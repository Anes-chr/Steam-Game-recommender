"""Full-scale preprocessing pipeline for Modern Steam Data (Kozyriev 41M + FronkonGames 192 MB Parquet).

Streams recommendations.csv in 2M-row chunks (low RAM, zero arbitrary downsampling) and exports the exact
schema expected by src/training/mine_rules.py, src/training/recommender.py, src/evaluation/baselines.py, and app/server.py.

Usage:
    python src/preprocessing/preprocess_modern.py --out-dir data_modern
    python src/preprocessing/preprocess_modern.py --kozyriev-dir <path> --fronkon-parquet <path> --out-dir data_modern
"""

import argparse
import ast
import html
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

MIN_HOURS_PLAYED = 1.0
MAX_USER_GAMES = 200
MIN_USER_GAMES = 3
MIN_ITEM_PLAYERS = 30
BAYESIAN_M = 10.0
SEED = 42

NON_GAME_GENRES = {
    "utilities",
    "web publishing",
    "video production",
    "software training",
    "audio production",
    "photo editing",
    "accounting",
    "design & illustration",
    "animation & modeling",
    "education",
}

NON_GAME_TITLE_RE = re.compile(
    r"\b(?:demo|beta|playtest|test server|public test|dedicated server|sdk|soundtrack|ost|trailer|artbook|benchmark|server tool)\b",
    re.IGNORECASE,
)


def _parse_tokens(val):
    """Parse list, dict (SteamSpy tag votes), JSON array, or comma-separated string into unique lowercase tokens."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    raw_items = []
    if isinstance(val, dict):
        raw_items = [k for k, _ in sorted(val.items(), key=lambda kv: -float(kv[1] or 0))]
    elif isinstance(val, (list, tuple, np.ndarray)):
        raw_items = list(val)
    elif isinstance(val, str):
        s = val.strip()
        if not s:
            return []
        if s.startswith("{") or s.startswith("["):
            try:
                return _parse_tokens(json.loads(s))
            except Exception:
                try:
                    return _parse_tokens(ast.literal_eval(s))
                except Exception:
                    pass
        raw_items = [x.strip() for x in s.split(",")]
    else:
        return []

    seen, out = set(), []
    for x in raw_items:
        if x is None:
            continue
        t = html.unescape(str(x)).strip().lower()
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _pick_col(df, candidates):
    cols_lower = {c.lower().replace(" ", "_"): c for c in df.columns}
    for cand in candidates:
        key = cand.lower().replace(" ", "_")
        if key in cols_lower:
            return cols_lower[key]
    return None


def _parse_price(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).strip().lower()
    if "free" in s:
        return 0.0
    m = re.search(r"\d+(?:[.,]\d+)?", s)
    return float(m.group().replace(",", ".")) if m else np.nan


def load_and_merge_games(kozyriev_dir: Path | None, fronkon_parquet: Path | None):
    """Build unified cleaned game catalog favoring FronkonGames (up to 2026) + Kozyriev fallback."""
    frames = []

    # Preload Kozyriev games_metadata.json tags so we can enrich FronkonGames rows as well
    meta_tags = {}
    if kozyriev_dir and (kozyriev_dir / "games_metadata.json").exists():
        with open(kozyriev_dir / "games_metadata.json", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    aid = str(int(rec["app_id"]))
                    meta_tags[aid] = _parse_tokens(rec.get("tags", []))
                except Exception:
                    continue

    if fronkon_parquet and fronkon_parquet.exists():
        fg = pd.read_parquet(fronkon_parquet)
        c_id = _pick_col(fg, ["appid", "app_id", "id"])
        c_name = _pick_col(fg, ["name", "app_name", "title"])
        c_dev = _pick_col(fg, ["developers", "developer"])
        c_pub = _pick_col(fg, ["publishers", "publisher"])
        c_gen = _pick_col(fg, ["genres"])
        c_tag = _pick_col(fg, ["tags"])
        c_cat = _pick_col(fg, ["categories", "specs"])
        c_price = _pick_col(fg, ["price"])
        c_meta = _pick_col(fg, ["metacritic_score", "metascore"])
        c_pos = _pick_col(fg, ["positive"])
        c_neg = _pick_col(fg, ["negative"])
        c_us = _pick_col(fg, ["user_score"])

        sub = pd.DataFrame()
        sub["item_id"] = pd.to_numeric(fg[c_id], errors="coerce")
        sub = sub.dropna(subset=["item_id"]).copy()
        fg = fg.loc[sub.index]
        sub["item_id"] = sub["item_id"].astype(np.int64).astype(str)
        sub["app_name"] = fg[c_name].astype("string").map(lambda s: html.unescape(s).strip() if pd.notna(s) else pd.NA)
        sub["developer"] = [_parse_tokens(x)[0] if _parse_tokens(x) else "unknown" for x in fg[c_dev]] if c_dev else "unknown"
        sub["publisher"] = [_parse_tokens(x)[0] if _parse_tokens(x) else "unknown" for x in fg[c_pub]] if c_pub else "unknown"
        sub["genres"] = [_parse_tokens(x) for x in fg[c_gen]] if c_gen else [[] for _ in range(len(sub))]
        fg_tags = [_parse_tokens(x) for x in fg[c_tag]] if c_tag else [[] for _ in range(len(sub))]
        # Merge FronkonGames tags + Kozyriev tags (if FronkonGames tags are sparse)
        merged_tags = []
        for iid, ft in zip(sub["item_id"], fg_tags):
            kt = meta_tags.get(iid, [])
            if not kt:
                merged_tags.append(ft)
            elif not ft:
                merged_tags.append(kt)
            else:
                seen = set(ft)
                merged_tags.append(ft + [t for t in kt if t not in seen])
        sub["tags"] = merged_tags
        sub["specs"] = [_parse_tokens(x) for x in fg[c_cat]] if c_cat else [[] for _ in range(len(sub))]
        sub["price"] = fg[c_price].apply(_parse_price) if c_price else 0.0
        ms = pd.to_numeric(fg[c_meta], errors="coerce") if c_meta else pd.Series(np.nan, index=fg.index)
        sub["metascore_missing"] = ms.isna() | (ms <= 0)
        sub["metascore_norm"] = np.where(sub["metascore_missing"], np.nan, (ms / 100.0).clip(0.0, 1.0))

        if c_pos and c_neg:
            pos = pd.to_numeric(fg[c_pos], errors="coerce").fillna(0.0)
            neg = pd.to_numeric(fg[c_neg], errors="coerce").fillna(0.0)
            tot = pos + neg
            sub["sentiment_missing"] = tot <= 0
            sub["sentiment_score"] = np.where(tot > 0, (2.0 * pos / np.maximum(tot, 1.0)) - 1.0, np.nan)
        elif c_us:
            us = pd.to_numeric(fg[c_us], errors="coerce")
            sub["sentiment_missing"] = us.isna() | (us <= 0)
            sub["sentiment_score"] = np.where(sub["sentiment_missing"], np.nan, (us / 50.0) - 1.0)
        else:
            sub["sentiment_missing"] = True
            sub["sentiment_score"] = np.nan

        sub["source_prio"] = 0
        frames.append(sub)

    if kozyriev_dir and (kozyriev_dir / "games.csv").exists():
        kg = pd.read_csv(kozyriev_dir / "games.csv")

        c_id = _pick_col(kg, ["app_id", "appid", "id"])
        c_name = _pick_col(kg, ["title", "app_name", "name"])
        c_price = _pick_col(kg, ["price_final", "price_original", "price"])
        c_pos = _pick_col(kg, ["positive_ratio"])

        ksub = pd.DataFrame()
        ksub["item_id"] = pd.to_numeric(kg[c_id], errors="coerce")
        ksub = ksub.dropna(subset=["item_id"]).copy()
        kg = kg.loc[ksub.index]
        ksub["item_id"] = ksub["item_id"].astype(np.int64).astype(str)
        ksub["app_name"] = kg[c_name].astype("string").map(lambda s: html.unescape(s).strip() if pd.notna(s) else pd.NA)
        ksub["developer"] = "unknown"
        ksub["publisher"] = "unknown"
        ksub["genres"] = [[] for _ in range(len(ksub))]
        ksub["tags"] = [meta_tags.get(iid, []) for iid in ksub["item_id"]]
        ksub["specs"] = [[] for _ in range(len(ksub))]
        ksub["price"] = kg[c_price].apply(_parse_price) if c_price else 0.0
        ksub["metascore_missing"] = True
        ksub["metascore_norm"] = np.nan
        if c_pos:
            pr = pd.to_numeric(kg[c_pos], errors="coerce")
            ksub["sentiment_missing"] = pr.isna()
            ksub["sentiment_score"] = (pr / 50.0) - 1.0
        else:
            ksub["sentiment_missing"] = True
            ksub["sentiment_score"] = np.nan
        ksub["source_prio"] = 1
        frames.append(ksub)

    if not frames:
        raise FileNotFoundError("No game metadata files found (provide FronkonGames parquet and/or Kozyriev games.csv).")

    df = pd.concat(frames, ignore_index=True)
    df = df[df["app_name"].notna() & (df["app_name"] != "")]
    df = df.sort_values("source_prio").drop_duplicates(subset="item_id", keep="first").reset_index(drop=True)
    n_valid = len(df)

    is_dlc = df["specs"].map(lambda s: "downloadable content" in s)
    is_non_game = df["app_name"].astype(str).str.contains(NON_GAME_TITLE_RE, regex=True, na=False)
    is_software = df["genres"].map(lambda gs: len(gs) > 0 and all(g in NON_GAME_GENRES for g in gs))
    df = df[~(is_dlc | is_non_game | is_software)].reset_index(drop=True)

    tags_genres = []
    for gs, ts in zip(df["genres"], df["tags"]):
        seen, merged = set(), []
        for tok in gs + ts:
            if tok not in seen:
                seen.add(tok)
                merged.append(tok)
        tags_genres.append(merged)
    df["tags_genres"] = tags_genres

    df["price"] = df["price"].fillna(df["price"].median()).fillna(0.0).astype(float)
    ms_mean = float(df["metascore_norm"].mean()) if df["metascore_norm"].notna().any() else 0.7
    sent_mean = float(df["sentiment_score"].mean()) if df["sentiment_score"].notna().any() else 0.3
    df["metascore_norm"] = df["metascore_norm"].fillna(ms_mean).astype(float)
    df["sentiment_score"] = df["sentiment_score"].fillna(sent_mean).clip(-1.0, 1.0).astype(float)
    df["app_name"] = df["app_name"].astype(str)

    games_clean = df[
        [
            "item_id", "app_name", "developer", "publisher",
            "genres", "tags", "tags_genres", "specs", "price",
            "metascore_norm", "metascore_missing", "sentiment_score", "sentiment_missing",
        ]
    ].copy()

    stats = {
        "raw_merged_unique_ids": int(n_valid),
        "removed_dlc_spec": int(is_dlc.sum()),
        "removed_non_game_title": int((~is_dlc & is_non_game).sum()),
        "removed_software_genre": int((~is_dlc & ~is_non_game & is_software).sum()),
        "cleaned_games": int(len(games_clean)),
    }
    return games_clean, stats


def stream_kozyriev_positive_interactions(rec_csv: Path, valid_game_ids_int: set[int], chunksize: int = 2_000_000):
    """Pass 1: Stream recommendations.csv with compact int32/float32 arrays (low RAM, full 41M scan)."""
    use_cols = ["app_id", "user_id", "is_recommended", "hours"]
    pos_chunks = []
    hours_bins = Counter()
    n_raw_rows = 0
    n_pos_raw = 0
    n_neg_raw = 0

    for idx_c, chunk in enumerate(pd.read_csv(rec_csv, usecols=lambda c: c in use_cols, chunksize=chunksize)):
        n_raw_rows += len(chunk)
        app_num = pd.to_numeric(chunk["app_id"], errors="coerce")
        uid_num = pd.to_numeric(chunk["user_id"], errors="coerce")
        valid_mask = app_num.notna() & uid_num.notna()
        aids = app_num.loc[valid_mask].astype(np.int32)
        in_cat = aids.isin(valid_game_ids_int)
        if not in_cat.any():
            continue
        sub = chunk.loc[valid_mask].loc[in_cat]
        aids_arr = aids.loc[in_cat].to_numpy(dtype=np.int32)
        uids_arr = uid_num.loc[valid_mask].loc[in_cat].to_numpy(dtype=np.int32)
        hrs = pd.to_numeric(sub["hours"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float32)
        rec_b = sub["is_recommended"].astype(bool).to_numpy()
        n_pos_raw += int(rec_b.sum())
        n_neg_raw += int((~rec_b).sum())

        hours_bins["<1h"] += int((hrs < 1.0).sum())
        hours_bins["1-5h"] += int(((hrs >= 1.0) & (hrs < 5.0)).sum())
        hours_bins["5-20h"] += int(((hrs >= 5.0) & (hrs < 20.0)).sum())
        hours_bins[">=20h"] += int((hrs >= 20.0).sum())

        keep = rec_b & (hrs >= MIN_HOURS_PLAYED)
        if keep.any():
            pos_chunks.append(
                pd.DataFrame(
                    {
                        "user_id": uids_arr[keep],
                        "app_id": aids_arr[keep],
                        "hours": hrs[keep],
                    }
                )
            )

        if (idx_c + 1) % 5 == 0:
            print(f"    streamed {n_raw_rows:,} rows...", flush=True)

    if not pos_chunks:
        raise ValueError("No positive interactions remained after filtering recommendations.csv.")

    pos_df = pd.concat(pos_chunks, ignore_index=True)
    pos_df = pos_df.sort_values("hours", ascending=False).drop_duplicates(subset=["user_id", "app_id"], keep="first")
    n_after_dedup = len(pos_df)

    # Iterative k-core on integer IDs (ultra-fast, minimal RAM)
    cur = pos_df
    for _ in range(10):
        n_before = len(cur)
        uc = cur.groupby("user_id")["app_id"].transform("count")
        cur = cur[uc >= MIN_USER_GAMES]
        ic = cur.groupby("app_id")["user_id"].transform("count")
        cur = cur[ic >= MIN_ITEM_PLAYERS]
        if len(cur) == n_before:
            break

    cur = (
        cur.sort_values(["user_id", "hours"], ascending=[True, False])
        .groupby("user_id", sort=False)
        .head(MAX_USER_GAMES)
        .reset_index(drop=True)
    )
    cur["user_id"] = cur["user_id"].astype(str)
    cur["item_id"] = cur["app_id"].astype(str)
    cur = cur.drop(columns=["app_id"])
    cur["weight"] = np.log1p(cur["hours"].to_numpy(dtype=np.float32)).astype(np.float32)

    inter_stats = {
        "raw_review_rows": int(n_raw_rows),
        "raw_positive_valid_games": int(n_pos_raw),
        "raw_negative_valid_games": int(n_neg_raw),
        "positive_ge1h_dedup": int(n_after_dedup),
        "hours_bins_raw_valid_games": dict(hours_bins),
        "kcore_users": int(cur["user_id"].nunique()),
        "kcore_items": int(cur["item_id"].nunique()),
        "kcore_positive_interactions": int(len(cur)),
    }
    return cur, inter_stats


def stream_train_dislike_table(
    rec_csv: Path,
    catalog_item_ids: list[str],
    eval_blocked_users: set[str],
    chunksize: int = 2_000_000,
):
    """Pass 2: Stream recommendations.csv to compute train-only Bayesian dislike rates with zero RAM blowup."""
    cat_int_map = {int(iid): idx for idx, iid in enumerate(catalog_item_ids)}
    n_cat = len(catalog_item_ids)
    n_pos = np.zeros(n_cat, dtype=np.int64)
    n_neg = np.zeros(n_cat, dtype=np.int64)
    n_excluded = 0

    use_cols = ["app_id", "user_id", "is_recommended"]
    for chunk in pd.read_csv(rec_csv, usecols=lambda c: c in use_cols, chunksize=chunksize):
        app_num = pd.to_numeric(chunk["app_id"], errors="coerce")
        valid_mask = app_num.notna() & chunk["user_id"].notna()
        chunk = chunk.loc[valid_mask].copy()
        cidx = app_num.loc[valid_mask].astype(np.int64).map(cat_int_map)
        in_cat = cidx.notna()
        if not in_cat.any():
            continue
        chunk = chunk.loc[in_cat].copy()
        uids = chunk["user_id"].astype(str).str.strip()
        is_eval = uids.isin(eval_blocked_users).to_numpy()
        n_excluded += int(is_eval.sum())

        train_mask = ~is_eval
        if not train_mask.any():
            continue
        t_cidx = cidx.loc[in_cat].to_numpy()[train_mask].astype(np.int32)
        t_rec = chunk["is_recommended"].astype(bool).to_numpy()[train_mask]
        np.add.at(n_pos, t_cidx[t_rec], 1)
        np.add.at(n_neg, t_cidx[~t_rec], 1)

    n_rev = n_pos + n_neg
    tot_pos = int(n_pos.sum())
    tot_neg = int(n_neg.sum())
    global_neg_rate = float(tot_neg / max(1, tot_pos + tot_neg))
    dislike_rate = (n_neg + BAYESIAN_M * global_neg_rate) / (n_rev + BAYESIAN_M)

    dislike_df = pd.DataFrame(
        {
            "item_id": catalog_item_ids,
            "n_reviews": n_rev,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "dislike_rate": dislike_rate.astype(np.float64),
        }
    )
    rev_stats = {
        "train_catalog_reviews": int(tot_pos + tot_neg),
        "excluded_val_test_reviews": int(n_excluded),
        "global_neg_rate": round(global_neg_rate, 4),
    }
    return dislike_df, rev_stats


def build_eval_df(df_split, item2idx, seed):
    rng = np.random.default_rng(seed)
    sub = df_split[df_split["item_id"].isin(item2idx)].copy()
    sub["item_idx"] = sub["item_id"].map(item2idx).astype(np.int32)

    records = []
    for uid, grp in sub.groupby("user_id", sort=True):
        if len(grp) < MIN_USER_GAMES:
            continue
        items = grp["item_idx"].to_numpy(dtype=np.int32)
        weights = grp["weight"].to_numpy(dtype=np.float32)
        n = len(items)
        n_target = max(1, min(20, int(round(0.2 * n))))
        if n - n_target < 2:
            n_target = n - 2
        perm = rng.permutation(n)
        tgt_idx = perm[:n_target]
        hist_idx = perm[n_target:]
        records.append(
            {
                "user_id": uid,
                "history_items": items[hist_idx].tolist(),
                "history_weights": [round(float(w), 4) for w in weights[hist_idx]],
                "target_items": items[tgt_idx].tolist(),
            }
        )
    return pd.DataFrame(records)


def run_pipeline(kozyriev_dir: Path, fronkon_parquet: Path | None, out_dir: Path, chunksize: int = 2_000_000):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading & merging FronkonGames + Kozyriev game metadata...", flush=True)
    games_clean, game_stats = load_and_merge_games(kozyriev_dir, fronkon_parquet)
    valid_ids_int = {int(iid) for iid in games_clean["item_id"]}
    print(f"  Cleaned games catalog: {game_stats['cleaned_games']:,}", flush=True)

    rec_csv = kozyriev_dir / "recommendations.csv"
    if not rec_csv.exists():
        raise FileNotFoundError(f"Missing recommendations.csv at {rec_csv}")

    print("[2/5] Streaming recommendations.csv (Pass 1) & applying lossless iterative k-core...", flush=True)
    interactions, inter_stats = stream_kozyriev_positive_interactions(rec_csv, valid_ids_int, chunksize=chunksize)
    print(
        f"  Post k-core: {inter_stats['kcore_users']:,} users, {inter_stats['kcore_items']:,} items, "
        f"{inter_stats['kcore_positive_interactions']:,} positive interactions",
        flush=True,
    )

    print("[3/5] Strict 70/15/15 user split BEFORE building catalog & CSR matrices...", flush=True)
    unique_users = np.array(sorted(interactions["user_id"].unique()))
    rng = np.random.default_rng(SEED)
    perm_u = rng.permutation(len(unique_users))
    n_u = len(unique_users)
    n_tr = int(0.70 * n_u)
    n_va = int(0.15 * n_u)

    train_users = set(unique_users[perm_u[:n_tr]])
    val_users = set(unique_users[perm_u[n_tr : n_tr + n_va]])
    test_users = set(unique_users[perm_u[n_tr + n_va :]])

    assert train_users.isdisjoint(val_users)
    assert train_users.isdisjoint(test_users)
    assert val_users.isdisjoint(test_users)

    train_df = interactions[interactions["user_id"].isin(train_users)].copy()
    val_df = interactions[interactions["user_id"].isin(val_users)].copy()
    test_df = interactions[interactions["user_id"].isin(test_users)].copy()

    train_item_counts = train_df.groupby("item_id")["user_id"].nunique()
    catalog_item_ids = sorted(train_item_counts[train_item_counts >= max(5, MIN_ITEM_PLAYERS // 2)].index)
    item2idx = {iid: idx for idx, iid in enumerate(catalog_item_ids)}
    catalog_set = set(catalog_item_ids)

    train_cat = train_df[train_df["item_id"].isin(item2idx)].copy()
    train_user_ids = sorted(train_cat["user_id"].unique())
    train_u2idx = {u: idx for idx, u in enumerate(train_user_ids)}

    rows = train_cat["user_id"].map(train_u2idx).to_numpy(dtype=np.int32)
    cols = train_cat["item_id"].map(item2idx).to_numpy(dtype=np.int32)
    vals_w = train_cat["weight"].to_numpy(dtype=np.float32)
    vals_b = np.ones(len(train_cat), dtype=np.int8)

    n_tu, n_ci = len(train_user_ids), len(catalog_item_ids)
    R_train_weighted = sp.csr_matrix((vals_w, (rows, cols)), shape=(n_tu, n_ci))
    R_train_binary = sp.csr_matrix((vals_b, (rows, cols)), shape=(n_tu, n_ci))

    sp.save_npz(out_dir / "R_train_weighted.npz", R_train_weighted)
    sp.save_npz(out_dir / "R_train_binary.npz", R_train_binary)
    with open(out_dir / "item_index.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "item_ids": catalog_item_ids,
                "item2idx": item2idx,
                "n_train_users": n_tu,
                "n_catalog_items": n_ci,
            },
            f,
        )

    item_pop_counts = np.asarray(R_train_binary.sum(axis=0)).ravel().astype(int)
    pop_map = {iid: int(cnt) for iid, cnt in zip(catalog_item_ids, item_pop_counts)}
    games_clean["in_catalog"] = games_clean["item_id"].isin(catalog_set)
    games_clean["n_train_players"] = games_clean["item_id"].map(pop_map).fillna(0).astype(int)
    games_clean["pop_prob"] = (games_clean["n_train_players"] / max(1, n_tu)).astype(float)
    games_clean["self_info"] = np.where(
        games_clean["n_train_players"] > 0,
        -np.log2(games_clean["pop_prob"].clip(lower=1.0 / max(1, n_tu))),
        math.log2(max(2, n_tu)),
    ).astype(float)
    games_clean.to_parquet(out_dir / "games.parquet", index=False)

    print("[4/5] Building validation/test splits & streaming train-only dislike table (Pass 2)...", flush=True)
    val_eval = build_eval_df(val_df, item2idx, SEED + 1)
    test_eval = build_eval_df(test_df, item2idx, SEED + 2)
    val_eval.to_parquet(out_dir / "val_eval.parquet", index=False)
    test_eval.to_parquet(out_dir / "test_eval.parquet", index=False)

    assert set(val_eval["user_id"]).isdisjoint(set(train_user_ids))
    assert set(test_eval["user_id"]).isdisjoint(set(train_user_ids))
    assert set(val_eval["user_id"]).isdisjoint(set(test_eval["user_id"]))

    dislike_df, rev_stats = stream_train_dislike_table(
        rec_csv, catalog_item_ids, val_users | test_users, chunksize=chunksize
    )
    dislike_df.to_parquet(out_dir / "dislike_table.parquet", index=False)

    print("[5/5] Saving prep_stats.json...", flush=True)
    prep_stats = {
        "source": "Kozyriev 41M + FronkonGames 2026",
        "games": game_stats,
        "interactions": inter_stats,
        "reviews": rev_stats,
        "splits": {
            "total_clean_users": int(n_u),
            "train_users_with_catalog_items": int(n_tu),
            "val_eval_users": int(len(val_eval)),
            "test_eval_users": int(len(test_eval)),
            "catalog_items": int(n_ci),
            "train_nnz": int(R_train_binary.nnz),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(out_dir / "prep_stats.json", "w", encoding="utf-8") as f:
        json.dump(prep_stats, f, indent=2)

    print(f"DONE in {prep_stats['elapsed_sec']}s | train={n_tu:,}, val_eval={len(val_eval):,}, test_eval={len(test_eval):,}, catalog={n_ci:,}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Preprocess Kozyriev + FronkonGames into modern Parquet/CSR artifacts.")
    parser.add_argument("--manifest", type=Path, default=Path("data_modern_raw/manifest.json"))
    parser.add_argument("--kozyriev-dir", type=Path, default=None)
    parser.add_argument("--fronkon-parquet", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data_modern"))
    parser.add_argument("--chunksize", type=int, default=2_000_000)
    args = parser.parse_args()

    k_dir = args.kozyriev_dir
    f_pq = args.fronkon_parquet
    if args.manifest.exists():
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        k_dir = k_dir or (Path(manifest["kozyriev_dir"]) if "kozyriev_dir" in manifest else None)
        f_pq = f_pq or (Path(manifest["fronkongames_parquet"]) if "fronkongames_parquet" in manifest else None)

    if k_dir is None:
        raise FileNotFoundError("Kozyriev directory not provided and data_modern_raw/manifest.json not found.")

    run_pipeline(k_dir, f_pq, args.out_dir, chunksize=args.chunksize)


if __name__ == "__main__":
    main()
