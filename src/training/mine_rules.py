"""Association rule mining, algorithm benchmarking, statistical pruning, and tag rule mining.

Strictly operates on TRAIN split artifacts (R_train_binary.npz, games.parquet) — zero val/test leakage.
Outputs:
- reports_modern/mining_benchmark.json             (Apriori vs FP-Growth vs Eclat vs Closed/Maximal runtime & compression)
- reports_modern/pruning_stats.json                (Before/after statistical pruning diagnostics)
- data_modern/rules.parquet                        (Dual-bucket statistically pruned 1->1 + 2->1 rules with NPMI, Kulczynski, IR, chi2/Fisher)
- data_modern/rules_naive_unpruned.parquet         (True unpruned high-support confidence-sorted baseline)
- data_modern/rules_maximal.parquet                (Rules from Maximal itemset compression)
- data_modern/tag_rules.parquet                    (Secondary Tag/Genre association rules for cold-start fallback)
"""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from mlxtend.frequent_patterns import apriori
from scipy.stats import chi2, hypergeom

DATA_DIR = Path("data_modern")
REPORT_DIR = Path("reports_modern")

MIN_COUNT_1TO1 = 10
MIN_SUPP_2TO1 = 0.005
BUCKET_ACC_1TO1 = 45
BUCKET_SEM_1TO1 = 65
MAX_RULES_2TO1 = 50_000
MAX_PER_CONSEQUENT_2TO1 = 500


def eclat_maxlen3(B_sub, col_ids, min_count):
    """Fast exact vertical Eclat bounded to max_len=3 using sparse pair pruning."""
    n_tx = B_sub.shape[0]
    B_int = B_sub.astype(np.int32)
    C = (B_int.T @ B_int).tocoo()

    counts = np.asarray(B_int.sum(axis=0)).ravel().astype(np.int32)
    B_csc = B_sub.tocsc()

    tidsets = {}
    results = {}
    for j in range(B_sub.shape[1]):
        if counts[j] >= min_count:
            cid = int(col_ids[j])
            tidsets[cid] = B_csc.indices[B_csc.indptr[j] : B_csc.indptr[j + 1]].astype(np.int32)
            results[frozenset((cid,))] = int(counts[j]) / n_tx

    adj = defaultdict(set)
    pair_list = []
    for r, c, v in zip(C.row, C.col, C.data):
        if r < c and v >= min_count:
            a, b = int(col_ids[r]), int(col_ids[c])
            results[frozenset((a, b))] = int(v) / n_tx
            adj[a].add(b)
            adj[b].add(a)
            pair_list.append((a, b))

    for a, b in pair_list:
        common_c = sorted(c for c in (adj[a] & adj[b]) if c > b)
        if not common_c:
            continue
        tab = np.intersect1d(tidsets[a], tidsets[b], assume_unique=True)
        for c in common_c:
            cnt = int(np.intersect1d(tab, tidsets[c], assume_unique=True).shape[0])
            if cnt >= min_count:
                results[frozenset((a, b, c))] = cnt / n_tx

    return results


def fpgrowth_maxlen3(B_sub, col_ids, min_count):
    """Exact depth-bounded FP-Growth (stops conditional recursion at depth 3)."""
    n_tx = B_sub.shape[0]
    counts = np.asarray(B_sub.sum(axis=0)).ravel().astype(np.int32)
    freq_mask = counts >= min_count
    order = np.argsort(-counts[freq_mask])
    ordered_local = np.where(freq_mask)[0][order]
    rank_map = {int(loc): r for r, loc in enumerate(ordered_local)}
    rank_to_cid = [int(col_ids[loc]) for loc in ordered_local]

    results = {}
    for r, cid in enumerate(rank_to_cid):
        results[frozenset((cid,))] = int(counts[ordered_local[r]]) / n_tx

    children = [{}]
    parent = [-1]
    node_item = [-1]
    node_cnt = [0]
    header = defaultdict(list)

    B_csr = B_sub.tocsr()
    for u in range(n_tx):
        s, e = B_csr.indptr[u], B_csr.indptr[u + 1]
        tx = sorted(rank_map[int(j)] for j in B_csr.indices[s:e] if int(j) in rank_map)
        if not tx:
            continue
        cur = 0
        for item_r in tx:
            nxt = children[cur].get(item_r)
            if nxt is None:
                nxt = len(children)
                children.append({})
                parent.append(cur)
                node_item.append(item_r)
                node_cnt.append(1)
                children[cur][item_r] = nxt
                header[item_r].append(nxt)
            else:
                node_cnt[nxt] += 1
            cur = nxt

    def _mine(hdr, suffix, depth):
        for item_r in sorted(hdr.keys(), reverse=True):
            cid = rank_to_cid[item_r]
            new_sfx = suffix + (cid,)
            paths = []
            cond_cnt = defaultdict(int)
            tot_sup = 0
            for nd in hdr[item_r]:
                w = node_cnt[nd]
                tot_sup += w
                p = parent[nd]
                path = []
                while p > 0:
                    pr = node_item[p]
                    path.append(pr)
                    cond_cnt[pr] += w
                    p = parent[p]
                if path:
                    paths.append((path, w))
            if depth >= 2:
                results[frozenset(new_sfx)] = tot_sup / n_tx
            if depth >= 3:
                continue
            freq_cond = {r for r, c in cond_cnt.items() if c >= min_count}
            if not freq_cond:
                continue
            if depth == 2:
                for r in freq_cond:
                    results[frozenset(new_sfx + (rank_to_cid[r],))] = cond_cnt[r] / n_tx
                continue
            c_hdr = defaultdict(list)
            c_children = [{}]
            c_parent = [-1]
            c_item = [-1]
            c_cnt = [0]
            for path, w in paths:
                f_path = sorted((r for r in path if r in freq_cond), key=lambda r: -cond_cnt[r])
                if not f_path:
                    continue
                cur = 0
                for r in f_path:
                    nxt = c_children[cur].get(r)
                    if nxt is None:
                        nxt = len(c_children)
                        c_children.append({})
                        c_parent.append(cur)
                        c_item.append(r)
                        c_cnt.append(w)
                        c_children[cur][r] = nxt
                        c_hdr[r].append(nxt)
                    else:
                        c_cnt[nxt] += w
                    cur = nxt
            for r2, nds2 in c_hdr.items():
                sup2 = sum(c_cnt[n2] for n2 in nds2)
                s2 = new_sfx + (rank_to_cid[r2],)
                results[frozenset(s2)] = sup2 / n_tx
                d3_cnt = defaultdict(int)
                for n2 in nds2:
                    w2 = c_cnt[n2]
                    p2 = c_parent[n2]
                    while p2 > 0:
                        d3_cnt[c_item[p2]] += w2
                        p2 = c_parent[p2]
                for r3, c3 in d3_cnt.items():
                    if c3 >= min_count:
                        results[frozenset(s2 + (rank_to_cid[r3],))] = c3 / n_tx

    _mine(header, (), 1)
    return results


def extract_closed_and_maximal(freq_map):
    """Extract exact Closed and Maximal itemsets from a frequent itemset dict."""
    by_len = defaultdict(list)
    for s, v in freq_map.items():
        by_len[len(s)].append((s, v))

    closed_map = {}
    maximal_map = {}
    for k_len, items_k in by_len.items():
        supers = by_len.get(k_len + 1, [])
        for s, v in items_k:
            has_super = False
            has_same_sup = False
            for sup_s, sup_v in supers:
                if s.issubset(sup_s):
                    has_super = True
                    if abs(sup_v - v) < 1e-12:
                        has_same_sup = True
                        break
            if not has_same_sup:
                closed_map[s] = v
            if not has_super:
                maximal_map[s] = v
    return closed_map, maximal_map


def benchmark_miners(R_bin, R_w):
    """Compare Apriori, FP-Growth, Eclat, and Closed/Maximal on top-50 train baskets."""
    n_u, n_i = R_bin.shape
    # Cap algorithm-timing benchmark matrix at 50,000 train users for fast Apriori/FP-Growth comparison
    if n_u > 50_000:
        rng = np.random.default_rng(42)
        u_iter = np.sort(rng.choice(n_u, size=50_000, replace=False))
    else:
        u_iter = range(n_u)

    tx_rows, tx_cols = [], []
    tx_id = 0
    for u in u_iter:
        s, e = R_w.indptr[u], R_w.indptr[u + 1]
        if e - s < 2:
            continue
        order = np.argsort(-R_w.data[s:e])[:50]
        picked = R_w.indices[s:e][order]
        tx_rows.extend([tx_id] * len(picked))
        tx_cols.extend(picked.tolist())
        tx_id += 1

    B = sp.csr_matrix(
        (np.ones(len(tx_rows), dtype=bool), (tx_rows, tx_cols)),
        shape=(tx_id, n_i),
        dtype=bool,
    )
    n_tx = B.shape[0]
    counts = np.asarray(B.sum(axis=0)).ravel()

    bench_supps = [0.05, 0.03, 0.02] if (counts >= 0.05 * n_tx).sum() >= 10 else [0.005, 0.002, 0.001]
    bench_rows = []
    for supp in bench_supps:
        min_cnt = max(2, int(math.ceil(supp * n_tx)))
        freq_cols = np.where(counts >= min_cnt)[0]
        B_sub = B[:, freq_cols].tocsr()
        df_dense = pd.DataFrame(B_sub.toarray(), columns=[int(c) for c in freq_cols])

        t0 = time.perf_counter()
        fp_map = fpgrowth_maxlen3(B_sub, freq_cols, min_cnt)
        t_fp = time.perf_counter() - t0

        t0 = time.perf_counter()
        ec_map = eclat_maxlen3(B_sub, freq_cols, min_cnt)
        t_ec = time.perf_counter() - t0

        t0 = time.perf_counter()
        res_ap = apriori(df_dense, min_support=supp, use_colnames=True, max_len=3, low_memory=True)
        t_ap = time.perf_counter() - t0
        n_ap = len(res_ap)

        t0 = time.perf_counter()
        closed_map, maximal_map = extract_closed_and_maximal(fp_map)
        t_cm = time.perf_counter() - t0

        assert len(fp_map) == len(ec_map) == n_ap, f"Mismatch: fp={len(fp_map)}, ec={len(ec_map)}, ap={n_ap}"

        row = {
            "min_support": supp,
            "n_transactions": int(n_tx),
            "n_freq_1items": int(len(freq_cols)),
            "apriori_sec": round(t_ap, 3),
            "fpgrowth_sec": round(t_fp, 3),
            "eclat_sec": round(t_ec, 3),
            "closed_maximal_sec": round(t_cm, 3),
            "n_frequent_itemsets": int(len(fp_map)),
            "n_apriori_itemsets": int(n_ap),
            "n_eclat_itemsets": int(len(ec_map)),
            "n_closed_itemsets": int(len(closed_map)),
            "n_maximal_itemsets": int(len(maximal_map)),
            "closed_compression_pct": round(100.0 * (1.0 - len(closed_map) / max(1, len(fp_map))), 2),
            "maximal_compression_pct": round(100.0 * (1.0 - len(maximal_map) / max(1, len(fp_map))), 2),
        }
        bench_rows.append(row)
        print(
            f"  [supp={supp:.3f}] exact={len(fp_map):6d} | "
            f"Apriori={t_ap:.2f}s, FP-Growth={t_fp:.2f}s, Eclat={t_ec:.2f}s | "
            f"Maximal={len(maximal_map)} (-{row['maximal_compression_pct']}%)",
            flush=True,
        )

    supp_mx = 0.01 if bench_supps[0] == 0.05 else 0.0005
    mc_mx = max(2, int(math.ceil(supp_mx * n_tx)))
    fc_mx = np.where(counts >= mc_mx)[0]
    if len(fc_mx) > 800:
        fc_mx = np.sort(fc_mx[np.argsort(-counts[fc_mx])[:800]])
        mc_mx = max(mc_mx, int(counts[fc_mx].min()))
    fp_01 = eclat_maxlen3(B[:, fc_mx].tocsr(), fc_mx, mc_mx)
    _, mx_01 = extract_closed_and_maximal(fp_01)
    print(f"  [supp={supp_mx:.3f} maximal] freq={len(fp_01):,} -> maximal={len(mx_01):,}", flush=True)

    return bench_rows, (mx_01, fp_01), n_tx


def compute_rule_stats_vectorized(n_A, n_B, n_AB, N):
    """Vectorized Support, Confidence, Lift, NPMI, Kulczynski, Imbalance Ratio, and Chi2/Fisher p-value."""
    n_A = n_A.astype(np.float64)
    n_B = n_B.astype(np.float64)
    n_AB = n_AB.astype(np.float64)
    Nf = float(N)

    supp = n_AB / Nf
    conf = n_AB / np.maximum(n_A, 1.0)
    rev_conf = n_AB / np.maximum(n_B, 1.0)
    lift = conf / np.maximum(n_B / Nf, 1e-12)
    npmi = np.clip(
        np.log(np.maximum(lift, 1e-12)) / np.maximum(-np.log(np.maximum(supp, 1e-12)), 1e-12),
        -1.0,
        1.0,
    )
    kulc = 0.5 * (conf + rev_conf)
    denom_ir = n_A + n_B - n_AB
    ir = np.abs(n_A - n_B) / np.maximum(denom_ir, 1.0)

    a = n_AB
    b = np.maximum(0.0, n_A - a)
    c = np.maximum(0.0, n_B - a)
    d = np.maximum(0.0, Nf - n_A - n_B + a)

    num = Nf * np.maximum(0.0, np.abs(a * d - b * c) - 0.5 * Nf) ** 2
    den = np.maximum((a + b) * (c + d) * (a + c) * (b + d), 1.0)
    chi2_stat = np.where(a * d > b * c, num / den, 0.0)
    p_vals = chi2.sf(chi2_stat, df=1)

    min_exp = np.minimum(n_A * n_B, np.minimum(n_A * (Nf - n_B), (Nf - n_A) * n_B)) / Nf
    low_mask = (min_exp < 5.0) & (lift > 1.0)
    if np.any(low_mask):
        p_vals[low_mask] = hypergeom.sf(
            a[low_mask].astype(np.int64) - 1,
            int(N),
            n_A[low_mask].astype(np.int64),
            n_B[low_mask].astype(np.int64),
        )

    return supp, conf, rev_conf, lift, npmi, kulc, ir, chi2_stat, p_vals


def _build_rule_df(ant_len, ant_1, ant_2, cons, n_AB, stats):
    supp, conf, rev_conf, lift, npmi, kulc, ir, chi2_stat, p_vals = stats
    return pd.DataFrame(
        {
            "ant_len": ant_len,
            "ant_1": ant_1,
            "ant_2": ant_2,
            "cons": cons,
            "n_AB": n_AB,
            "support": supp.astype(np.float32),
            "confidence": conf.astype(np.float32),
            "rev_confidence": rev_conf.astype(np.float32),
            "lift": lift.astype(np.float32),
            "npmi": npmi.astype(np.float32),
            "kulczynski": kulc.astype(np.float32),
            "ir": ir.astype(np.float32),
            "chi2": chi2_stat.astype(np.float32),
            "p_value": p_vals.astype(np.float64),
        }
    )


def mine_full_1to1_rules(R_bin):
    """Exact full-catalog 1->1 co-occurrence rules via sparse matrix multiplication."""
    N, _ = R_bin.shape
    min_cnt = 15 if N > 200_000 else MIN_COUNT_1TO1
    R_int = R_bin.astype(np.int32)
    C = (R_int.T @ R_int).tocoo()

    item_counts = np.asarray(R_int.sum(axis=0)).ravel().astype(np.int64)
    mask = (C.row != C.col) & (C.data >= min_cnt)
    ants = C.row[mask].astype(np.int32)
    conss = C.col[mask].astype(np.int32)
    n_AB = C.data[mask].astype(np.int64)
    stats = compute_rule_stats_vectorized(item_counts[ants], item_counts[conss], n_AB, N)
    df = _build_rule_df(
        np.ones(len(ants), dtype=np.int8),
        ants,
        np.full(len(ants), -1, dtype=np.int32),
        conss,
        n_AB.astype(np.int32),
        stats,
    )
    return df, item_counts


def mine_2to1_rules(R_bin, item_counts):
    """Exact 2->1 rules from length-3 frequent itemsets over full R_train_binary using pair-pruned Eclat."""
    N, _ = R_bin.shape
    supp_2 = 0.0005 if N > 200_000 else MIN_SUPP_2TO1
    min_cnt = max(MIN_COUNT_1TO1, int(math.ceil(supp_2 * N)))
    freq_cols = np.where(item_counts >= min_cnt)[0]
    cap_cols = 800 if N > 200_000 else 600
    if len(freq_cols) > cap_cols:
        top_local = np.argsort(-item_counts[freq_cols])[:cap_cols]
        freq_cols = np.sort(freq_cols[top_local])
        min_cnt = max(min_cnt, int(item_counts[freq_cols].min()))
    sup_map = eclat_maxlen3(R_bin[:, freq_cols].astype(bool).tocsr(), freq_cols, min_cnt)

    rows = []
    for S, s_supp in sup_map.items():
        if len(S) != 3:
            continue
        s_list = sorted(S)
        for b in s_list:
            A = tuple(x for x in s_list if x != b)
            a_supp = sup_map.get(frozenset(A))
            if not a_supp:
                continue
            rows.append((A[0], A[1], b, int(round(s_supp * N)), int(round(a_supp * N)), int(item_counts[b])))

    if not rows:
        return pd.DataFrame(
            columns=[
                "ant_len", "ant_1", "ant_2", "cons", "n_AB", "support",
                "confidence", "rev_confidence", "lift", "npmi", "kulczynski", "ir", "chi2", "p_value",
            ]
        )

    arr = np.array(rows, dtype=np.int64)
    stats = compute_rule_stats_vectorized(arr[:, 4], arr[:, 5], arr[:, 3], N)
    return _build_rule_df(
        np.full(len(arr), 2, dtype=np.int8),
        arr[:, 0].astype(np.int32),
        arr[:, 1].astype(np.int32),
        arr[:, 2].astype(np.int32),
        arr[:, 3].astype(np.int32),
        stats,
    )


def build_maximal_rules(maximal_pair, item_counts, N):
    """Convert maximal itemsets into rules for compression benchmark."""
    mx_set, fp_map = maximal_pair
    rows = []
    for S, s_supp in mx_set.items():
        if len(S) < 2 or len(S) > 3:
            continue
        s_list = sorted(S)
        for b in s_list:
            A = tuple(x for x in s_list if x != b)
            a_supp = fp_map.get(frozenset(A))
            if not a_supp:
                continue
            rows.append((len(A), A[0], A[1] if len(A) == 2 else -1, b,
                         int(round(s_supp * N)), int(round(a_supp * N)), int(item_counts[b])))
    if not rows:
        return pd.DataFrame()
    arr = np.array(rows, dtype=np.int64)
    stats = compute_rule_stats_vectorized(arr[:, 5], arr[:, 6], arr[:, 4], N)
    df = _build_rule_df(
        arr[:, 0].astype(np.int8),
        arr[:, 1].astype(np.int32),
        arr[:, 2].astype(np.int32),
        arr[:, 3].astype(np.int32),
        arr[:, 4].astype(np.int32),
        stats,
    )
    return df[(df["lift"] >= 1.2) & (df["p_value"] < 0.01)].reset_index(drop=True)


def mine_tag_rules(games_df):
    """Secondary Tag/Genre Association Rules (1->1) for cold-start fallback."""
    cat_games = games_df[games_df["in_catalog"]].reset_index(drop=True)
    n_g = len(cat_games)

    tag_freq = defaultdict(int)
    for tgs in cat_games["tags_genres"]:
        for t in tgs:
            tag_freq[t] += 1

    valid_tags = sorted(t for t, c in tag_freq.items() if 10 <= c <= 0.45 * n_g)
    tag2idx = {t: i for i, t in enumerate(valid_tags)}

    rows, cols = [], []
    for g_idx, tgs in enumerate(cat_games["tags_genres"]):
        for t in tgs:
            if t in tag2idx:
                rows.append(g_idx)
                cols.append(tag2idx[t])

    T = sp.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(n_g, len(valid_tags)))
    C = (T.T @ T).tocoo()
    tag_cnt = np.asarray(T.sum(axis=0)).ravel().astype(np.int64)

    mask = (C.row != C.col) & (C.data >= 5)
    ants = C.row[mask]
    conss = C.col[mask]
    n_AB = C.data[mask]
    supp, conf, rev_conf, lift, npmi, kulc, ir, chi2_stat, p_vals = compute_rule_stats_vectorized(
        tag_cnt[ants], tag_cnt[conss], n_AB, n_g
    )

    df = pd.DataFrame(
        {
            "ant_tag": [valid_tags[i] for i in ants],
            "cons_tag": [valid_tags[i] for i in conss],
            "n_AB": n_AB.astype(np.int32),
            "support": supp.astype(np.float32),
            "confidence": conf.astype(np.float32),
            "lift": lift.astype(np.float32),
            "npmi": npmi.astype(np.float32),
            "kulczynski": kulc.astype(np.float32),
            "ir": ir.astype(np.float32),
            "p_value": p_vals.astype(np.float64),
        }
    )
    df = df[(df["lift"] >= 1.5) & (df["p_value"] < 0.01) & (df["kulczynski"] >= 0.10)].copy()
    df["score"] = df["confidence"] * np.log1p(df["lift"]) * df["kulczynski"]
    df = df.sort_values(["ant_tag", "score"], ascending=[True, False]).groupby("ant_tag").head(25).reset_index(drop=True)
    return df


def summarize_rules(df, n_catalog):
    if len(df) == 0:
        return {"n_rules": 0, "unique_consequents": 0, "catalog_consequent_pct": 0.0, "top10_consequent_share": 0.0}
    vc = df["cons"].value_counts()
    return {
        "n_rules": int(len(df)),
        "unique_consequents": int(len(vc)),
        "catalog_consequent_pct": round(100.0 * len(vc) / max(1, n_catalog), 2),
        "top10_consequent_share": round(float(vc.head(10).sum() / len(df)), 4),
        "mean_confidence": round(float(df["confidence"].mean()), 4),
        "mean_lift": round(float(df["lift"].mean()), 4),
        "mean_npmi": round(float(df["npmi"].mean()), 4),
        "mean_kulczynski": round(float(df["kulczynski"].mean()), 4),
        "mean_ir": round(float(df["ir"].mean()), 4),
    }


def main():
    global DATA_DIR, REPORT_DIR
    parser = argparse.ArgumentParser(description="Mine and statistically prune association rules.")
    parser.add_argument("--data-dir", type=Path, default=Path("data_modern"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports_modern"))
    args, _ = parser.parse_known_args()
    DATA_DIR = args.data_dir
    REPORT_DIR = args.report_dir

    t0 = time.time()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    R_bin = sp.load_npz(DATA_DIR / "R_train_binary.npz")
    R_w = sp.load_npz(DATA_DIR / "R_train_weighted.npz")
    games_df = pd.read_parquet(DATA_DIR / "games.parquet")
    with open(DATA_DIR / "item_index.json", "r", encoding="utf-8") as f:
        item_index = json.load(f)
    n_catalog = item_index["n_catalog_items"]
    n_train_users = R_bin.shape[0]

    print(f"[1/4] Benchmarking Apriori vs FP-Growth vs Eclat vs Closed/Maximal on {n_train_users} train users...", flush=True)
    bench_rows, maximal_pair_01, n_tx_bench = benchmark_miners(R_bin, R_w)
    with open(REPORT_DIR / "mining_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(bench_rows, f, indent=2)

    print("[2/4] Mining full-catalog 1->1 and 2->1 rules on train users...", flush=True)
    df_1to1, item_counts = mine_full_1to1_rules(R_bin)
    print(f"  1->1 raw candidates: {len(df_1to1):,}", flush=True)
    df_2to1 = mine_2to1_rules(R_bin, item_counts)
    print(f"  2->1 raw candidates: {len(df_2to1):,}", flush=True)
    raw_all = pd.concat([df_1to1, df_2to1], ignore_index=True) if len(df_2to1) > 0 else df_1to1.copy()

    # Save true unpruned naive confidence baseline (no Kulc/IR/Chi2 filtering!)
    naive_supp = 0.001 if n_train_users > 200_000 else 0.005
    naive_df = (
        raw_all[(raw_all["support"] >= naive_supp) & (raw_all["confidence"] >= 0.20) & (raw_all["lift"] >= 1.2)]
        .sort_values("confidence", ascending=False)
        .head(100_000)
        .reset_index(drop=True)
    )
    naive_df.to_parquet(DATA_DIR / "rules_naive_unpruned.parquet", index=False)

    # Dual-Bucket Anti-Monopoly 1->1 Selection (preserves both strong accuracy & sharp semantic peers!)
    sig_1 = df_1to1[(df_1to1["lift"] >= 1.2) & (df_1to1["p_value"] < 0.01) & (df_1to1["kulczynski"] >= 0.05)].copy()

    sig_1["acc_score"] = sig_1["confidence"] * np.log1p(sig_1["lift"]) * (0.5 + 0.5 * sig_1["kulczynski"])
    bucket_acc = sig_1.sort_values(["ant_1", "acc_score"], ascending=[True, False]).groupby("ant_1").head(BUCKET_ACC_1TO1)

    sem_sub = sig_1[(sig_1["ir"] <= 0.85) & (sig_1["npmi"] >= 0.12)].copy()
    sem_sub["sem_score"] = sem_sub["npmi"] * np.log1p(sem_sub["lift"]) * sem_sub["kulczynski"] * (1.0 - 0.75 * sem_sub["ir"])
    bucket_sem = sem_sub.sort_values(["ant_1", "sem_score"], ascending=[True, False]).groupby("ant_1").head(BUCKET_SEM_1TO1)

    drop_cols = ["acc_score", "sem_score"]
    pruned_1 = (
        pd.concat([bucket_acc, bucket_sem], ignore_index=True)
        .drop_duplicates(subset=["ant_1", "cons"], keep="first")
        .drop(columns=[c for c in drop_cols if c in bucket_acc.columns or c in bucket_sem.columns])
    )

    pruned_2 = df_2to1[(df_2to1["lift"] >= 1.2) & (df_2to1["p_value"] < 0.01) & (df_2to1["kulczynski"] >= 0.08)].copy()
    pruned_2["rank_score"] = pruned_2["kulczynski"] * np.log1p(pruned_2["lift"])
    pruned_2 = (
        pruned_2.sort_values(["cons", "rank_score"], ascending=[True, False])
        .groupby("cons")
        .head(MAX_PER_CONSEQUENT_2TO1)
        .sort_values("rank_score", ascending=False)
        .head(MAX_RULES_2TO1)
        .drop(columns=["rank_score"])
    )

    rules_pruned = pd.concat([pruned_1, pruned_2], ignore_index=True) if len(pruned_2) > 0 else pruned_1.reset_index(drop=True)
    rules_pruned.to_parquet(DATA_DIR / "rules.parquet", index=False)

    rules_max = build_maximal_rules(maximal_pair_01, item_counts, n_tx_bench)
    rules_max.to_parquet(DATA_DIR / "rules_maximal.parquet", index=False)

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(raw_all), size=min(8000, len(raw_all)), replace=False)
    sample_df = raw_all.iloc[sample_idx]
    sample_plot = {
        "lift": np.clip(sample_df["lift"].to_numpy(), 0, 15).round(3).tolist(),
        "kulczynski": sample_df["kulczynski"].to_numpy().round(4).tolist(),
        "ir": sample_df["ir"].to_numpy().round(4).tolist(),
        "kept": ((sample_df["lift"] >= 1.2) & (sample_df["p_value"] < 0.01) & (sample_df["kulczynski"] >= 0.05)).to_numpy().tolist(),
    }

    pruning_stats = {
        "raw_candidates": summarize_rules(raw_all, n_catalog),
        "naive_conf_top100k": summarize_rules(naive_df, n_catalog),
        "pruned_v4": summarize_rules(rules_pruned, n_catalog),
        "pruned_1to1_count": int(len(pruned_1)),
        "pruned_2to1_count": int(len(pruned_2)),
        "maximal_rules_count": int(len(rules_max)),
        "scatter_sample": sample_plot,
    }
    with open(REPORT_DIR / "pruning_stats.json", "w", encoding="utf-8") as f:
        json.dump(pruning_stats, f, indent=2)

    print(
        f"  Raw: {len(raw_all):,} | Naive unpruned unique cons: {pruning_stats['naive_conf_top100k']['unique_consequents']} "
        f"| Dual-bucket Pruned v4: {len(rules_pruned):,} rules, unique cons: {pruning_stats['pruned_v4']['unique_consequents']} "
        f"({pruning_stats['pruned_v4']['catalog_consequent_pct']}% of catalog)",
        flush=True,
    )

    print("[3/4] Mining secondary Tag/Genre association rules...", flush=True)
    tag_rules = mine_tag_rules(games_df)
    tag_rules.to_parquet(DATA_DIR / "tag_rules.parquet", index=False)
    print(f"  tag_rules.parquet saved: {len(tag_rules):,} rules across {tag_rules['ant_tag'].nunique()} antecedent tags", flush=True)

    print(f"[4/4] Mining complete in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
