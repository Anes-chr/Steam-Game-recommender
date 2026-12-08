"""Extract lightweight rich game descriptions/details for catalog games in data_modern/.

Reads data_modern_raw/manifest.json (FronkonGames parquet + Kozyriev games_metadata.json) and writes
data_modern/game_details.parquet (~3-4 MB) for fast on-demand GET /games/{item_id} queries.
"""

import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Build lightweight game_details.parquet for web demo.")
    parser.add_argument("--manifest", type=Path, default=Path("data_modern_raw/manifest.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data_modern"))
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    fg_path = Path(manifest["fronkongames_parquet"])
    k_dir = Path(manifest["kozyriev_dir"])

    games = pd.read_parquet(args.data_dir / "games.parquet")
    cat_ids = set(games.loc[games["in_catalog"], "item_id"].astype(str))
    print(f"Target catalog games: {len(cat_ids):,}", flush=True)

    # Load Kozyriev descriptions as fallback
    koz_desc = {}
    meta_path = k_dir / "games_metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    aid = str(int(rec["app_id"]))
                    if aid in cat_ids and rec.get("description"):
                        koz_desc[aid] = html.unescape(str(rec["description"])).strip()
                except Exception:
                    continue

    fg = pd.read_parquet(
        fg_path,
        columns=[
            "appID",
            "short_description",
            "release_date",
            "metacritic_score",
            "positive",
            "negative",
            "estimated_owners",
            "header_image",
            "website",
        ],
    )
    fg["item_id"] = pd.to_numeric(fg["appID"], errors="coerce")
    fg = fg.dropna(subset=["item_id"]).copy()
    fg["item_id"] = fg["item_id"].astype(np.int64).astype(str)
    fg = fg[fg["item_id"].isin(cat_ids)].drop_duplicates(subset="item_id", keep="first").reset_index(drop=True)

    fg_map = fg.set_index("item_id").to_dict(orient="index")

    rows = []
    for iid in sorted(cat_ids):
        r = fg_map.get(iid, {})
        desc = r.get("short_description")
        if desc is None or (isinstance(desc, float) and np.isnan(desc)) or not str(desc).strip():
            desc = koz_desc.get(iid, "")
        else:
            desc = html.unescape(str(desc)).strip()

        def _clean_str(v):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return ""
            return str(v).strip()

        def _clean_int(v):
            try:
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    return 0
                return int(v)
            except Exception:
                return 0

        rows.append(
            {
                "item_id": iid,
                "short_description": desc,
                "release_date": _clean_str(r.get("release_date")),
                "metacritic_score": _clean_int(r.get("metacritic_score")),
                "positive": _clean_int(r.get("positive")),
                "negative": _clean_int(r.get("negative")),
                "estimated_owners": _clean_str(r.get("estimated_owners")),
                "header_image": _clean_str(r.get("header_image")),
                "website": _clean_str(r.get("website")),
            }
        )

    out_df = pd.DataFrame(rows)
    out_path = args.data_dir / "game_details.parquet"
    out_df.to_parquet(out_path, index=False)
    print(f"Saved {out_path} ({len(out_df):,} rows, {out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
