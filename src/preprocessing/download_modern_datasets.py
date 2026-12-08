"""Download helper for modern Steam datasets (runs ONLY when executed manually).

Downloads:
1. Kaggle: antonkozyriev/game-recommendations-on-steam (~2 GB recommendations.csv + games/users/metadata)
2. Hugging Face: FronkonGames/steam-games-dataset (~192 MB Parquet with 154k+ games up to 2026)

Usage:
    python src/preprocessing/download_modern_datasets.py --dry-run
    python src/preprocessing/download_modern_datasets.py
"""

import argparse
import json
import os
from pathlib import Path


def check_packages():
    import importlib.util

    return {
        "kagglehub": importlib.util.find_spec("kagglehub") is not None,
        "huggingface_hub": importlib.util.find_spec("huggingface_hub") is not None,
        "datasets": importlib.util.find_spec("datasets") is not None,
        "pyarrow": importlib.util.find_spec("pyarrow") is not None,
    }


def download_kozyriev(out_dir: Path) -> Path:
    import kagglehub

    print("[1/2] Downloading antonkozyriev/game-recommendations-on-steam via kagglehub...", flush=True)
    try:
        cached_path = Path(kagglehub.dataset_download("antonkozyriev/game-recommendations-on-steam"))
    except Exception as exc:
        raise RuntimeError(
            "Kaggle download failed. Ensure ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY "
            "environment variables are configured."
        ) from exc

    files = {p.name: str(p) for p in cached_path.iterdir()} if cached_path.exists() else {}
    print(f"  Kozyriev dataset ready at: {cached_path} ({len(files)} files)", flush=True)
    return cached_path


def download_fronkongames(out_dir: Path) -> Path:
    target_dir = out_dir / "fronkongames"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_parquet = target_dir / "games.parquet"

    print("[2/2] Downloading FronkonGames/steam-games-dataset (~192 MB Parquet)...", flush=True)
    try:
        from huggingface_hub import hf_hub_download, list_repo_files

        repo_id = "FronkonGames/steam-games-dataset"
        files = list_repo_files(repo_id=repo_id, repo_type="dataset")
        parquet_files = [f for f in files if f.endswith(".parquet")]
        if parquet_files:
            # Prefer a single consolidated parquet or concatenate shards
            if len(parquet_files) == 1:
                local_file = Path(hf_hub_download(repo_id=repo_id, filename=parquet_files[0], repo_type="dataset"))
                target_parquet.write_bytes(local_file.read_bytes())
                print(f"  Saved {target_parquet} ({target_parquet.stat().st_size / 1e6:.1f} MB)", flush=True)
                return target_parquet
    except Exception as exc:
        print(f"  Direct hf_hub_download fallback -> datasets.load_dataset ({exc})", flush=True)

    from datasets import load_dataset

    ds = load_dataset("FronkonGames/steam-games-dataset", split="train")
    df = ds.to_pandas()
    df.to_parquet(target_parquet, index=False)
    print(f"  Saved {target_parquet} ({len(df):,} games, {target_parquet.stat().st_size / 1e6:.1f} MB)", flush=True)
    return target_parquet


def main():
    parser = argparse.ArgumentParser(description="Download modern Steam recommendation datasets.")
    parser.add_argument("--out-dir", type=Path, default=Path("data_modern_raw"))
    parser.add_argument("--only-kozyriev", action="store_true")
    parser.add_argument("--only-frokongames", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and check packages without downloading.")
    args = parser.parse_args()

    pkgs = check_packages()
    if args.dry_run:
        print("DRY RUN — no files will be downloaded.")
        print("Installed packages:", json.dumps(pkgs, indent=2))
        print("Planned output directory:", args.out_dir.resolve())
        if not args.only_frokongames:
            print("  - Kaggle: antonkozyriev/game-recommendations-on-steam (~2 GB recommendations.csv + metadata)")
        if not args.only_kozyriev:
            print("  - Hugging Face: FronkonGames/steam-games-dataset (~192 MB Parquet)")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Route large Kaggle/HF caches onto D: rather than C:
    os.environ.setdefault("KAGGLEHUB_CACHE", str((args.out_dir / "kaggle_cache").resolve()))
    os.environ.setdefault("HF_HOME", str((args.out_dir / "hf_cache").resolve()))
    manifest_path = args.out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    if not args.only_frokongames:
        k_path = download_kozyriev(args.out_dir)
        manifest["kozyriev_dir"] = str(k_path.resolve())

    if not args.only_kozyriev:
        f_path = download_fronkongames(args.out_dir)
        manifest["fronkongames_parquet"] = str(f_path.resolve())

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest: {manifest_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
