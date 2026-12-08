"""Validation tuning (Accuracy + IPS/Tail), Pareto sweep, ablation study, and single final test benchmark."""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluation.baselines import (
    EASERBaseline,
    GenreWeightedPopularityBaseline,
    GlobalPopularityBaseline,
    ItemKNNCosineBaseline,
    ItemKNNJaccardBaseline,
    MaximalRulesBaseline,
    NaiveUnprunedRulesBaseline,
    TruncatedSVDBaseline,
)
from src.evaluation.eval import Evaluator
from src.training.recommender import AssociationRecommenderV3

DATA_DIR = Path("data_modern")
REPORT_DIR = Path("reports_modern")


def main():
    global DATA_DIR, REPORT_DIR
    parser = argparse.ArgumentParser(description="Run validation tuning, ablations, and single test benchmark.")
    parser.add_argument("--data-dir", type=Path, default=Path("data_modern"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports_modern"))
    parser.add_argument("--max-test-users", type=int, default=10000)
    args, _ = parser.parse_known_args()
    DATA_DIR = args.data_dir
    REPORT_DIR = args.report_dir
    max_test = args.max_test_users if len(pd.read_parquet(DATA_DIR / "test_eval.parquet")) > args.max_test_users else None

    t0 = time.time()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    val_df = pd.read_parquet(DATA_DIR / "val_eval.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test_eval.parquet")
    evaluator = Evaluator(DATA_DIR)

    print(f"Loaded val ({len(val_df):,} users) and test ({len(test_df):,} users).", flush=True)

    # ------------------------------------------------------------------
    # 1. Validation Tuning (NEVER touch test_df here!)
    # ------------------------------------------------------------------
    print("\n[1/4] Tuning AssociationRecommenderV3 (v4) on validation split (3,000 users)...", flush=True)
    rec_v4 = AssociationRecommenderV3(DATA_DIR)

    safe_candidates = [
        {"min_kulc": 0.05, "max_ir": 0.98, "beta_c": 1.2, "beta_l": 0.4, "beta_k": 0.4, "gamma_ir": 0.15, "mu_2": 1.2, "lambda_dislike": 0.4},
        {"min_kulc": 0.05, "max_ir": 0.95, "beta_c": 1.0, "beta_l": 0.6, "beta_k": 0.6, "gamma_ir": 0.25, "mu_2": 1.4, "lambda_dislike": 0.5},
        {"min_kulc": 0.06, "max_ir": 0.92, "beta_c": 0.9, "beta_l": 0.6, "beta_k": 0.8, "gamma_ir": 0.30, "mu_2": 1.5, "lambda_dislike": 0.6},
    ]

    val_tuning = []
    best_safe = safe_candidates[0]
    best_ndcg = -1.0
    for idx, cfg in enumerate(safe_candidates):
        rec_v4.set_params(**cfg)
        m = evaluator.evaluate_model(rec_v4, val_df, k_list=(10,), max_users=3000, discovery_weight=0.0)
        val_tuning.append({"stage": "safe", "config_id": idx, **cfg, **m})
        print(f"  safe cfg {idx}: NDCG@10={m['NDCG@10']:.4f} | HR@10={m['HR@10']:.4f} | IPS={m['IPS_NDCG@10']:.4f} | Tail={m['Tail_NDCG@10']:.4f}", flush=True)
        if m["NDCG@10"] > best_ndcg:
            best_ndcg = m["NDCG@10"]
            best_safe = cfg

    # Tune Semantic & Discovery parameters on IPS + Tail NDCG@10 at balanced d=0.35
    sem_candidates = [
        {"sem_max_ir": 0.72, "eta_disc": 0.70},
        {"sem_max_ir": 0.78, "eta_disc": 0.85},
        {"sem_max_ir": 0.84, "eta_disc": 0.85},
        {"sem_max_ir": 0.78, "eta_disc": 1.00},
    ]
    best_sem = sem_candidates[1]
    best_tail_score = -1.0
    for idx, scfg in enumerate(sem_candidates):
        full_cfg = {**best_safe, **scfg}
        rec_v4.set_params(**full_cfg)
        m = evaluator.evaluate_model(rec_v4, val_df, k_list=(10,), max_users=3000, discovery_weight=0.35)
        comb_tail = 0.5 * m["IPS_NDCG@10"] + 0.5 * m["Tail_NDCG@10"]
        val_tuning.append({"stage": "semantic_d0.35", "config_id": idx, **full_cfg, **m})
        print(
            f"  sem cfg {idx} (ir<={scfg['sem_max_ir']}, eta={scfg['eta_disc']}): "
            f"NDCG@10={m['NDCG@10']:.4f} | IPS={m['IPS_NDCG@10']:.4f} | Tail={m['Tail_NDCG@10']:.4f} | Cov={m['Coverage@10']:.4f} | Nov={m['Novelty@10']:.2f}",
            flush=True,
        )
        if comb_tail > best_tail_score:
            best_tail_score = comb_tail
            best_sem = scfg

    best_cfg = {**best_safe, **best_sem}
    print(f"  Selected best v4 config: {best_cfg}", flush=True)
    rec_v4.set_params(**best_cfg)

    # ------------------------------------------------------------------
    # 2. Safe <-> Discovery Pareto Sweep on Validation
    # ------------------------------------------------------------------
    print("\n[2/4] Tracing Safe <-> Discovery Pareto frontier on validation set...", flush=True)
    pareto_rows = []
    for delta in [0.0, 0.15, 0.25, 0.35, 0.50, 0.75, 0.90, 1.0]:
        m = evaluator.evaluate_model(rec_v4, val_df, k_list=(10,), max_users=3000, discovery_weight=delta)
        pareto_rows.append(
            {
                "discovery_weight": delta,
                "HR@10": m["HR@10"],
                "NDCG@10": m["NDCG@10"],
                "IPS_NDCG@10": m["IPS_NDCG@10"],
                "Tail_NDCG@10": m["Tail_NDCG@10"],
                "Recall@10": m["Recall@10"],
                "Coverage@10": m["Coverage@10"],
                "Novelty@10": m["Novelty@10"],
                "ILD@10": m["ILD@10"],
                "Gini@10": m["Gini@10"],
                "Top1pctShare@10": m["Top1pctShare@10"],
            }
        )
        print(
            f"  delta={delta:.2f} | NDCG@10={m['NDCG@10']:.4f} IPS={m['IPS_NDCG@10']:.4f} Tail={m['Tail_NDCG@10']:.4f} "
            f"Cov@10={m['Coverage@10']:.4f} Nov@10={m['Novelty@10']:.2f} Gini={m['Gini@10']:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 3. Component Ablation Study on Validation (at d=0.35)
    # ------------------------------------------------------------------
    print("\n[3/4] Running component ablation study on validation set...", flush=True)
    ablation_specs = [
        ("Full Pruned Rules v4 (Balanced d=0.35)", dict(best_cfg, use_playtime_weights=True, use_pruning=True, use_2to1=True, use_fallback=True, use_semantic=True, use_max_agg=True), 0.35),
        ("Safe Mode (d=0.0, pure accuracy)", dict(best_cfg), 0.0),
        ("No Semantic NPMI/IR Blending", dict(best_cfg, use_semantic=False), 0.35),
        ("No Max-Specificity Aggregation", dict(best_cfg, use_max_agg=False), 0.35),
        ("No Playtime Weighting", dict(best_cfg, use_playtime_weights=False), 0.35),
        ("No Statistical Pruning (Kulc/IR/Chi2 off)", dict(best_cfg, use_pruning=False), 0.35),
        ("No Dislike Penalty (lambda=0)", {**best_cfg, "lambda_dislike": 0.0}, 0.35),
        ("1->1 Rules Only (no 2->1)", dict(best_cfg, use_2to1=False), 0.35),
        ("No 2-Tier Cold-Start Fallback", dict(best_cfg, use_fallback=False), 0.35),
    ]
    ablation_rows = []
    for label, params, delta in ablation_specs:
        rec_v4.set_params(**params)
        m = evaluator.evaluate_model(rec_v4, val_df, k_list=(10,), max_users=3000, discovery_weight=delta)
        ablation_rows.append({"variant": label, **m})
        print(
            f"  {label:42s} | NDCG@10={m['NDCG@10']:.4f} IPS={m['IPS_NDCG@10']:.4f} Tail={m['Tail_NDCG@10']:.4f} "
            f"Cov@10={m['Coverage@10']:.4f} Nov={m['Novelty@10']:.2f}",
            flush=True,
        )

    rec_v4.set_params(**best_cfg)

    # ------------------------------------------------------------------
    # 4. Final Strictly-Once Evaluation on Untouched Test Split (11 Models)
    # ------------------------------------------------------------------
    print("\n[4/4] Fitting baselines & evaluating ALL 11 models ONCE on untouched test_eval.parquet...", flush=True)
    models = [
        ("Global Popularity", GlobalPopularityBaseline(DATA_DIR), {}),
        ("Genre-Weighted Popularity", GenreWeightedPopularityBaseline(DATA_DIR), {}),
        ("Naive Unpruned Rules (v1/v2)", NaiveUnprunedRulesBaseline(DATA_DIR), {}),
        ("Closed/Maximal Rules (FPMax)", MaximalRulesBaseline(DATA_DIR), {}),
        ("Item-KNN (Cosine)", ItemKNNCosineBaseline(DATA_DIR, n_neighbors=100), {}),
        ("Item-KNN (Jaccard)", ItemKNNJaccardBaseline(DATA_DIR, n_neighbors=100), {}),
        ("TruncatedSVD (BM25, k=128)", TruncatedSVDBaseline(DATA_DIR, n_components=128), {}),
        ("EASE^R (Linear Ceiling)", EASERBaseline(DATA_DIR, l2_reg=500.0), {}),
        ("Pruned Rules v4 (Safe d=0.0)", rec_v4, {"discovery_weight": 0.0}),
        ("Pruned Rules v4 (Balanced d=0.35)", rec_v4, {"discovery_weight": 0.35}),
        ("Pruned Rules v4 (Discovery d=0.75)", rec_v4, {"discovery_weight": 0.75}),
    ]

    test_results = {}
    for name, mod, kw in models:
        tm = time.perf_counter()
        res = evaluator.evaluate_model(mod, test_df, k_list=(5, 10, 20), max_users=max_test, bootstrap_ci=True, n_boot=400, **kw)
        res["eval_sec"] = round(time.perf_counter() - tm, 2)
        test_results[name] = res
        print(
            f"  {name:34s} | HR@10={res['HR@10']:.4f} NDCG={res['NDCG@10']:.4f} IPS={res['IPS_NDCG@10']:.4f} "
            f"Tail={res['Tail_NDCG@10']:.4f} Cov={res['Coverage@10']:.4f} Nov={res['Novelty@10']:.2f} "
            f"Gini={res['Gini@10']:.3f} ({res['eval_sec']}s)",
            flush=True,
        )

    out = {
        "best_config": best_cfg,
        "validation_tuning": val_tuning,
        "validation_pareto": pareto_rows,
        "validation_ablation": ablation_rows,
        "test_benchmark": test_results,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    with open(REPORT_DIR / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\nSaved {REPORT_DIR / 'benchmark_results.json'} in {out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
