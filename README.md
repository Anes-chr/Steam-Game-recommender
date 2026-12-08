# Steam Game Recommender v4 (2CS IASD — ESI-SBA)

An unsupervised, explainable **Steam Game Recommender** built around **Statistically Pruned Association Rule Mining** under a strict **CRISP-DM** methodology with zero user-level data leakage.

Trained and benchmarked on **41,154,794 player reviews** from [Kozyriev's Game Recommendations on Steam (Kaggle)](https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam) joined with up-to-2026 game metadata from [FronkonGames Steam Games Dataset (Hugging Face)](https://huggingface.co/datasets/FronkonGames/steam-games-dataset) (`3,195,414` clean users, `15,300` catalog items, `125,209` cleaned games).

---

## Architecture Overview

1. **Preprocessing (`src/preprocessing/`):**
   - Cleans `135,586` raw Steam titles down to `125,209` base games (removes `9,363` playtests/demos/OST/SDK and `1,014` non-game software; merges store descriptions, Metacritic scores, positive/negative review counts, and header images into `game_details.parquet`).
   - Streams all `41,154,794` interactions in `int32`/`float32` chunks, filters positive recommendations with `hours >= 1.0`, and runs lossless iterative `(u >= 3, i >= 30)` $k$-core (`3,195,414` users, `22,182,272` positive interactions).
   - Splits unique users **70% train / 15% validation / 15% test** *before* catalog creation, CSR matrix export, popularity priors, or train-only Bayesian dislike tables (`m = 10`).

2. **Training & Rule Mining (`src/training/`):**
   - Benchmarks **Apriori**, depth-bounded **FP-Growth**, vertical **Eclat**, and **Closed/Maximal** compression (`reports_modern/mining_benchmark.json`).
   - Prunes candidate co-occurrences using **NPMI**, **Kulczynski**, **Imbalance Ratio (IR)**, **Lift** ($\ge 1.2$), and vectorized **$\chi^2$ / Fisher's Exact** ($p < 0.01$) with dual-bucket anti-monopoly selection (`95,333` rules covering `7,254` games = `47.41%` of the catalog vs. `71` for unpruned naive confidence), plus `7,645` secondary tag rules.
   - `AssociationRecommenderV3` blends Accuracy rules with row-$L_2$-normalized **Semantic NPMI/IR rules**, `max`-specificity aggregation, **always-on TF-IDF + Tag-Rule cold-start fusion**, Bayesian dislike dampening, and a live Safe $\leftrightarrow$ Discovery slider ($\delta \in [0, 1]$).

3. **Evaluation & Plotting (`src/evaluation/`):**
   - Compares **11 models across 5 paradigms** on `10,000` unseen test users across standard (`HR@10`, `NDCG@10`), popularity-debiased (`IPS_NDCG@10`, `Tail_NDCG@10`), and beyond-accuracy (`Coverage@10`, `Novelty@10`, `ILD@10`, `Gini@10`) metrics with 95% bootstrap confidence intervals.

4. **Minimal Web Demo (`app/`):**
   - FastAPI backend (`GET /games/search`, `GET /games/{item_id}`, `GET /presets`, `POST /recommend`) serving `data_modern/` (~2–5 ms inference) with an explicit `Preset library` dropdown, **`Show prediction details`** (rule & statistical metrics), and **`See game details`** (store description, release date, Metacritic/Steam review score, tags, and Steam link).

---

## Test Benchmark Highlights (`data_modern`, `n = 10,000` Unseen Users)

| Model | HR@10 | NDCG@10 | IPS_NDCG@10 | Tail_NDCG@10 | Coverage@10 | Novelty@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Global Popularity | `0.0704` | `0.0274` | `0.0234` | `0.0000` | `0.0011` | `4.92` |
| Naive Unpruned Rules | `0.0269` | `0.0149` | `0.0122` | `0.0115` | `0.0046` | `1.31` |
| TruncatedSVD (`k=128`) | `0.0934` | `0.0428` | `0.0386` | `0.0436` | `0.0306` | `6.81` |
| EASE$^R$ ($\lambda=500$) | `0.1177` | `0.0503` | `0.0490` | `0.0577` | `0.3367` | **`9.54`** |
| Item-KNN (Cosine) | `0.1954` | `0.0881` | `0.0808` | `0.0733` | **`0.3523`** | `7.48` |
| **Pruned Rules v4 (Safe $\delta=0.0$)** | **`0.2016`** | **`0.0931`** | **`0.0853`** | `0.0666` | `0.2443` | `6.69` |
| **Pruned Rules v4 (Balanced $\delta=0.35$)** | `0.1807` | `0.0806` | `0.0774` | **`0.0734`** | `0.3095` | `7.79` |

---

## Repository Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── server.py                              # FastAPI backend & /games/{item_id} metadata API
│   └── static/index.html                      # Minimal white editorial UI
├── data_modern/                               # Prebuilt CSR matrices, rules, & catalog (~139 MB)
├── notebooks/
│   └── steam_recommender_crisp_dm.ipynb       # Executable CRISP-DM study & figures
├── reports_modern/
│   ├── benchmark_results.json                 # 11-model test benchmark, Pareto sweep, ablations
│   ├── mining_benchmark.json                  # Apriori vs FP-Growth vs Eclat vs Closed/Maximal
│   ├── pruning_stats.json                     # Before/after statistical pruning diagnostics
│   └── figures/                               # 6 CRISP-DM publication figures (150 DPI)
├── src/
│   ├── __init__.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── download_modern_datasets.py        # Kaggle (Kozyriev) + Hugging Face (FronkonGames) downloader
│   │   ├── preprocess_modern.py               # 41M interaction streamer, k-core & zero-leakage splitter
│   │   └── build_game_details.py              # Store description, Metacritic & review stats builder
│   ├── training/
│   │   ├── __init__.py
│   │   ├── mine_rules.py                      # Frequent itemset benchmark + dual-bucket & tag rule miner
│   │   └── recommender.py                     # v4 Semantic + Always-On Cold-Start scoring engine
│   └── evaluation/
│       ├── __init__.py
│       ├── baselines.py                       # Popularity, Naive/FPMax Rules, KNN, TruncatedSVD, EASE^R
│       ├── eval.py                            # HR, NDCG, IPS-NDCG, Tail-NDCG, Beyond-Accuracy + CIs
│       ├── run_experiments.py                 # Validation tuning, Pareto frontier, ablations & test run
│       └── generate_plots.py                  # Generates CRISP-DM figures in reports_modern/figures/
├── requirements.txt
└── .gitignore
```

---

## Launching the Web Demo

Prebuilt `data_modern/` artifacts are included in this repository, so the web demo and [CRISP-DM notebook](notebooks/steam_recommender_crisp_dm.ipynb) run immediately after installing dependencies:

```bash
pip install -r requirements.txt
uvicorn app.server:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000` in your browser.

---

## Reproducing the Full Pipeline From Scratch

Raw source dumps (`data_modern_raw/`, ~2.4 GB) are excluded from Git tracking and can be fetched via the downloader script or directly from [Kaggle](https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam) and [Hugging Face](https://huggingface.co/datasets/FronkonGames/steam-games-dataset):

```bash
# 1. Preprocessing (Download, 41M Streaming K-Core Split & Game Details)
python src/preprocessing/download_modern_datasets.py
python src/preprocessing/preprocess_modern.py --out-dir data_modern
python src/preprocessing/build_game_details.py

# 2. Training (Algorithm Benchmark, Dual-Bucket Pruning & Tag Rules)
python src/training/mine_rules.py --data-dir data_modern --report-dir reports_modern

# 3. Evaluation (Validation Tuning, Pareto Sweep, Ablations & 11-Model Test Run)
python src/evaluation/run_experiments.py --data-dir data_modern --report-dir reports_modern
python src/evaluation/generate_plots.py --data-dir data_modern --report-dir reports_modern
```
