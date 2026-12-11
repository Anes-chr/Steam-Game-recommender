# Game Recommendation System (2CS IASD, ESI-SBA)

**Module:** Machine Learning (Unsupervised Learning Track) | **Instructor:** Dr. N. Dif | **Academic Year:** 2026-2027  
**Group Members:** Chouari Mohammed Anes, Abadelia Mohamed Imed Eddine, Ali Younes, Ouazene Abdelmohcin

An explainable Steam game recommender built around **Unsupervised Statistically Pruned Association Rule Mining** under **CRISP-DM**, trained and evaluated with strict zero-leakage user splitting (`70/15/15`) across **41,154,794 player reviews** from [Kozyriev's Game Recommendations on Steam (Kaggle)](https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam) joined with up-to-2026 metadata from [FronkonGames Steam Games Dataset (Hugging Face)](https://huggingface.co/datasets/FronkonGames/steam-games-dataset) (`3,195,414` clean users, `15,300` catalog items, `125,209` cleaned games).

---

## Interactive Web Demo

Prebuilt `data_modern/` artifacts are included in this repository, so the FastAPI web app and [CRISP-DM notebook](notebooks/steam_recommender_crisp_dm.ipynb) run immediately after installing dependencies (~2-5 ms per query):

```bash
pip install -r requirements.txt
uvicorn app.server:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000` in your browser. The interface includes a `Preset library` dropdown, search across all `125,209` cleaned titles (including cold-start games), playtime weighting, a `Safe <-> Discovery` slider, **`Show prediction details`** (`Conf`, `Lift`, `Kulc`, `IR`, `p`-value), and **`See game details`** (descriptions, Metacritic/Steam review scores, tags).

![Deployed FastAPI Web UI](reports_modern/figures/web_ui_demo.png)

---

## Architecture Overview

1. **Preprocessing (`src/preprocessing/`):**
   - Cleans `135,586` merged Steam titles down to `125,209` base games (removes `9,363` playtests/DLCs/demos/OSTs/SDKs and `1,014` non-game software entries; builds `game_details.parquet`).
   - Streams all `41,154,794` interactions in 2M-row `int32`/`float32` chunks, filters positive reviews with `hours >= 1.0`, and applies iterative `(u >= 3, i >= 30)` $k$-core pruning (`3,195,414` users, `22,182,272` positive edges).
   - Splits unique users **70% train / 15% validation / 15% test** *before* catalog indexing, CSR matrix construction, popularity priors, or train-only Bayesian dislike smoothing (`m = 10`).

2. **Training & Rule Mining (`src/training/`):**
   - Benchmarks **Apriori**, depth-bounded **FP-Growth**, vertical **Eclat**, and **Closed/Maximal (FPMax)** (`reports_modern/mining_benchmark.json`).
   - Computes **Lift**, **Kulczynski**, **Imbalance Ratio (IR)**, **NPMI**, and **Fisher's exact test ($p < 0.01$)** with two-bucket per-antecedent selection (`95,333` rules covering `7,254` games = `47.41%` of the catalog vs. `71` for naive support/confidence rules), plus `7,645` secondary tag rules.
   - `AssociationRecommenderV3` combines Accuracy rules with row-$L_2$-normalized **Semantic NPMI/IR rules**, max-pooling specificity, TF-IDF + tag-rule cold-start fusion, Bayesian dislike dampening, and the live `Safe <-> Discovery` slider ($\delta \in [0, 1]$).

3. **Evaluation & Visualization (`src/evaluation/`):**
   - Evaluates **11 models across 5 distinct paradigms** once on `10,000` unseen test users across ranking accuracy (`HR@10`, `NDCG@10`), popularity-debiased metrics (`IPS_NDCG@10`, `Tail_NDCG@10`), and beyond-accuracy metrics (`Coverage@10`, `Novelty@10`, `ILD@10`, `Gini@10`) with 95% bootstrap confidence intervals.

---

## Project Evolution & Test Benchmark (`data_modern`, `n = 10,000` Test Users)

### Three-Version Progression

| Version | Dataset & Split | Catalog | Rule Consequent Cov. | HR@10 | NDCG@10 | Coverage@10 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Version 1:** Hybrid ALS + Naive FP-Growth | UCSD 2016 (LOO, leaky) | `5,868` | `145` (`2.47%`) | `0.3233` | `0.2076` | `3.24%` |
| **Version 2:** Statistically Pruned ARM (Safe / Bal.) | UCSD Clean (`70/15/15`) | `3,265` | `2,014` (`61.68%`) | `0.7416` / `0.6607` | `0.2911` / `0.2092` | `8.09%` / `41.01%` |
| **Version 3:** Full Overhaul (Safe / Bal.) | **Modern 41M (`70/15/15`)** | **`15,300`** | **`7,254` (`47.41%`)** | **`0.2016` (#1)** | **`0.0931` (#1)** | `24.43%` / `30.95%` |

### 11-Model Test Comparison (`n = 10,000` Unseen Users)

| Model | HR@10 | NDCG@10 | IPS_NDCG@10 | Tail_NDCG@10 | Coverage@10 | Novelty@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Global Popularity | `0.0704` | `0.0274` | `0.0234` | `0.0000` | `0.0011` | `4.92` |
| Naive Support/Conf Baseline* | `0.0269` | `0.0149` | `0.0122` | `0.0115` | `0.0046` | `1.31` |
| TruncatedSVD (`k=128`) | `0.0934` | `0.0428` | `0.0386` | `0.0436` | `0.0306` | `6.81` |
| EASE$^R$ ($\lambda=500$) | `0.1177` | `0.0503` | `0.0490` | `0.0577` | `0.3367` | **`9.54`** |
| Item-KNN (Cosine) | `0.1954` | `0.0881` | `0.0808` | `0.0733` | **`0.3523`** | `7.48` |
| **Pruned Rules v4 (Safe $\delta=0.0$)** | **`0.2016`** | **`0.0931`** | **`0.0853`** | `0.0666` | `0.2443` | `6.69` |
| **Pruned Rules v4 (Balanced $\delta=0.35$)** | `0.1807` | `0.0806` | `0.0774` | **`0.0734`** | `0.3095` | `7.79` |

*\*At `support >= 0.001` ($\ge 2{,}237$ co-occurrences), `confidence >= 0.20`, and `lift >= 1.2`, only `107` rules pass on the sparse 2.23M-user matrix (`0.46%` catalog coverage, `NonEmpty@10 = 0.2128`).*

![Multi-Paradigm Benchmark Comparison](reports_modern/figures/05_paradigm_benchmark_comparison.png)

![Safe vs Discovery Pareto Frontier](reports_modern/figures/06_safe_vs_discovery_pareto.png)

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
│   └── figures/                               # CRISP-DM plots (150 DPI) & UI screenshot
├── src/
│   ├── __init__.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── download_modern_datasets.py        # Kaggle (Kozyriev) + Hugging Face (FronkonGames) downloader
│   │   ├── preprocess_modern.py               # 41M interaction streamer, k-core & zero-leakage splitter
│   │   └── build_game_details.py              # Store description, Metacritic & review stats builder
│   ├── training/
│   │   ├── __init__.py
│   │   ├── mine_rules.py                      # Frequent itemset benchmark + two-bucket & tag rule miner
│   │   └── recommender.py                     # v4 Semantic + Cold-Start scoring engine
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

## Reproducing the Full Pipeline From Scratch

Raw source dumps (`data_modern_raw/`, ~2.4 GB) are excluded from Git tracking and can be fetched via the downloader script or directly from [Kaggle](https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam) and [Hugging Face](https://huggingface.co/datasets/FronkonGames/steam-games-dataset):

```bash
# 1. Preprocessing (Download, 41M Streaming K-Core Split & Game Details)
python src/preprocessing/download_modern_datasets.py
python src/preprocessing/preprocess_modern.py --out-dir data_modern
python src/preprocessing/build_game_details.py

# 2. Training (Algorithm Benchmark, Two-Bucket Pruning & Tag Rules)
python src/training/mine_rules.py --data-dir data_modern --report-dir reports_modern

# 3. Evaluation (Validation Tuning, Pareto Sweep, Ablations & 11-Model Test Run)
python src/evaluation/run_experiments.py --data-dir data_modern --report-dir reports_modern
python src/evaluation/generate_plots.py --data-dir data_modern --report-dir reports_modern
```
