"""Multi-paradigm baseline recommenders for rigorous comparative evaluation.

Includes:
- GlobalPopularityBaseline
- GenreWeightedPopularityBaseline
- NaiveUnprunedRulesBaseline (true unpruned high-support confidence-sorted baseline)
- MaximalRulesBaseline (FPMax compressed rule set)
- ItemKNNCosineBaseline (Top-K sparse item-item cosine similarity on weighted matrix)
- ItemKNNJaccardBaseline (Top-K sparse item-item Jaccard similarity on binary matrix)
- TruncatedSVDBaseline (IDF + L2 normalized TruncatedSVD, k=128)
- EASERBaseline (Steck 2019 closed-form linear item-item autoencoder)
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


def _topk_sparse_sim(S: sp.csr_matrix, k: int = 100) -> sp.csr_matrix:
    """Keep top-k highest values per row to keep KNN memory/scoring fast."""
    S = S.tocsr()
    S.setdiag(0.0)
    S.eliminate_zeros()
    rows, cols, vals = [], [], []
    for r in range(S.shape[0]):
        s, e = S.indptr[r], S.indptr[r + 1]
        if e - s <= k:
            rows.extend([r] * (e - s))
            cols.extend(S.indices[s:e])
            vals.extend(S.data[s:e])
        else:
            idx = np.argpartition(-S.data[s:e], k)[:k]
            rows.extend([r] * k)
            cols.extend(S.indices[s:e][idx])
            vals.extend(S.data[s:e][idx])
    return sp.csr_matrix((vals, (rows, cols)), shape=S.shape, dtype=np.float32)


class GlobalPopularityBaseline:
    def __init__(self, data_dir: str | Path = "data_modern"):
        data_dir = Path(data_dir)
        R_bin = sp.load_npz(data_dir / "R_train_binary.npz")
        self.pop = np.asarray(R_bin.sum(axis=0)).ravel().astype(np.float64)
        self.order = np.argsort(-self.pop).astype(np.int32)

    def score_user(self, hist_items, hist_weights, top_k=10):
        banned = set(int(i) for i in hist_items)
        out = [i for i in self.order if int(i) not in banned][:top_k]
        return np.array(out, dtype=np.int32), {}


class GenreWeightedPopularityBaseline:
    def __init__(self, data_dir: str | Path = "data_modern"):
        data_dir = Path(data_dir)
        with open(data_dir / "item_index.json", "r", encoding="utf-8") as f:
            item_ids = json.load(f)["item_ids"]
        games = pd.read_parquet(data_dir / "games.parquet")
        cat = games[games["in_catalog"]].set_index("item_id").reindex(item_ids).reset_index()
        self.log_pop = np.log1p(cat["n_train_players"].to_numpy(dtype=np.float64))

        genres = sorted({g for gs in cat["genres"] for g in gs})
        g2i = {g: i for i, g in enumerate(genres)}
        r, c = [], []
        for idx_i, gs in enumerate(cat["genres"]):
            for g in gs:
                if g in g2i:
                    r.append(idx_i)
                    c.append(g2i[g])
        self.G = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(item_ids), len(genres)))

    def score_user(self, hist_items, hist_weights, top_k=10):
        hist_arr = np.asarray(hist_items, dtype=np.int32)
        if len(hist_arr) == 0:
            return np.argsort(-self.log_pop)[:top_k], {}
        w = np.asarray(hist_weights, dtype=np.float64)
        u_gen = np.asarray(w @ self.G[hist_arr]).ravel()
        if u_gen.sum() > 0:
            u_gen /= u_gen.sum()
        aff = np.asarray(self.G @ u_gen).ravel()
        scores = (aff + 0.05) * self.log_pop
        scores[hist_arr] = -np.inf
        top = np.argpartition(-scores, top_k)[:top_k]
        top = top[np.argsort(-scores[top])]
        return top.astype(np.int32), {}


class NaiveUnprunedRulesBaseline:
    """True unpruned confidence-sorted rules (high support >=0.005, max(conf), no Kulc/IR/Chi2/fallback)."""

    def __init__(self, data_dir: str | Path = "data_modern"):
        data_dir = Path(data_dir)
        R_bin = sp.load_npz(data_dir / "R_train_binary.npz")
        self.n_items = R_bin.shape[1]
        naive_path = data_dir / "rules_naive_unpruned.parquet"
        naive = pd.read_parquet(naive_path if naive_path.exists() else data_dir / "rules.parquet")

        self.r1 = defaultdict(list)
        self.r2 = defaultdict(list)
        for row in naive.itertuples(index=False):
            if row.ant_len == 1:
                self.r1[int(row.ant_1)].append((int(row.cons), float(row.confidence)))
            else:
                self.r2[(int(row.ant_1), int(row.ant_2))].append((int(row.cons), float(row.confidence)))

    def score_user(self, hist_items, hist_weights, top_k=10):
        hist_set = sorted(set(int(x) for x in hist_items))
        scores = np.zeros(self.n_items, dtype=np.float64)
        for a in hist_set:
            for c, cf in self.r1.get(a, []):
                if cf > scores[c]:
                    scores[c] = cf
        top_hist = hist_set[:30]
        for i in range(len(top_hist)):
            for j in range(i + 1, len(top_hist)):
                for c, cf in self.r2.get((top_hist[i], top_hist[j]), []):
                    if cf > scores[c]:
                        scores[c] = cf
        scores[hist_set] = -1.0
        pos = np.where(scores > 0)[0]
        if len(pos) == 0:
            return np.array([], dtype=np.int32), {"empty": True}
        pos = pos[np.argsort(-scores[pos])[:top_k]]
        return pos.astype(np.int32), {"empty": False}


class MaximalRulesBaseline:
    """Association rule recommender built from FPMax compressed maximal itemsets."""

    def __init__(self, data_dir: str | Path = "data_modern"):
        data_dir = Path(data_dir)
        with open(data_dir / "item_index.json", "r", encoding="utf-8") as f:
            self.n_items = json.load(f)["n_catalog_items"]
        df = pd.read_parquet(data_dir / "rules_maximal.parquet")
        self.r1 = defaultdict(list)
        self.r2 = defaultdict(list)
        if len(df) > 0:
            strength = df["confidence"] * np.log1p(df["lift"]) * df["kulczynski"]
            for row, st in zip(df.itertuples(index=False), strength):
                if row.ant_len == 1:
                    self.r1[int(row.ant_1)].append((int(row.cons), float(st)))
                elif row.ant_len == 2:
                    self.r2[(int(row.ant_1), int(row.ant_2))].append((int(row.cons), float(st)))

    def score_user(self, hist_items, hist_weights, top_k=10):
        hist_arr = np.asarray(hist_items, dtype=np.int32)
        w = np.asarray(hist_weights, dtype=np.float64)
        scores = np.zeros(self.n_items, dtype=np.float64)
        for a, wi in zip(hist_arr, w):
            for c, st in self.r1.get(int(a), []):
                scores[c] += wi * st
        pairs = sorted(zip(hist_arr.tolist(), w.tolist()), key=lambda x: x[0])[:30]
        for i in range(len(pairs)):
            for j in range(i + 1, len(pairs)):
                for c, st in self.r2.get((pairs[i][0], pairs[j][0]), []):
                    scores[c] += 0.5 * (pairs[i][1] + pairs[j][1]) * st
        scores[hist_arr] = -1.0
        pos = np.where(scores > 0)[0]
        if len(pos) == 0:
            return np.array([], dtype=np.int32), {}
        pos = pos[np.argsort(-scores[pos])[:top_k]]
        return pos.astype(np.int32), {}


class ItemKNNCosineBaseline:
    """Item-based collaborative filtering using Cosine similarity on weighted sparse matrix."""

    def __init__(self, data_dir: str | Path = "data_modern", n_neighbors: int = 100):
        data_dir = Path(data_dir)
        R_w = sp.load_npz(data_dir / "R_train_weighted.npz").astype(np.float32)
        self.n_items = R_w.shape[1]
        col_norms = np.sqrt(np.asarray(R_w.power(2).sum(axis=0)).ravel())
        col_norms[col_norms == 0] = 1.0
        R_norm = R_w @ sp.diags(1.0 / col_norms)
        S = (R_norm.T @ R_norm).tocsr()
        self.S = _topk_sparse_sim(S, k=n_neighbors).T.tocsr()

    def score_user(self, hist_items, hist_weights, top_k=10):
        hist_arr = np.asarray(hist_items, dtype=np.int32)
        if len(hist_arr) == 0:
            return np.array([], dtype=np.int32), {}
        w = np.asarray(hist_weights, dtype=np.float32)
        scores = np.asarray(w @ self.S[hist_arr]).ravel()
        scores[hist_arr] = -np.inf
        top = np.argpartition(-scores, top_k)[:top_k]
        top = top[np.argsort(-scores[top])]
        return top.astype(np.int32), {}


class ItemKNNJaccardBaseline:
    """Item-based collaborative filtering using exact sparse Jaccard similarity."""

    def __init__(self, data_dir: str | Path = "data_modern", n_neighbors: int = 100):
        data_dir = Path(data_dir)
        R_bin = sp.load_npz(data_dir / "R_train_binary.npz").astype(np.float32)
        self.n_items = R_bin.shape[1]
        C = (R_bin.T @ R_bin).tocoo()
        cnt = np.asarray(R_bin.sum(axis=0)).ravel().astype(np.float32)
        mask = (C.row != C.col) & (C.data > 0)
        r, c, inter = C.row[mask], C.col[mask], C.data[mask]
        union = np.maximum(1.0, cnt[r] + cnt[c] - inter)
        S = sp.csr_matrix((inter / union, (r, c)), shape=(self.n_items, self.n_items), dtype=np.float32)
        self.S = _topk_sparse_sim(S, k=n_neighbors).T.tocsr()

    def score_user(self, hist_items, hist_weights, top_k=10):
        hist_arr = np.asarray(hist_items, dtype=np.int32)
        if len(hist_arr) == 0:
            return np.array([], dtype=np.int32), {}
        ones = np.ones(len(hist_arr), dtype=np.float32)
        scores = np.asarray(ones @ self.S[hist_arr]).ravel()
        scores[hist_arr] = -np.inf
        top = np.argpartition(-scores, top_k)[:top_k]
        top = top[np.argsort(-scores[top])]
        return top.astype(np.int32), {}


class TruncatedSVDBaseline:
    """Latent-factor collaborative filtering baseline via IDF + L2-normalized TruncatedSVD."""

    def __init__(self, data_dir: str | Path = "data_modern", n_components: int = 128, seed: int = 42):
        data_dir = Path(data_dir)
        R_w = sp.load_npz(data_dir / "R_train_weighted.npz").astype(np.float32)
        df_cnt = np.asarray((R_w > 0).sum(axis=0)).ravel().astype(np.float32)
        self.idf = np.log1p(R_w.shape[0] / np.maximum(1.0, df_cnt)).astype(np.float32)
        R_idf = normalize(R_w @ sp.diags(self.idf), norm="l2", axis=1)
        svd = TruncatedSVD(n_components=n_components, random_state=seed)
        svd.fit(R_idf)
        self.V = svd.components_.astype(np.float32)
        self.Vt = self.V.T

    def score_user(self, hist_items, hist_weights, top_k=10):
        hist_arr = np.asarray(hist_items, dtype=np.int32)
        if len(hist_arr) == 0:
            return np.array([], dtype=np.int32), {}
        w = np.asarray(hist_weights, dtype=np.float32) * self.idf[hist_arr]
        norm = np.linalg.norm(w)
        if norm > 0:
            w = w / norm
        u_lat = w @ self.Vt[hist_arr]
        scores = self.V.T @ u_lat
        scores[hist_arr] = -np.inf
        top = np.argpartition(-scores, top_k)[:top_k]
        top = top[np.argsort(-scores[top])]
        return top.astype(np.int32), {}


class EASERBaseline:
    """Closed-form Embarrassingly Shallow Autoencoder (Steck, WWW 2019) reference ceiling."""

    def __init__(self, data_dir: str | Path = "data_modern", l2_reg: float = 500.0, max_items: int = 10000):
        data_dir = Path(data_dir)
        R_bin = sp.load_npz(data_dir / "R_train_binary.npz").astype(np.float32)
        n_items = R_bin.shape[1]
        self.n_items = n_items

        if n_items > max_items:
            cnt = np.asarray(R_bin.sum(axis=0)).ravel()
            keep = np.sort(np.argsort(-cnt)[:max_items])
            self.full_to_sub = {int(g): s for s, g in enumerate(keep)}
            self.sub_to_full = keep.astype(np.int32)
            R_sub = R_bin[:, keep]
        else:
            self.full_to_sub = None
            self.sub_to_full = None
            R_sub = R_bin

        G = (R_sub.T @ R_sub).toarray().astype(np.float32)
        diag_idx = np.diag_indices_from(G)
        G[diag_idx] += l2_reg
        P = np.linalg.inv(G)
        B = P / (-np.diag(P)[:, None])
        B[diag_idx] = 0.0
        self.B = B.astype(np.float32)

    def score_user(self, hist_items, hist_weights, top_k=10):
        hist_arr = np.asarray(hist_items, dtype=np.int32)
        if len(hist_arr) == 0:
            return np.array([], dtype=np.int32), {}
        if self.full_to_sub is None:
            scores = self.B[hist_arr].sum(axis=0)
            scores[hist_arr] = -np.inf
            top = np.argpartition(-scores, top_k)[:top_k]
            top = top[np.argsort(-scores[top])]
            return top.astype(np.int32), {}
        sub_hist = [self.full_to_sub[int(i)] for i in hist_arr if int(i) in self.full_to_sub]
        if not sub_hist:
            return np.array([], dtype=np.int32), {}
        sub_scores = self.B[sub_hist].sum(axis=0)
        sub_scores[sub_hist] = -np.inf
        take = min(top_k, len(sub_scores))
        top_sub = np.argpartition(-sub_scores, take)[:take]
        top_sub = top_sub[np.argsort(-sub_scores[top_sub])]
        return self.sub_to_full[top_sub].astype(np.int32), {}
