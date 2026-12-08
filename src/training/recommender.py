"""Statistically pruned Association Rule scoring engine (v4) with semantic debiasing and cold-start fusion."""

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class AssociationRecommenderV3:
    """Dual-mode (Accuracy + Semantic NPMI/IR) rule recommender with always-on cold-start fusion."""

    def __init__(
        self,
        data_dir: str | Path = "data_modern",
        min_kulc: float = 0.05,
        max_ir: float = 0.98,
        sem_max_ir: float = 0.78,
        beta_c: float = 1.2,
        beta_l: float = 0.4,
        beta_k: float = 0.4,
        gamma_ir: float = 0.15,
        mu_2: float = 1.2,
        eta_disc: float = 0.85,
        lambda_dislike: float = 0.4,
    ):
        self.data_dir = Path(data_dir)
        with open(self.data_dir / "item_index.json", "r", encoding="utf-8") as f:
            idx_data = json.load(f)
        self.item_ids = idx_data["item_ids"]
        self.item2idx = idx_data["item2idx"]
        self.n_catalog = len(self.item_ids)
        self.n_train_users = idx_data["n_train_users"]

        self.all_games = pd.read_parquet(self.data_dir / "games.parquet")
        self.all_id2row = {iid: i for i, iid in enumerate(self.all_games["item_id"])}

        cat_df = self.all_games[self.all_games["in_catalog"]].set_index("item_id").reindex(self.item_ids).reset_index()
        self.cat_games = cat_df
        self.app_names = cat_df["app_name"].tolist()
        self.n_train_players = cat_df["n_train_players"].to_numpy(dtype=np.float64)
        self.pop_prob = np.clip(cat_df["pop_prob"].to_numpy(dtype=np.float64), 1.0 / max(1, self.n_train_users), 1.0)
        self.self_info = cat_df["self_info"].to_numpy(dtype=np.float64)
        self.log_pop = np.log1p(self.n_train_players)

        dislike_df = pd.read_parquet(self.data_dir / "dislike_table.parquet")
        d_map = dict(zip(dislike_df["item_id"], dislike_df["dislike_rate"]))
        nrev_map = dict(zip(dislike_df["item_id"], dislike_df["n_reviews"]))
        self.global_neg_rate = float(dislike_df["dislike_rate"].mean())
        self.dislike_rate = np.array([d_map.get(iid, self.global_neg_rate) for iid in self.item_ids], dtype=np.float64)
        self.n_reviews = np.array([nrev_map.get(iid, 0) for iid in self.item_ids], dtype=np.int32)

        self.rules_df = pd.read_parquet(self.data_dir / "rules.parquet")
        self.tag_rules_df = pd.read_parquet(self.data_dir / "tag_rules.parquet")

        self._build_content_and_tag_matrices()
        self.set_params(
            min_kulc=min_kulc,
            max_ir=max_ir,
            sem_max_ir=sem_max_ir,
            beta_c=beta_c,
            beta_l=beta_l,
            beta_k=beta_k,
            gamma_ir=gamma_ir,
            mu_2=mu_2,
            eta_disc=eta_disc,
            lambda_dislike=lambda_dislike,
        )

    def _build_content_and_tag_matrices(self):
        # TF-IDF content vectors over ALL 18,717 cleaned games for cold-start fusion
        docs_all = [list(tgs) for tgs in self.all_games["tags_genres"]]
        self.tfidf = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True, max_df=0.45, min_df=3)
        self.X_tfidf_all = normalize(self.tfidf.fit_transform(docs_all), norm="l2", axis=1).tocsr()
        cat_rows = [self.all_id2row[iid] for iid in self.item_ids]
        self.X_tfidf_cat = self.X_tfidf_all[cat_rows].tocsr()

        # Tag-rule matrix
        all_tags = sorted(set(self.tag_rules_df["ant_tag"]) | set(self.tag_rules_df["cons_tag"]))
        self.tag2idx = {t: i for i, t in enumerate(all_tags)}
        n_t = len(all_tags)

        rows, cols = [], []
        for idx_i, tgs in enumerate(self.cat_games["tags_genres"]):
            for t in tgs:
                if t in self.tag2idx:
                    rows.append(idx_i)
                    cols.append(self.tag2idx[t])
        T = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(self.n_catalog, n_t))
        row_norms = np.sqrt(np.maximum(1.0, np.asarray(T.sum(axis=1)).ravel()))
        self.item_tag_mat = sp.diags(1.0 / row_norms) @ T

        tr_r = self.tag_rules_df["ant_tag"].map(self.tag2idx).to_numpy()
        tr_c = self.tag_rules_df["cons_tag"].map(self.tag2idx).to_numpy()
        tr_w = (
            self.tag_rules_df["confidence"].to_numpy(dtype=np.float64)
            * np.log1p(self.tag_rules_df["lift"].to_numpy(dtype=np.float64))
            * self.tag_rules_df["kulczynski"].to_numpy(dtype=np.float64)
        )
        self.tag_rule_mat = sp.csr_matrix((tr_w, (tr_r, tr_c)), shape=(n_t, n_t))

        self.tag_rule_explain = defaultdict(list)
        for row in self.tag_rules_df.itertuples(index=False):
            self.tag_rule_explain[row.cons_tag].append((row.ant_tag, float(row.confidence), float(row.lift)))

        genres = sorted({g for gs in self.cat_games["genres"] for g in gs})
        self.genre2idx = {g: i for i, g in enumerate(genres)}
        gr, gc = [], []
        for idx_i, gs in enumerate(self.cat_games["genres"]):
            for g in gs:
                if g in self.genre2idx:
                    gr.append(idx_i)
                    gc.append(self.genre2idx[g])
        self.item_genre_mat = sp.csr_matrix(
            (np.ones(len(gr), dtype=np.float32), (gr, gc)),
            shape=(self.n_catalog, max(1, len(genres))),
        )

    def set_params(
        self,
        min_kulc: float = 0.05,
        max_ir: float = 0.98,
        sem_max_ir: float = 0.78,
        beta_c: float = 1.2,
        beta_l: float = 0.4,
        beta_k: float = 0.4,
        gamma_ir: float = 0.15,
        mu_2: float = 1.2,
        eta_disc: float = 0.85,
        lambda_dislike: float = 0.4,
        use_playtime_weights: bool = True,
        use_pruning: bool = True,
        use_2to1: bool = True,
        use_fallback: bool = True,
        use_semantic: bool = True,
        use_max_agg: bool = True,
    ):
        self.min_kulc = min_kulc
        self.max_ir = max_ir
        self.sem_max_ir = sem_max_ir
        self.beta_c = beta_c
        self.beta_l = beta_l
        self.beta_k = beta_k
        self.gamma_ir = gamma_ir
        self.mu_2 = mu_2
        self.eta_disc = eta_disc
        self.lambda_dislike = lambda_dislike
        self.use_playtime_weights = use_playtime_weights
        self.use_pruning = use_pruning
        self.use_2to1 = use_2to1
        self.use_fallback = use_fallback
        self.use_semantic = use_semantic
        self.use_max_agg = use_max_agg

        df = self.rules_df
        if use_pruning:
            mask = (df["kulczynski"] >= min_kulc) & (df["ir"] <= max_ir) & (df["p_value"] < 0.01) & (df["lift"] >= 1.2)
            sub = df[mask]
        else:
            sub = df

        conf = np.clip(sub["confidence"].to_numpy(dtype=np.float64), 1e-6, 1.0)
        lift_term = np.log1p(np.clip(sub["lift"].to_numpy(dtype=np.float64), 0.0, 100.0))
        kulc = np.clip(sub["kulczynski"].to_numpy(dtype=np.float64), 1e-6, 1.0)
        ir = np.clip(sub["ir"].to_numpy(dtype=np.float64), 0.0, 1.0)
        npmi = np.clip(sub["npmi"].to_numpy(dtype=np.float64), 0.0, 1.0) if "npmi" in sub.columns else np.sqrt(kulc)

        # Accuracy-oriented strength
        st_acc = (conf ** beta_c) * (lift_term ** beta_l) * (kulc ** beta_k) * np.maximum(0.05, 1.0 - gamma_ir * ir)

        # Semantic / specificity-oriented strength (penalizes asymmetric blockbuster links)
        sem_mask = (ir <= sem_max_ir) & (npmi > 0.10)
        st_sem = np.where(
            sem_mask,
            (npmi ** 1.5) * lift_term * kulc * ((1.0 - ir) ** 1.2),
            0.0,
        )

        ant_len = sub["ant_len"].to_numpy()
        ant_1 = sub["ant_1"].to_numpy()
        ant_2 = sub["ant_2"].to_numpy()
        cons = sub["cons"].to_numpy()

        m1 = ant_len == 1
        self.W_acc = sp.csr_matrix((st_acc[m1], (ant_1[m1], cons[m1])), shape=(self.n_catalog, self.n_catalog))

        W_sem_raw = sp.csr_matrix((st_sem[m1], (ant_1[m1], cons[m1])), shape=(self.n_catalog, self.n_catalog))
        W_sem_raw.eliminate_zeros()
        # Row-L2 normalize so niche antecedents carry equal peak voting power to popular games
        self.W_sem = normalize(W_sem_raw, norm="l2", axis=1).tocsr()

        # Store 1->1 lookup per antecedent for fast explanations
        self.rules_1_explain = defaultdict(list)
        sub_1 = sub[m1]
        # Map row-normalized semantic weights back for accurate per-rule explanation ranking
        w_sem_lookup = {}
        coo_sem = self.W_sem.tocoo()
        for r, c, v in zip(coo_sem.row, coo_sem.col, coo_sem.data):
            w_sem_lookup[(int(r), int(c))] = float(v)

        for row, sa in zip(sub_1.itertuples(index=False), st_acc[m1]):
            a1, c1 = int(row.ant_1), int(row.cons)
            ss = w_sem_lookup.get((a1, c1), 0.0)
            self.rules_1_explain[a1].append(
                (c1, float(sa), ss, float(row.confidence), float(row.lift), float(row.kulczynski), float(row.ir), float(row.p_value))
            )

        self.ant2_map = {}
        self.ant2_active_items = set()
        if use_2to1:
            m2 = ant_len == 2
            tmp = defaultdict(lambda: ([], [], [], []))
            sub_2 = sub[m2]
            for row, sa, ss in zip(sub_2.itertuples(index=False), st_acc[m2], st_sem[m2]):
                key = (int(row.ant_1), int(row.ant_2))
                self.ant2_active_items.add(key[0])
                self.ant2_active_items.add(key[1])
                tmp[key][0].append(int(row.cons))
                tmp[key][1].append(float(sa * mu_2))
                tmp[key][2].append(float(ss * mu_2))
                tmp[key][3].append(
                    (float(row.confidence), float(row.lift), float(row.kulczynski), float(row.ir), float(row.p_value))
                )
            for k, (cs, sas, sss, metas) in tmp.items():
                self.ant2_map[k] = (
                    np.array(cs, dtype=np.int32),
                    np.array(sas, dtype=np.float64),
                    np.array(sss, dtype=np.float64),
                    metas,
                )

        excess_dislike = np.maximum(0.0, self.dislike_rate - self.global_neg_rate)
        self.dislike_mult = np.maximum(0.15, 1.0 - self.lambda_dislike * excess_dislike)

    def _compute_tier2_tier3(self, hist_items, hist_weights, extra_tags=None, extra_genres=None, discovery_weight=0.35):
        n = self.n_catalog
        u_tag = np.zeros(len(self.tag2idx), dtype=np.float64)
        if len(hist_items) > 0:
            w = np.asarray(hist_weights, dtype=np.float64) if self.use_playtime_weights else np.ones(len(hist_items))
            u_tag += np.asarray(w @ self.item_tag_mat[hist_items]).ravel()
        if extra_tags:
            for t, wt in extra_tags:
                ti = self.tag2idx.get(t)
                if ti is not None:
                    u_tag[ti] += wt

        tier2_scores = np.zeros(n, dtype=np.float64)
        if u_tag.sum() > 0:
            prop_tags = np.asarray(u_tag @ self.tag_rule_mat).ravel() + 0.5 * u_tag
            tier2_scores = np.asarray(self.item_tag_mat @ prop_tags).ravel()

        u_gen = np.zeros(self.item_genre_mat.shape[1], dtype=np.float64)
        if len(hist_items) > 0:
            w = np.asarray(hist_weights, dtype=np.float64) if self.use_playtime_weights else np.ones(len(hist_items))
            u_gen += np.asarray(w @ self.item_genre_mat[hist_items]).ravel()
        if extra_genres:
            for g, wt in extra_genres:
                gi = self.genre2idx.get(g)
                if gi is not None:
                    u_gen[gi] += wt

        if u_gen.sum() > 0:
            u_gen = u_gen / (u_gen.sum() + 1e-9)
            genre_aff = np.asarray(self.item_genre_mat @ u_gen).ravel()
        else:
            genre_aff = np.zeros(n, dtype=np.float64)

        tier3_scores = (genre_aff + 0.1) * self.log_pop

        if discovery_weight > 0:
            disc_mult = (self.pop_prob / self.pop_prob.max()) ** (-self.eta_disc * (discovery_weight ** 1.25))
            tier2_scores *= disc_mult
            tier3_scores *= disc_mult

        tier2_scores *= self.dislike_mult
        tier3_scores *= self.dislike_mult
        return tier2_scores, tier3_scores, u_tag

    def score_user(self, hist_items, hist_weights, top_k=10, discovery_weight=0.35):
        """Fast evaluation scoring returning (top_k_indices, tier_counts)."""
        hist_arr = np.asarray(hist_items, dtype=np.int32)
        if len(hist_arr) == 0:
            return np.argsort(-self.log_pop)[:top_k], {"tier1": 0, "tier2": 0, "tier3": top_k}

        w = (
            np.asarray(hist_weights, dtype=np.float64)
            if self.use_playtime_weights
            else np.ones(len(hist_arr), dtype=np.float64)
        )

        s_acc = np.asarray(w @ self.W_acc[hist_arr]).ravel()
        s_sem_sum = np.asarray(w @ self.W_sem[hist_arr]).ravel()

        if self.use_max_agg:
            s_sem_max = np.asarray((sp.diags(w) @ self.W_sem[hist_arr]).max(axis=0).toarray()).ravel()
        else:
            s_sem_max = s_sem_sum

        if self.use_2to1 and self.ant2_map:
            order = np.argsort(-w)[:25]
            active_pairs = [(int(hist_arr[o]), float(w[o])) for o in order if int(hist_arr[o]) in self.ant2_active_items]
            active_pairs.sort(key=lambda x: x[0])
            m_act = len(active_pairs)
            for i in range(m_act):
                a1, w1 = active_pairs[i]
                for j in range(i + 1, m_act):
                    hit = self.ant2_map.get((a1, active_pairs[j][0]))
                    if hit is not None:
                        cons_arr, sa_arr, ss_arr, _ = hit
                        wp = 0.5 * (w1 + active_pairs[j][1])
                        s_acc[cons_arr] += wp * sa_arr
                        if np.any(ss_arr > 0):
                            s_sem_sum[cons_arr] += wp * ss_arr * 0.25
                            if self.use_max_agg:
                                s_sem_max[cons_arr] = np.maximum(s_sem_max[cons_arr], wp * ss_arr * 0.25)

        s_acc[hist_arr] = 0.0
        s_sem_sum[hist_arr] = 0.0
        s_sem_max[hist_arr] = 0.0

        s_sem = 0.55 * s_sem_sum + 0.45 * s_sem_max if self.use_max_agg else s_sem_sum

        acc_max = s_acc.max()
        sem_max = s_sem.max()
        s_acc_n = s_acc / acc_max if acc_max > 0 else s_acc
        s_sem_n = s_sem / sem_max if sem_max > 0 else s_sem

        if self.use_semantic:
            alpha_sem = min(1.0, 1.4 * discovery_weight)
            scores = (1.0 - alpha_sem) * s_acc_n + alpha_sem * s_sem_n
        else:
            scores = s_acc_n

        scores[hist_arr] = -np.inf

        if discovery_weight > 0:
            disc_mult = (self.pop_prob / self.pop_prob.max()) ** (-self.eta_disc * (discovery_weight ** 1.25))
            pos_mask = scores > 0
            scores[pos_mask] *= disc_mult[pos_mask]

        pos_mask = scores > 0
        scores[pos_mask] *= self.dislike_mult[pos_mask]

        n_tier1 = int(pos_mask.sum())
        if n_tier1 >= top_k:
            top_idx = np.argpartition(-scores, top_k)[:top_k]
            top_idx = top_idx[np.argsort(-scores[top_idx])]
            return top_idx, {"tier1": top_k, "tier2": 0, "tier3": 0}

        t1_idx = np.where(pos_mask)[0]
        t1_idx = t1_idx[np.argsort(-scores[t1_idx])]
        selected = list(t1_idx)
        used = set(hist_arr.tolist()) | set(selected)

        if not self.use_fallback:
            return np.array(selected, dtype=np.int32), {"tier1": len(selected), "tier2": 0, "tier3": 0}

        t2_scores, t3_scores, _ = self._compute_tier2_tier3(hist_arr, w, discovery_weight=discovery_weight)
        t2_scores[list(used)] = -np.inf
        t3_scores[list(used)] = -np.inf

        need = top_k - len(selected)
        t2_pos = np.where(t2_scores > 0)[0]
        if len(t2_pos) > 0:
            take = min(need, len(t2_pos))
            cand2 = t2_pos[np.argsort(-t2_scores[t2_pos])[:take]]
            selected.extend(cand2.tolist())
            used.update(cand2.tolist())
        n_t2 = len(selected) - len(t1_idx)

        need = top_k - len(selected)
        if need > 0:
            t3_scores[list(used)] = -np.inf
            cand3 = np.argpartition(-t3_scores, need)[:need]
            cand3 = cand3[np.argsort(-t3_scores[cand3])]
            selected.extend(cand3.tolist())
        n_t3 = len(selected) - len(t1_idx) - n_t2

        return np.array(selected[:top_k], dtype=np.int32), {"tier1": len(t1_idx), "tier2": n_t2, "tier3": n_t3}

    def recommend(self, played_games, top_k=10, discovery_weight=0.35):
        """Interactive explainable recommendation API with always-on Cold-Start Fusion."""
        t0 = time.perf_counter()
        if isinstance(played_games, dict):
            parsed = [(str(k), float(v)) for k, v in played_games.items()]
        else:
            parsed = []
            for g in played_games:
                if isinstance(g, dict):
                    parsed.append((str(g["item_id"]), float(g.get("hours", 5.0))))
                else:
                    parsed.append((str(g), 5.0))

        hist_items, hist_weights = [], []
        cold_inputs = []  # (row_idx_in_all_games, app_name, hours, weight, tags_genres, genres)

        for iid, hrs in parsed:
            w = math.log1p(max(0.0, hrs))
            if iid in self.item2idx:
                hist_items.append(self.item2idx[iid])
                hist_weights.append(w)
            elif iid in self.all_id2row:
                r_all = self.all_id2row[iid]
                row = self.all_games.iloc[r_all]
                cold_inputs.append((r_all, row["app_name"], hrs, w, list(row["tags_genres"]), list(row["genres"])))

        hist_arr = np.asarray(hist_items, dtype=np.int32)
        w_arr = np.asarray(hist_weights, dtype=np.float64)

        alpha_sem = min(1.0, 1.4 * discovery_weight) if self.use_semantic else 0.0

        # Track both s_acc and s_sem + rule explanations
        s_acc = np.zeros(self.n_catalog, dtype=np.float64)
        s_sem_sum = np.zeros(self.n_catalog, dtype=np.float64)
        s_sem_max = np.zeros(self.n_catalog, dtype=np.float64)
        contrib = defaultdict(list)

        for a_idx, wi in zip(hist_arr, w_arr):
            a_name = self.app_names[int(a_idx)]
            for c_idx, sa, ss, conf, lift, kulc, ir, pval in self.rules_1_explain.get(int(a_idx), []):
                va = wi * sa
                vs = wi * ss
                s_acc[c_idx] += va
                s_sem_sum[c_idx] += vs
                if vs > s_sem_max[c_idx]:
                    s_sem_max[c_idx] = vs
                contrib[c_idx].append((va, vs, [a_name], conf, lift, kulc, ir, pval))

        if self.use_2to1 and self.ant2_map and len(hist_arr) >= 2:
            order = np.argsort(-w_arr)[:25]
            active_pairs = [(int(hist_arr[o]), float(w_arr[o])) for o in order if int(hist_arr[o]) in self.ant2_active_items]
            active_pairs.sort(key=lambda x: x[0])
            for i in range(len(active_pairs)):
                a1, w1 = active_pairs[i]
                for j in range(i + 1, len(active_pairs)):
                    a2, w2 = active_pairs[j]
                    hit = self.ant2_map.get((a1, a2))
                    if hit is not None:
                        cons_arr, sa_arr, ss_arr, metas = hit
                        wp = 0.5 * (w1 + w2)
                        for c_idx, sa, ss, meta in zip(cons_arr, sa_arr, ss_arr, metas):
                            va = wp * sa
                            vs = wp * ss * 0.25
                            s_acc[c_idx] += va
                            s_sem_sum[c_idx] += vs
                            if vs > s_sem_max[c_idx]:
                                s_sem_max[c_idx] = vs
                            contrib[int(c_idx)].append(
                                (va, vs, [self.app_names[a1], self.app_names[a2]], meta[0], meta[1], meta[2], meta[3], meta[4])
                            )

        if len(hist_arr) > 0:
            s_acc[hist_arr] = 0.0
            s_sem_sum[hist_arr] = 0.0
            s_sem_max[hist_arr] = 0.0

        s_sem = 0.55 * s_sem_sum + 0.45 * s_sem_max if self.use_max_agg else s_sem_sum
        acc_max = s_acc.max()
        sem_max = s_sem.max()
        s_acc_n = s_acc / acc_max if acc_max > 0 else s_acc
        s_sem_n = s_sem / sem_max if sem_max > 0 else s_sem

        tier1_scores = (1.0 - alpha_sem) * s_acc_n + alpha_sem * s_sem_n
        if discovery_weight > 0:
            disc_mult = (self.pop_prob / self.pop_prob.max()) ** (-self.eta_disc * (discovery_weight ** 1.25))
            pos_t1 = tier1_scores > 0
            tier1_scores[pos_t1] *= disc_mult[pos_t1]
        pos_t1 = tier1_scores > 0
        tier1_scores[pos_t1] *= self.dislike_mult[pos_t1]
        t1_max = tier1_scores.max()
        tier1_norm = tier1_scores / t1_max if t1_max > 0 else tier1_scores

        # Always-On Cold-Start Content + Tag-Rule Fusion when cold-start games exist
        cold_scores_norm = np.zeros(self.n_catalog, dtype=np.float64)
        cold_share = 0.0
        cold_sim_per_input = []
        if cold_inputs:
            u_tfidf = np.zeros(self.X_tfidf_all.shape[1], dtype=np.float64)
            u_tag = np.zeros(len(self.tag2idx), dtype=np.float64)
            w_cold_sum = 0.0
            for r_all, nm, hrs, wi, tgs, _ in cold_inputs:
                w_cold_sum += wi
                row_vec = np.asarray(self.X_tfidf_all[r_all].toarray()).ravel()
                u_tfidf += wi * row_vec
                sims = np.asarray(self.X_tfidf_cat @ row_vec).ravel()
                cold_sim_per_input.append((nm, hrs, set(tgs), sims))
                for t in tgs:
                    ti = self.tag2idx.get(t)
                    if ti is not None:
                        u_tag[ti] += wi

            tfidf_sim = np.asarray(self.X_tfidf_cat @ u_tfidf).ravel() / max(1e-9, np.linalg.norm(u_tfidf))
            prop_tags = np.asarray(u_tag @ self.tag_rule_mat).ravel() + 0.5 * u_tag
            tag_sim = np.asarray(self.item_tag_mat @ prop_tags).ravel()
            if tag_sim.max() > 0:
                tag_sim /= tag_sim.max()

            raw_cold = 0.70 * tfidf_sim + 0.30 * tag_sim
            if len(hist_arr) > 0:
                raw_cold[hist_arr] = 0.0
            if discovery_weight > 0:
                disc_mult = (self.pop_prob / self.pop_prob.max()) ** (-0.5 * self.eta_disc * (discovery_weight ** 1.25))
                raw_cold *= disc_mult
            raw_cold *= self.dislike_mult
            c_max = raw_cold.max()
            if c_max > 0:
                cold_scores_norm = raw_cold / c_max

            w_cat_sum = float(w_arr.sum())
            if w_cat_sum == 0:
                cold_share = 1.0
            else:
                cold_share = min(0.75, max(0.28, w_cold_sum / (w_cat_sum + w_cold_sum)))

        combined = (1.0 - cold_share) * tier1_norm + cold_share * cold_scores_norm
        if len(hist_arr) > 0:
            combined[hist_arr] = -np.inf

        pos_comb = np.where(combined > 0)[0]
        top_comb = pos_comb[np.argsort(-combined[pos_comb])[:top_k]]

        results = []
        used = set(hist_arr.tolist())

        def _format_item(c_idx, score_val, tier_label, because_list):
            row = self.cat_games.iloc[int(c_idx)]
            return {
                "item_id": row["item_id"],
                "app_name": row["app_name"],
                "genres": list(row["genres"]),
                "tags": list(row["tags"][:5]),
                "price": float(row["price"]),
                "score": round(float(score_val), 4),
                "tier": tier_label,
                "n_train_players": int(row["n_train_players"]),
                "novelty": round(float(row["self_info"]), 2),
                "dislike_rate": round(float(self.dislike_rate[int(c_idx)]), 3),
                "because": because_list,
            }

        for c_idx in top_comb:
            used.add(int(c_idx))
            c_i = int(c_idx)
            t1_part = (1.0 - cold_share) * tier1_norm[c_i]
            cold_part = cold_share * cold_scores_norm[c_i]

            because = []
            # Rank firing item rules by active blend (accuracy vs semantic)
            item_rules = contrib.get(c_i, [])
            if item_rules:
                ranked_rules = sorted(
                    item_rules,
                    key=lambda r: -((1.0 - alpha_sem) * (r[0] / max(1e-9, acc_max)) + alpha_sem * (r[1] / max(1e-9, sem_max))),
                )[:2]
                for r in ranked_rules:
                    because.append(
                        {
                            "antecedents": r[2],
                            "confidence": round(r[3], 3),
                            "lift": round(r[4], 2),
                            "kulczynski": round(r[5], 3),
                            "ir": round(r[6], 3),
                            "p_value": float(f"{r[7]:.2e}"),
                        }
                    )

            if cold_part > 0.25 * max(t1_part, 1e-9) and cold_sim_per_input:
                best_cold = max(cold_sim_per_input, key=lambda x: x[3][c_i])
                c_name, c_hrs, c_tags, c_sims = best_cold
                item_tags = set(self.cat_games.iloc[c_i]["tags_genres"])
                shared = sorted(c_tags & item_tags)[:4]
                because.insert(
                    0,
                    {
                        "antecedents": [f"{c_name} (cold-start, {c_hrs:.0f}h) -> tags: {', '.join(shared) or 'profile'}"],
                        "confidence": round(float(c_sims[c_i]), 3),
                        "lift": 1.0,
                    },
                )
                tier_lbl = "Tier 1+2: Cold-Start Fusion" if item_rules else "Tier 2: Cold-Start Tag Match"
            else:
                tier_lbl = "Tier 1: Item Rules"

            results.append(_format_item(c_i, combined[c_i], tier_lbl, because[:2]))

        if len(results) < top_k:
            ex_tags = [(t, wi) for _, _, _, wi, tgs, _ in cold_inputs for t in tgs]
            ex_gen = [(g, wi) for _, _, _, wi, _, gs in cold_inputs for g in gs]
            t2_scores, t3_scores, u_tag_fb = self._compute_tier2_tier3(
                hist_arr, w_arr, extra_tags=ex_tags, extra_genres=ex_gen, discovery_weight=discovery_weight
            )
            t2_scores[list(used)] = -np.inf
            t2_pos = np.where(t2_scores > 0)[0]
            if len(t2_pos) > 0:
                take = min(top_k - len(results), len(t2_pos))
                cand2 = t2_pos[np.argsort(-t2_scores[t2_pos])[:take]]
                user_top_tags = {t for t, i in self.tag2idx.items() if u_tag_fb[i] > 0}
                for c_idx in cand2:
                    used.add(int(c_idx))
                    item_tags = set(self.cat_games.iloc[int(c_idx)]["tags_genres"])
                    matched_rule = None
                    for ct in item_tags:
                        for ant_t, cf, lf in self.tag_rule_explain.get(ct, []):
                            if ant_t in user_top_tags:
                                matched_rule = {"antecedents": [f"Tag: {ant_t} -> {ct}"], "confidence": round(cf, 3), "lift": round(lf, 2)}
                                break
                        if matched_rule:
                            break
                    if not matched_rule:
                        shared = sorted(user_top_tags & item_tags)[:3]
                        matched_rule = {"antecedents": [f"Shared tags: {', '.join(shared) or 'profile'}"], "confidence": 0.0, "lift": 1.0}
                    results.append(_format_item(c_idx, t2_scores[c_idx], "Tier 2: Tag Rules", [matched_rule]))

        if len(results) < top_k:
            need = top_k - len(results)
            t3_scores[list(used)] = -np.inf
            cand3 = np.argpartition(-t3_scores, need)[:need]
            cand3 = cand3[np.argsort(-t3_scores[cand3])]
            for c_idx in cand3:
                results.append(
                    _format_item(
                        c_idx,
                        t3_scores[c_idx],
                        "Tier 3: Genre Popularity",
                        [{"antecedents": ["Genre-matched popularity fallback"], "confidence": 0.0, "lift": 1.0}],
                    )
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "recommendations": results[:top_k],
            "latency_ms": latency_ms,
            "n_matched_catalog_inputs": len(hist_items),
            "n_cold_start_inputs": len(cold_inputs),
        }
