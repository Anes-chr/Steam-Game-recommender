"""Unified accuracy, ranking, popularity-debiased (IPS & Tail), diversity, and bias evaluation suite."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


class Evaluator:
    def __init__(self, data_dir: str | Path = "data_modern"):
        data_dir = Path(data_dir)
        with open(data_dir / "item_index.json", "r", encoding="utf-8") as f:
            idx_data = json.load(f)
        self.item_ids = idx_data["item_ids"]
        self.n_catalog = len(self.item_ids)
        self.n_train_users = idx_data["n_train_users"]

        games = pd.read_parquet(data_dir / "games.parquet")
        cat = games[games["in_catalog"]].set_index("item_id").reindex(self.item_ids).reset_index()
        self.self_info = cat["self_info"].to_numpy(dtype=np.float64)
        self.n_train_players = cat["n_train_players"].to_numpy(dtype=np.float64)
        self.pop_prob = np.clip(cat["pop_prob"].to_numpy(dtype=np.float64), 1.0 / max(1, self.n_train_users), 1.0)

        # Propensity weights for IPS-NDCG@K (Schnabel et al., propensity ~ p^0.5)
        prop = np.sqrt(self.pop_prob)
        self.inv_prop = 1.0 / np.maximum(prop, 1e-4)
        self.inv_prop /= np.median(self.inv_prop)

        # Top-50 popular blockbusters mask for Tail-HR@10 / Tail-NDCG@10
        top50_idx = set(np.argsort(-self.n_train_players)[:50].tolist())
        self.top50_set = top50_idx

        ranks = np.argsort(np.argsort(self.n_train_players))
        self.pop_pct = ranks / max(1, self.n_catalog - 1)
        top1_cutoff = np.percentile(self.n_train_players, 99)
        self.is_top1pct = self.n_train_players >= top1_cutoff

        self.item_tags = [set(tgs) for tgs in cat["tags_genres"]]

    def _ild_at_k(self, rec_items):
        m = len(rec_items)
        if m < 2:
            return 0.0
        dist_sum = 0.0
        pairs = 0
        for i in range(m):
            ti = self.item_tags[int(rec_items[i])]
            for j in range(i + 1, m):
                tj = self.item_tags[int(rec_items[j])]
                union = len(ti | tj)
                jac = len(ti & tj) / union if union > 0 else 0.0
                dist_sum += 1.0 - jac
                pairs += 1
        return dist_sum / pairs if pairs > 0 else 0.0

    @staticmethod
    def _gini(counts):
        x = np.sort(counts.astype(np.float64))
        n = len(x)
        s = x.sum()
        if s == 0:
            return 1.0
        idx = np.arange(1, n + 1)
        return float((2.0 * np.sum(idx * x)) / (n * s) - (n + 1.0) / n)

    def evaluate_model(
        self,
        model,
        eval_df: pd.DataFrame,
        k_list=(5, 10, 20),
        max_users=None,
        bootstrap_ci: bool = False,
        n_boot: int = 400,
        seed: int = 42,
        **score_kwargs,
    ):
        if max_users is not None and len(eval_df) > max_users:
            eval_sub = eval_df.sample(n=max_users, random_state=seed)
        else:
            eval_sub = eval_df

        max_k = max(k_list)
        n_u = len(eval_sub)

        per_user_hr = {k: np.zeros(n_u, dtype=np.float64) for k in k_list}
        per_user_prec = {k: np.zeros(n_u, dtype=np.float64) for k in k_list}
        per_user_rec = {k: np.zeros(n_u, dtype=np.float64) for k in k_list}
        per_user_ndcg = {k: np.zeros(n_u, dtype=np.float64) for k in k_list}

        ips_ndcg10 = np.zeros(n_u, dtype=np.float64)
        tail_hr10_list = []
        tail_ndcg10_list = []

        nov10 = np.zeros(n_u, dtype=np.float64)
        ild10 = np.zeros(n_u, dtype=np.float64)
        pop_pct10 = np.zeros(n_u, dtype=np.float64)
        top1_share10 = np.zeros(n_u, dtype=np.float64)
        non_empty = np.zeros(n_u, dtype=np.float64)
        rec_counts_10 = np.zeros(self.n_catalog, dtype=np.int64)
        tier_totals = {"tier1": 0, "tier2": 0, "tier3": 0}

        for u_i, row in enumerate(eval_sub.itertuples(index=False)):
            recs, meta = model.score_user(row.history_items, row.history_weights, top_k=max_k, **score_kwargs)
            if isinstance(meta, dict):
                for tk in ("tier1", "tier2", "tier3"):
                    tier_totals[tk] += int(meta.get(tk, 0))

            targets = set(int(x) for x in row.target_items)
            n_tgt = len(targets)

            if len(recs) > 0:
                non_empty[u_i] = 1.0

            rec_list = [int(x) for x in recs]
            for k in k_list:
                rk = rec_list[:k]
                hits = [1 if item in targets else 0 for item in rk]
                n_hit = sum(hits)
                per_user_hr[k][u_i] = 1.0 if n_hit > 0 else 0.0
                per_user_prec[k][u_i] = n_hit / float(k)
                per_user_rec[k][u_i] = n_hit / float(max(1, n_tgt))

                dcg = sum(1.0 / math.log2(pos + 2) for pos, h in enumerate(hits) if h)
                idcg = sum(1.0 / math.log2(pos + 2) for pos in range(min(k, n_tgt)))
                per_user_ndcg[k][u_i] = dcg / idcg if idcg > 0 else 0.0

            rk10 = rec_list[:10]
            # IPS-weighted NDCG@10 (corrects blockbuster observation bias)
            ips_dcg = sum(self.inv_prop[item] / math.log2(pos + 2) for pos, item in enumerate(rk10) if item in targets)
            top_tgt_props = sorted((self.inv_prop[t] for t in targets), reverse=True)[:10]
            ips_idcg = sum(p / math.log2(pos + 2) for pos, p in enumerate(top_tgt_props))
            ips_ndcg10[u_i] = ips_dcg / ips_idcg if ips_idcg > 0 else 0.0

            # Tail-HR@10 & Tail-NDCG@10 over non-Top-50 held-out targets
            tail_tgts = {t for t in targets if t not in self.top50_set}
            if tail_tgts:
                t_hits = [1 if item in tail_tgts else 0 for item in rk10]
                tail_hr10_list.append(1.0 if sum(t_hits) > 0 else 0.0)
                t_dcg = sum(1.0 / math.log2(pos + 2) for pos, h in enumerate(t_hits) if h)
                t_idcg = sum(1.0 / math.log2(pos + 2) for pos in range(min(10, len(tail_tgts))))
                tail_ndcg10_list.append(t_dcg / t_idcg if t_idcg > 0 else 0.0)

            if len(rk10) > 0:
                rec_counts_10[rk10] += 1
                nov10[u_i] = float(np.mean(self.self_info[rk10]))
                ild10[u_i] = self._ild_at_k(rk10)
                pop_pct10[u_i] = float(np.mean(self.pop_pct[rk10]))
                top1_share10[u_i] = float(np.mean(self.is_top1pct[rk10]))

        tail_hr_arr = np.asarray(tail_hr10_list, dtype=np.float64)
        tail_ndcg_arr = np.asarray(tail_ndcg10_list, dtype=np.float64)

        res = {
            "n_users": int(n_u),
            "NonEmpty@10": round(float(non_empty.mean()), 4),
            "Coverage@10": round(float((rec_counts_10 > 0).sum() / self.n_catalog), 4),
            "Novelty@10": round(float(nov10.mean()), 4),
            "ILD@10": round(float(ild10.mean()), 4),
            "Gini@10": round(self._gini(rec_counts_10), 4),
            "Top1pctShare@10": round(float(top1_share10.mean()), 4),
            "MeanPopPct@10": round(float(pop_pct10.mean()), 4),
            "IPS_NDCG@10": round(float(ips_ndcg10.mean()), 4),
            "Tail_HR@10": round(float(tail_hr_arr.mean()), 4) if len(tail_hr_arr) else 0.0,
            "Tail_NDCG@10": round(float(tail_ndcg_arr.mean()), 4) if len(tail_ndcg_arr) else 0.0,
        }

        tot_tier = sum(tier_totals.values())
        if tot_tier > 0:
            res["Tier1_Share"] = round(tier_totals["tier1"] / tot_tier, 4)
            res["Tier2_Share"] = round(tier_totals["tier2"] / tot_tier, 4)
            res["Tier3_Share"] = round(tier_totals["tier3"] / tot_tier, 4)

        for k in k_list:
            res[f"HR@{k}"] = round(float(per_user_hr[k].mean()), 4)
            res[f"Precision@{k}"] = round(float(per_user_prec[k].mean()), 4)
            res[f"Recall@{k}"] = round(float(per_user_rec[k].mean()), 4)
            res[f"NDCG@{k}"] = round(float(per_user_ndcg[k].mean()), 4)

        if bootstrap_ci:
            rng = np.random.default_rng(seed)
            ci = {}
            for name, arr in [
                ("HR@10", per_user_hr[10]),
                ("NDCG@10", per_user_ndcg[10]),
                ("IPS_NDCG@10", ips_ndcg10),
                ("Tail_NDCG@10", tail_ndcg_arr),
                ("Recall@10", per_user_rec[10]),
                ("Novelty@10", nov10),
                ("ILD@10", ild10),
            ]:
                m_len = len(arr)
                idx_b = rng.integers(0, m_len, size=(n_boot, m_len))
                means = arr[idx_b].mean(axis=1)
                lo, hi = np.percentile(means, [2.5, 97.5])
                ci[name] = [round(float(lo), 4), round(float(hi), 4)]
            res["ci95"] = ci

        return res
