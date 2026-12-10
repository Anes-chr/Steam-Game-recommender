"""Lightweight FastAPI backend for the Steam Game Recommender v4 web demo."""

import json
import os
import sys
from pathlib import Path
from typing import Any, List, Union

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.training.recommender import AssociationRecommenderV3

_DATA_REL = os.environ.get("STEAM_DATA_DIR", "data_modern")
_REPORT_REL = os.environ.get("STEAM_REPORT_DIR", "reports_modern")
DATA_DIR = Path(_DATA_REL) if Path(_DATA_REL).is_absolute() else ROOT_DIR / _DATA_REL
REPORT_DIR = Path(_REPORT_REL) if Path(_REPORT_REL).is_absolute() else ROOT_DIR / _REPORT_REL
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

app = FastAPI(title="Steam Game Recommender v4 (Association Rule Mining)", version="4.0")

_DEFAULT_CFG = {
    "min_kulc": 0.05,
    "max_ir": 0.98,
    "sem_max_ir": 0.78,
    "beta_c": 1.2,
    "beta_l": 0.4,
    "beta_k": 0.4,
    "gamma_ir": 0.15,
    "mu_2": 1.2,
    "eta_disc": 1.0,
    "lambda_dislike": 0.4,
}
_bench_path = REPORT_DIR / "benchmark_results.json"
if _bench_path.exists():
    try:
        _loaded_cfg = json.loads(_bench_path.read_text(encoding="utf-8")).get("best_config", {})
        _DEFAULT_CFG.update({k: v for k, v in _loaded_cfg.items() if k in _DEFAULT_CFG})
    except Exception:
        pass

# Load tuned v4 recommender once at startup
REC = AssociationRecommenderV3(data_dir=DATA_DIR, **_DEFAULT_CFG)

# Pre-index searchable catalog
_GAMES_DF = REC.all_games.sort_values("n_train_players", ascending=False).reset_index(drop=True)
_GAMES_BY_ID = {str(r.item_id).strip(): r for r in _GAMES_DF.itertuples(index=False)}

_DETAILS_MAP = {}
_details_path = DATA_DIR / "game_details.parquet"
if _details_path.exists():
    _det_df = pd.read_parquet(_details_path)
    _det_df["item_id"] = _det_df["item_id"].astype(str).str.strip()
    _DETAILS_MAP = _det_df.set_index("item_id").to_dict(orient="index")

_SEARCH_RECORDS = [
    {
        "item_id": r.item_id,
        "app_name": r.app_name,
        "name_lower": r.app_name.lower(),
        "genres": list(r.genres),
        "tags": list(r.tags[:5]),
        "price": float(r.price),
        "in_catalog": bool(r.in_catalog),
        "n_train_players": int(r.n_train_players),
    }
    for r in _GAMES_DF.itertuples(index=False)
]


def _find_by_exact_or_partial(name_substr: str):
    q = name_substr.lower()
    for rec in _SEARCH_RECORDS:
        if rec["in_catalog"] and rec["name_lower"] == q:
            return rec
    for rec in _SEARCH_RECORDS:
        if rec["in_catalog"] and q in rec["name_lower"]:
            return rec
    for rec in _SEARCH_RECORDS:
        if rec["name_lower"] == q:
            return rec
    for rec in _SEARCH_RECORDS:
        if q in rec["name_lower"]:
            return rec
    return None


class GameInput(BaseModel):
    item_id: str
    hours: float = Field(default=10.0, ge=0.0, le=20000.0)


class RecommendRequest(BaseModel):
    games: List[Union[GameInput, str]]
    top_k: int = Field(default=10, ge=1, le=30)
    discovery_weight: float = Field(default=0.35, ge=0.0, le=1.0)


@app.get("/")
def serve_home():
    return FileResponse(STATIC_INDEX)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "dataset": DATA_DIR.name,
        "n_catalog": REC.n_catalog,
        "n_all_games": len(REC.all_games),
        "n_rules": len(REC.rules_df),
        "n_tag_rules": len(REC.tag_rules_df),
    }

@app.get("/ping")
def ping():
    return True


@app.get("/games/search")
def search_games(q: str = Query(default="", max_length=80), limit: int = Query(default=12, ge=1, le=30)):
    ql = q.strip().lower()
    if not ql:
        hits = _SEARCH_RECORDS[:limit]
    else:
        prefix = [r for r in _SEARCH_RECORDS if r["name_lower"].startswith(ql)]
        substr = [r for r in _SEARCH_RECORDS if ql in r["name_lower"] and not r["name_lower"].startswith(ql)]
        hits = (prefix + substr)[:limit]
    return {
        "results": [
            {k: v for k, v in r.items() if k != "name_lower"}
            for r in hits
        ]
    }


@app.get("/games/{item_id}")
def get_game_details(item_id: str):
    key = str(item_id).strip()
    r = _GAMES_BY_ID.get(key)
    if r is None:
        raise HTTPException(status_code=404, detail="Game not found")
    det = _DETAILS_MAP.get(key, {})
    pos = int(det.get("positive", 0) or 0)
    neg = int(det.get("negative", 0) or 0)
    tot = pos + neg
    pos_pct = round(100.0 * pos / tot, 1) if tot > 0 else None
    return {
        "item_id": r.item_id,
        "app_name": r.app_name,
        "developer": r.developer,
        "publisher": r.publisher,
        "price": float(r.price),
        "genres": list(r.genres),
        "tags": list(r.tags[:10]),
        "specs": list(r.specs[:8]),
        "n_train_players": int(r.n_train_players),
        "short_description": det.get("short_description", ""),
        "release_date": det.get("release_date", ""),
        "metacritic_score": int(det.get("metacritic_score", 0) or 0),
        "positive": pos,
        "negative": neg,
        "positive_pct": pos_pct,
        "estimated_owners": det.get("estimated_owners", ""),
        "header_image": det.get("header_image", ""),
        "website": det.get("website", ""),
        "steam_url": f"https://store.steampowered.com/app/{r.item_id}/",
    }


@app.get("/presets")
def get_presets():
    spec = {
        "FPS Veteran": [("Counter-Strike", 240), ("Left 4 Dead 2", 45), ("Insurgency", 30)],
        "Indie & Co-op": [("Hollow Knight", 40), ("Hades", 35), ("Terraria", 120)],
        "Strategy & RPG": [("ELDEN RING", 110), ("Sid Meier’s Civilization", 180), ("Cyberpunk 2077", 60)],
        "Mixed + Cold-Start": [("Hollow Knight", 25), ("Resident Evil 4", 10), ("Stardew Valley", 10), ("DARK SOULS", 2)],
    }
    presets = []
    for label, entries in spec.items():
        games_out = []
        for nm, hrs in entries:
            rec = _find_by_exact_or_partial(nm)
            if rec:
                games_out.append({"item_id": rec["item_id"], "app_name": rec["app_name"], "hours": hrs})
        presets.append({"name": label, "games": games_out})
    return {"presets": presets}


@app.post("/recommend")
def recommend_games(req: RecommendRequest) -> dict[str, Any]:
    parsed = []
    for item in req.games:
        if isinstance(item, str):
            parsed.append({"item_id": item, "hours": 10.0})
        else:
            parsed.append({"item_id": item.item_id, "hours": item.hours})
    if not parsed:
        return {"recommendations": [], "latency_ms": 0.0, "n_matched_catalog_inputs": 0, "n_cold_start_inputs": 0}
    return REC.recommend(parsed, top_k=req.top_k, discovery_weight=req.discovery_weight)
