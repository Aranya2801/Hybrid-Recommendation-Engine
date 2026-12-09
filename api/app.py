"""Small FastAPI service around a trained hybrid.

Startup order for the model:
  1. artifacts/model.pkl if it exists (scripts/train.py writes it)
  2. otherwise fit on data/ml-100k if the data is there
  3. otherwise fit on the synthetic set, so the API always boots

IDs in requests and responses are the raw MovieLens ids, not the internal
indices. Feedback only changes the per-user blend weights held in memory;
the component models are not retrained online.
"""

from __future__ import annotations

import os
import pickle
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hybridrec.config import build_components, load_params  # noqa: E402
from hybridrec.data import load  # noqa: E402
from hybridrec.evaluate import top_k  # noqa: E402
from hybridrec.explain import explain  # noqa: E402
from hybridrec.feedback import OnlineWeights  # noqa: E402
from hybridrec.hybrid import WeightedHybrid  # noqa: E402

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "artifacts" / "model.pkl"))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
# torch makes the image ~1GB bigger and NeuMF adds little, so the default boot skips it
BOOT_COMPONENTS = ["ease", "itemknn", "als", "content", "graph", "sequential", "trending"]


class State:
    model: WeightedHybrid
    ds = None
    online: OnlineWeights
    uidx: dict
    iidx: dict
    source: str


state = State()


def _boot():
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            blob = pickle.load(f)
        state.model, state.ds, state.source = blob["model"], blob["dataset"], str(MODEL_PATH)
    else:
        name = "ml-100k" if (DATA_DIR / "ml-100k" / "u.data").exists() else "synthetic"
        ds = load(name, DATA_DIR)
        params = load_params(name, ROOT / "results")
        state.model = WeightedHybrid(build_components(BOOT_COMPONENTS, params)).fit(ds.interactions, ds)
        state.ds, state.source = ds, f"fit at startup on {name}"
    state.online = OnlineWeights(state.model.weights)
    state.uidx = {int(u): i for i, u in enumerate(state.ds.user_ids)}
    state.iidx = {int(it): i for i, it in enumerate(state.ds.item_ids)}


@asynccontextmanager
async def lifespan(_app):
    t = time.time()
    _boot()
    state.boot_sec = round(time.time() - t, 2)
    yield


app = FastAPI(title="Hybrid recommender", version="0.2.0", lifespan=lifespan)


def _user(user_id: int) -> int:
    if user_id not in state.uidx:
        raise HTTPException(404, f"unknown user_id {user_id}")
    return state.uidx[user_id]


def _item(item_id: int) -> int:
    if item_id not in state.iidx:
        raise HTTPException(404, f"unknown item_id {item_id}")
    return state.iidx[item_id]


def _item_json(i: int, score: float | None = None) -> dict:
    row = state.ds.items.iloc[i]
    out = {"item_id": int(state.ds.item_ids[i]), "title": row.title, "genres": list(row.genres)}
    if score is not None:
        out["score"] = round(float(score), 4)
    return out


@app.get("/health")
def health():
    return {"status": "ok", "model": state.source, "users": state.ds.n_users,
            "items": state.ds.n_items, "components": list(state.model.components),
            "boot_sec": getattr(state, "boot_sec", None)}


@app.get("/recommend")
def recommend(user_id: int, k: int = Query(10, ge=1, le=100), explain_items: bool = False):
    u = _user(user_id)
    parts = state.model.component_scores(np.array([u]))
    S = state.model.blend(parts, state.online.get(u))
    idx = top_k(S, k)[0]
    items = [_item_json(i, S[0, i]) for i in idx]
    if explain_items:
        for it, i in zip(items, idx):
            it["why"] = explain(state.model, state.ds, u, int(i))["reason"]
    return {"user_id": user_id, "weights": {a: round(b, 3) for a, b in state.online.get(u).items()},
            "items": items}


@app.get("/explain")
def explain_one(user_id: int, item_id: int):
    return explain(state.model, state.ds, _user(user_id), _item(item_id))


@app.get("/similar")
def similar(item_id: int, k: int = Query(10, ge=1, le=100), by: str = "itemknn"):
    i = _item(item_id)
    comp = state.model.components.get(by)
    if by == "itemknn" and comp is not None:
        sims = np.asarray(comp.sim[:, i].todense()).ravel()
    elif by == "content" and comp is not None:
        sims = comp.item_sim[i].copy()
    else:
        raise HTTPException(400, "by must be 'itemknn' or 'content'")
    sims[i] = -np.inf
    idx = top_k(sims[None, :], k)[0]
    return {"item": _item_json(i), "by": by, "similar": [_item_json(j, sims[j]) for j in idx]}


@app.get("/trending")
def trending(k: int = Query(10, ge=1, le=100)):
    comp = state.model.components.get("trending")
    if comp is None:
        raise HTTPException(400, "trending component not loaded")
    idx = top_k(comp.scores_[None, :], k)[0]
    return {"items": [_item_json(i, comp.scores_[i]) for i in idx]}


class Feedback(BaseModel):
    user_id: int
    item_id: int
    clicked: bool = True


@app.post("/feedback")
def feedback(fb: Feedback):
    u, i = _user(fb.user_id), _item(fb.item_id)
    parts = state.model.component_scores(np.array([u]))
    scores = {n: float(p[0, i]) for n, p in parts.items()}
    w = state.online.update(u, scores, fb.clicked)
    return {"user_id": fb.user_id, "weights": {a: round(b, 3) for a, b in w.items()}}
