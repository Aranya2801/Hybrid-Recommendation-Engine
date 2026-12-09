"""Turn a hybrid score into something a person can read.

The breakdown is exact (it's the weighted, normalised component scores that
were summed). The sentence on top is a template picked from the component
that contributed most, filled with concrete evidence from the user's own
history: the past item most similar to this one, the shared genres, or the
item they watched last.
"""

from __future__ import annotations

import numpy as np

from .data import Dataset
from .hybrid import WeightedHybrid

LABELS = {
    "ease": "users with similar taste",
    "itemknn": "items you liked",
    "als": "your overall taste profile",
    "neumf": "your overall taste profile",
    "content": "genres and themes you like",
    "graph": "connections between your items and genres",
    "sequential": "what you watched most recently",
    "trending": "it is popular right now",
}


def _history(hybrid: WeightedHybrid, user: int) -> np.ndarray:
    X = hybrid.X
    return X.indices[X.indptr[user]:X.indptr[user + 1]]


def _closest_liked(hybrid: WeightedHybrid, user: int, item: int):
    hist = _history(hybrid, user)
    if len(hist) == 0:
        return None, 0.0
    comps = hybrid.components
    if "itemknn" in comps:
        sims = np.asarray(comps["itemknn"].sim[hist, item].todense()).ravel()
    elif "content" in comps:
        sims = comps["content"].item_sim[hist, item]
    else:
        return None, 0.0
    j = int(np.argmax(sims))
    return int(hist[j]), float(sims[j])


def explain(hybrid: WeightedHybrid, ds: Dataset, user: int, item: int) -> dict:
    if item in set(_history(hybrid, user).tolist()):
        return {"item_id": int(ds.item_ids[item]), "title": ds.items.title.iloc[item],
                "already_seen": True, "reason": "Already in this user's history, so it is never recommended."}
    contrib = hybrid.contributions(user, np.array([item])).iloc[0]
    total = float(contrib.sum())
    top = contrib.drop(labels=["popularity_penalty"], errors="ignore").idxmax()
    title = ds.items.title.iloc[item]
    evidence = {}

    liked, sim = _closest_liked(hybrid, user, item)
    if liked is not None and sim > 0:
        evidence["similar_to"] = {"item_id": int(ds.item_ids[liked]), "title": ds.items.title.iloc[liked],
                                  "similarity": round(sim, 3)}
    hist = _history(hybrid, user)
    if len(hist):
        user_genres = {}
        for i in hist:
            for g in ds.items.genres.iloc[i]:
                user_genres[g] = user_genres.get(g, 0) + 1
        shared = [g for g in ds.items.genres.iloc[item] if g in user_genres]
        shared.sort(key=lambda g: -user_genres[g])
        if shared:
            evidence["shared_genres"] = shared[:3]
    seq = hybrid.components.get("sequential")
    if seq is not None and user in seq.last:
        recent = seq.last[user]
        evidence["recent"] = [ds.items.title.iloc[i] for i in recent[:3]]
        # which recent item leads to this one most strongly
        trans = np.asarray(seq.T[recent, item].todense()).ravel()
        if trans.max() > 0:
            evidence["leads_here_from"] = ds.items.title.iloc[recent[int(np.argmax(trans))]]

    if top in ("itemknn", "ease") and "similar_to" in evidence:
        reason = f"Because you liked {evidence['similar_to']['title']}."
    elif top == "content" and "shared_genres" in evidence:
        reason = f"Matches genres you watch a lot: {', '.join(evidence['shared_genres'])}."
    elif top == "sequential" and "leads_here_from" in evidence:
        reason = f"People who watched {evidence['leads_here_from']} often watch this next."
    elif top == "trending":
        reason = "Popular with other users right now."
    else:
        reason = f"Recommended mainly because of {LABELS.get(top, top)}."

    pos = contrib[contrib > 0]
    share = {k: round(float(v), 3) for k, v in (pos / pos.sum()).items()} if pos.sum() > 0 else {}
    return {
        "item_id": int(ds.item_ids[item]),
        "title": title,
        "score": round(total, 4),
        "reason": reason,
        "main_signal": top,
        "contributions": {k: round(float(v), 4) for k, v in contrib.items()},
        "share_of_positive_score": share,
        "evidence": evidence,
    }
