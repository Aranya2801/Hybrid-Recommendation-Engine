"""NeuMF (He et al., WWW 2017). Optional, needs torch.

Trained with BCE and sampled negatives. On MovieLens this ends up roughly
on par with ALS, which matches what Rendle et al. (RecSys 2020) reported
about NCF vs. well-tuned MF. It stays in mostly for the ablation.
"""

from __future__ import annotations

import numpy as np

from .base import Recommender

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None


if torch is not None:

    class _NeuMF(nn.Module):
        def __init__(self, n_users, n_items, dim, layers):
            super().__init__()
            self.gu = nn.Embedding(n_users, dim)
            self.gi = nn.Embedding(n_items, dim)
            self.mu = nn.Embedding(n_users, layers[0] // 2)
            self.mi = nn.Embedding(n_items, layers[0] // 2)
            mlp = []
            for a, b in zip(layers[:-1], layers[1:]):
                mlp += [nn.Linear(a, b), nn.ReLU()]
            self.mlp = nn.Sequential(*mlp)
            self.out = nn.Linear(dim + layers[-1], 1)
            for e in (self.gu, self.gi, self.mu, self.mi):
                nn.init.normal_(e.weight, std=0.01)

        def forward(self, u, i):
            g = self.gu(u) * self.gi(i)
            m = self.mlp(torch.cat([self.mu(u), self.mi(i)], dim=-1))
            return self.out(torch.cat([g, m], dim=-1)).squeeze(-1)


class NeuMF(Recommender):
    name = "neumf"

    def __init__(self, dim: int = 32, layers=(64, 32, 16), epochs: int = 15, neg: int = 4,
                 lr: float = 2e-3, batch: int = 2048, weight_decay: float = 1e-6, seed: int = 0):
        self.dim = dim
        self.layers = list(layers)
        self.epochs = epochs
        self.neg = neg
        self.lr = lr
        self.batch = batch
        self.weight_decay = weight_decay
        self.seed = seed

    def fit(self, train, ds):
        if torch is None:
            raise ImportError("NeuMF needs torch: pip install torch")
        super().fit(train, ds)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net = _NeuMF(ds.n_users, ds.n_items, self.dim, self.layers)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        lossf = nn.BCEWithLogitsLoss()
        pu, pi = train.user.values, train.item.values
        seen = self.X.tolil().rows
        for _ in range(self.epochs):
            nu = np.repeat(pu, self.neg)
            ni = rng.integers(0, ds.n_items, len(nu))
            # resample the (rare) negatives that hit a positive, once is enough
            bad = np.array([ni[k] in seen[nu[k]] for k in range(len(nu))])
            ni[bad] = rng.integers(0, ds.n_items, bad.sum())
            U = np.concatenate([pu, nu])
            It = np.concatenate([pi, ni])
            Y = np.concatenate([np.ones(len(pu)), np.zeros(len(nu))]).astype(np.float32)
            perm = rng.permutation(len(U))
            U, It, Y = (torch.from_numpy(a[perm]) for a in (U.astype(np.int64), It.astype(np.int64), Y))
            self.net.train()
            for s in range(0, len(U), self.batch):
                opt.zero_grad()
                loss = lossf(self.net(U[s:s + self.batch], It[s:s + self.batch]), Y[s:s + self.batch])
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def score(self, users):
        items = torch.arange(self.n_items)
        out = np.empty((len(users), self.n_items), dtype=np.float32)
        with torch.no_grad():
            for r, u in enumerate(users):
                uu = torch.full((self.n_items,), int(u), dtype=torch.long)
                out[r] = self.net(uu, items).numpy()
        return out
