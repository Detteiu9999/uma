"""Coherent generalized Harville probabilities for the first three finishers."""
from itertools import permutations

import numpy as np


class RaceDistribution:
    @classmethod
    def from_orders(cls, orders):
        orders = np.asarray(orders, dtype=float)
        if (orders.ndim != 3 or len(orders) < 3 or orders.shape != (len(orders),)*3
                or not np.isfinite(orders).all() or (orders < 0).any()
                or not np.isclose(orders.sum(), 1., rtol=1e-9, atol=1e-12)):
            raise ValueError('A finite normalized first-three order distribution is required')
        idx = np.arange(len(orders))
        invalid = ((idx[:, None, None] == idx[None, :, None]) | (idx[:, None, None] == idx[None, None, :])
                   | (idx[None, :, None] == idx[None, None, :]))
        if np.any(orders[invalid] != 0):
            raise ValueError('Repeated runners cannot occupy finishing positions')
        result = cls.__new__(cls)
        result.orders = orders/orders.sum()
        result.win = result.orders.sum(axis=(1, 2))
        result._marginals()
        return result

    def _marginals(self):
        self.exactas = self.orders.sum(axis=2)
        self.quinellas = self.exactas+self.exactas.T
        pairs = self.orders.sum(axis=2)+self.orders.sum(axis=1)+self.orders.sum(axis=0)
        self.wides = pairs+pairs.T
        self.top2 = np.clip(self.win+self.exactas.sum(axis=0), 0, 1)
        self.top3 = np.clip(self.top2+self.orders.sum(axis=(0, 1)), 0, 1)

    def __init__(self, win, exponents=(1., 1.), stage_strengths=None):
        win = np.asarray(win, dtype=float)
        exponents = np.asarray(exponents, dtype=float)
        if (win.ndim != 1 or len(win) < 3 or not np.isfinite(win).all()
                or (win <= 0).any() or not np.isclose(win.sum(), 1)
                or exponents.shape != (2,) or not np.isfinite(exponents).all() or (exponents <= 0).any()):
            raise ValueError("Positive normalized strengths and two positive exponents required")
        n = len(win)
        if stage_strengths is not None:
            stage_strengths = np.asarray(stage_strengths, float)
            if stage_strengths.shape != (n, 2) or not np.isfinite(stage_strengths).all() or (stage_strengths <= 0).any():
                raise ValueError('Two positive conditional strengths per horse required')
        self.win = win/win.sum()
        self.orders = np.zeros((n, n, n))
        logp = np.log(self.win)
        for a in range(n):
            remaining = np.array([i for i in range(n) if i != a])
            w = exponents[0]*logp[remaining] if stage_strengths is None else np.log(stage_strengths[remaining, 0])
            w = np.exp(w-w.max())
            for b, conditional in zip(remaining, w/w.sum()):
                last = remaining[remaining != b]
                v = exponents[1]*logp[last] if stage_strengths is None else np.log(stage_strengths[last, 1])
                v = np.exp(v-v.max())
                self.orders[a, b, last] = self.win[a]*conditional*v/v.sum()
        self.exactas = self.orders.sum(axis=2)
        self.quinellas = self.exactas+self.exactas.T
        pairs = self.orders.sum(axis=2)+self.orders.sum(axis=1)+self.orders.sum(axis=0)
        self.wides = pairs+pairs.T
        self.top2 = np.clip(self.win+self.exactas.sum(axis=0), 0, 1)
        self.top3 = np.clip(self.top2+self.orders.sum(axis=(0, 1)), 0, 1)

    def exacta(self, a, b):
        return float(self.exactas[a, b])

    def quinella(self, a, b):
        return float(self.quinellas[a, b])

    def wide(self, a, b):
        return float(self.wides[a, b])

    def trio(self, a, b, c):
        return float(sum(self.orders[o] for o in permutations((a, b, c))))

    def trifecta(self, a, b, c):
        return float(self.orders[a, b, c])

    def wakuren(self, frames, w1, w2):
        return float(sum(self.exactas[a, b] for a in range(len(frames)) for b in range(len(frames))
                         if a != b and ((frames[a] == w1 and frames[b] == w2)
                                        or (frames[a] == w2 and frames[b] == w1))))
