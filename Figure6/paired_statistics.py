"""Model-free exact signed-rank/bootstrap rules retained from the frozen validation analysis."""
import numpy as np
from scipy.stats import rankdata

def effect(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    v[abs(v) < 1e-12] = 0.0
    if not len(v):
        return dict(n=0, mean=None, CI_low=None, CI_high=None, p=None, positive_n=0)
    nz = v[v != 0]
    p = 1.0
    if len(nz):
        ranks = (2 * rankdata(abs(nz))).astype(np.int64)
        codes = np.arange(2 ** len(nz), dtype=np.uint32)
        signs = (codes[:, None] >> np.arange(len(nz), dtype=np.uint32) & 1).astype(np.int8) * 2 - 1
        distribution = signs @ ranks
        observed = abs(np.sign(nz).astype(np.int64) @ ranks)
        p = float(np.mean(abs(distribution) >= observed))
    rng = np.random.default_rng(20261130)
    boots = v[rng.integers(len(v), size=(10000, len(v)))].mean(1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return dict(n=len(v), mean=float(v.mean()), CI_low=float(lo), CI_high=float(hi), p=p, positive_n=int((v > 0).sum()))

def holm(rows):
    ordered = sorted((i for i, r in enumerate(rows) if r['p'] is not None), key=lambda i: rows[i]['p'])
    running = 0.0
    for rank, i in enumerate(ordered):
        running = max(running, min(1.0, rows[i]['p'] * (len(ordered) - rank)))
        rows[i]['p_holm'] = running
    for r in rows:
        r.setdefault('p_holm', None)
