"""Rewire only directed TIN-to-TIN edges. All endpoints use the same graph per seed and rate."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

# This series uses the recurrent scope selected after comparing rewiring scopes.
RATES = (0, 1, 2, 5, 10, 50)
TABLE = Path(__file__).resolve().parent / "data" / "recurrent_graphs.csv"
PLAN = pd.read_csv(TABLE).set_index(["seed", "rate"], verify_integrity=True)
SEEDS = tuple(PLAN.index.get_level_values("seed").unique().tolist())


@njit(cache=True, nogil=True)
def _switch(source, target, occupied, pool, negative, pairs, rng_seed):
    """Exchange two targets per accepted draw, without replacing either edge twice."""
    np.random.seed(rng_seed)
    updated = target.copy()
    remaining = len(pool)
    mixed = 0
    for _ in range(pairs):
        for attempt in range(80):
            a = np.random.randint(remaining)
            b = np.random.randint(remaining)
            if a == b:
                continue
            if a > b:
                a, b = b, a
            i, j = pool[a], pool[b]
            x, y = source[i], source[j]
            u, v = target[i], target[j]
            if x == y or u == v or x == v or y == u or occupied[x, v] or occupied[y, u]:
                continue
            updated[i], updated[j] = v, u
            # Keep every original edge reserved, including edges already replaced.
            occupied[x, v] = occupied[y, u] = 2
            mixed += negative[x] != negative[y]
            pool[b] = pool[remaining - 1]
            pool[a] = pool[remaining - 2]
            remaining -= 2
            break
        else:
            raise RuntimeError("No valid pair in the fixed draw sequence")
    return updated, mixed


def rewire(graph, seed, rate):
    """Use the recorded swap seed and verify the exact ordered target array."""
    if (seed, rate) not in PLAN.index:
        raise ValueError("Choose a seed and level from data/recurrent_graphs.csv")
    row = PLAN.loc[seed, rate]
    lo, hi = graph["bounds"][[6, -3]]
    target = graph["indices"]
    source = np.repeat(np.arange(len(graph["V"]), dtype=np.int32), np.diff(graph["indptr"]))
    inside = (source >= lo) & (source < hi) & (target >= lo) & (target < hi)
    pool = np.flatnonzero(inside).astype(np.int32)
    pairs = round(len(pool) * rate / 200)
    if 2 * pairs != row.TIN_TIN_changed or len(pool) != 578367:
        raise ValueError("Unexpected recurrent edge count")
    occupied = np.zeros((hi, len(graph["V"])), dtype=np.uint8)
    occupied[source, target] = 1
    # Stream 2 indexes the recurrent pathway in the original four-pathway model.
    stream = np.random.SeedSequence([int(row.swap_seed), rate, 2]).generate_state(1)[0]
    updated, mixed = _switch(source, target, occupied, pool, graph["weights"] < 0,
                             pairs, int(stream))
    changed = target != updated
    if (changed.sum() != 2 * pairs or changed[~inside].any()
            or (source[changed] == updated[changed]).any()
            or mixed != row.TIN_TIN_cross_sign_pairs
            or not np.array_equal(np.bincount(updated), np.bincount(target))):
        raise ValueError("Rewiring checks failed")
    if hashlib.sha256(updated.tobytes()).hexdigest() != row.graph:
        raise ValueError(f"Adjacency differs for seed {seed} at {rate}%")
    # Each source retains its own signed weight, out-degree and dynamical state.
    return dict(graph, indices=updated)


if __name__ == "__main__":
    import warnings
    from simulate import build
    warnings.filterwarnings("ignore", message="All named models and their ids are cleared.")
    for s in SEEDS:
        g = build(s)
        for level in RATES:
            rewire(g, s, level)
        print("Verified all six graphs for", s, flush=True)
