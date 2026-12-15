"""Figure 6A–I. Topology, distance cutoff and recurrent TIN rewiring."""
from pathlib import Path
import sys
import random
import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import (PROB, CELLS, TASKS, auc, build, calcium, matrix, noise, pi, profiles,
                   response, rgc_events, save, snr, targets, visual)

NETWORKS = ['biological','ER_cell','BA_cell','matrix_shuffled']
CUTOFFS = {1:'threshold_1um', 2:'biological', 4:'threshold_4um'}
REWIRES = {0:'biological', **{r:f'rewire_{r}pct' for r in (1,2,5,10,50)}}
READOUTS = ['TPN-E','TPN-O']
PLAN = pd.DataFrame(matrix(6,'rewiring'),columns=['seed','swap_seed','rate','changed','mixed'])
SEEDS = list(map(int,PLAN.seed.unique()))
PLAN = PLAN.set_index(['seed','rate'])
# Scope chosen after comparing rewiring designs. Preserve signed source weights and both degrees.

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
    row = PLAN.loc[seed, rate]
    lo, hi = graph["bounds"][[6, -3]]
    target = graph["indices"]
    source = np.repeat(np.arange(len(graph["V"]), dtype=np.int32), np.diff(graph["indptr"]))
    inside = (source >= lo) & (source < hi) & (target >= lo) & (target < hi)
    pool = np.flatnonzero(inside).astype(np.int32)
    pairs = round(len(pool) * rate / 200)
    if 2 * pairs != row.changed or len(pool) != 578367:
        raise ValueError("Unexpected recurrent edge count")
    occupied = np.zeros((hi, len(graph["V"])), dtype=np.uint8)
    occupied[source, target] = 1
    stream = np.random.SeedSequence([int(row.swap_seed), rate, 2]).generate_state(1)[0]
    updated, mixed = _switch(source, target, occupied, pool, graph["weights"] < 0,
                             pairs, int(stream))
    changed = target != updated
    if (changed.sum() != 2 * pairs or changed[~inside].any()
            or (source[changed] == updated[changed]).any()
            or mixed != row.mixed
            or not np.array_equal(np.bincount(updated), np.bincount(target))):
        raise ValueError("Rewiring checks failed")
    return dict(graph, indices=updated)


def recurrent(g):
    src = np.repeat(np.arange(len(g['V']), dtype=np.int32), np.diff(g['indptr']))
    lo, hi = map(int, (g['bounds'][6], g['bounds'][-3]))
    mask = (src >= lo) & (src < hi) & (g['indices'] >= lo) & (g['indices'] < hi)
    return (src, mask, src[mask] - lo, g['indices'][mask] - lo, lo, hi)

def rng_for(seed, tag):
    return np.random.default_rng(np.random.SeedSequence([20261201, seed, tag, 48819]))

def uniform_undirected(n, m, rng):
    """Uniform simple G(n,m), sampled without replacement, no loops."""
    assert 0 <= m <= n * (n - 1) // 2
    keys = np.empty(0, np.int64)
    while len(keys) < m:
        take = int((m - len(keys)) * 1.15) + 64
        a = rng.integers(n, size=take)
        b = rng.integers(n, size=take)
        keep = a != b
        keys = np.union1d(keys, np.minimum(a[keep], b[keep]) * n + np.maximum(a[keep], b[keep]))
    keys = rng.choice(keys, m, replace=False)
    return (keys // n, keys % n)

def ba_undirected(n, m, seed, rng):
    """Standard preferential attachment, initial(m+1)-node star, no repairs."""
    assert 1 <= m < n
    prng = random.Random(int(seed))
    s = [0] * m
    t = list(range(1, m + 1))
    repeated = s + t
    for new in range(m + 1, n):
        targets = set()
        while len(targets) < m:
            targets.add(repeated[prng.randrange(len(repeated))])
        targets = sorted(targets)
        s.extend([new] * m)
        t.extend(targets)
        repeated.extend(targets)
        repeated.extend([new] * m)
    assert len(s) == m * (n - m)
    perm = rng.permutation(n)
    a = perm[np.asarray(s)]
    b = perm[np.asarray(t)]
    return (np.minimum(a, b), np.maximum(a, b))

def closest_ba_m(n, target_directed_edges):
    return min(range(1, n // 2 + 1), key=lambda m: (abs(2 * m * (n - m) - target_directed_edges), m))

def sample_type_edges(g, prob, seed):
    b = g['bounds']
    lo = int(b[6])
    n = int(b[-3] - lo)
    parts = []
    for i in range(6, 50):
        for j in range(6, 50):
            p = float(prob[i, j])
            npre = int(b[i + 1] - b[i])
            npost = int(b[j + 1] - b[j])
            k = int(npost * p)
            if k == 0:
                continue
            connseed = int(np.random.SeedSequence([20261201, seed, i, j, 413]).generate_state(1)[0] % (2 ** 31 - 1))
            native_seed = int(np.random.RandomState(connseed).randint(0, int(100000000.0)))
            t = targets(npre, npost, k, native_seed) + int(b[j] - lo)
            s = np.repeat(np.arange(int(b[i] - lo), int(b[i + 1] - lo), dtype=np.int64), k)
            parts.append(s * n + t)
    return np.concatenate(parts) if parts else np.empty(0, np.int64)

def rebuild(g, keys):
    src, mask, os, ot, lo, hi = recurrent(g)
    n = hi - lo
    keys = np.sort(keys)
    assert len(np.unique(keys)) == len(keys)
    s = keys // n
    t = keys % n
    ext = g['indices'][~mask]
    es = src[~mask]
    ep = np.r_[0, np.cumsum(np.bincount(es, minlength=len(g['V'])))]
    rp = np.r_[0, np.cumsum(np.bincount(s, minlength=n))]
    rows = []
    lens = []
    for cell in range(len(g['V'])):
        old = ext[ep[cell]:ep[cell + 1]]
        if lo <= cell < hi:
            row = np.r_[old[old < lo], t[rp[cell - lo]:rp[cell - lo + 1]] + lo, old[old >= hi]].astype(np.int32)
        else:
            row = old
        rows.append(row)
        lens.append(len(row))
    new = dict(g)
    new['indices'] = np.concatenate(rows)
    new['indptr'] = np.r_[0, np.cumsum(lens)].astype(g['indptr'].dtype)
    ns, nm, ss, tt, _, _ = recurrent(new)
    assert np.array_equal(ns[~nm], src[~mask]) and np.array_equal(new['indices'][~nm], g['indices'][~mask])
    for k in set(g) - {'indices', 'indptr'}:
        assert np.array_equal(new[k], g[k]), k
    return new

def graph_for(intact, seed, architecture):
    """Modify only the recurrent block, or remove all incident TIN edges for no_TIN."""
    if architecture == 'biological':
        return intact
    if architecture.startswith('rewire_'):
        return rewire(intact, seed, int(architecture.split('_')[1].removesuffix('pct')))
    _, _, source, target, lo, hi = recurrent(intact)
    n = hi - lo
    if architecture in ('ER_cell', 'BA_cell'):
        rng = rng_for(seed, 21 if architecture == 'ER_cell' else 22)
        if architecture == 'ER_cell':
            a, b = uniform_undirected(n, round(len(source) / 2), rng)
        else:
            a, b = ba_undirected(n, closest_ba_m(n, len(source)), 20261201 + seed * 7919 + 22, rng)
        keys = np.r_[a * n + b, b * n + a]
    elif architecture == 'no_TIN':
        src = np.repeat(np.arange(len(intact['V'])), np.diff(intact['indptr']))
        dst = intact['indices']
        keep = ~((src >= lo) & (src < hi) | (dst >= lo) & (dst < hi))
        prefix = np.r_[0, np.cumsum(keep, dtype=np.int64)]
        return dict(intact, indices=dst[keep], indptr=prefix[intact['indptr']])
    else:
        p = PROB.copy()
        tin = p[6:-2, 6:-2]
        if architecture == 'matrix_shuffled':
            tin[:] = rng_for(seed, 13).permutation(tin.ravel()).reshape(tin.shape)
        elif architecture in ('threshold_1um', 'threshold_4um'):
            # The 4 µm input includes 12 rule-based revisions (Source_data, 6_cutoff_edits).
            tin[:] = matrix(6, architecture.replace('threshold', 'cutoff'))
        else:
            raise ValueError(architecture)
        keys = sample_type_edges(intact, p.round(3), seed)
    return rebuild(intact, keys)

TH = profiles()


def performance(g, ev):
    e, o = [auc(response(g,ev[t])) for t in TASKS]
    dl, sl = (auc(response(g,ev['BMD'],TH[k])) for k in ('DL','SL'))
    return e[0]/sum(e), o[1]/sum(o), pi(*dl), pi(*sl)


def simulate_panels(n):
    ac, df, low, gi = [], [], [], []
    arches = list(dict.fromkeys([*NETWORKS,*CUTOFFS.values(),'no_TIN']))
    for seed in [*range(1,n+1),*SEEDS[:n]]:
        g = build(seed)
        ev = {t:rgc_events(g,visual(t)) for t in TASKS}
        ev['BMD'] = rgc_events(g,calcium(4,'BD_10'))
        if seed <= 15:
            values = {}
            for name in arches:
                l,s,d,v = performance(graph_for(g,seed,name),ev)
                values[name] = (l,s,(l+s)/2,d,v,d-v)
                if name in NETWORKS:
                    ac.append((seed,name,*values[name]))
            for um,name in CUTOFFS.items():
                df.extend([(seed,um,'TIN',*values[name]),(seed,um,'no_TIN',*values['no_TIN'])])
        else:
            drives = {(t,nl):rgc_events(g,noise(t,nl,True)) for t in TASKS for nl in (.01,.05)}
            for name in dict.fromkeys([*arches,*REWIRES.values()]):
                a = graph_for(g,seed,name)
                if name in REWIRES.values():
                    rate = next(r for r,k in REWIRES.items() if k==name)
                    l,s,d,v = performance(a,ev)
                    gi.append((seed,rate,l,s,d,v,d-v))
                for (t,nl),u in drives.items():
                    y,b,r = snr(response(a,u),130000)
                    for k,pop in enumerate(READOUTS):
                        low.append((seed,name,t,nl,pop,CELLS[k-2],y[k],b[k],r[k]))
    metrics = 'looming smd two_task_mean DL SL span'
    return {'6AC':pd.DataFrame(ac,columns=('seed architecture '+metrics).split()),
            '6DF':pd.DataFrame(df,columns=('seed threshold_um arm '+metrics).split()),
            '6BEH_AUC':pd.DataFrame(low,columns='seed network stimulus level population N stimulus_AUC baseline_AUC SNR'.split()),
            '6GI':pd.DataFrame(gi,columns='seed rate looming smd DL SL span'.split())}


def summarize(raw):
    # Average the two low-noise SNRs within each seed before combining tasks.
    idx = ['seed','network','stimulus','population']
    means = raw.groupby(idx,as_index=False).SNR.mean()
    target = means.population == means.stimulus.map(dict(zip(TASKS,READOUTS)))
    b = means[target & means.network.isin(NETWORKS)].groupby(idx[:2],as_index=False).SNR.mean()
    out = {'6B':b}
    for key,lookup,col in [('6E',CUTOFFS,'cutoff_um'),('6H',REWIRES,'rate')]:
        x = means[means.network.isin(lookup.values())].copy()
        x[col] = x.pop('network').map({v:k for k,v in lookup.items()})
        out[key] = x[['seed',col,'stimulus','population','SNR']]
    return out


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv)>1 else 15
    if not 1 <= n <= 15:
        raise ValueError('Expected 1–15 paired networks')
    tables = simulate_panels(n)
    save({**tables,**summarize(tables['6BEH_AUC'])})
