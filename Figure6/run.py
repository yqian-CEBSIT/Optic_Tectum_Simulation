"""Figure 6A–I. Topology, distance cutoff and recurrent TIN rewiring."""
from pathlib import Path
import argparse
import sys
import random
import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import wilcoxon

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


def low_noise_drives(g):
    # As in Figure 3F/M, shift the 13 s calcium onset to 15 s.
    return {(t,nl):rgc_events(g,noise(t,nl)) for t in TASKS for nl in (.01,.05)}


def low_noise_rows(seed,name,graph,task,nl,events):
    # The shared SNR uses 0–15 s baseline and 15–30 s evoked AUC.
    y,b,r = snr(response(graph,events))
    return [(seed,name,task,nl,pop,CELLS[k-2],y[k],b[k],r[k])
            for k,pop in enumerate(READOUTS)]


def simulate_panels(n, beh_only=False):
    ac, df, low, gi = [], [], [], []
    arches = list(dict.fromkeys([*NETWORKS,*CUTOFFS.values(),'no_TIN']))
    seeds = SEEDS[:n] if beh_only else [*range(1,n+1),*SEEDS[:n]]
    for seed in seeds:
        g = build(seed)
        if not beh_only:
            ev = {t:rgc_events(g,visual(t)) for t in TASKS}
            ev['BMD'] = rgc_events(g,calcium(4,'BD_10'))
        if seed not in SEEDS:
            values = {}
            for name in arches:
                l,s,d,v = performance(graph_for(g,seed,name),ev)
                values[name] = (l,s,(l+s)/2,d,v,d-v)
                if name in NETWORKS:
                    ac.append((seed,name,*values[name]))
            for um,name in CUTOFFS.items():
                df.extend([(seed,um,'TIN',*values[name]),(seed,um,'no_TIN',*values['no_TIN'])])
        else:
            drives = low_noise_drives(g)
            for name in dict.fromkeys([*arches,*REWIRES.values()]):
                a = graph_for(g,seed,name)
                if not beh_only and name in REWIRES.values():
                    rate = next(r for r,k in REWIRES.items() if k==name)
                    l,s,d,v = performance(a,ev)
                    gi.append((seed,rate,l,s,d,v,d-v))
                for (t,nl),u in drives.items():
                    low.extend(low_noise_rows(seed,name,a,t,nl,u))
    raw = pd.DataFrame(low,columns='seed network stimulus level population N stimulus_AUC baseline_AUC SNR'.split())
    if beh_only:
        return {'6BEH_AUC':raw}
    metrics = 'looming smd two_task_mean DL SL span'
    return {'6AC':pd.DataFrame(ac,columns=('seed architecture '+metrics).split()),
            '6DF':pd.DataFrame(df,columns=('seed threshold_um arm '+metrics).split()),
            '6BEH_AUC':raw,
            '6GI':pd.DataFrame(gi,columns='seed rate looming smd DL SL span'.split())}


def summarize(raw):
    # Average the two low-noise SNRs within each seed before combining tasks.
    idx = ['seed','network','stimulus','population']
    means = raw.groupby(idx,as_index=False).SNR.mean()
    target = means.population == means.stimulus.map(dict(zip(TASKS,READOUTS)))
    b = means[target & means.network.isin(NETWORKS)].groupby(idx[:2],as_index=False).SNR.mean()
    b['order'] = b.network.map(NETWORKS.index)
    out = {'6B':b.sort_values(['seed','order']).drop(columns='order')}
    for key,lookup,col in [('6E',CUTOFFS,'cutoff_um'),('6H',REWIRES,'rate')]:
        # 6E shows both outputs. 6H compares each target with its paired 0% network.
        data = means[target] if key == '6H' else means
        x = data[data.network.isin(lookup.values())].copy()
        x[col] = x.pop('network').map({v:k for k,v in lookup.items()})
        out[key] = x.sort_values(['seed','stimulus',col,'population'])[['seed',col,'stimulus','population','SNR']]
    return out


def paired_pvalues(raw, panel_b):
    """Two-sided signed-rank tests, with Holm correction within each panel."""
    def holm(diffs):
        p = pd.Series({k:wilcoxon(d,method='exact').pvalue for k,d in diffs.items()})
        ranked = p.sort_values() * np.arange(len(p),0,-1)
        return ranked.cummax().clip(upper=1).reindex(p.index)

    b = panel_b.pivot(index='seed',columns='network',values='SNR')
    x = raw.pivot_table(index='seed',columns=['stimulus','population','network'],
                        values='SNR',aggfunc='mean')
    db = {net:b.biological-b[net] for net in NETWORKS[1:]}
    de, dh, controls_b, controls_e = {}, {}, {}, {}
    for task,pop,alternate in zip(TASKS,READOUTS,reversed(READOUTS)):
        target = x[task,pop]
        other = x[task,alternate]
        for um,net in CUTOFFS.items():
            de[f'{task} {um} um'] = target[net]-other[net]
            controls_b[f'{task} {um} um'] = target[net]-target.no_TIN
        for rate,net in REWIRES.items():
            if rate == 0:
                continue
            key = f'{task} {rate}%'
            dh[key] = target[net]-target.biological
            if rate in (1,2,5,10):
                controls_b[key] = dh[key]
                controls_e[key] = target[net]-other[net]
    # Keep the original control comparisons in the B/E families (17/14 tests).
    return {'6B':holm(db | controls_b).loc[list(db)],
            '6E':holm(de | controls_e).loc[list(de)], '6H':holm(dh)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n', type=int, nargs='?', default=15, choices=range(1,16))
    parser.add_argument('--beh', action='store_true', help='Run only the low-noise panels B, E and H')
    args = parser.parse_args()
    tables = simulate_panels(args.n, args.beh)
    raw = tables['6BEH_AUC']
    tables.update(summarize(raw))
    save(tables)
    if args.n == len(SEEDS):
        for panel,p in paired_pvalues(raw,tables['6B']).items():
            print(panel,'Holm-adjusted P',p.to_string(),sep='\n')
