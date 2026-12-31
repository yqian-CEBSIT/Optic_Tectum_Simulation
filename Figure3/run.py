"""Run Figure 3 and S4 panels together or specify CJ, DK, EL or FM."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import (CELLS, LEVELS, NAMES, TASKS, build, matrix, noise, response,
                   rgc_events, save, snr)

# Top three by mean robustness score in 3EL_S4, in looming and SMD order.
SELECTED = [('E_S56_SGC','E_S34_SGC_SAC','E_S12_S56'), ('E_S12','E_S12_S56','E_S56_SGC')]
LOW = (.01,.05)


def cj(n):
    rows = []
    for seed in range(1,min(5,n)+1):
        g = build(seed,decimals=2)
        for task in TASKS:
            for nl in LEVELS:
                s,b,_ = snr(response(g,rgc_events(g,noise(task,nl))))
                for k,pop in enumerate(NAMES[-2:]):
                    rows.append((task,seed,nl,pop,s[k],b[k]))
    x = pd.DataFrame(rows,columns='task seed nl TPN stimulus_AUC_per_cell baseline_AUC_per_cell'.split())
    target = x.TPN == x.task.map(dict(zip(TASKS,NAMES[-2:])))
    clean = x[target & (x.nl==0)].groupby('task').stimulus_AUC_per_cell.mean()
    x['clean_target_AUC'] = x.task.map(clean)
    x['normalized_response'] = x.stimulus_AUC_per_cell/x.clean_target_AUC
    return {'3CJ':x}


def dk_response(g, drive, j):
    # Use the same 15 s baseline, 15 s signal and population AUC floor as C/J.
    signal, baseline, ratio = snr(response(g, rgc_events(g, drive)))
    return signal[j], baseline[j], ratio[j]


def dk(n, workers=1):
    # Columns: task, noise level, round ID, no-TIN seed, e-only seed, i-only seed.
    seeds = pd.DataFrame(matrix(3, 'seeds'))
    groups = seeds.groupby([0, 1])
    expected = pd.MultiIndex.from_product([range(len(TASKS)), LEVELS])
    if (seeds.shape != (15 * len(expected), 6) or seeds.isna().any().any()
            or seeds.duplicated([0, 1, 2]).any()
            or not groups.size().reindex(expected).eq(15).all()):
        raise ValueError('Expected 15 distinct D/K rounds per task and noise level')
    tables = [matrix(3, key) for key in 'NEI']
    sizes = matrix(3, 'cells').astype(int).T
    if not np.all(sizes[:, -2:] == CELLS[-2:]):
        raise ValueError('The C/J SNR floor requires matching TPN population sizes')
    rows = []
    pending = deque()

    def collect():
        task, nl, r, triplet, jobs = pending.popleft()
        ref, e, i = (job.result() for job in jobs)
        for arm, seed, result in zip(('only_e', 'only_i'), triplet[1:], (e, i)):
            fold = result[2] / ref[2] if ref[2] > 0 else np.nan
            rows.append((r, task, nl, arm, seed, *result, triplet[0], *ref, fold))
        done = len(rows) // 2
        if done % 15 == 0 or done == 12 * n:
            print(f'D/K: {done}/{12*n} seed triplets', flush=True)

    # Build serially because build() resets global RNGs. Only the simulations
    # run concurrently, with a bounded number of networks in memory.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j, nl, r, *values in groups.head(n).itertuples(index=False, name=None):
            task = TASKS[int(j)]
            drive = noise(task, nl)
            triplet = tuple(map(int, values))
            jobs = []
            for k, seed in enumerate(triplet):
                g = build(seed, tables[k], sizes[k], 2)
                jobs.append(pool.submit(dk_response, g, drive, int(j)))
            pending.append((task, nl, int(r), triplet, jobs))
            if 3 * len(pending) >= workers:
                collect()
        while pending:
            collect()
    cols = ('round task nl arm seed signal_AUC baseline_AUC SNR '
            'seed_noTIN signal_AUC_noTIN baseline_AUC_noTIN SNR_noTIN fold')
    return {'3DK': pd.DataFrame(rows, columns=cols.split())}


def lesion(g, j, arm):
    if arm == 'intact':
        return g
    dst = g['indices']
    src = np.repeat(np.arange(len(g['V']),dtype=np.int32),np.diff(g['indptr']))
    kind = np.repeat(np.arange(len(CELLS)),CELLS)
    if arm in ('target3','remaining17'):
        group = SELECTED[j] if arm == 'target3' else np.setdiff1d(NAMES[6:26],SELECTED[j])
        hit = np.isin(NAMES,group)[kind]
        keep = ~(hit[src] | hit[dst])
    else:
        keep = (kind[src]<6) & (kind[dst]>=50)
        if arm != 'no_TIN':
            k = np.flatnonzero(NAMES==arm)[0]
            keep |= (kind[src]==k) | (kind[dst]==k)
    prefix = np.r_[0,np.cumsum(keep,dtype=np.int64)]
    return dict(g,indices=dst[keep],indptr=prefix[g['indptr']])


def paired(n, screen):
    arms = ['no_TIN',*NAMES[6:-2]] if screen else ['intact','target3','remaining17']
    rows = []
    for i in range(n):
        seed = (1 if screen else 401)+i
        g = build(seed)
        for j,task in enumerate(TASKS):
            for nl in LOW:
                ev = rgc_events(g,noise(task,nl))
                for arm in arms:
                    s,b,r = snr(response(lesion(g,j,arm),ev))
                    if arm == arms[0]:
                        ref = r[j]
                    rows.append((task,seed,arm,nl,s[j]*CELLS[-2:][j],b[j]*CELLS[-2:][j],r[j],r[j]/ref))
    x = pd.DataFrame(rows,columns='task seed arm nl stimulus_AUC baseline_AUC SNR fold'.split())
    if screen:
        z = x[x.arm!='no_TIN'].pivot(index=['task','arm','seed'],columns='nl',values='fold')
        z.columns = ['fold_001','fold_005']
        z['gain_pct'] = 100*(z.mean(axis=1)-1)
        return {'3EL_S4':z.reset_index()}
    return {'3FGMN':x.groupby(['task','seed','arm'],as_index=False)[['stimulus_AUC','baseline_AUC','SNR','fold']].mean()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', nargs='?', type=str.upper, default='ALL',
                        choices=['ALL','CJ','DK','EL','FM'])
    parser.add_argument('n', nargs='?', type=int, default=15,
                        help='Number of rounds (1 to 15 for D/K)')
    parser.add_argument('--workers', type=int, default=1,
                        help='Concurrent D/K trajectories. Graph construction is serial.')
    args = parser.parse_args()
    if args.n < 1 or (args.n > 15 and args.panel in ('DK','ALL')):
        parser.error('Use a positive sample count, at most 15 for D/K')
    if args.workers < 1:
        parser.error('--workers must be positive')
    jobs = {'CJ':cj, 'DK':lambda n: dk(n, args.workers),
            'EL':lambda n: paired(n,True), 'FM':lambda n: paired(n,False)}
    for name in (jobs if args.panel == 'ALL' else [args.panel]):
        save(jobs[name](args.n))
