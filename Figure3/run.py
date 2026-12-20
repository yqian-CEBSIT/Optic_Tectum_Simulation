"""Figure 3 and S4. Run all panels or specify CJ, DK, EL or FM and a sample count."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import (CELLS, LEVELS, NAMES, TASKS, build, matrix, noise, response,
                   rgc_events, save, snr)

TOP_THREE = [('E_S56_SGC','E_S34_SGC_SAC','E_S12_S56'), ('E_S12','E_S12_S56','E_S56_SGC')]
# Fourth type from the submitted Figure 3E/L, added to the three highest scores per stimulus.
SELECTED = [group + (extra,) for group, extra in zip(TOP_THREE, ('E_S34_S56', 'E_S56'))]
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


def dk_auc(hz):
    # 3D/K only: baseline 0–13 s, signal 13–30 s, no denominator floor.
    dt = 0.0001
    split, end = 130_000, 300_000
    if len(hz) != end:
        raise ValueError("3D/K requires a 30 s trace at 0.1 ms resolution")
    return hz[split:end].sum(0)*dt, hz[:split].sum(0)*dt


def dk(n):
    tables = [matrix(3,k) for k in 'NEI']
    cells = matrix(3,'cells').astype(int).T
    rows = []
    # Historical examples selected by fold change or curve similarity.
    plan = pd.DataFrame(matrix(3,'seeds')).groupby([0,1]).head(n)
    for j,nl,r,*seeds in plan.to_numpy():
        j = int(j)
        u = noise(TASKS[j],nl,historical=True)
        for k,seed in enumerate(seeds):
            g = build(int(seed),tables[k],cells[k],2)
            s,b = dk_auc(response(g,rgc_events(g,u)))
            ratio = s[j]/b[j] if b[j] else np.nan
            if k == 0:
                ref = (int(seed),s[j],b[j],ratio)
            else:
                fold = ratio/ref[-1] if np.isfinite(ref[-1]) and ref[-1] != 0 else np.nan
                rows.append((int(r),TASKS[j],nl,('only_e','only_i')[k-1],int(seed),s[j],b[j],ratio,*ref,fold))
    cols = 'round task nl arm seed signal_AUC baseline_AUC raw_SNR seed_noTIN signal_AUC_noTIN baseline_AUC_noTIN raw_SNR_noTIN fold'
    return {'3DK':pd.DataFrame(rows,columns=cols.split())}


def lesion(g, j, arm):
    if arm == 'intact':
        return g
    dst = g['indices']
    src = np.repeat(np.arange(len(g['V']),dtype=np.int32),np.diff(g['indptr']))
    kind = np.repeat(np.arange(len(CELLS)),CELLS)
    if arm in ('target4','remaining16'):
        group = SELECTED[j] if arm == 'target4' else np.setdiff1d(NAMES[6:26],SELECTED[j])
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
    arms = ['no_TIN',*NAMES[6:-2]] if screen else ['intact','target4','remaining16']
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
    panel = sys.argv[1].upper() if len(sys.argv)>1 else 'ALL'
    n = int(sys.argv[2]) if len(sys.argv)>2 else 15
    jobs = {'CJ':cj, 'DK':dk, 'EL':lambda k: paired(k,True), 'FM':lambda k: paired(k,False)}
    for name in (jobs if panel == 'ALL' else [panel]):
        save(jobs[name](n))
