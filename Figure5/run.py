"""Figure 5D, I–K and S6. Graded drive, selective blockade and stimulus gating."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import (TASKS, NORMAL, auc, blocks, build, calcium, pi, profiles,
                   noise, response, rgc_events, save, snr, visual)

TH = profiles()
DL_WEIGHTS = (1., .75, .50, .25, 0.)


def graded_drive(g, seed):
    # 5D uses the Figure 4 input. Equal drive is the reference for each TPN.
    ev = rgc_events(g, calcium(4, 'BD_10'))
    responses = []
    for a in DL_WEIGHTS:
        th = NORMAL + a*(TH['DL'] - NORMAL) + (1-a)*(TH['SL'] - NORMAL)
        responses.append(auc(response(g, ev, th)))
    ref = responses[DL_WEIGHTS.index(.5)]
    for a, y in zip(DL_WEIGHTS, responses):
        yield seed, a, 1-a, *y, pi(*y), *(y/ref)


def supplemental(g, seed, traces):
    # S6 retains the 16° input and the unmodulated reference.
    ev = rgc_events(g, calcium(5, 'BD_16'))
    modes = {('S6CD', act, 'none'): th for act, th in
             [('DL', TH['DL']), ('Normal', NORMAL), ('SL', TH['SL'])]}
    for act in ('DL','SL'):
        for block, th in blocks(TH[act]):
            modes['S6E',act,block] = th
    cache = {}
    for (panel,mode,block), th in modes.items():
        key = th.tobytes()
        if key not in cache:
            hz = response(g,ev,th)
            cache[key] = auc(hz)
            if seed <= 5 and panel == 'S6CD':
                traces.setdefault(mode,[]).append(hz.reshape(600,1000,2).mean(1))
        y = cache[key]
        yield seed,panel,mode,block,*y,pi(*y)


def jk_seed(seed):
    g = build(seed, decimals=2)
    for j, task in enumerate(TASKS):
        for level in (0, .01, .05, .1):
            ev = rgc_events(g, noise(task, level))
            for on in (False, True):
                th = TH[('DL','SL')[j]] if on else NORMAL
                s, b, r = snr(response(g, ev, th, gated=on))
                condition = 'stimulus_only' if on else 'control'
                yield seed, task, level, condition, s[j], b[j], r[j]


def jk_table(gated):
    df = pd.DataFrame(gated, columns='seed task noise condition stimulus_auc baseline_auc snr'.split())
    # Curves use the Figure 3C/J reference. SNR gain pairs each seed and noise level.
    off = df[df.condition == 'control']
    clean = off[off.noise == 0].groupby('task').stimulus_auc.mean()
    df['normalized_response'] = df.stimulus_auc / df.task.map(clean)
    matched = off.set_index(['seed', 'task', 'noise']).snr
    df['snr_gain'] = df.snr / matched.loc[pd.MultiIndex.from_frame(df[['seed','task','noise']])].to_numpy()
    return df


def run(n=15):
    graded, rows, acc, gated, traces = [], [], [], [], {}
    for seed in range(1,n+1):
        g = build(seed)
        if seed <= 10:
            graded.extend(graded_drive(g, seed))
            rows.extend(supplemental(g, seed, traces))
        for j, task in enumerate(TASKS):
            ev = rgc_events(g,visual(task))
            for act in ('control',('DL','SL')[j]):
                y = auc(response(g,ev,TH[act]))
                acc.append((seed,task,act,*y,y[j]/y.sum()))
        if seed <= 5:
            gated.extend(jk_seed(seed))
    table = pd.DataFrame(rows,columns='seed panel mode block E_AUC O_AUC PI'.split())
    ref = table[table['mode']=='Normal'].set_index('seed')
    for ch in 'EO':
        table[ch+'_fold'] = table[ch+'_AUC']/table.seed.map(ref[ch+'_AUC'])
    curves = [(k,(i+.5)/10-30,*v) for k,y in traces.items() for i,v in enumerate(np.mean(y,axis=0))]
    return {'5D':pd.DataFrame(graded,columns='seed DL_weight SL_weight E_AUC O_AUC PI E_fold O_fold'.split()),
            'S6CDE':table,
            '5I':pd.DataFrame(acc,columns='seed task profile E_auc O_auc accuracy'.split()),
            '5JK':jk_table(gated),
            'S6B':pd.DataFrame(curves,columns='condition time_from_onset_s TPN_E_Hz TPN_O_Hz'.split())}


if __name__ == '__main__':
    save(run(int(sys.argv[1]) if len(sys.argv)>1 else 15))
