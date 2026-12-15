"""Figure 5D, I–K and S6. Graded drive, selective blockade and stimulus gating."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import (TASKS, NORMAL, auc, blocks, build, calcium, pi, profiles,
                   noise, response, rgc_events, save, snr, visual)

TH = profiles()
DRIVES = [(1,0), (.75,.25), (0,0), (.25,.75), (0,1)]


def bmd(g, seed, traces):
    # 16° input fitted to S6D/E: SO/S12 ×1.33, S34/S56 ×0.75 at 30–45 s plus small trace edits.
    ev = rgc_events(g,calcium(5,'BD_16'))
    modes = {('5D',str(i),'none'):NORMAL+a*(TH['DL']-NORMAL)+b*(TH['SL']-NORMAL)
             for i,(a,b) in enumerate(DRIVES)}
    for act in ('DL','SL'):
        for block, th in blocks(TH[act]):
            modes['S6E',act,block] = th
    cache = {}
    for (panel,mode,block), th in modes.items():
        key = th.tobytes()
        if key not in cache:
            hz = response(g,ev,th)
            cache[key] = auc(hz)
            if seed <= 5 and mode in ('0','2','4'):
                name = {'0':'DL','2':'Normal','4':'SL'}[mode]
                traces.setdefault(name,[]).append(hz.reshape(600,1000,2).mean(1))
        y = cache[key]
        yield seed,panel,mode,block,*y,pi(*y)


def run(n=15):
    rows, acc, gated, traces = [], [], [], {}
    for seed in range(1,n+1):
        g = build(seed)
        if seed <= 10:
            rows.extend(bmd(g,seed,traces))
        for j, task in enumerate(TASKS):
            ev = rgc_events(g,visual(task))
            for act in ('control',('DL','SL')[j]):
                y = auc(response(g,ev,TH[act]))
                acc.append((seed,task,act,*y,y[j]/y.sum()))
        if seed > 5:
            continue
        g = build(seed,decimals=2)
        for j, task in enumerate(TASKS):
            for level in (0,.01,.05,.1):
                ev = rgc_events(g,noise(task,level))
                for on in (False,True):
                    hz = response(g,ev,TH[('DL','SL')[j]] if on else NORMAL,gated=on)
                    s,b,r = snr(hz)
                    if level == 0 and not on:
                        clean = r[j]
                    condition = 'stimulus_only' if on else 'control'
                    gated.append((seed,task,level,condition,s[j],b[j],r[j],r[j]/clean))
    table = pd.DataFrame(rows,columns='seed panel mode block E_AUC O_AUC PI'.split())
    ref = table[table['mode']=='2'].set_index('seed')
    for ch in 'EO':
        table[ch+'_fold'] = table[ch+'_AUC']/table.seed.map(ref[ch+'_AUC'])
    curves = [(k,(i+.5)/10-30,*v) for k,y in traces.items() for i,v in enumerate(np.mean(y,axis=0))]
    return {'5D_S6CDE':table,
            '5I':pd.DataFrame(acc,columns='seed task profile E_auc O_auc accuracy'.split()),
            '5JK':pd.DataFrame(gated,columns='seed task noise condition stimulus_auc baseline_auc snr snr_vs_clean_control'.split()),
            'S6B':pd.DataFrame(curves,columns='condition time_from_onset_s TPN_E_Hz TPN_O_Hz'.split())}


if __name__ == '__main__':
    save(run(int(sys.argv[1]) if len(sys.argv)>1 else 15))
