"""Replay a Figure 6 graph and stimulus with the original Figure 2 dynamics."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from analysis import TASKS, NETWORKS, REWIRES, CUTOFFS
from graphs import ROOT, graph_for, shuffle_thresholds
from engine import integrate_threshold

sys.path[:0] = [str(ROOT/'tools'),str(ROOT/'Figure3/revision'),str(ROOT/'Figure4/replay')]
from build_figure2_graph import build, notebook_model
from fixed_graph import rates
from replay import drive as noise_input, LEVELS
from flexibility import drive as bmd_input


def inputs(endpoint, task, level):
    if endpoint=='robustness':
        return noise_input(task, level, historical=True)
    if endpoint=='flexibility':
        return bmd_input(10)
    suffix={'looming':'L','smd':'S'}[task]
    env=notebook_model(ROOT/f'Figure2/Figure2_Simulation_WholeOT_{suffix}.ipynb')
    return np.column_stack([np.asarray(env[f'inp{i}']) for i in range(1,7)])


def thresholds(graph, seed, profile, shuffle, rep):
    if profile=='baseline': return np.full(len(graph['V']),-50.)
    names=pd.read_csv(ROOT/'Figure2/neuron_number.csv').Type
    table=pd.read_csv(ROOT/'Figure4/replay/notebook_thresholds.csv')
    lookup=table.pivot(index='population',columns='profile',values='threshold_mV')
    pair=lookup.loc[names,['SL_5HT_activation','DL_5HT_activation']].to_numpy()
    cell_profiles=np.repeat(pair,np.diff(graph['bounds']),axis=0)
    return shuffle_thresholds(cell_profiles,graph['bounds'],seed,rep,shuffle)[:,int(profile=='DL')]


def evaluate(g, u, seed, arch, endpoint, task=None, nl=None, profile='baseline', shuffle=0, rep=1, events=None):
    threshold=thresholds(g,seed,profile,shuffle,rep)
    # Precomputed RGC events are valid only when the graph has no recurrent inputs to RGCs.
    # Heterogeneous modulation within a cell type needs the per-cell threshold solver.
    by_type = threshold[g['bounds'][:-1]]
    if events is not None and np.array_equal(np.repeat(by_type, np.diff(g['bounds'])), threshold):
        from fixed_graph import simulate
        counts = simulate(g, events, by_type)
    else:
        state = [g[k].copy() for k in ('V','t_last','ge','gi','spike')]
        counts = integrate_threshold(*state,g['indices'],g['indptr'],g['weights'],g['bounds'],u,threshold,0,1)
    r=rates(counts,np.diff(g['bounds'])[-2:])
    row=dict(seed=seed,architecture=arch,endpoint=endpoint,task=task,nl=nl,
             profile=profile,shuffle=shuffle,rep=rep)
    if endpoint=='robustness':
        base=r[:130000].sum(0)*.0001
        signal=r[130000:].sum(0)*.0001
        snr = signal / np.maximum(base, 1.0 / np.diff(g['bounds'])[-2:])
        for j,pop in enumerate(('E','O')):
            row.update({pop+'_signal_AUC':signal[j],pop+'_baseline_AUC':base[j],pop+'_SNR':snr[j]})
    else:
        e,o=r[300000:450000].sum(0)*.0001
        row.update(E_AUC=e,O_AUC=o)
        if endpoint=='accuracy':
            row['accuracy']=(e if task=='looming' else o)/(e+o) if e+o else 0.
        else:
            row['PI']=(e-o)/(e+o) if e+o else 0.
    return row


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seed',type=int,required=True)
    cli.add_argument('--architecture',choices=sorted(set(NETWORKS+list(REWIRES.values())+list(CUTOFFS.values())+['no_TIN'])),required=True)
    cli.add_argument('--endpoint',choices=['accuracy','robustness','flexibility'],required=True)
    cli.add_argument('--task',choices=TASKS)
    cli.add_argument('--nl',choices=LEVELS,type=float)
    cli.add_argument('--profile',choices=['baseline','SL','DL'],default='baseline')
    cli.add_argument('--shuffle',type=int,choices=[0,50,100],default=0)
    cli.add_argument('--rep',type=int,choices=[1,2,3],default=1)
    cli.add_argument('--out',type=Path,default=Path('results/Figure6/trials'))
    a=cli.parse_args()
    if (a.task is None)!=(a.endpoint=='flexibility') or (a.nl is not None)!=(a.endpoint=='robustness'):
        cli.error('Accuracy needs --task; robustness needs --task and --nl; flexibility uses 10° BMD.')
    if a.endpoint!='flexibility' and a.profile!='baseline' or a.shuffle and (a.profile=='baseline' or a.architecture!='biological'):
        cli.error('Target shuffles use biological connectivity and an active SL or DL profile.')
    g=graph_for(build(a.seed),a.seed,a.architecture)
    u=inputs(a.endpoint,a.task,a.nl)
    row=evaluate(g,u,a.seed,a.architecture,a.endpoint,a.task,a.nl,a.profile,a.shuffle,a.rep)
    a.out.mkdir(parents=True,exist_ok=True)
    name=f'{a.seed}_{a.architecture}_{a.endpoint}_{a.task or "BMD"}_{a.nl or 0}_{a.profile}_{a.shuffle}_{a.rep}'
    pd.DataFrame([row]).to_csv(a.out/(name+'.csv'),index=False)
    print(row)

if __name__=='__main__':
    main()
