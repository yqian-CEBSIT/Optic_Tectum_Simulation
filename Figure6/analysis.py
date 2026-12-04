"""Absolute AUC-SNR, paired readout contrasts and 5-HT target shuffles in Figure 6."""
from pathlib import Path
import numpy as np
import pandas as pd
from paired_statistics import effect, holm

DATA = Path(__file__).resolve().parent / 'data'
TASKS = ('looming', 'smd')
NETWORKS = ['biological', 'ER_cell', 'BA_cell', 'matrix_shuffled']
READOUTS = ['TPN-E', 'TPN-O']
CUTOFFS = {1: 'threshold_1um', 2: 'biological', 4: 'threshold_4um'}
REWIRES = {0: 'biological', **{r: f'rewire_{r}pct' for r in (1, 2, 5, 10)}}
LEVELS = [.01, .05, .1, .2, .5]


def seed_snrs(architectures, levels, target_only=False):
    raw = pd.read_csv(DATA / 'TPN_AUC_by_noise.csv', float_precision='round_trip')
    raw = raw[raw.architecture.isin(architectures) & raw.nl.isin(levels)].copy()
    if target_only:
        raw = raw[raw.readout == raw.task.map(dict(zip(TASKS, READOUTS)))]
    keys = ['seed', 'architecture', 'task', 'readout']
    raw['ratio'] = raw.signal_AUC / raw.baseline_AUC.where(raw.baseline_AUC > 0)
    wide = raw.pivot(index=keys, columns='nl', values='ratio').reindex(columns=levels)
    expected = pd.MultiIndex.from_tuples(
        [(s,a,t,p) for s in range(1,16) for a in architectures for t in TASKS
         for p in ([dict(zip(TASKS,READOUTS))[t]] if target_only else READOUTS)], names=keys)
    if not wide.index.sort_values().equals(expected.sort_values()):
        raise ValueError('Incomplete seed, graph, task or population series')
    return wide.mean(axis=1,skipna=False).rename('SNR').reset_index()


def readouts(panel):
    # 2 μm and 0% rewiring share the same graph and enter the E family only once.
    arches = list(dict.fromkeys([*CUTOFFS.values(), *REWIRES.values()])) if panel=='E' else list(REWIRES.values())
    seed = seed_snrs(arches, LEVELS if panel=='E' else [.01,.05])
    tests = []
    for (task,arch),group in seed.groupby(['task','architecture']):
        pair = group.pivot(index='seed',columns='readout',values='SNR')
        first,second = READOUTS if task=='looming' else READOUTS[::-1]
        tests.append(dict(task=task,architecture=arch,condition=first,reference=second,
                          **effect(pair[first]-pair[second])))
    holm(tests)
    return seed, pd.DataFrame(tests).set_index(['task','architecture'])


def network_snr():
    seed = seed_snrs(NETWORKS, LEVELS, target_only=True)
    tasks = seed.pivot(index=['seed','architecture'],columns='task',values='SNR')
    values = tasks.mean(axis=1,skipna=False).unstack('architecture')
    tests = [dict(control=a,**effect(values.biological-values[a])) for a in NETWORKS[1:]]
    archived = pd.read_csv(DATA/'SNR_contrasts_Holm20.csv')
    others = archived.loc[archived.panel!='B',['p']].to_dict('records')
    if len(others)!=14: raise ValueError('Incomplete correction family for panel B')
    holm(tests + others)
    return values, pd.DataFrame(tests).set_index('control').p_holm


def target_gradient_data():
    trial = pd.read_csv(DATA/'target_shuffles.csv')
    trial = trial.set_index(['seed','shuffle','rep'], verify_integrity=True)
    span = (trial.DL-trial.SL).unstack('rep')
    if list(span.columns)!=[1,2,3] or span.isna().any().any():
        raise ValueError('Expected three target shuffles per seed and level')
    values = span.mean(axis=1).unstack('shuffle').rename(columns={50:'shuffle_50',100:'shuffle_100'})
    original = pd.read_csv(DATA/'flexibility_baseline_SL_DL_span.csv')
    values.insert(0,'original',original[original.architecture=='biological'].set_index('seed').span)
    tests=[dict(first=a,second=b,**effect(values[a]-values[b])) for a,b in zip(values.columns,values.columns[1:])]
    holm(tests)
    return values,pd.DataFrame(tests).set_index(['first','second'])
