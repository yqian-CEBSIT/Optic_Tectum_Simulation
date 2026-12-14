"""Figure 6V3 measurements and paired comparisons, calculated from unrounded AUCs."""
from pathlib import Path

import numpy as np
import pandas as pd
from paired_statistics import effect, holm

DATA = Path(__file__).resolve().parent / 'data'
TASKS = ('looming', 'smd')
NETWORKS = ['biological', 'ER_cell', 'BA_cell', 'matrix_shuffled']
READOUTS = ['TPN-E', 'TPN-O']
CUTOFFS = {1: 'threshold_1um', 2: 'biological', 4: 'threshold_4um'}
REWIRES = {0: 'biological', **{r: f'rewire_{r}pct' for r in (1, 2, 5, 10, 50)}}
LEVELS = [.01, .05]
SIZES = {'TPN-E': 2615, 'TPN-O': 727}
PLAN = pd.read_csv(DATA / 'recurrent_graphs.csv').set_index(['seed', 'rate'], verify_integrity=True)
SEEDS = PLAN.index.get_level_values('seed').unique().tolist()
if (len(SEEDS) != 15 or set(SEEDS).intersection(range(1, 16))
        or set(PLAN.index) != {(s, r) for s in SEEDS for r in REWIRES}):
    raise ValueError('Expected 15 distinct recurrent seeds, each with all six levels')
ARCHES = list(dict.fromkeys([*NETWORKS, *CUTOFFS.values(), 'no_TIN', *REWIRES.values()]))


def seed_snrs():
    raw = pd.read_csv(DATA / 'low_noise_auc.csv', float_precision='round_trip')
    cols = ['seed', 'network', 'stimulus', 'population', 'level']
    expected = pd.MultiIndex.from_product([SEEDS, ARCHES, TASKS, READOUTS, LEVELS], names=cols)
    if (not raw.set_index(cols, verify_integrity=True).index.sort_values().equals(expected.sort_values())
            or not raw.N.eq(raw.population.map(SIZES)).all()):
        raise ValueError('Incomplete Figure 6 AUC series or population size mismatch')
    auc = raw[['stimulus_AUC', 'baseline_AUC']].to_numpy()
    if not np.isfinite(auc).all() or (auc < 0).any():
        raise ValueError('Invalid AUC')
    # B/E/H use the 13–30 s AUC and a 0–13 s baseline floored at one spike per population.
    raw['SNR'] = raw.stimulus_AUC / np.maximum(raw.baseline_AUC, 1.0 / raw.N)
    # Average the two ratios within seed, before aggregating tasks or networks.
    wide = raw.pivot(index=cols[:-1], columns='level', values='SNR')
    return wide[LEVELS].mean(axis=1, skipna=False).unstack(cols[1:-1]).loc[SEEDS]


def contrast(panel, key, first, second, display=True):
    return dict(panel=panel, key=key, display=display, **effect(first - second))


def adjusted(rows):
    holm(rows)
    return pd.DataFrame(rows)


def snr_results():
    """Reproduce the B, E and H adjustment families including auxiliary contrasts."""
    wide = seed_snrs()
    def v(arch, task, pop=None):
        return wide[arch, task, pop or READOUTS[TASKS.index(task)]]

    bars, tests = {}, []
    for i, arch in enumerate(NETWORKS):
        key = f'B{i}'
        bars[key] = (v(arch, 'looming') + v(arch, 'smd')) / 2
        if i:
            tests.append(contrast('B', key, bars['B0'], bars[key]))

    # Keep the pre-existing 17-test family. Auxiliary comparisons retain rates 1–10%.
    common = [REWIRES[r] for r in (1, 2, 5, 10)]
    for task in TASKS:
        for a in common:
            tests.append(contrast('B', task+'_'+a, v(a, task), v('biological', task), False))
        for level, a in CUTOFFS.items():
            tests.append(contrast('B', f'{task}_cutoff_{level}', v(a, task), v('no_TIN', task), False))
    blocks = [adjusted(tests)]
    for panel, arches in [('E', [*CUTOFFS.values(), *common]), ('H', list(REWIRES.values()))]:
        tests = []
        for j, task in enumerate(TASKS):
            for i, arch in enumerate(arches):
                shown = panel == 'H' or i < 3
                rates = list(REWIRES)
                key = f'E{j*3+i}' if panel == 'E' else ('HlE' if j == 0 else 'HsO') + str(rates[i])
                if not shown:
                    key = task + '_' + arch
                pair = [v(arch, task, pop) for pop in READOUTS]
                tests.append(contrast(panel, key, pair[j], pair[1-j], shown))
                if shown:
                    for k, y in enumerate(pair):
                        b = f'E{j*6+i*2+k}' if panel == 'E' else ('Hl' if j == 0 else 'Hs') + 'EO'[k] + str(rates[i])
                        bars[b] = y
        blocks.append(adjusted(tests))
    if [len(x) for x in blocks] != [17, 14, 12]:
        raise ValueError('Unexpected comparison family')
    return pd.DataFrame(bars), pd.concat(blocks, ignore_index=True)


def rewiring_results():
    """G uses the target AUC fraction. I uses the difference between the two preference indices."""
    raw = pd.read_csv(DATA / 'rewiring_auc.csv', float_precision='round_trip')
    expected = pd.MultiIndex.from_product([SEEDS, list(REWIRES)], names=['seed', 'rate'])
    raw = raw.set_index(['seed', 'rate'], verify_integrity=True)
    if not raw.index.sort_values().equals(expected.sort_values()):
        raise ValueError('Missing or unexpected seed/rate pair')
    raw = raw.loc[expected]
    def metric(prefix):
        e, o = raw[prefix + '_E'], raw[prefix + '_O']
        if not np.isfinite(e + o).all() or (e + o <= 0).any() or (e < 0).any() or (o < 0).any():
            raise ValueError('Invalid response in ' + prefix)
        numerator = {'Gl': e, 'Gs': o}.get(prefix, e - o)
        return numerator / (e + o)
    bars, tests = {}, []
    for key, values in [('Gl', metric('Gl')), ('Gs', metric('Gs')), ('I', metric('DL') - metric('SL'))]:
        wide = values.unstack('rate').loc[SEEDS]
        for rate in REWIRES:
            name = key + str(rate)
            bars[name] = wide[rate]
            if rate:
                tests.append(contrast(key[0], name, wide[rate], wide[0]))
    return pd.DataFrame(bars), adjusted(tests)


def revised_panels():
    snr, pop = snr_results()
    gi, paired = rewiring_results()
    return snr.join(gi, validate='1:1'), pd.concat([pop, paired], ignore_index=True)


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
