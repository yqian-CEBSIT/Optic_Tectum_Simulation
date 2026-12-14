"""Validate seed runs. With all 30 networks present, rebuild the plotting tables."""
import argparse
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd

from analysis import CUTOFFS, DATA, REWIRES, SEEDS

ORIGINAL = list(range(1, 16))
ALL = ORIGINAL + SEEDS


def rebuild(trials, output, seeds):
    if output.resolve() == DATA.resolve():
        raise ValueError('Choose a separate output folder')
    frames = []
    for seed in seeds:
        trial = pd.read_csv(trials / f'seed_{seed}.csv', float_precision='round_trip')
        if not trial.seed.eq(seed).all() or len(trial) != (72 if seed in SEEDS else 44):
            raise ValueError(f'Incomplete trial series for seed {seed}')
        frames.append(trial)
    runs = pd.concat(frames, ignore_index=True)
    acc = runs.query("endpoint=='accuracy'").set_index(['seed','architecture','task'], verify_integrity=True)
    snr = runs.query("endpoint=='robustness'").set_index(['seed','architecture','task','nl'], verify_integrity=True)
    flex = runs.query("endpoint=='flexibility'").set_index(
        ['seed','architecture','profile','shuffle','rep'], verify_integrity=True)
    tables = {}
    for name in ['low_noise_auc', 'rewiring_auc', 'accuracy_each_seed_two_tasks_and_equal_mean',
                 'flexibility_baseline_SL_DL_span', 'cutoff_accuracy_flexibility_per_seed', 'target_shuffles']:
        reference = pd.read_csv(DATA / (name + '.csv'), float_precision='round_trip')
        fresh = reference.copy()
        for row in reference.itertuples():
            if row.seed not in seeds:
                continue
            s = row.seed
            a = getattr(row,'architecture','biological')
            if name == 'cutoff_accuracy_flexibility_per_seed':
                a = CUTOFFS[row.threshold_um] if row.arm == 'TIN' else 'no_TIN'
            if a in ('ER_type','BA_type'):
                # Historical ancillary graphs only, outside panels A-I.
                continue
            new = {}
            if name == 'low_noise_auc':
                result = snr.loc[s, row.network, row.stimulus, row.level]
                pop = row.population[-1]
                new = {'stimulus_AUC': result[pop + '_signal_AUC'],
                       'baseline_AUC': result[pop + '_baseline_AUC']}
                np.testing.assert_allclose(result[pop + '_SNR'],
                    new['stimulus_AUC'] / max(new['baseline_AUC'], 1/row.N))
            elif name == 'rewiring_auc':
                a = REWIRES[row.rate]
                for key, task in [('Gl','looming'), ('Gs','smd'), ('DL',None), ('SL',None)]:
                    result = acc.loc[s,a,task] if task else flex.loc[s,a,key,0,1]
                    for pop in 'EO':
                        new[key+'_'+pop] = result[pop+'_AUC']
            else:
                if 'looming' in fresh:
                    new.update({t:acc.at[(s,a,t),'accuracy'] for t in ('looming','smd')})
                    new['two_task_mean'] = (new['looming']+new['smd'])/2
                if 'DL' in fresh:
                    for profile in ('DL','SL'):
                        key = (s,a,profile,getattr(row,'shuffle',0),getattr(row,'rep',1))
                        new[profile] = flex.at[key,'PI']
                    if 'baseline' in fresh:
                        new['baseline'] = flex.at[(s,a,'baseline',0,1),'PI']
                    if 'span' in fresh:
                        new['span'] = new['DL']-new['SL']
            for col, value in new.items():
                np.testing.assert_allclose(value, reference.at[row.Index,col], rtol=1e-10, atol=1e-11,
                                           err_msg=f'{name} seed {s} column {col}')
                fresh.at[row.Index,col] = value
        tables[name+'.csv'] = fresh
    print('Verified replay against the source tables for', len(seeds), 'seeds.')
    if set(seeds) != set(ALL):
        print('Subset check only. No partial tables were exported.')
        return
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(output/name, index=False)
    # Families for unchanged A/C/D include historical, non-displayed controls.
    for name in ('paired_comparisons_primary_Holm35_secondary_Holm5.csv', 'original_cutoff_tests.csv'):
        copy2(DATA/name, output/name)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--trials', type=Path, default=Path('results/Figure6/trials'))
    cli.add_argument('--out', type=Path, default=Path('results/Figure6/tables'))
    cli.add_argument('--seeds', type=int, nargs='+', default=ALL, choices=ALL)
    args = cli.parse_args()
    rebuild(args.trials, args.out, args.seeds)
