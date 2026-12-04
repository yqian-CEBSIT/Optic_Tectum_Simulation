"""Assemble a full fixed-protocol replay for plotting; check published multiple-testing families."""
import argparse
from pathlib import Path
from shutil import copy2
import numpy as np
import pandas as pd
from analysis import CUTOFFS, DATA


def rebuild(trials, output):
    if output.resolve()==DATA.resolve():
        raise ValueError('Choose a new output directory for the replay')
    seeds=[*range(1,16),*range(416,431)]
    frames=[]
    for seed in seeds:
        trial=pd.read_csv(trials/f'seed_{seed}.csv')
        if not trial.seed.eq(seed).all(): raise ValueError(f'Unexpected identity in seed {seed}')
        frames.append(trial)
    all_runs=pd.concat(frames,ignore_index=True)
    acc=all_runs.query("endpoint=='accuracy'").set_index(['seed','architecture','task'],verify_integrity=True)
    snr=all_runs.query("endpoint=='robustness'").set_index(['seed','architecture','task','nl'],verify_integrity=True)
    flex=all_runs.query("endpoint=='flexibility'").set_index(['seed','architecture','profile','shuffle','rep'],verify_integrity=True)
    tables={}
    for filename in ['TPN_AUC_by_noise','accuracy_each_seed_two_tasks_and_equal_mean','flexibility_baseline_SL_DL_span',
                     'rewiring_accuracy_flexibility_per_seed','cutoff_accuracy_flexibility_per_seed','independent_rewiring','target_shuffles']:
        reference=pd.read_csv(DATA/(filename+'.csv'),float_precision='round_trip')
        fresh=reference.copy()
        for row in reference.itertuples():
            a=getattr(row,'architecture','biological')
            if filename=='cutoff_accuracy_flexibility_per_seed':
                a=CUTOFFS[row.threshold_um] if row.arm=='TIN' else 'no_TIN'
            if a in ('ER_type','BA_type'):
                # Ancillary tests in the archived families used additional type-level graphs.
                continue
            key=(row.seed,a)
            replacement={}
            if filename=='TPN_AUC_by_noise':
                result=snr.loc[(*key,row.task,row.nl)]
                pop=row.readout[-1]
                replacement={x:result[pop+'_'+x] for x in ['signal_AUC','baseline_AUC']}
            else:
                if 'looming' in fresh:
                    replacement.update({t:acc.at[(*key,t),'accuracy'] for t in ('looming','smd')})
                    replacement['two_task_mean']=(replacement['looming']+replacement['smd'])/2
                if 'DL' in fresh:
                    for profile in ('DL','SL'):
                        result=flex.loc[(*key,profile,getattr(row,'shuffle',0),getattr(row,'rep',1))]
                        replacement[profile]=result.PI
                        if filename=='independent_rewiring':
                            for pop in ('E','O'):
                                replacement[profile+'_'+pop+'_AUC']=result[pop+'_AUC']
                    if 'span' in fresh:
                        replacement['span']=replacement['DL']-replacement['SL']
            for col,value in replacement.items():
                fresh.at[row.Index,col]=value
        # Historical p-value families also contain endpoints outside A–J. Only use
        # their archived corrections when the fixed-protocol estimates reproduce.
        for col in fresh.select_dtypes('number'):
            np.testing.assert_allclose(fresh[col],reference[col],rtol=1e-10,atol=1e-11,err_msg=f'{filename}: {col}')
        tables[filename+'.csv']=fresh
    output.mkdir(parents=True,exist_ok=True)
    for name,frame in tables.items():
        frame.to_csv(output/name,index=False)
    for filename in ['paired_comparisons_primary_Holm35_secondary_Holm5','SNR_contrasts_Holm20','original_cutoff_tests','original_rewiring_and_target_tests']:
        copy2(DATA/(filename+'.csv'),output/(filename+'.csv'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--trials',type=Path,default=Path('results/Figure6/trials'))
    cli.add_argument('--out',type=Path,default=Path('results/Figure6/tables'))
    args=cli.parse_args()
    rebuild(args.trials,args.out)
