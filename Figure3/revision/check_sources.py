"""Recalculate Figure 3 C/D/J/K curves, the S5 folds and E/L scores from condition tables."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA=Path(__file__).resolve().parent/'data'


def main():
    raw=pd.read_csv(DATA/'conditions.csv.gz')
    keys=['task','seed','nl']
    ref=raw[raw.assay=='reference'].set_index(keys).SNR
    nref=len(ref)
    row=raw[raw.assay=='single_rowcol'].join(ref.rename('denominator'),on=keys,validate='many_to_one')
    np.testing.assert_allclose(row.SNR,row.stimulus_AUC/np.maximum(1,row.baseline_AUC))
    wide=row.assign(fold=row.SNR/row.denominator).pivot(index=['task','arm','seed'],columns='nl',values='fold')
    saved=pd.read_csv(DATA/'EL_S5_by_seed.csv').set_index(wide.index.names).loc[wide.index]
    np.testing.assert_allclose(wide,saved[['fold_0','fold_001','fold_005']],atol=1e-11)
    low=wide[[.01,.05]].mean(axis=1)
    np.testing.assert_allclose(saved.gain_pct,100*(low-1),atol=1e-11)
    np.testing.assert_allclose(saved.original_score,low-wide[0],atol=1e-11)
    target={'looming':'TPN_E','smd':'TPN_O'}
    cj=pd.read_csv(DATA/'CJ_by_seed.csv')
    clean=cj[cj.nl.eq(0)&cj.TPN.eq(cj.task.map(target))].groupby('task').stimulus_AUC_per_cell.mean()
    cj['value']=cj.stimulus_AUC_per_cell/cj.task.map(clean)
    cj=cj.rename(columns={'TPN':'series'}).assign(kind='response')
    frames=[cj]
    for task in target:
        dk=pd.read_csv(DATA/('DK_'+task+'_by_round.csv'))
        snr=dk.signal_AUC/dk.baseline_AUC.where(dk.baseline_AUC>0)
        ref=dk.signal_AUC_noTIN/dk.baseline_AUC_noTIN.where(dk.baseline_AUC_noTIN>0)
        dk['value']=snr/ref.where(ref>0)
        np.testing.assert_allclose(dk.value,dk.fold,rtol=1e-10,equal_nan=True)
        frames.append(dk.rename(columns={'arm':'series'}).assign(kind='family_fold'))
    idx=['task','kind','series','nl']
    agg=pd.concat(frames).groupby(idx).value.agg(['mean','sem','count'])
    table=pd.read_csv(DATA/'CDJK_accepted_curves.csv').set_index(idx).loc[agg.index]
    np.testing.assert_allclose(agg,table[['mean','sem','n']],rtol=1e-10,atol=1e-13,equal_nan=True)
    print(f'{len(row)} single-type conditions, {nref} matched denominators and {len(agg)} curve points verified.')

if __name__=='__main__':main()
