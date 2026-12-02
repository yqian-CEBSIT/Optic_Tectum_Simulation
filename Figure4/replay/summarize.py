"""Aggregate matched trials, check denominators, and compare with the submitted bars."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE=Path(__file__).resolve().parent

def read_trials(folder, original=False):
    frames=[]
    for path in sorted(folder.glob('BMD*_seed*.csv')):
        frame=pd.read_csv(path,dtype={'activation':str})
        if 'sheet' not in frame:
            frame['sheet']=np.where(frame.degrees==10,'Sheet1','original_reference' if original else 'smoothed_repaired')
        frames.append(frame)
    data=pd.concat(frames,ignore_index=True)
    index=['sheet','degrees','seed','profile','activation','block']
    assert not data.duplicated(index).any()
    assert set(data.seed)==set(range(1,11))
    assert (data.groupby([x for x in index if x!='seed']).size()==10).all()
    expected=(50 if original else 470)
    assert len(data)==expected
    np.testing.assert_allclose(data.PI,(data.E_AUC-data.O_AUC)/(data.E_AUC+data.O_AUC))
    return data


def aggregate(trials, raw16, out):
    data=pd.concat([read_trials(trials),read_trials(raw16,True)],ignore_index=True)
    ident=['sheet','degrees','seed']
    control=data[data.activation.eq('control')].set_index(ident)
    for name in ['E','O']:
        den=control[name+'_AUC']
        assert (den>0).all()
        data[name+'_fold']=data[name+'_AUC']/data.set_index(ident).index.map(den)
    data.to_csv(out/'per_seed.csv',index=False)
    main=data[~data.profile.eq('10deg_proxy')].copy()
    keys=['sheet','degrees','profile','activation','block']
    vals=['PI','E_fold','O_fold']
    means=main.melt(id_vars=keys+['seed'],value_vars=vals,var_name='measure').groupby(keys+['measure']).value.agg(['mean','sem','count']).reset_index()
    submitted=pd.read_csv(HERE/'submitted_plot_estimates.csv')
    comparisons=means.merge(submitted[submitted.degrees.isin([10,16])],on=['degrees','activation','block','measure'])
    comparisons['difference_from_approximate_bar']=comparisons['mean']-comparisons.approx_submitted_value
    comparisons.to_csv(out/'original_comparison.csv',index=False)
    tests=[]
    for (sheet,degree),group in main.groupby(['sheet','degrees']):
        base=group[group.activation=='control'].set_index('seed').PI
        for (profile,activation),g in group.query("block=='none' and profile!='shared'").groupby(['profile','activation']):
            g=g.set_index('seed').sort_index()
            for metric in vals:
                d=g[metric]-(base.loc[g.index] if metric=='PI' else 1)
                tests.append(dict(sheet=sheet,degrees=degree,profile=profile,activation=activation,endpoint=metric,
                                  reference='paired control PI' if metric=='PI' else 'fold = 1',n=len(d),mean_difference=d.mean(),
                                  positive=int((d>0).sum()),negative=int((d<0).sum()),
                                  p_exact_two_sided=wilcoxon(d,method='exact').pvalue))
        for profile,g in group.query("profile!='shared' and block=='none'").groupby('profile'):
            v=g.pivot(index='seed',columns='activation',values='PI')
            d=v.DL-v.SL
            tests.append(dict(sheet=sheet,degrees=degree,profile=profile,activation='DL minus SL',endpoint='PI',
                              reference='paired SL PI',n=len(d),mean_difference=d.mean(),positive=int((d>0).sum()),negative=int((d<0).sum()),
                              p_exact_two_sided=wilcoxon(d,method='exact').pvalue))
    pd.DataFrame(tests).to_csv(out/'paired_tests.csv',index=False)
    proxy=data[data.profile.eq('10deg_proxy')].copy()
    # In 5D, "Normal" provides the response reference for both populations.
    for name in ['E','O']:
        den=proxy[proxy.activation.astype(float)==0].set_index('seed')[name+'_AUC']
        proxy[name+'_vs_normal']=proxy[name+'_AUC']/proxy.seed.map(den)
    proxy.groupby('activation')[['E_vs_normal','O_vs_normal','PI']].agg(['mean','sem']).to_csv(out/'graded_10deg_proxy.csv')
    traces=[]
    for folder,unprocessed in [(trials,False),(raw16,True)]:
        for f in sorted(folder.glob('*_rates_100ms.npz')):
            degree=int(f.name.split('_')[0][3:]); seed=int(f.name.split('_')[1][4:])
            sheet='original_reference' if unprocessed else ('Sheet1' if degree==10 else 'smoothed_repaired')
            with np.load(f) as z:
                for key in z.files:
                    profile,activation=key.split('_')
                    e,o=z[key].T
                    traces.append(pd.DataFrame(dict(sheet=sheet,degrees=degree,seed=seed,profile=profile,activation=activation,
                                              time_s=np.arange(600)*.1+.05,E_mean_Hz=e,O_mean_Hz=o)))
    t=pd.concat(traces,ignore_index=True)
    assert t.groupby(['sheet','degrees','profile','activation','time_s']).size().eq(5).all()
    t.to_csv(out/'traces_100ms.csv.gz',index=False)
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('trials','original16','out'):p.add_argument('--'+flag,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);aggregate(a.trials,a.original16,a.out)
