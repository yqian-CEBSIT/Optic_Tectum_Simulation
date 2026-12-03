"""Export Figure 3 and S5 for the top-three vs remaining-seventeen ablation comparison."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE/'data'
import plot_style as old
import argparse

def checked_inputs():
    design=json.loads((DATA/'design.json').read_text())
    single=pd.read_csv(DATA/'EL_S5_by_seed.csv')
    rank=pd.read_csv(DATA/'EL_summary.csv')
    rankidx=rank.set_index(['task','arm']).sort_index()
    assert not single.duplicated(['task','arm','seed']).any()
    by=single.groupby(['task','arm'])
    assert len(rankidx)==88 and by.seed.nunique().eq(15).all()
    assert set(single.seed)==set(range(1,16))
    low_gain=100*(single[['fold_001','fold_005']].mean(axis=1)-1)
    np.testing.assert_allclose(low_gain,single.gain_pct,atol=2e-11)
    np.testing.assert_allclose(by.gain_pct.mean().loc[rankidx.index],rankidx.gain_mean,atol=2e-11)
    np.testing.assert_allclose(by.gain_pct.sem().loc[rankidx.index],rankidx.gain_sem,atol=2e-11)
    data=pd.read_csv(DATA/'per_seed.csv')
    cond=pd.read_csv(DATA/'conditions.csv')
    readouts=cond[cond.nl.isin([.01,.05]) & cond.arm.isin(['intact','remaining17','target3'])]
    w=readouts.pivot(index=['task','seed','nl'],columns='arm',values='SNR')
    assert len(w)==60 and (w.intact>0).all()
    paired=w.div(w.intact,axis=0).groupby(['task','seed']).mean()
    v=data.pivot(index=['task','seed'],columns='arm',values='fold')
    np.testing.assert_allclose(paired[['target3','remaining17']],v.loc[paired.index,['target3','remaining17']],atol=1e-12)
    groups=design['groups']
    sf=pd.read_csv(DATA/'paired_statistics.csv').query("metric=='loss' and comparator=='remaining17'").set_index('task')
    assert len(sf)==2 and sf.n.eq(15).all()
    gc=pd.read_csv(DATA/'statistics.csv')
    gc=gc[gc.endpoint.isin(['evoked','baseline'])].assign(measure=lambda d:d.endpoint.map({'evoked':'stimulus_AUC','baseline':'baseline_AUC'})).set_index(['task','measure'])
    activity=pd.DataFrame(index=paired.index)
    for endpoint in ['stimulus_AUC','baseline_AUC']:
        measured=readouts.groupby(['task','seed','arm'])[endpoint].mean().unstack()
        for source,label in [('intact','intact'),('target3','delete')]:
            activity[endpoint+'_'+label]=measured[source]
        for task in groups:
            diff=(measured.intact-measured.target3).loc[task]
            np.testing.assert_allclose(diff.mean(),gc.loc[task,endpoint]['mean'],atol=1e-8)
    for task,g in groups.items():
        e=rank[rank.task.eq(task)&rank.arm.str.startswith('E_')]
        assert g['target3']==e.sort_values('gain_rank_from_right').arm.iloc[:3].tolist()
        assert set(g['remaining17'])==set(e.arm)-set(g['target3']) and len(g['remaining17'])==17
        np.testing.assert_allclose(100*(paired.loc[task].remaining17-paired.loc[task].target3).mean(),sf.loc[task,'mean'])
    return single,rank,groups,paired,sf,activity,gc

def draw_fold(ax,group,p,task):
    values=group[['target3','remaining17']].to_numpy()
    assert values.shape==(15,2) and values.min()>.9 and values.max()<1.007
    ax.axhline(1,lw=.7,ls=':',color='.25',zorder=0)
    old.bars_and_points(ax,[0,1],values,old.STIMULUS_COLOR[task],['#f000eb','#828282'],.57)
    ax.set_ylim(.90,1.027)
    ax.set_xlim(-.52,1.52)
    ax.set_yticks([.90,.95,1],['0.90','0.95','1.00'])
    ax.set_ylabel('Fold of SNR (after / intact)',fontsize=7.5,labelpad=2)
    ax.set_xticks([0,1],['Top 3\nablated','Other 17\nablated'],fontsize=6.7)
    ax.tick_params(axis='y',labelsize=7)
    old.bracket(ax,0,1,1.012,old.significance(p))

def main_plate(rank,groups,paired,sf,activity,gc):
    curve=pd.read_csv(DATA/'CDJK_accepted_curves.csv')
    fig=plt.figure(figsize=(old.W,old.H),dpi=100)
    for i,(task,(stim,pop,panels,_)) in enumerate(old.TASKS.items()):
        dy=(0,539)[i];ctop=(0,526)[i]
        ax=old.plate_axes(fig,0,(0,521)[i],932,(242,261)[i]);ax.set_axis_off()
        ax.imshow(plt.imread(HERE/'inputs/submission_panels'/('AB.png' if i==0 else 'HI.png')),aspect='auto',interpolation='none')
        c=old.plate_axes(fig,998,ctop+30,196,175)
        old.panel_letter(fig,936,(0,525)[i],'CJ'[i])
        c.set_title(f'{stim}-evoked responses',fontsize=8.8,pad=4)
        old.curve_panel(c,curve[(curve.task==task)&(curve.kind=='response')],False,task)
        d=old.plate_axes(fig,57,287+dy,154,154)
        old.panel_letter(fig,0,247+dy,'DK'[i]+'†')
        old.curve_panel(d,curve[(curve.task==task)&(curve.kind=='family_fold')],True,task)
        e=old.plate_axes(fig,273,287+dy,521,154)
        old.panel_letter(fig,221,247+dy,panels[0])
        sub=rank[rank.task==task].copy()
        sub=sub.assign(order=sub.gain_mean.round(12)).sort_values(['order','matrix_order']).reset_index(drop=True)
        old.rank_plot(e,sub,'gain_mean','gain_sem',0,'Low-noise SNR gain (%)')
        selected=sub[sub.arm.isin(groups[task]['target3'])]
        assert selected.index.tolist()==[41,42,43]
        e.scatter(selected.index,selected.gain_mean,facecolors=old.COLORS['E'],edgecolors=old.COLORS['E'],s=19,lw=.9,zorder=4,clip_on=False)
        for token,label in zip(sub.arm,e.get_xticklabels()):
            if token in groups[task]['target3']:label.set_fontweight('bold')
        e.set_title(f'{stim}-evoked {pop} response at low noise (0.01, 0.05)',fontsize=8.7,pad=3.4,loc='left',x=.02)
        e.tick_params(axis='x',labelsize=5.65,pad=1.2,length=2)
        e.tick_params(axis='y',labelsize=6.8)
        e.yaxis.label.set_size(7.9)
        f=old.plate_axes(fig,846,309+dy,107,158)
        old.panel_letter(fig,804,247+dy,panels[1])
        f.set_title(f'{stim}-evoked {pop}\nresponse under low noise',fontsize=7.3,pad=5)
        draw_fold(f,paired.loc[task],sf.loc[task,'p_holm'],task)
        old.panel_letter(fig,973,247+dy,panels[2])
        old.activity_panel(fig,dy,activity.loc[task],gc,task,pop)
    old.plate_text(fig,2,1050,'Filled points in E/L mark the three e-TIN types ablated together. F/M show paired seeds averaged over noise levels 0.01 and 0.05 (n = 15, mean ± SEM). In G/N, Deleted denotes top-three ablation.',fontsize=6.45,color='.18')
    old.plate_text(fig,2,1067,'† D/K show retrospectively selected runs. D uses e-TIN folds <1.5 at zero noise and >2 at 0.01 and 0.05. K uses runs selected for similarity to the submitted curves. At 0.5, the K fold is undefined (n.e.).',fontsize=6.3,color='.23')
    fig.savefig(DEST/'Figure3_top3_vs_remaining17.pdf',metadata={'Title':'Figure 3 | Low-noise TPN responses and e-TIN ablation'})
    plt.close(fig)

def s5_plate(single,rank):
    fig=plt.figure(figsize=(12.2,6.35),dpi=100)
    for j,(task,(stim,pop,_,_)) in enumerate(old.TASKS.items()):
        matrix_order=rank[rank.task==task].set_index('arm').matrix_order
        for i,(col,level) in enumerate([('fold_001','0.01'),('fold_005','0.05')]):
            x=(64,682)[j];y=(37,354)[i]
            ax=fig.add_axes([(x+9)/1220,1-(y+169+7)/635,517/1220,169/635])
            v=single[single.task==task].groupby('arm')[col].agg(['mean','sem']).join(matrix_order).reset_index()
            assert len(v)==44 and (v['mean']-v['sem']).min()>=0.25 and (v['mean']+v['sem']).max()<=1.15
            old.rank_plot(ax,v,'mean','sem',1,'Fold of SNR (vs. without TIN)',small=True)
            ax.set_ylim(0.25, 1.15)
            ax.set_yticks([0.25, 0.50, 0.75, 1.00], ['0.25', '0.50', '0.75', '1.00'])
            ax.tick_params(axis='x',labelsize=5.75,pad=1.3);ax.tick_params(axis='y',labelsize=7,pad=2)
            ax.yaxis.label.set_size(8.4)
            ax.text(.021,1.022,'Noise level: nl = '+level,transform=ax.transAxes,ha='left',va='bottom',fontsize=7.8)
            if i==0:ax.text(.99,1.025,f'{stim}-evoked {pop}',transform=ax.transAxes,ha='right',va='bottom',fontsize=7.8)
            fig.text(((0,620)[j]+9)/1220,1-(y-36+7)/635,'ABCD'[j*2+i],va='top',fontsize=12,weight='bold')
    fig.text(.06,.029,'Magenta and green denote e-TINs and i-TINs, respectively. Points show mean ± SEM across 15 seeds. The dotted line marks the paired no-TIN reference (fold = 1).',fontsize=7,color='.22')
    fig.text(.06,.009,'For Figure 3E (A, B) and Figure 3L (C, D), the two folds were averaged within each morphotype and seed. Gain (%) = 100 × (mean fold − 1).',fontsize=7,color='.22')
    fig.savefig(DEST/'FigureS5_low_noise_4panels.pdf',metadata={'Title':'Figure S5 | Single-morphotype SNR folds at two low noise levels'})
    plt.close(fig)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    DEST = parser.parse_args().out
    single,rank,groups,paired,sf,activity,gc=checked_inputs()
    DEST.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({'font.size':7.4,'axes.linewidth':.75,'axes.labelpad':2.1,'xtick.major.size':2.4,'ytick.major.size':2.4,'xtick.major.pad':2,'ytick.major.pad':2}):
        main_plate(rank,groups,paired,sf,activity,gc)
        s5_plate(single,rank)
