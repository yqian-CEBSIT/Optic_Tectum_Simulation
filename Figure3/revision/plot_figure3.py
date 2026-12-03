"""Export Figure 3 and S5 for the top-three vs remaining-seventeen ablation comparison."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE/'data'
import plot_style as old
import argparse
import ablation_panels as ablation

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
    groups=design['groups']
    for task,g in groups.items():
        e=rank[rank.task.eq(task)&rank.arm.str.startswith('E_')]
        assert g['target3']==e.sort_values('gain_rank_from_right').arm.iloc[:3].tolist()
        assert set(g['remaining17'])==set(e.arm)-set(g['target3']) and len(g['remaining17'])==17
    return single,rank,groups

def main_plate(rank,groups,means,snr_tests,auc_tests):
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
        d=old.plate_axes(fig,51,287+dy,137,154)
        old.panel_letter(fig,0,247+dy,'DK'[i]+'†')
        old.curve_panel(d,curve[(curve.task==task)&(curve.kind=='family_fold')],True,task)
        e=old.plate_axes(fig,238,287+dy,417,154)
        old.panel_letter(fig,196,247+dy,panels[0])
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
        f=old.plate_axes(fig,738,309+dy,164,152)
        old.panel_letter(fig,667,247+dy,panels[1])
        ablation.draw_snr(f,means,snr_tests,task,compact=True)
        old.panel_letter(fig,916,247+dy,panels[2])
        high=old.plate_axes(fig,976,307+dy,219,97)
        low=old.plate_axes(fig,976,415+dy,219,46)
        ablation.draw_activity(high,low,means,auc_tests,task,compact=True)
        old.plate_text(fig,928,387+dy,f'{pop} activity (AUC)',ha='center',rotation=90,rotation_mode='anchor',fontsize=7.2)
    old.plate_text(fig,2,1050,'F/M show target SNR. Top 3, Other 17 and I_ns denote ablations. Symbols compare each ablation with Intact (paired, Holm-adjusted). Points average the two low noise levels in each seed (n = 15, mean ± SEM).',fontsize=6.35,color='.18')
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
    single,rank,groups=checked_inputs()
    means=ablation.read_ablation_data()
    snr_tests=ablation.comparisons(means, ["SNR"], ablation.ARMS)
    auc_tests=ablation.comparisons(means, ablation.AUC, ablation.ACTIVITY_ARMS)
    DEST.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({'font.size':7.4,'axes.linewidth':.75,'axes.labelpad':2.1,'xtick.major.size':2.4,'ytick.major.size':2.4,'xtick.major.pad':2,'ytick.major.pad':2}):
        main_plate(rank,groups,means,snr_tests,auc_tests)
        s5_plate(single,rank)
    ablation.export_pairs(DEST,means,snr_tests,auc_tests)
