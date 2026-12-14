"""Export Figure 3 and S4 for the top-three vs remaining-seventeen ablation comparison."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE/'data'
import plot_style as old
import argparse


def display_order(frame, panel, metric, sem, baseline):
    """Keep exact ties at baseline in submission order. Do not change analytic ranks."""
    order = pd.read_csv(DATA/'submitted_tin_order.csv')[panel].tolist()
    if len(set(order)) != len(order) or set(order) != set(frame.arm):
        raise ValueError(f'Unexpected morphotypes in {panel}')
    tie = frame[metric].eq(baseline) & frame[sem].eq(0)
    # Restrict the permutation to the tied slots, even if other points look identical.
    slots = sorted(frame.loc[tie, 'matrix_order'])
    members = set(frame.loc[tie, 'arm'])
    mapping = dict(zip([a for a in order if a in members], slots))
    return frame.assign(display_order=frame.arm.map(mapping).fillna(frame.matrix_order))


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

def paired_panels():
    """Use the archived paired estimates and test families from the manuscript."""
    raw = pd.read_csv(DATA / "conditions.csv")
    raw = raw[raw.nl.isin([.01, .05]) & raw.arm.isin(["intact", "target3", "remaining17"])].copy()
    keys = ["task", "seed", "nl"]
    assert not raw.duplicated(keys + ["arm"]).any() and len(raw) == 180
    raw["score"] = raw.stimulus_AUC / raw.baseline_AUC.clip(lower=1)
    np.testing.assert_allclose(raw.score, raw.SNR, atol=1e-9)
    wide = raw.pivot(index=keys, columns="arm", values="score")
    ratios = wide.div(wide.intact, axis=0).groupby(level=["task", "seed"]).mean()
    release = pd.read_csv(DATA / "3FM_paired_folds.csv").set_index(["task", "seed"]).sort_index()
    assert ratios.index.equals(release.index) and set(release.index.get_level_values("seed")) == set(range(401, 416))
    np.testing.assert_allclose(ratios[["target3", "remaining17"]],
        release[["Top 3 e-TINs", "Other 17 e-TINs"]], atol=1e-11, rtol=0)
    stats = pd.read_csv(DATA / "paired_statistics.csv")
    tests = stats[(stats.comparator == "remaining17") & (stats.metric == "loss")].set_index("task")
    activity = raw.groupby(["task","seed","arm"])[["stimulus_AUC","baseline_AUC"]].mean().unstack("arm")
    activity.columns = [a+"_"+("delete" if b=="target3" else b) for a,b in activity.columns]
    auc = pd.read_csv(DATA / "statistics.csv").query("family == 'auc'").copy()
    auc["metric"] = auc.endpoint.map({"evoked":"stimulus_AUC","baseline":"baseline_AUC"})
    return ratios, tests, activity, auc.set_index(["task","metric"])


def draw_folds(ax, task, values, tests):
    vals = values.loc[task, ["target3","remaining17"]].to_numpy()
    stim,pop,_,_ = old.TASKS[task]
    ticks = np.linspace(.90,1.02,7) if task == "looming" else np.linspace(.98,1.01,4)
    assert vals.min() >= ticks[0] and vals.max() <= ticks[-1]
    old.bars_and_points(ax, np.arange(2), vals, old.STIMULUS_COLOR[task], ["#e300d6","#676767"], .54)
    ax.set(xticks=[0,1], xticklabels=["Specific\nablation","Non-specific\ne-TIN ablation"],
           yticks=ticks, ylim=(ticks[0],ticks[-1]), xlim=(-.5,1.5))
    ax.yaxis.set_major_formatter("{x:.2f}")
    ax.tick_params(labelsize=7)
    ax.set_ylabel("Fold of SNR (after / intact)", fontsize=8)
    ax.set_title(f"{stim}-evoked {pop} response under low noise", fontsize=8)
    old.bracket(ax,.04,.96,ticks[-1]-.10*(ticks[-1]-ticks[0]),old.significance(tests.loc[task,"p_holm"]))


def main_plate(rank,groups):
    ratios,tests,activity,auc = paired_panels()
    from fixed_dk import checked_curves
    curve=checked_curves()
    fig=plt.figure(figsize=(old.W,old.H),dpi=100)
    for i,(task,(stim,pop,panels,_)) in enumerate(old.TASKS.items()):
        dy=(0,539)[i];ctop=(0,526)[i]
        # A/B and H/I are experimental illustrations. This plate draws model panels only.
        c=old.plate_axes(fig,45,ctop+30,200,168)
        old.panel_letter(fig,0,(0,525)[i],'CJ'[i])
        c.set_title(f'{stim}-evoked responses',fontsize=8.8,pad=4)
        old.curve_panel(c,curve[(curve.task==task)&(curve.kind=='response')],False,task)
        d=old.plate_axes(fig,340,ctop+30,175,168)
        old.panel_letter(fig,280,ctop,'DK'[i]+'†')
        old.curve_panel(d,curve[(curve.task==task)&(curve.kind=='family_fold')],True,task)
        e=old.plate_axes(fig,640,ctop+30,546,168)
        old.panel_letter(fig,565,ctop,panels[0])
        sub=rank[rank.task==task].copy()
        sub=display_order(sub,'3'+panels[0],'gain_mean','gain_sem',0)
        sub=sub.sort_values(['gain_mean','display_order']).reset_index(drop=True)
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
        f=old.plate_axes(fig,155,322+dy,300,141)
        old.panel_letter(fig,75,285+dy,panels[1])
        draw_folds(f,task,ratios,tests)
        old.panel_letter(fig,925,285+dy,panels[2])
        old.activity_panel(fig,dy,activity.loc[task],auc,task,pop)
    old.plate_text(fig,2,1050,'F/M compare the top three e-TIN types with the remaining 17. G/N compare intact and top-three ablation. Each point averages two low noise levels per seed (n = 15, mean ± SEM).',fontsize=6.35,color='.18')
    old.plate_text(fig,2,1067,'† D/K show retrospectively selected runs. D uses e-TIN folds <1.5 at zero noise and >2 at 0.01 and 0.05. K uses runs selected for similarity to the submitted curves. At 0.5, the K fold is undefined (n.e.).',fontsize=6.3,color='.23')
    fig.savefig(DEST/'Figure3_top3_vs_remaining17.pdf',metadata={'Title':'Figure 3 | Low-noise TPN responses and e-TIN ablation'})
    # Export the updated ranking panels separately for layout in the manuscript.
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.transforms import Bbox
    with PdfPages(DEST/'Figure3_E_L_low_noise_gain.pdf') as pages:
        for top_px in (0, 526):
            padding = 5
            left = (565 - padding) / 100
            bottom = old.H - (top_px + 290) / 100
            crop = Bbox.from_bounds(left, bottom, (1210-565+padding)/100, 2.90)
            pages.savefig(fig, bbox_inches=crop)
    plt.close(fig)

def s4_plate(single,rank):
    fig=plt.figure(figsize=(12.2,6.35),dpi=100)
    for j,(task,(stim,pop,_,_)) in enumerate(old.TASKS.items()):
        matrix_order=rank[rank.task==task].set_index('arm').matrix_order
        for i,(col,level) in enumerate([('fold_001','0.01'),('fold_005','0.05')]):
            x=(64,682)[j];y=(37,354)[i]
            ax=fig.add_axes([(x+9)/1220,1-(y+169+7)/635,517/1220,169/635])
            v=single[single.task==task].groupby('arm')[col].agg(['mean','sem']).join(matrix_order).reset_index()
            assert len(v)==44 and (v['mean']-v['sem']).min()>=0.25 and (v['mean']+v['sem']).max()<=1.15
            v=display_order(v,'S4'+'ABCD'[j*2+i],'mean','sem',1)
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
    fig.savefig(DEST/'FigureS4_low_noise_4panels.pdf',metadata={'Title':'Figure S4 | Single-morphotype SNR folds at two low noise levels'})
    plt.close(fig)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    DEST = parser.parse_args().out
    single,rank,groups=checked_inputs()
    DEST.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({'font.size':7.4,'axes.linewidth':.75,'axes.labelpad':2.1,'xtick.major.size':2.4,'ytick.major.size':2.4,'xtick.major.pad':2,'ytick.major.pad':2}):
        main_plate(rank,groups)
        s4_plate(single,rank)
