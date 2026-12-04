"""Plot the ten reviewer-control panels from seed-level results."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import analysis
from analysis import DATA, CUTOFFS, REWIRES, NETWORKS, TASKS, READOUTS, readouts, network_snr, target_gradient_data
from paired_statistics import effect, holm

COL={'looming':'#ef7318','smd':'#00a9d3'}
LABEL={'looming':'Looming','smd':'SMD'}
NAMES=['TIN','ER','BA','Matrix-\nshuffled']
RATES=[0,1,2,5,10]
SPAN='PI(DL) − PI(SL)'
SNR_AXIS=r'AUC-SNR ($\times 10^{5}$)'

def mark(p):
    return '****' if p<.0001 else '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'ns'

def bar(ax,x,series,col,width=.32,hatched=False,point_size=8):
    vals=series.sort_index().dropna().to_numpy()
    if len(vals)<2: raise ValueError('At least two estimable seed values required')
    mu=vals.mean();ci=t.ppf(.975,len(vals)-1)*vals.std(ddof=1)/np.sqrt(len(vals))
    ax.bar(x,mu,width,fc='white',ec=col,lw=1.25,hatch='////' if hatched else None,zorder=1)
    ax.errorbar(x,mu,yerr=ci,fmt='none',ecolor='.14',capsize=1.7,elinewidth=.8,zorder=4)
    jitter=np.random.default_rng(612).uniform(-.27,.27,len(vals))*width
    ax.scatter(x+jitter,vals,s=point_size,fc='white',ec=col,linewidth=.46,zorder=3)
    return max(mu+ci,vals.max())

def style(ax,letter,title,ylabel,legend_below_title=False):
    ax.set_title(title,fontsize=11,pad=22 if legend_below_title else 9)
    ax.set_ylabel(ylabel,fontsize=9)
    ax.text(-.15,1.26 if legend_below_title else 1.09,letter,transform=ax.transAxes,fontsize=13,fontweight='bold',va='center')
    for side in ['right','top']: ax.spines[side].set_visible(False)
    ax.tick_params(direction='out',length=3,pad=3)
    ax.margins(x=.05)

def rewiring_accuracy_by_stimulus(ax, values, tests):
    estimates=values.set_index(['architecture','seed'],verify_integrity=True)
    paired=tests.set_index(['endpoint','control'],verify_integrity=True)
    ticks=[]
    for group,(task,color) in enumerate([('looming','#d58e00'),('smd',COL['smd'])]):
        start=group*(len(RATES)+1)
        for index,rate in enumerate(RATES):
            x=start+index
            ticks.append(x)
            arch=REWIRES[rate]
            trials=estimates.loc[arch,task].sort_index()
            if trials.index.tolist()!=list(range(1,16)) or not trials.between(0,1).all():
                raise ValueError(f'Incomplete accuracy series for {task} at {rate}% rewiring')
            peak=bar(ax,x,trials,color,.70,point_size=5)
            if rate:
                test=paired.loc[('accuracy_'+task,arch)]
                np.testing.assert_allclose((trials-estimates.loc[REWIRES[0],task]).mean(),test.mean_difference,atol=1e-13)
                ax.annotate(mark(test.p_Holm),(x,peak),xytext=(0,3),textcoords='offset points',
                            ha='center',va='bottom',fontsize=7.5)
        ax.annotate(LABEL[task],(start+(len(RATES)-1)/2,0),xycoords=ax.get_xaxis_transform(),
                    xytext=(0,-13),textcoords='offset points',ha='center',va='top',color=color,
                    fontsize=9,weight='bold')
    ax.set_xticks(ticks,[str(r) for r in RATES]*2)
    ax.set_xlim(-.6,ticks[-1]+.6)
    ax.set_ylim(0,1)
    ax.set_yticks(np.linspace(0,1,6))
    ax.set_xlabel('Rewired TIN edges (%)',labelpad=16)
    style(ax,'G','Accuracy','Accuracy',legend_below_title=True)
    ax.tick_params(axis='x',labelsize=7.5,pad=2)
    ax.text(.5,1.05,'Paired with 0% within each stimulus',transform=ax.transAxes,
            ha='center',fontsize=7.8,color='.25')

def cutoff_panel(ax,df,metric,stats,letter,title,ylabel,local_key=False):
    # Two task blocks. Each cutoff has one intact and one ablated bar.
    xt=[]; ticklabels=[]
    for j,task in enumerate(TASKS):
        for i,um in enumerate(CUTOFFS):
            center=i+j*3.95; xt.append(center);ticklabels.append('4*' if um==4 else str(um))
            if metric=='SNR':
                intact=df[(df.architecture==CUTOFFS[um])&(df.task==task)].set_index('seed').SNR/1e5
                none=df[(df.architecture=='no_TIN')&(df.task==task)].set_index('seed').SNR/1e5
                q=stats[(stats.panel=='cutoff_SNR')&(stats.task==task)&(stats.level==str(um))].iloc[0].p_holm
            else:
                cut=df[df.threshold_um==um].set_index('seed')
                intact=cut[cut.arm=='TIN'][task];none=cut[cut.arm=='no_TIN'][task]
                q=stats[(stats.endpoint=='accuracy_'+task)&(stats.threshold_um==um)].iloc[0].p_holm
            top=max(bar(ax,center-.19,intact,COL[task],.34),bar(ax,center+.19,none,COL[task],.34,True))
            if local_key:
                # The horizontal bracket spans only the two bars sharing a cutoff.
                y=top+(.023 if metric=='accuracy' else .23)
                ax.plot([center-.19,center-.19,center+.19,center+.19],
                        [y*.987,y,y,y*.987],color='.28',lw=.60)
                ax.annotate(mark(q),(center,y),xytext=(0,1.5),textcoords='offset points',ha='center',fontsize=7.5)
            else:
                ax.annotate(mark(q),(center,top),xytext=(0,4),textcoords='offset points',ha='center',fontsize=7.5)
    for center,task in [(1,'looming'),(4.95,'smd')]:
        label=LABEL[task]
        if local_key and metric=='SNR':
            label += ' · '+('TPN-E' if task=='looming' else 'TPN-O')
        ax.text(center,-.17,label,transform=ax.get_xaxis_transform(),ha='center',color=COL[task],fontsize=8.5,weight='bold')
    ax.set_xticks(xt,ticklabels);ax.set_xlim(-.67,6.62)
    ax.set_ylim(0,1.10 if metric=='accuracy' else ax.get_ylim()[1]*1.16)
    ax.set_xlabel('TIN cutoff (μm)',labelpad=20)
    style(ax,letter,title,ylabel,legend_below_title=local_key)

def grouped_tpn_panel(ax, letter, summary, tests):
    """Use the D/G task blocks, with a TPN-E/TPN-O pair at each tick."""
    cutoff = letter == 'E'
    conditions = CUTOFFS if cutoff else REWIRES
    group_step = 3.95 if cutoff else len(conditions) + 1
    by_seed = summary.pivot(index='seed', columns=['task', 'architecture', 'readout'], values='SNR').sort_index(axis=1)
    colors = dict(zip(READOUTS, [COL['looming'], COL['smd']]))
    ticks, labels, brackets = [], [], []
    for j, task in enumerate(TASKS):
        start = j * group_step
        for k, (level, architecture) in enumerate(conditions.items()):
            x = start + k
            pair = by_seed[task, architecture].loc[:, READOUTS]
            test = tests.loc[task, architecture]
            if pair.index.tolist() != list(range(1, 16)) or not np.isfinite(pair).all().all() or test['n'] != 15:
                raise ValueError(f'Incomplete paired SNR data for {task}, {architecture}')
            delta = pair[test.condition] - pair[test.reference]
            np.testing.assert_allclose(delta.mean(), test['mean'], rtol=1e-10)
            peaks = [bar(ax, x + offset, pair[pop]/1e5, colors[pop], .34, point_size=4)
                     for offset, pop in zip([-.19, .19], READOUTS)]
            brackets.append((x, max(peaks), mark(test.p_holm)))
            ticks.append(x)
            labels.append('4*' if cutoff and level == 4 else str(level))
        center = start + (len(conditions)-1)/2
        if cutoff:
            ax.text(center, -.17, LABEL[task], transform=ax.get_xaxis_transform(),
                    ha='center', color=COL[task], fontsize=8.5, weight='bold')
        else:
            ax.annotate(LABEL[task], (center, 0), xycoords=ax.get_xaxis_transform(),
                        xytext=(0, -13), textcoords='offset points', ha='center', va='top',
                        color='#d58e00' if task == 'looming' else COL[task], fontsize=9, weight='bold')
    limit = max(peak for _, peak, _ in brackets) * 1.16
    for x, peak, symbol in brackets:
        y = peak + .03 * limit
        ax.plot([x-.19, x-.19, x+.19, x+.19], [y-.014*limit, y, y, y-.014*limit], color='.25', lw=.60)
        ax.annotate(symbol, (x, y), xytext=(0, .7), textcoords='offset points',
                    ha='center', va='bottom', fontsize=7)
    ax.set_xticks(ticks, labels)
    ax.set_xlim((-.67, 6.62) if cutoff else (-.6, ticks[-1]+.6))
    ax.set_ylim(0, limit)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
    ax.set_xlabel('TIN cutoff (μm)' if cutoff else 'Rewired TIN edges (%)', labelpad=20 if cutoff else 16)
    style(ax, letter, 'Robustness' if cutoff else 'Low-noise robustness', SNR_AXIS, legend_below_title=True)
    if not cutoff:
        ax.tick_params(axis='x', labelsize=7.5, pad=2)
    keys = [Patch(fc='white', ec=colors[p], lw=1.2, label=p) for p in READOUTS]
    ax.legend(handles=keys, loc='lower center', bbox_to_anchor=(.5, 1.00), ncol=2,
              fontsize=7.6, handlelength=1.15, columnspacing=1.1, borderaxespad=.15)

def intact_cutoff_modulation(ax, cutoff):
    """Panel F uses the BMD modulation span on the same 15 seeds at each cutoff."""
    intact = cutoff.loc[cutoff.arm == 'TIN']
    np.testing.assert_allclose(intact.span, intact.DL - intact.SL, rtol=0, atol=1e-12)
    values = intact.pivot(index='seed', columns='threshold_um', values='span').sort_index()
    thresholds = list(CUTOFFS)
    if (values.index.tolist() != list(range(1, 16)) or values.columns.tolist() != thresholds
            or not np.isfinite(values.to_numpy()).all()):
        raise ValueError('Panel F requires the same 15 intact TIN networks at every cutoff')

    rows = []
    for um in thresholds:
        rows.append(dict(cutoff_um=um, reference='zero span', **effect(values[um])))
    holm(rows)
    tests = pd.DataFrame(rows).rename(columns={
        'mean': 'mean_span', 'CI_low': 'bootstrap_mean_CI_low',
        'CI_high': 'bootstrap_mean_CI_high', 'p': 'p_exact_two_sided',
        'p_holm': 'p_Holm3'})


    peaks = []
    for i, row in enumerate(tests.itertuples()):
        peak = bar(ax, i, values[row.cutoff_um], '#79638c', .55)
        peaks.append(peak)
        ax.annotate(mark(row.p_Holm3), (i, peak), xytext=(0, 4),
                    textcoords='offset points', ha='center', va='bottom', fontsize=8)
    ax.set_ylim(0, max(peaks)*1.18)
    ax.set_xlim(-.55, len(thresholds)-.45)
    ax.set_xticks(range(len(thresholds)), ['4*' if um == 4 else str(um) for um in thresholds])
    ax.set_xlabel('TIN cutoff (μm)')
    style(ax, 'F', 'Flexibility', SPAN, legend_below_title=True)
    ax.text(.5, 1.05, 'Intact TIN · 10° black moving dot', transform=ax.transAxes,
            ha='center', fontsize=7.8, color='.25')

def rewiring_modulation(ax,rw,rt,letter,title,show_all=False,replication_label=None):
    for i,arch in enumerate(REWIRES.values()):
        peak=bar(ax,i,rw[rw.architecture==arch].set_index('seed').span,'#79638c',.58)
        if i:
            comparison=rt[(rt.endpoint=='flexibility')&(rt.control==arch)].iloc[0]
            q=comparison.p_bonferroni29 if replication_label else comparison.p_Holm
            if show_all or q<.05:
                show_value=show_all and not replication_label and arch==REWIRES[10]
                label=f'{mark(q)}\nP = {q:.4f}' if show_value else mark(q)
                ax.annotate(label,(i,peak),xytext=(0,4),textcoords='offset points',ha='center',va='bottom',fontsize=7.5)
    ax.set_ylim(0,ax.get_ylim()[1]*(1.17 if show_all else 1.08))
    ax.set_xticks(range(5),list(map(str,RATES)));ax.set_xlabel('Rewired TIN edges (%)')
    style(ax,letter,title,SPAN,legend_below_title=bool(replication_label))
    if replication_label:
        ax.text(.5,1.05,replication_label,transform=ax.transAxes,ha='center',fontsize=8,color='.25')

def target_gradient(ax):
    values,tests=target_gradient_data()
    arms=['original','shuffle_50','shuffle_100']
    if list(values)!=arms or values.index.tolist()!=list(range(1,16)) or not np.isfinite(values).all().all():
        raise ValueError('Incomplete target-shuffle gradient')
    colors=['#777777','#a18caf','#78568e']
    peaks=[bar(ax,i,values[arm],colors[i],.52) for i,arm in enumerate(arms)]
    for i,(left,right) in enumerate(zip(arms,arms[1:])):
        test=tests.loc[(left,right)]
        np.testing.assert_allclose(test['mean'],(values[left]-values[right]).mean())
        y=max(peaks[i:i+2])+.10
        ax.plot([i,i,i+1,i+1],[y-.045,y,y,y-.045],color='.25',lw=.75)
        ax.text(i+.5,y+.012,mark(test.p_holm),ha='center',va='bottom',fontsize=8)
    ax.set_ylim(min(0.,values.min().min()-.02),max(peaks)+.35)
    ax.set_xlim(-.55,2.55)
    ax.set_xticks([0,1,2],['0 (original)','50','100 (full)'])
    ax.set_xlabel('Cells included in target shuffle (%)')
    style(ax,'J','5-HT target-dependent bias',SPAN)


def render(out):
    from matplotlib.lines import Line2D
    width,height=806.4,960
    fig=plt.figure(figsize=(width/72,height/72))
    # Coordinates are measured from the top edge in PDF points so the A/C
    # source vectors and the new axes share the original three column positions.
    def axes(column,top,h):
        x=[52.416,325.118,597.82][column]
        return fig.add_axes((x/width,(height-top-h)/height,200.52/width,h/height))

    def row_heading(y,title,handles=(),detail=''):
        fy=1-y/height
        fig.text(.035,fy,title,weight='bold',fontsize=11,va='center')
        if handles:
            fig.legend(handles=handles,loc='center right',bbox_to_anchor=(.98,fy),
                       frameon=False,ncol=len(handles),fontsize=8.5,handlelength=1.2,columnspacing=1.5)
        if detail:
            fig.text(.98,fy,detail,ha='right',va='center',fontsize=8,color='.25')
        fig.add_artist(Line2D([.035,.98],[fy-.012]*2,transform=fig.transFigure,color='.82',lw=.5))


    arm_keys=[Patch(fc='white',ec='.35',label='With TIN (intact)'),
              Patch(fc='white',ec='.35',hatch='////',label='Without TIN')]
    row_heading(14, '11,448-cell TIN networks', detail='B averages Looming TPN-E and SMD TPN-O within seed.')
    base=pd.read_csv(DATA/'paired_comparisons_primary_Holm35_secondary_Holm5.csv')
    for index,(letter,file,metric,endpoint,title,label,limits) in enumerate([
        ('A','accuracy_each_seed_two_tasks_and_equal_mean.csv','two_task_mean','secondary_equal_task_mean','Two-task mean accuracy','Accuracy',(.75,1.0)),
        ('B',None,None,None,'Two-task mean target SNR',SNR_AXIS,None),
        ('C','flexibility_baseline_SL_DL_span.csv','span','flexibility','5-HT output modulation',SPAN,(1.1,1.5))]):
        ax=axes(index,64.8,168.48)
        if file:
            values=pd.read_csv(DATA/file).pivot(index='seed',columns='architecture',values=metric)
            tests=base[base.endpoint==endpoint].set_index('control').p_Holm
        else:
            values,tests=network_snr()
            values=values/1e5
        peaks=[bar(ax,k,values[arch],'.5',.6,point_size=10) for k,arch in enumerate(NETWORKS)]
        if limits: ax.set_ylim(*limits)
        else: ax.set_ylim(0,max(peaks)*1.2)
        for k,arch in enumerate(NETWORKS[1:],1):
            ax.annotate(mark(tests[arch]),(k,peaks[k]),xytext=(0,4),textcoords='offset points',ha='center',color='.4')
        ax.set_xticks(range(4),NAMES)
        style(ax,letter,title,label)
    cutoff=pd.read_csv(DATA/'cutoff_accuracy_flexibility_per_seed.csv')
    ds=pd.read_csv(DATA/'original_cutoff_tests.csv')
    rw=pd.read_csv(DATA/'rewiring_accuracy_flexibility_per_seed.csv')
    rt=pd.read_csv(DATA/'original_rewiring_and_target_tests.csv')
    row_heading(279,'TIN connectivity cutoff',detail='2 μm is the primary cutoff.')
    d,e,f=[axes(i,335,116) for i in range(3)]
    cutoff_panel(d,cutoff,'accuracy',ds,'D','Accuracy','Accuracy',local_key=True)
    grouped_tpn_panel(e,'E',*readouts('E'))
    intact_cutoff_modulation(f,cutoff)
    d.legend(handles=arm_keys,loc='lower center',bbox_to_anchor=(.5,1.00),
             ncol=2,fontsize=7.6,handlelength=1.15,columnspacing=1.1,borderaxespad=.15)

    row_heading(516,'Rewiring of TIN connections')
    g=axes(0,572,115);h=axes(1,572,115)
    rewiring_accuracy_by_stimulus(g,rw,rt)
    grouped_tpn_panel(h,'H',*readouts('H'))

    independent=pd.read_csv(DATA/'independent_rewiring.csv')
    spans=independent.pivot(index='seed',columns='rate',values='span')
    if spans.index.tolist()!=list(range(416,431)): raise ValueError('Expected follow-up seeds 416–430')
    stats=[]
    for rate in RATES[1:]:
        test=effect(spans[rate]-spans[0])
        stats.append(dict(endpoint='flexibility', control=REWIRES[rate], p_bonferroni29=min(1,29*test['p'])))
    i=axes(2,572,115)
    rewiring_modulation(i,independent,pd.DataFrame(stats),'I','Flexibility',True,'Independent seeds (n = 15)')
    i.set_xticks(range(5),['0 (ref.)','1','2','5','10'])
    j=fig.add_axes((.35,(height-746-110)/height,.32,110/height))
    target_gradient(j)
    j.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(.5))
    notes=[
        'Dots are computational seeds. Bars show means and 95% t intervals. I uses seeds 416–430. All other panels use seeds 1–15.',
        'SNR = stimulus AUC (13–30 s) / baseline AUC (0–13 s). B and E average five nonzero noise levels. H averages 0.01 and 0.05.',
        'E and H compare TPN-E with TPN-O at each stimulus and graph (Holm-14 and Holm-10). At 0.01 the intact target baseline spikes occurred only at initialization.',
        'A–C compare each network with TIN. D compares intact with TIN ablation. 4* includes 12 rule-based changes to the 4 μm probabilities.',
        'F tests the intact modulation span against zero. G and I compare with 0% rewiring. I uses a 29-fold Bonferroni correction.',
        'J permutes paired SL/DL thresholds within e-TIN, i-TIN and pooled TPN cells. Each seed averages three shuffles per nonzero level.',
        'Adjusted P: ns ≥ .05, * < .05, ** < .01, *** < .001, **** < .0001.'
    ]
    for y,note in zip(np.linspace(891,949,len(notes)),notes):
        fig.text(.045,1-y/height,note,fontsize=7.5,va='center')
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out)
    plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('results/Figure6/Figure6_A-J.pdf'))
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':9,'pdf.fonttype':42,'axes.linewidth':.85,'hatch.linewidth':.55})
    parser.add_argument("--data",type=Path,default=DATA,help="Released tables or tables from rebuild_tables.py")
    args=parser.parse_args()
    analysis.DATA=DATA=args.data
    render(args.out)
