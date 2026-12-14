"""Draw the nine computational panels in Figure 6 and a separate response-only control."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import t

import analysis
from analysis import NETWORKS, CUTOFFS, TASKS, REWIRES, revised_panels, target_gradient_data
from paired_statistics import effect, holm

GOLD, BLUE, ORANGE, PURPLE = '#d58e00', '#00abd4', '#ff7300', '#79638c'
STIMULI = ['Looming', 'SMD']
FILLS = ['#afaacf', '#df8f91', '#7dd6c8', '#bbbbbb']
SPAN = 'PI(DL) − PI(SL)'
SNR = r'Robustness ($\times 10^5$)'
XR = 'Rewired TIN–TIN edges (%)'


def mark(p):
    return '****' if p < .0001 else '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'ns'


def bar(ax, x, series, color, width=.62, fill=False, hatch=False):
    vals = np.asarray(series, float)
    if len(vals) != 15 or not np.isfinite(vals).all():
        raise ValueError('Each displayed bar requires 15 seeds')
    mean = vals.mean()
    ci = t.ppf(.975, 14) * vals.std(ddof=1) / np.sqrt(15)
    ax.bar(x, mean, width, fc=color if fill else 'white', ec=color, lw=1.1,
           hatch='////' if hatch else None, zorder=1)
    jitter = ((np.arange(15) * 7 + 5) % 15 / 14 - .5) * width * .66
    ax.scatter(x+jitter, vals, s=10 if fill else 5, facecolor='white',
               edgecolor='#666666' if fill else color, lw=.5, zorder=2)
    ax.errorbar(x, mean, ci, color='black', capsize=2, lw=.8, zorder=3)
    return max(mean+ci, vals.max())


def bracket(ax, x, y, height, p):
    ax.plot([x, y], [height]*2, lw=.75, color='black', clip_on=False)
    ax.annotate(mark(p), ((x+y)/2, height), xytext=(0, 1.5),
                textcoords='offset points', ha='center', fontsize=8)


def block(fig, spec, letter, ylabel, split=False):
    if split:
        pair = spec.subgridspec(1, 2, wspace=.20)
        axes = [fig.add_subplot(pair[0,i]) for i in (0,1)]
    else:
        axes = [fig.add_subplot(spec)]
    axes[0].set_ylabel(ylabel, fontsize=10)
    pos = spec.get_position(fig)
    fig.text(pos.x0-.049, pos.y1+.024, letter, weight='bold', fontsize=13)
    if split:
        axes[1].tick_params(axis='y', labelsize=7)
        for j, ax in enumerate(axes):
            ax.set_xlabel(STIMULI[j], weight='bold', color=[GOLD,BLUE][j], labelpad=2)
        fig.legend([Patch(fc='white',ec=c) for c in (ORANGE,BLUE)], ['TPN-E','TPN-O'],
                   frameon=False, ncol=2, handlelength=1.2, fontsize=8,
                   loc='lower center', bbox_to_anchor=(pos.x0+pos.width/2,pos.y1))
        fig.text(pos.x0+pos.width/2, pos.y0-.061, 'TIN cutoff (µm)' if letter=='E' else XR, ha='center')
        return axes
    return axes[0]


def task_names(ax, centers):
    for j, x in enumerate(centers):
        ax.annotate(STIMULI[j], (x,0), xycoords=ax.get_xaxis_transform(),
                    xytext=(0,-17), textcoords='offset points', va='top',
                    ha='center', color=[GOLD,BLUE][j], weight='bold')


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
    ax.set_ylabel(SPAN)
    ax.set_title('5-HT target-dependent bias (response only)', fontsize=11, pad=10)


def render(out):
    data = analysis.DATA
    values, tests = revised_panels()
    displayed = tests[tests.display].set_index(['panel','key'], verify_integrity=True).p_holm
    out.parent.mkdir(exist_ok=True, parents=True)
    tests.to_csv(out.parent/'BEGHI_tests.csv', index=False)
    values.to_csv(out.parent/'BEGHI_by_seed.csv')
    fig = plt.figure(figsize=(12.2,10))
    layout = fig.add_gridspec(3,3,left=.075,right=.98,top=.937,bottom=.128,wspace=.33,hspace=.53)
    base = pd.read_csv(data/'paired_comparisons_primary_Holm35_secondary_Holm5.csv')
    for j,(panel,table,metric,endpoint,title,limits) in enumerate([
        ('A','accuracy_each_seed_two_tasks_and_equal_mean','two_task_mean','secondary_equal_task_mean','Accuracy',(.75,1)),
        ('B',None,None,None,SNR,(0,3.56)),
        ('C','flexibility_baseline_SL_DL_span','span','flexibility',SPAN,(1.1,1.55))]):
        a = block(fig,layout[0,j],panel,title)
        a.set_ylim(*limits)
        if table:
            obs = pd.read_csv(data/(table+'.csv')).pivot(index='seed',columns='architecture',values=metric)
            pvals = base[base.endpoint==endpoint].set_index('control').p_Holm
        for i, arch in enumerate(NETWORKS):
            series = obs[arch] if table else values[f'B{i}']/1e5
            bar(a,i,series,FILLS[i],fill=True)
            if i:
                p = pvals[arch] if table else displayed['B',f'B{i}']
                bracket(a,0,i,limits[1]-(3.4-i)*(limits[1]-limits[0])*.072,p)
        a.set_xticks(range(4),['TIN','ER','BA','Matrix-\nshuffled'])

    cutoff = pd.read_csv(data/'cutoff_accuracy_flexibility_per_seed.csv')
    cut_tests = pd.read_csv(data/'original_cutoff_tests.csv').set_index(['endpoint','threshold_um'])
    a = block(fig,layout[1,0],'D','Accuracy')
    for j,task in enumerate(TASKS):
        for i,u in enumerate(CUTOFFS):
            x = i+4*j
            arm = cutoff[cutoff.threshold_um==u]
            top = max(bar(a,x+(k-.5)*.4,arm[arm.arm==name][task],[GOLD,BLUE][j],.34,hatch=k==1)
                      for k,name in enumerate(['TIN','no_TIN']))
            bracket(a,x-.2,x+.2,top+.024,cut_tests.loc[('accuracy_'+task,u),'p_holm'])
    a.set_ylim(0,1.1)
    a.set_xticks([0,1,2,4,5,6],['1','2','4*']*2)
    task_names(a,[1,5])
    a.set_xlabel('TIN cutoff (µm)',labelpad=17)
    a.legend([Patch(fc='white',ec='.35',hatch=h) for h in [None,'////']],
             ['With TIN (intact)','Without TIN'],loc='lower center',bbox_to_anchor=(.5,1),
             frameon=False,ncol=2,fontsize=8,handlelength=1.2)
    f = block(fig,layout[1,2],'F',SPAN)
    modulation = cutoff[cutoff.arm=='TIN'].pivot(index='seed',columns='threshold_um',values='span')
    checks = [effect(modulation[u]) for u in CUTOFFS]
    holm(checks)
    for i,u in enumerate(CUTOFFS):
        top = bar(f,i,modulation[u],PURPLE,.55)
        f.text(i,top+.04,mark(checks[i]['p_holm']),ha='center')
    f.set(ylim=(0,1.7),xlabel='TIN cutoff (µm)')
    f.set_xticks(range(3),['1','2','4*'])

    for row,letter,levels in [(1,'E',list(CUTOFFS)),(2,'H',list(REWIRES))]:
        halves = block(fig,layout[row,1],letter,SNR,split=True)
        for j,a in enumerate(halves):
            limit = 2.5 if not j else (7 if letter=='E' else 5)
            a.set_ylim(0,limit)
            for i,level in enumerate(levels):
                tag = str(level)
                ids = ([f'E{j*6+2*i+k}' for k in range(2)] if row==1
                       else [('Hl' if j==0 else 'Hs')+k+tag for k in 'EO'])
                top = max(bar(a,i+(k-.5)*.42,values[name]/1e5,[ORANGE,BLUE][k],.34)
                          for k,name in enumerate(ids))
                key = f'E{3*j+i}' if row==1 else ids[j]
                bracket(a,i-.24,i+.24,top+.037*limit,displayed[letter,key])
            a.set_xticks(range(len(levels)),['1','2','4*'] if row==1 else levels)
            a.tick_params(axis='x',labelsize=8)
    for col,letter,title,limits in [(0,'G','Accuracy',(.60,1)),(2,'I',SPAN,(1.,1.60))]:
        a = block(fig,layout[2,col],letter,title)
        ticks = []
        for j,prefix in enumerate(['Gl','Gs'] if letter=='G' else ['I']):
            for i,rate in enumerate(REWIRES):
                x = i+j*7
                ticks.append(x)
                if not rate:
                    a.axvspan(x-.45,x+.45,color='#eff3f6',zorder=0)
                key = prefix+str(rate)
                top = bar(a,x,values[key],PURPLE if col else [GOLD,BLUE][j])
                if rate:
                    a.annotate(mark(displayed[letter,key]),(x,top),xytext=(0,4),
                               textcoords='offset points',ha='center',fontsize=8)
        a.set_ylim(*limits)
        a.set_xticks(ticks,list(REWIRES)*(1 if col else 2),fontsize=8)
        if not col:
            task_names(a,[2.5,9.5])
        a.set_xlabel(XR,labelpad=17)
        a.set_title('vs. 0%',fontsize=8)
    fig.text(.075,.028,'Means and 95% t intervals across 15 seeds. B, E and H use noise levels 0.01 and 0.05. '
             'E and H compare TPN-E with TPN-O within each condition. 4* includes 12 rule-based revisions.',fontsize=8)
    fig.savefig(out)
    plt.close(fig)
    fig=plt.figure(figsize=(5.5,3.7))
    target_gradient(fig.add_axes([.16,.18,.78,.63]))
    fig.savefig(out.parent/'target_shuffle_response.pdf')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('results/Figure6/Figure6_A-I.pdf'))
    parser.add_argument('--data',type=Path,default=analysis.DATA)
    args=parser.parse_args()
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.linewidth':.85,'hatch.linewidth':.55,
                         'axes.spines.top':False,'axes.spines.right':False})
    analysis.DATA=args.data
    render(args.out)
