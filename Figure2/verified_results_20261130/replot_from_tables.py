"""Portable plotting only: keep next to all_plotted_values_15seeds.csv and paired_statistics_Holm4.csv.
Requires Python, NumPy, pandas, matplotlib. Does not rerun BrainPy or alter data.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'pdf.fonttype':42})

COND = ['intact', 'specific', 'nonspecific', 'top1_I_ns']

COLOR = {'looming': '#ff7800', 'smd': '#00b5e2'}

DOT = {'intact': '#999999', 'specific': '#00bb00', 'nonspecific': '#999999', 'top1_I_ns': '#8064a2'}

def bracket(ax, x1, x2, y, h, p):
    ax.plot([x1, x1, x2, x2], [y,y+h,y+h,y], color='.25', lw=.7)
    stars = '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'ns'
    ax.text((x1+x2)/2, y+h+.003, stars, ha='center', va='bottom', fontsize=9)

def draw(ax, q, task, tests, annotation=True):
    for x, cond in enumerate(COND):
        values = q[(q.task==task) & (q.condition==cond)].sort_values('seed').accuracy.to_numpy()
        assert values.shape == (15,)
        ax.bar(x, values.mean(), width=.59, facecolor='white', edgecolor=COLOR[task], lw=1.25)
        ax.scatter(x+np.linspace(-.18,.18,15), values, s=19, facecolors='white', edgecolors=DOT[cond], lw=.8, zorder=3)
        ax.errorbar(x, values.mean(), yerr=values.std(ddof=1)/np.sqrt(15), color='black', capsize=2, lw=.7, zorder=4)
    ax.set_xticks(range(4), ['Intact','Specific\nablation','Non-specific\nablation','Top1 I_ns\nablation'])
    ax.set_ylabel('Accuracy')
    ax.set_ylim(.6, 1.17 if annotation else 1.03)
    ax.set_yticks([.6,.7,.8,.9,1.])
    ax.set_xlim(-.6,3.6)
    ax.set_title('Looming-evoked TPN-E response' if task=='looming' else 'SMD-evoked TPN-O response',
                 color=COLOR[task], pad=14, fontsize=10)
    if annotation:
        for left,right,x1,x2,y in [('intact','top1_I_ns',0,3,1.095), ('top1_I_ns','specific',1,3,1.005)]:
            p = tests[(tests.task==task)&(tests.comparison==left+' minus '+right)].p_holm.iloc[0]
            bracket(ax,x1,x2,y,.014,p)

def plot(q, tests):
    dest = Path('results/Figure2/Top1')
    dest.mkdir(parents=True,exist_ok=True)
    for annotation in [False, True]:
        suffix = '_with_statistics' if annotation else ''
        fig, axs = plt.subplots(1,2,figsize=(8.8,3.8))
        fig.subplots_adjust(left=.075,right=.985,bottom=.25,top=.80,wspace=.29)
        for i, task in enumerate(['looming','smd']):
            draw(axs[i],q,task,tests,annotation)
            axs[i].text(-.15,1.07,'A' if i==0 else 'B',transform=axs[i].transAxes,fontsize=12,weight='bold')
        fig.savefig(dest/f'Figure2_Top1_I_ns_Looming_SMD{suffix}.png',dpi=350)
        fig.savefig(dest/f'Figure2_Top1_I_ns_Looming_SMD{suffix}.pdf')
        plt.close(fig)
        for task in ['looming','smd']:
            fig, ax = plt.subplots(figsize=(4.65,3.7))
            fig.subplots_adjust(left=.15,right=.98,bottom=.25,top=.79)
            draw(ax,q,task,tests,annotation)
            fig.savefig(dest/f'Figure2_Top1_I_ns_{task}{suffix}.png',dpi=400)
            fig.savefig(dest/f'Figure2_Top1_I_ns_{task}{suffix}.pdf')
            plt.close(fig)
if __name__=='__main__':
    data=pd.read_csv(O/'all_plotted_values_15seeds.csv')
    tests=pd.read_csv(O/'paired_statistics_Holm4.csv')
    assert data.groupby(['task','condition']).seed.nunique().eq(15).all()
    assert data.window.eq('nominal').all() and data.start_s.eq(30).all() and data.end_s.eq(45).all()
    plot(data,tests)
