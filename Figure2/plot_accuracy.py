"""Draw Figure 2 E, G/H and J/K from paired, per-cell evoked AUCs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# The paper_order CSVs transcribe the displayed F/I labels, independently of simulated AUC.
DATA = Path(__file__).with_name('verified_results_20261130')
COLORS = {'looming':'#ff7900','smd':'#00aaca'}
POP = {'looming':'TPN-E','smd':'TPN-O'}


def bars(ax,values,colors,labels,positions,pairs):
    for j,column in enumerate(values):
        v=values[column].to_numpy()
        x=positions[j]
        ax.bar(x,v.mean(),width=.64,color='white',edgecolor=colors[j],linewidth=1.35)
        ax.scatter(x+np.linspace(-.18,.18,len(v)),v,s=10,facecolor='white',edgecolor=colors[j],linewidth=.6)
        ax.errorbar(x,v.mean(),v.std(ddof=1)/np.sqrt(len(v)),fmt='none',ecolor='.2',capsize=2)
    ax.set_xticks(positions,labels,fontsize=8)
    for a,b,p in pairs:
        y=max(values.iloc[:,[a,b]].max())*1.08
        ax.plot([positions[a],positions[b]],[y,y],color='.3',lw=.7)
        stars='***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'ns'
        ax.text((positions[a]+positions[b])/2,y,stars,ha='center',va='bottom')
    ax.spines[['top','right']].set_visible(False)


def draw(out):
    raw=pd.read_csv(DATA/'notebook_all_seed_accuracy_and_AUC_original_definition.csv').query("window=='nominal'")
    tests=pd.read_csv(DATA/'notebook_E_G_J_primary4_accuracy_tests_Holm.csv').set_index(['task','comparison'])
    folds=pd.read_csv(DATA/'notebook_H_K_primary2_between_pathway_fold_tests_Holm.csv').set_index('task')
    fig,axes=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    axes[1,0].remove()
    paired=[]
    for i,(task,color) in enumerate(COLORS.items()):
        sub=raw[raw.task==task]
        e=sub.pivot(index='seed',columns='condition',values='E_auc_spikes_per_cell')
        o=sub.pivot(index='seed',columns='condition',values='O_auc_spikes_per_cell')
        acc=(e if task=='looming' else o)/(e+o)
        reference=sub.pivot(index='seed',columns='condition',values='accuracy').loc[acc.index,acc.columns]
        np.testing.assert_allclose(acc,reference)
        paired.extend([acc.intact.rename(task),acc.no_TIN.rename(task+'_no_TIN')])
        ax=axes[i,1]
        bars(ax,acc[['specific','nonspecific']],[color]*2,['Specific','Non-specific'],[0,1],
             [(0,1,tests.loc[task,'nonspecific minus specific'].p_holm)])
        ax.set(title=('G' if i==0 else 'J')+'   '+task.capitalize()+' · '+POP[task],ylabel='Accuracy',ylim=(0,1.12))
        ax=axes[i,2]
        ratio=pd.DataFrame({'TPN-E':e.specific/e.intact,'TPN-O':o.specific/o.intact})
        bars(ax,ratio,list(COLORS.values()),ratio.columns,[0,1],[(0,1,folds.loc[task].p_holm)])
        ax.axhline(1,color='.55',ls=':',lw=.8)
        ax.set(title=('H' if i==0 else 'K')+'   Specific ablation',ylabel='After / before')
    ax=axes[0,0]
    bars(ax,pd.concat(paired,axis=1),[COLORS['looming']]*2+[COLORS['smd']]*2,
         ['With TIN','Without','With TIN','Without'],[0,1,2.7,3.7],
         [(0,1,tests.loc['looming','intact minus no_TIN'].p_holm),(2,3,tests.loc['smd','intact minus no_TIN'].p_holm)])
    ax.set(title='E   Looming  /  SMD',ylabel='Accuracy',ylim=(0,1.12))
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out)
    plt.close(fig)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('results/Figure2/Figure2_EGHJK.pdf'))
    draw(cli.parse_args().out)
