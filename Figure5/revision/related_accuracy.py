"""Figure 5H. Compare control accuracy with DL activation for Looming and SL activation for SMD."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
TASKS={'looming':('L','DL',0,'#ff7900'),'smd':('S','SL',1,'#00aaca')}


def rerun(seeds):
    sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'Figure4/replay')]
    from build_figure2_graph import build, notebook_model
    from fixed_graph import rgc_events, simulate, rates
    from flexibility import profiles
    th={(kind,sub):vals for kind,sub,block,vals in profiles(10) if block=='none'}
    rows=[]
    drives={}
    for task,(suffix,_,_,_) in TASKS.items():
        env=notebook_model(ROOT/f'Figure2/Figure2_Simulation_WholeOT_{suffix}.ipynb')
        drives[task]=np.column_stack([np.asarray(env[f'inp{i}']) for i in range(1,7)])
    for seed in seeds:
        g=build(seed)
        for task,(_,active,j,_) in TASKS.items():
            events=rgc_events(g,drives[task])
            for profile,threshold in [('control',th['shared','control']),('notebook',th['notebook',active])]:
                counts=simulate(g,events,threshold)
                e,o=rates(counts,np.diff(g['bounds'])[-2:])[300000:450000].sum(0)*.0001
                rows.append((seed,task,profile,e,o))
    return pd.DataFrame(rows,columns=['seed','task','profile','E_auc','O_auc'])


def draw(data,out):
    fig,ax=plt.subplots(figsize=(4.4,3.1),layout='constrained')
    ticks=[]
    for i,(task,(_,active,j,color)) in enumerate(TASKS.items()):
        trial=data[data.task==task].copy()
        trial['accuracy']=trial[['E_auc','O_auc']].iloc[:,j]/(trial.E_auc+trial.O_auc)
        values=trial.pivot(index='seed',columns='profile',values='accuracy')[['control','notebook']]
        x=np.array([0,1])+3*i
        ax.bar(x,values.mean(),yerr=values.sem(),color='white',edgecolor=color,width=.63,capsize=2)
        ax.plot(x,values.T,c='.60',alpha=.5,lw=.6)
        if len(values)>1:
            p=wilcoxon(values.notebook,values.control,method='exact').pvalue
            y=values.max().max()+.03
            ax.plot(x,[y,y],c='.3',lw=.7)
            ax.text(x.mean(),y,'***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'ns',ha='center')
        ticks.extend([f'{task.upper() if j else "Looming"}\nControl',active+' 5-HT'])
    ax.spines[['top','right']].set_visible(False)
    ax.set(xticks=[0,1,3,4],xticklabels=ticks,ylabel='Accuracy',ylim=(0,1.12),title='H    Stimulus-specific 5-HT activation')
    fig.savefig(out/'Figure5H.pdf')
    plt.close(fig)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--simulate',action='store_true')
    cli.add_argument('--out',type=Path,default=Path('results/Figure5'))
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.simulate:
        data=rerun(range(1,16))
        data.to_csv(args.out/'5H_auc.csv',index=False)
    else:
        data=pd.read_csv(HERE/'results/5H_auc.csv')
    draw(data,args.out)
