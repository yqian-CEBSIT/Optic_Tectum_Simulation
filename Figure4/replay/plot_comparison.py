"""Draw a compact panel-by-panel comparison from the released matched-seed results."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

HERE=Path(__file__).resolve().parent
COL=['#222222','#a56519','#1678a2']
LABEL=['Submitted figure (approx.)','Notebook thresholds','Table S3 thresholds']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})

def compare(ax,d,items,ref):
    x=np.arange(len(items))
    for j,(profile,dx) in enumerate(zip(['paper','notebook','methods'],[-.18,0,.18])):
        means=[];errors=[]
        for a,b,m in items:
            v=d.query("activation==@a and block==@b and measure==@m")
            if profile=='paper':
                means.append(v.approx_submitted_value.iloc[0]); errors.append(0)
            else:
                row=v[v.profile.eq('shared' if a=='control' else profile)].iloc[0]
                means.append(row['mean']);errors.append(row['sem'])
        if j:ax.errorbar(x+dx,means,yerr=errors,fmt='o',ms=5,color=COL[j],capsize=3,lw=1)
        else:ax.plot(x+dx,means,'D',ms=4,mfc='white',mec=COL[j])
    ax.axhline(ref,color='.65',lw=.7,ls=':')
    ax.set_xlim(-.56,len(x)-.44)
    ax.set_xticks(x)
    ax.tick_params(length=3)

def main(out,tables):
    c=pd.read_csv(tables/'original_comparison.csv')
    rates=pd.read_csv(tables/'traces_100ms.csv.gz')
    pi=[(a,'none','PI') for a in ['control','DL','SL']]
    fold=[(a,'none',m) for a in ['DL','SL'] for m in ['E_fold','O_fold']]
    with PdfPages(out) as pdf:
        for deg,base,prefix in [(10,'Sheet1','Figure 4'),(16,'smoothed_repaired','Figure S6')]:
            fig=plt.figure(figsize=(9.4,8.1));fig.subplots_adjust(left=.09,right=.98,top=.86,bottom=.12,hspace=.72,wspace=.68)
            gs=fig.add_gridspec(3,6,height_ratios=[1,.98,1])
            fig.suptitle(f'{prefix}  |  {deg}° BMD',x=.09,ha='left',y=.97,fontsize=17,weight='bold')
            arms=['control','DL','SL']
            for j,a in enumerate(arms):
                ax=fig.add_subplot(gs[0,2*j:2*j+2])
                v=rates[(rates.sheet==base)&(rates.activation==a)&rates.profile.isin(['notebook','shared'])&rates.time_s.ge(20)]
                v=v.groupby('time_s')[['E_mean_Hz','O_mean_Hz']].mean()
                v=v/v.to_numpy().max();ax.axvspan(0,15,color='.94')
                for col,color,label in [('E_mean_Hz','#e77c22','TPN-E'),('O_mean_Hz','#00a7cf','TPN-O')]:
                    ax.plot(v.index-30,v[col],lw=1.1,color=color,label=label)
                ax.set_title(('Control' if j==0 else a+' activation'),loc='left')
                ax.set(xlim=(-10,30),ylim=(0,1.08),xlabel='Time from onset (s)')
                if j==0:ax.set_ylabel('Relative firing rate');ax.legend(frameon=False,fontsize=7,loc='upper left')
            panels=['4H','4I','4J'] if deg==10 else ['S6C','S6D','S6E']
            for j,(panel,items,labels,unit) in enumerate(zip(panels[:2],[fold,pi],[['DL\nTPN-E','DL\nTPN-O','SL\nTPN-E','SL\nTPN-O'],['Control','DL','SL']],['AUC fold (vs control)','Preference index'])):
                ax=fig.add_subplot(gs[1,3*j:3*j+3]);compare(ax,c[(c.panel==panel)&(c.sheet==base)],items,1 if j==0 else 0)
                ax.set_xticklabels(labels);ax.set_ylabel(unit);ax.set_title(panel+'  '+('Pathway response' if j==0 else 'Output preference'),loc='left',fontsize=11)
                if j:ax.set_ylim(-1.07,1.09)
            for j,a in enumerate(['DL','SL']):
                bx=fig.add_subplot(gs[2,j*3:j*3+3]);blocks=['none','TPN_E','TPN_O','e_TIN','i_TIN']
                compare(bx,c[(c.panel==panels[-1])&(c.sheet==base)],[(a,b,'PI') for b in blocks],0)
                bx.set_title(panels[-1]+'  '+a+' activation',loc='left',fontsize=11);bx.set_ylim(-1.07,1.09);bx.set_ylabel('Preference index')
                bx.set_xticklabels(['None','TPN-E','TPN-O','e-TIN','i-TIN']);bx.set_xlabel('5-HT action blocked on')
            handles=[plt.Line2D([],[],color=co,marker='D' if k==0 else 'o',ls='',mfc='white' if k==0 else co) for k,co in enumerate(COL)]
            fig.legend(handles,LABEL,loc='upper left',bbox_to_anchor=(.08,.935),ncol=3,frameon=False,fontsize=9)
            fig.text(.09,.035,'Traces average seeds 1–5, with one shared peak per condition in the displayed interval. Points show means ± SEM, seeds 1–10.\nOpen diamonds are read from the axes of the submitted panels. Original trial-level values are unavailable.',fontsize=8)
            pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(9.4,4.9));fig.subplots_adjust(left=.09,right=.98,bottom=.23,top=.79,wspace=.38)
        fig.suptitle('Input and threshold sensitivity',x=.09,ha='left',y=.94,weight='bold',fontsize=15)
        d=c[c.panel.eq('S6D')]
        for sh,color in [('smoothed_repaired','#a56519'),('original_reference','#1678a2')]:
            ys=[];err=[]
            for a,_,_ in pi:
                g=d[d.sheet.eq(sh)&d.activation.eq(a)&d.profile.isin(['notebook','shared'])].iloc[0];ys.append(g['mean']);err.append(g['sem'])
            axs[0].errorbar(range(3),ys,yerr=err,fmt='o-',label=sh,color=color,lw=1,capsize=3)
        axs[0].plot(range(3),[.02,.82,-.64],'D',color='.2',mfc='white',label='Submitted (approx.)')
        axs[0].set_xticks(range(3),['Control','DL','SL']);axs[0].set_title('S6D   16° workbook sheets',loc='left');axs[0].legend(frameon=False,fontsize=7)
        df=pd.read_csv(tables/'per_seed.csv');proxy=df[df.profile.eq('10deg_proxy')].copy();proxy['d']=proxy.activation.astype(float);v=proxy.groupby('d').PI.agg(['mean','sem']).sort_index(ascending=False)
        p=pd.read_csv(HERE/'submitted_plot_estimates.csv');p=p[p.panel.eq('5D')&p.measure.eq('PI')].copy();p['d']=p.activation.astype(float);p=p.set_index('d').loc[v.index]
        axs[1].errorbar(range(5),v['mean'],yerr=v['sem'],fmt='o-',label='10° repository proxy',color='#a56519',capsize=3)
        axs[1].plot(range(5),p.approx_submitted_value,'D:',color='.2',mfc='white',label='8° submitted (approx.)')
        axs[1].set_xticks(range(5),['DL','DL','Normal','SL','SL']);axs[1].set_title('5D   Graded 5-HT drive',loc='left');axs[1].legend(frameon=False,fontsize=8)
        for ax in axs:
            ax.axhline(0,lw=.7,color='.6',ls=':');ax.set_ylim(-1.1,1.1);ax.set_ylabel('Preference index')
        fig.text(.09,.06,'The 10° proxy uses the graded scaling in the repository. Several conditions put a TPN threshold at or below reset.\nThis makes the corresponding output saturate. The original 8° RGC input has not been identified.',fontsize=8.4)
        pdf.savefig(fig);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--tables',type=Path,default=HERE/'results')
    a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True);main(a.out,a.tables)
