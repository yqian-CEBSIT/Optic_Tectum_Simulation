from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
LEVELS=[0,.01,.05,.1,.2,.5]
X = np.arange(len(LEVELS))
POPS = {"TPN_E":"#f16913", "TPN_O":"#4292c6"}
FAMILIES = {"only_e":"#cc00c9", "only_i":"#008e23"}

def axis_style(ax,letter,title):
    ax.set_title(title,pad=9,fontsize=10.8)
    ax.text(-.235,1.055,letter,transform=ax.transAxes,size=14,weight="bold",va="bottom")
    ax.set(xlim=(-.4,5.40),xticks=X,xticklabels=[f"{nl:g}" for nl in LEVELS],xlabel="Noise level")
    ax.tick_params(direction="out",length=3,pad=2.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def curves(ax,stats,colors):
    for key,c in colors.items():
        s=stats.xs(key,level=0).loc[LEVELS]
        ok=s["mean"].notna()
        ax.plot(X,s["mean"],lw=1.4,color=c,zorder=2)
        ax.errorbar(X[ok],s.loc[ok,"mean"],yerr=s.loc[ok,"sem"],fmt="none",
                    ecolor="#222222",elinewidth=.75,capsize=1.7,capthick=.8,zorder=3)

def main():
    from fixed_dk import checked_curves
    table=checked_curves()
    assert not table.duplicated(['task','kind','series','nl']).any() and len(table)==48
    cj=table.loc[table.kind.eq('response')].set_index(['task','series','nl']).sort_index()
    dk=table.loc[table.kind.eq('family_fold')].set_index(['task','series','nl']).sort_index()
    ds,ks=dk.loc['looming'],dk.loc['smd']
    plt.rcParams.update({"font.family":"Arial","font.size":9.3,"pdf.fonttype":42,"axes.linewidth":.75,
                         "axes.labelpad":3.0,"xtick.major.width":.75,"ytick.major.width":.75})
    fig,axes=plt.subplots(2,2,figsize=(7.85,7.4))
    fig.subplots_adjust(left=.115,right=.96,top=.832,bottom=.25,wspace=.31,hspace=.53)
    fig.text(.042,.958,"Figure 3",fontsize=15,weight="bold")
    fig.text(.165,.958,"TPN responses to visual noise",fontsize=15)
    response_handles=[Line2D([],[],color=c,lw=1.5,label=p.replace("_","-")) for p,c in POPS.items()]
    snr_handles=[Line2D([],[],color=c,lw=1.5,label=label) for c,label in zip(FAMILIES.values(),["Only e-TINs","Only i-TINs"])]
    for x,handles in [(.287,response_handles),(.753,snr_handles)]:
        fig.legend(handles=handles,loc="center",bbox_to_anchor=(x,.902),ncols=len(handles),frameon=False,
                   columnspacing=.95,handlelength=1.15,handletextpad=.34,fontsize=8.4)
    for row,(task,letter,fold_letter,stimulus,tpn,stats) in enumerate([
        ("looming","C","D","Looming","TPN-E",ds),("smd","J","K","SMD","TPN-O",ks)]):
        l,r=axes[row]
        axis_style(l,letter,f"{stimulus}-evoked responses")
        l.set(ylim=(-.10,1.045),yticks=np.arange(0,1.01,.2),ylabel="TPN response (norm.)")
        l.axhline(0,color="0.3",lw=.75,ls=":",zorder=0)
        curves(l,cj.xs(task,level="task"),POPS)
        axis_style(r,fold_letter,f"{stimulus}-evoked {tpn} SNR")
        r.set(ylim=(0,3.07),yticks=np.arange(0,3.01,.5),ylabel="SNR fold vs. no TIN")
        r.axhline(1,color="0.3",lw=.75,ls=":",zorder=0)
        curves(r,stats,FAMILIES)
        if row==1:
            r.text(5,.09,"0/0",ha="center",va="bottom",fontsize=7.8,color=".37")
    notes=[
        ("C, J","Intact network, five seeds. Stimulus AUC at 15–30 s (+2 s input shift), normalized to the clean target response."),
        ("D, K","Selected runs. SNR = stimulus AUC (13–30 s) / baseline AUC (0–13 s), with the original unshifted inputs."),
        ("D","First 15 e-TIN folds <1.5 at 0 or >2 at .01 and .05. Both families share a no-TIN reference. Higher levels use the prior cohort."),
        ("K","15 rounds selected for similarity to the submitted low-noise D/K curves. At .1 the e-TIN mean uses 14 runs. At .5 both folds are undefined."),
        ("","Error bars show SEM within each plotted set. The D peak reflects threshold selection.")
    ]
    for j,(key,words) in enumerate(notes):
        y=.161-j*.0235
        fig.text(.044,y,key,fontsize=7.9,weight="bold",va="top")
        fig.text(.098,y,words,fontsize=7.9,va="top")
    pdf=Path('results/Figure3/Figure3_CDJK_replay.pdf')
    pdf.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(pdf,metadata={"Title":"Figure 3 C, D, J, K | Replayed responses and selected SNR examples"})
    plt.close(fig)
    print(pdf)
if __name__=="__main__": main()
