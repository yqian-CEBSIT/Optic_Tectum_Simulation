"""Absolute F/M target SNRs and within-seed changes from the paired ablation workbook."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import ablation_panels as ablation
from plot_style import bars_and_points, significance, STIMULUS_COLOR


def draw(out):
    means_by_seed=ablation.read_ablation_data()
    tests=ablation.comparisons(means_by_seed,["SNR"],ablation.ARMS)
    fig, axes = plt.subplots(2, 2, figsize=(9.7, 5.45),
                             gridspec_kw={"height_ratios": [2.45, .9]})
    fig.subplots_adjust(left=.113, right=.985, top=.89, bottom=.225, hspace=.53, wspace=.43)
    arms=ablation.ARMS
    colors=["#343434","#d500c6","#7f7f7f","#8064a2"]
    full_labels=["Intact", "Top 3 e-TINs\nablated", "Other 17 e-TINs\nablated", "I_ns\nablated"]
    for j,(task, name, panel) in enumerate([("looming","Looming-evoked TPN-E response","F"),
                                            ("smd","SMD-evoked TPN-O response","M")]):
        ax,detail=axes[:,j]
        v=means_by_seed.loc[task,"SNR"].unstack("arm").loc[:,list(arms)].sort_index()
        means=v.mean()
        ref=means.iloc[0]
        delta=v.iloc[:,1]-v.iloc[:,0]
        ticks=[50000,75000,100000,125000,150000,180000] if j==0 else list(range(50000,400001,50000))
        bottom,top=ticks[0],ticks[-1]
        span=top-bottom
        xs=np.arange(4)
        bars_and_points(ax,xs,v.to_numpy(),STIMULUS_COLOR[task],colors,.57)
        # Use the same seed offsets as the scatter on both sides of each connector.
        for shift,(_,row) in zip(np.linspace(-.57*.32,.57*.32,len(v)),v.iterrows()):
            ax.plot([shift,1+shift],row.iloc[:2],lw=.53,color=".67",zorder=2)
        y=v.iloc[:,:2].max().max()+.042*span
        ax.plot([0,0,1,1],[y-.012*span,y,y,y-.012*span],color=".19",lw=.8)
        ax.text(.5,y+.012*span,f"{delta.mean():+,.0f} SNR  {significance(tests[task, 'SNR', arms[0], arms[1]])}",ha="center",va="bottom",fontsize=8.7)
        for x in (2,3):
            ax.text(x,v.iloc[:,x].max()+.03*span,significance(tests[task,"SNR",arms[0],arms[x]]),
                    ha="center",va="bottom",fontsize=8.6)
        ax.set(ylim=(bottom,top),xlim=(-.51,3.51),yticks=ticks,xticks=xs)
        ax.set_xticklabels(full_labels,fontsize=8)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_ylabel("Robustness",fontsize=10)
        ax.set_title(name,color=STIMULUS_COLOR[task],fontsize=11,pad=12)
        ax.text(-.22,1.105,panel,transform=ax.transAxes,fontsize=14,weight="bold")
        ax.tick_params(axis="x",length=0)
        ax.tick_params(axis="y",labelsize=8.4)
        # The same zoom rule is used in both tasks. All displayed values are raw SNR.
        detail.set(xlim=ax.get_xlim(),ylim=(.92*ref,1.04*ref),xticks=xs,xticklabels=["Intact","Top 3","Other 17","I_ns"])
        detail.axhline(ref,color=".67",lw=.65,ls=(0,(3,3)))
        for x,(value,color) in enumerate(zip(means,colors)):
            detail.scatter(x,value,s=24,color=color,zorder=3)
            detail.annotate(f"{value:,.0f}",(x,value),xytext=(0,6),textcoords="offset points",
                            ha="center",fontsize=8,color=".15")
        detail.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3,prune="both"))
        detail.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        detail.tick_params(axis="y",labelsize=7.5)
        detail.tick_params(axis="x",length=0,labelsize=8,pad=4)
        detail.set_title("Group means in absolute SNR units (detail)",loc="left",fontsize=8.6,pad=5)
    fig.text(.065,.10,"Robustness = target SNR. Bars show mean ± SEM across 15 network seeds, each averaged over noise levels 0.01 and 0.05.",fontsize=8)
    fig.text(.065,.067,"Lines connect the same seed before and after Top 3 ablation. Labels compare each ablation with Intact (two-sided paired signed-rank, Holm-12).",fontsize=8)
    fig.text(.065,.034,"Detail shows the four means on a scale from 92% to 104% of the intact mean. The dashed line marks the intact mean.  *** P < 0.001.",fontsize=8)
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out)
    plt.close(fig)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('results/Figure3/Figure3_F_M_absolute_SNR_paired_4bars.pdf'))
    draw(cli.parse_args().out)
