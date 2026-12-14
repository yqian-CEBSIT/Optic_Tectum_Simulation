"""Plot the revised model panels from per-seed results. Times are in seconds."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
E, O, GRAY = "#ed7418", "#148abb", "#858585"
DL, SL = "#aa7429", "#427eab"
MODES = ["0", "1", "2", "3", "4"]
LEVELS = [0, .01, .05, .1]
BLOCKS = ["none", "TPN_E", "TPN_O", "e_TIN", "i_TIN"]
BLOCK_NAMES = ["None", "TPN-E", "TPN-O", "e-TIN", "i-TIN"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .8,
    "xtick.major.size": 3, "ytick.major.size": 3, "axes.labelpad": 4})

def label(ax, panel, title):
    ax.text(-.17, 1.12, panel, transform=ax.transAxes, fontsize=14, weight="bold")
    ax.set_title(title, fontsize=10, pad=10)

def bar(ax, x, y, color, fill="white"):
    points = np.asarray(y)
    ax.bar(x, points.mean(), width=.64, facecolor=fill, edgecolor=color, lw=1.2)
    ax.scatter(x+np.linspace(-.17,.17,len(points)), points, s=10, facecolors="white",
               edgecolors=color, lw=.6, zorder=3)
    ax.errorbar(x, points.mean(), yerr=points.std(ddof=1)/np.sqrt(len(points)),
                fmt="none", ecolor="#222222", elinewidth=.8, capsize=2, zorder=4)

def figure5(bmd, ij, out):
    fig = plt.figure(figsize=(10.5,3.95))
    fig.subplots_adjust(left=.06, right=.986, bottom=.33, top=.76, wspace=.57)
    ax, ai, aj = fig.subplots(1,3,gridspec_kw={"width_ratios":[1.22,1,1]})
    right = ax.twinx()
    right.spines["right"].set_visible(True)
    label(ax,"D","Graded 5-HT drive · 16° BMD")
    curves = []
    graded = bmd[bmd.panel=="5D"].groupby("mode")
    for col,axis,c,name,mark in [("E_fold",ax,E,"TPN-E","o"),("O_fold",ax,O,"TPN-O","o"),
                                 ("PI",right,"#282828","PI","s")]:
        agg = graded[col].agg(["mean","sem"]).loc[MODES]
        line = axis.errorbar(range(5),agg["mean"],yerr=agg["sem"],c=c,marker=mark,ms=3.2,
                             lw=1.25,elinewidth=.7,capsize=1.7,label=name)
        curves.append(line)
    ax.set(ylabel="TPN activity / Normal AUC",ylim=(0,5),yticks=range(6),xticks=range(5),
           xticklabels=["DL","DL-rich","Normal","SL-rich","SL"])
    ax.tick_params(axis="x",labelsize=7.3)
    right.set(ylabel="Preference index",ylim=(-1,1),yticks=[-1,-.5,0,.5,1])
    right.axhline(0,lw=.6,c=".8",ls=":",zorder=0)
    ax.legend(handles=curves,frameon=False,ncol=3,loc="upper center",fontsize=7,
              handlelength=1.3,columnspacing=.9)
    for axis,task,title,target,activation,c,p in [(ai,"looming","Looming","TPN-E","DL",E,"J"),
                                                   (aj,"smd","SMD","TPN-O","SL",O,"K")]:
        label(axis,p,f"{title}-evoked {target}")
        for cond,col,name in [("stimulus_only",c,f"With {activation} activation"),
                              ("control",GRAY,f"Without {activation} activation")]:
            subset = ij[(ij.task==task)&(ij.condition==cond)]
            g = subset.groupby("noise").snr_vs_clean_control.agg(["mean","sem"]).loc[LEVELS]
            axis.errorbar(range(4),g["mean"],yerr=g["sem"],c=col,ecolor="#333333",
                          marker="o",ms=2.6,lw=1.5,elinewidth=.65,capsize=2,label=name)
        axis.set(ylabel="Fold of SNR",xlabel="Input noise level",xticks=range(4),
                 xticklabels=["0","0.01","0.05","0.1"],ylim=(0,8.9 if task=="looming" else 3.9))
        axis.axhline(1,lw=.65,c=".65",ls=":",zorder=0)
        axis.legend(frameon=False,fontsize=7,loc="upper right",handlelength=1.3,
                    borderaxespad=.1,labelspacing=.25)
    fig.text(.06,.13,"D   TPN folds use the same seed’s Normal AUC. PI = (E − O)/(E + O) from unscaled AUCs. Mean ± SEM, 10 networks.",fontsize=8)
    fig.text(.06,.073,"J, K   5-HT is active only at 15–30 s. Both curves use the unactivated, zero-noise SNR of the same seed as reference. Mean ± SEM, 5 networks.",fontsize=8)
    fig.text(.06,.023,"D uses the processed 16° layer traces calibrated to S6D/E. J and K use the Figure 3 Looming and SMD recordings.",fontsize=8)
    fig.savefig(out/"Figure5_D_J_K.pdf")
    plt.close(fig)

def s6_statistics(d, out):
    normal = d[d["mode"]=="2"].set_index("seed").sort_index()
    tests = []
    for key, activation in [("0","DL"),("4","SL")]:
        g = d[d["mode"]==key].set_index("seed").sort_index()
        assert g.index.equals(normal.index)
        for panel,metric,delta in [("C","E_fold",g.E_fold-1),("C","O_fold",g.O_fold-1),
                                   ("D","PI",g.PI-normal.PI)]:
            tests.append((panel,activation,metric,wilcoxon(delta,method="exact").pvalue))
    table = pd.DataFrame(tests,columns=["panel","activation","metric","p_two_sided"])
    for _,rows in table.groupby("panel"):
        order = rows.sort_values("p_two_sided")
        table.loc[order.index,"p_Holm"] = np.minimum(1,np.maximum.accumulate(
            order.p_two_sided.to_numpy()*np.arange(len(rows),0,-1)))
    table.to_csv(out/"S6CD_statistics.csv",index=False)
    return table.set_index(["panel","activation","metric"]).p_Holm

def stars(p):
    return "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "ns"

def figure_s6(book, bmd, traces, out):
    d = bmd[bmd.panel=="5D"]
    blocks = bmd[bmd.panel=="S6E"]
    p = s6_statistics(d,out)
    fig = plt.figure(figsize=(10.6,6.55))
    layout = fig.add_gridspec(2,1,left=.08,right=.98,bottom=.19,top=.90,hspace=.77,height_ratios=[1,1])
    top = layout[0].subgridspec(1,4,width_ratios=[1.28,1,1,1],wspace=.45)
    bottom = layout[1].subgridspec(1,3,width_ratios=[1,.94,1.74],wspace=.50)
    a = fig.add_subplot(top[0])
    label(a,"A","16° BMD · model input")
    calcium = pd.read_excel(book, header=None, names=['Time', 'RGC_SO', 'RGC_S12', 'RGC_S34', 'RGC_S56', 'RGC_SGC', 'RGC_SAC'], sheet_name="smoothed_repaired")
    offsets = np.arange(5,-1,-1)*.52
    a.axvspan(0,15,color=".94")
    for col,offset in zip(calcium.columns[1:],offsets):
        a.plot(calcium.Time-30,calcium[col]+offset,c="#222222",lw=.8)
    a.set(xlim=(-6,27),ylim=(-.07,3.30),xticks=[0,15],yticks=offsets,
          yticklabels=[s.removeprefix("RGC_") for s in calcium.columns[1:]],xlabel="Time from onset (s)")
    a.tick_params(axis="y",length=0); a.spines["left"].set_visible(False)
    a.plot([-4.5,-4.5],[2.80,3.2],lw=1,c=".15")
    a.text(-3.7,3.0,"0.4 ΔF/F₀",va="center",fontsize=6.5)
    # Relative to peaks digitized from submitted S6B, the model peaks about
    # three seconds earlier. Report measured offsets and plot the unshifted clock.
    peaks = []
    submitted = {"Normal":18.79746835443038,"DL":19.3125,"SL":18.1875}
    for j,cond in enumerate(["Normal","DL","SL"]):
        ax = fig.add_subplot(top[j+1])
        label(ax,"B" if j==0 else "",cond if j==0 else cond+" activation")
        g = traces[(traces.condition==cond)&traces.time_from_onset_s.between(-10,30)].sort_values("time_from_onset_s")
        cols = ["TPN_E_Hz","TPN_O_Hz"]
        scale = g[cols].to_numpy().max()
        ax.axvspan(0,15,color=".94")
        for key,c in zip(cols,[E,O]):
            ax.plot(g.time_from_onset_s,g[key]/scale,color=c,lw=1)
        dom = cols[int(cond=="SL")]
        peak = g.loc[g[dom].idxmax(),"time_from_onset_s"]
        peaks.append((cond,dom,peak,submitted[cond],peak-submitted[cond]))
        ax.set(xlim=(-10,30),ylim=(0,1.07),xticks=[0,15,30],yticks=[0,.5,1],
               xlabel="Time from onset (s)")
        if j==0: ax.set_ylabel("Normalized rate")
    pd.DataFrame(peaks,columns=["condition","pathway","rerun_peak_s","submitted_peak_estimate_s",
                                "rerun_minus_submitted_s"]).to_csv(out/"S6B_peak_times.csv",index=False)
    fig.legend(handles=[Line2D([],[],color=c,label=k) for c,k in [(E,"TPN-E"),(O,"TPN-O")]],
               loc="upper right",bbox_to_anchor=(.985,.994),ncol=2,frameon=False,fontsize=8)
    c,dax,eax = [fig.add_subplot(cell) for cell in bottom]
    label(c,"C","Pathway response")
    for i,(mode,act) in enumerate([("0","DL"),("4","SL")]):
        group = d[d["mode"]==mode]
        for j,(key,color) in enumerate([("E_fold",E),("O_fold",O)]):
            pos = i*2.65+j
            bar(c,pos,group[key],color)
            c.text(pos,group[key].max()+.12,stars(p["C",act,key]),ha="center",fontsize=8)
    c.axhline(1,color=".5",lw=.7,ls=":")
    c.set(ylabel="AUC / Normal AUC",xticks=[.5,3.15],xticklabels=["DL","SL"],ylim=(0,3.6))
    label(dax,"D","Pathway preference")
    for pos,(mode,act,color) in enumerate([("2","Normal","#666666"),("0","DL",DL),("4","SL",SL)]):
        vals = d.loc[d["mode"]==mode,"PI"]
        bar(dax,pos,vals,color)
        if act!="Normal":
            y=vals.max()+.07 if vals.mean()>0 else vals.min()-.17
            dax.text(pos,y,stars(p["D",act,"PI"]),ha="center",fontsize=8)
    dax.set(ylabel="Preference index",xticks=range(3),xticklabels=["Normal","DL","SL"],ylim=(-1,1))
    label(eax,"E","Blocking 5-HT action by target")
    palette = ["#ffffff","#f6c8b8","#b6dfef","#e7b8eb","#c9e9c9"]
    for i,act in enumerate(["DL","SL"]):
        for j,(block,fill) in enumerate(zip(BLOCKS,palette)):
            group = blocks[(blocks["mode"]==act)&(blocks.block==block)]
            bar(eax,i*6+j,group.PI,[DL,SL][i],fill)
    eax.set(ylabel="Preference index",ylim=(-1,1),xticks=[2,8],xticklabels=["DL activation","SL activation"])
    for ax in (dax,eax): ax.axhline(0,ls=":",c=".5",lw=.7)
    eax.legend(handles=[Patch(facecolor=fill,edgecolor=".4",label=k) for k,fill in zip(BLOCK_NAMES,palette)],
               loc="upper center",bbox_to_anchor=(.5,-.13),frameon=False,ncol=5,fontsize=6.8,
               columnspacing=.65,handlelength=1)
    fig.text(.08,.089,"A shows the six processed model inputs. Layer gains were calibrated to submitted S6D/E. B averages five networks. Shading marks the 15 s stimulus.",fontsize=8)
    fig.text(.08,.046,"C–E show paired networks (n = 10), mean ± SEM. C tests fold against 1 and D tests PI against Normal (two-sided signed-rank, Holm within panel).",fontsize=8)
    fig.savefig(out/"FigureS6_A-E.pdf")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"results")
    parser.add_argument("--workbook",type=Path,default=HERE/"inputs/BD_16.xlsx")
    args=parser.parse_args()
    bmd=pd.read_csv(args.out/"BMD_per_seed.csv",dtype={"mode":str})
    ij=pd.read_csv(args.out/"IJ_per_seed.csv")
    traces=pd.read_csv(args.out/"S6B_mean_traces.csv")
    activated=ij[ij.condition=="stimulus_only"]
    metrics=["stimulus_auc_vs_same_noise_control","baseline_auc_vs_same_noise_control",
             "snr_vs_same_noise_control","snr_vs_clean_control"]
    summary=activated.groupby(["task","noise"])[metrics].agg(["mean","sem"])
    summary.columns=["_".join(x) for x in summary.columns]
    summary["n_pairs"]=activated.groupby(["task","noise"]).size()
    summary["n_snr_increased"]=activated.groupby(["task","noise"]).snr_vs_same_noise_control.apply(lambda v:(v>1).sum())
    summary.to_csv(args.out/"IJ_summary.csv")
    figure5(bmd,ij,args.out)
    figure_s6(args.workbook,bmd,traces,args.out)

if __name__=="__main__":
    main()
