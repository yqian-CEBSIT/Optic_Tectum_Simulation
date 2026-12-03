"""Draw the 10-degree BMD component-blocking panel from the ten paired Notebook trials."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BLOCKS = ["none", "TPN_E", "TPN_O", "e_TIN", "i_TIN"]
COLORS = ["#e5e5e5", "#fccebf", "#b4e3f5", "#f7aaf8", "#d3f7d3"]
LABELS = ["Control (no block)", "Block 5-HT action on TPN-E", "Block 5-HT action on TPN-O",
          "Block 5-HT action on e-TIN", "Block 5-HT action on i-TIN"]
CONDITIONS = ["DL", "SL"]
POINT_COLORS = {"DL": "#bc7822", "SL": "#247eaa"}


def source_values():
    cols = ["activation", "block", "seed", "E_AUC", "O_AUC", "PI", "graph_sha256", "counts_sha256"]
    released = pd.read_csv(HERE / "results/per_seed.csv")
    a = (released.query("degrees == 10 and profile == 'notebook'")[cols]
         .set_index(["activation", "block", "seed"]).sort_index())
    expected = pd.MultiIndex.from_product(
        [CONDITIONS, BLOCKS, range(1, 11)], names=a.index.names
    ).sort_values()
    pd.testing.assert_index_equal(a.index, expected)
    assert len(a) == 100 and a.index.is_unique
    assert set(a.index.get_level_values("seed")) == set(range(1, 11))
    assert a.groupby("seed").graph_sha256.nunique().eq(1).all()
    assert (a.E_AUC + a.O_AUC > 0).all()
    pi = (a.E_AUC - a.O_AUC) / (a.E_AUC + a.O_AUC)
    np.testing.assert_allclose(a.PI, pi, atol=1e-14, rtol=0)
    return pi


def draw(output):
    values = source_values()
    # Coordinates of the submitted panel on the embedded 220 dpi Figure 4 plate.
    # Keep the original physical axis dimensions when the PDF is placed at 100%.
    x0, x1, y0, y1 = 21, 578, 15, 308
    w, h = x1 - x0, y1 - y0
    pt = 415.32 / 1269
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial", "DejaVu Sans"],
                         "font.size":4.6, "pdf.fonttype":42, "axes.linewidth":.32,
                         "xtick.major.width":.28, "ytick.major.width":.28, "axes.unicode_minus":True})
    fig = plt.figure(figsize=(w*pt/72, h*pt/72), facecolor="white")
    def xy(x,y):
        return (x-x0)/w, (y1-y)/h
    def text(x,y,label,**kwargs):
        return fig.text(*xy(x,y),label,**kwargs)
    left, bottom = xy(137,279)
    ax = fig.add_axes([left, bottom, (573-137)/w, (279-57)/h])
    centers = {"DL":np.array([175,213,251,289,327]), "SL":np.array([394,432,470,508,546])}
    ax.set(xlim=(137,573), ylim=(-1,1))
    ax.spines[["top","right"]].set_visible(False)
    ax.set_yticks([-1,-.5,0,.5,1],["−1.0","−0.5","0.0","0.5","1.0"])
    ax.tick_params(axis="y", length=2.0, pad=1.5, labelsize=4.4)
    ax.set_xticks([251,470], ["DL_5-HT activation","SL_5-HT activation"])
    ax.tick_params(axis="x", length=0, pad=2.0, labelsize=4.55)
    ax.axhline(0,color="black",lw=.48,ls=(0,(.8,1.4)),zorder=0)
    for activation in CONDITIONS:
        ref = values.loc[(activation,"none")].mean()
        ax.axhline(ref,color="#c3c3c3",lw=.27,ls=(0,(3,2.1)),zorder=0)
        for x,b,color in zip(centers[activation],BLOCKS,COLORS):
            v = values.loc[(activation,b)].sort_index()
            assert v.size == 10
            ax.bar(x,v.mean(),width=25,facecolor=color,edgecolor="black",linewidth=.32,zorder=1)
            ax.scatter(x+np.linspace(-10.2,10.2,len(v)),v,s=1.6,facecolors="none",
                       edgecolors=POINT_COLORS[activation],linewidths=.21,zorder=3)
            ax.errorbar(x,v.mean(),yerr=v.sem(),fmt="none",ecolor="#242424",elinewidth=.27,
                        capsize=.8,capthick=.27,zorder=4)
    text(27,20,"J",size=6.8,fontweight="bold",va="top")
    text(50,169,"Preference",size=6.0,rotation=90,ha="center",va="center")
    text(79,83,"Escape",size=4.45,rotation=90,ha="center",va="center",color=POINT_COLORS["DL"])
    text(79,234,"Orienting",size=4.45,rotation=90,ha="center",va="center",color=POINT_COLORS["SL"])
    for top in [91,247]:
        arrow = FancyArrowPatch(xy(96,169),xy(96,top),transform=fig.transFigure,arrowstyle="-|>",
                                shrinkA=0,shrinkB=0,mutation_scale=4.1,lw=.32,color="black")
        fig.add_artist(arrow)
    fig.add_artist(Rectangle(xy(407,128),169/w,82/h,transform=fig.transFigure,
                             facecolor="white",edgecolor="none",zorder=1.9))
    for i,(label,color) in enumerate(zip(LABELS,COLORS)):
        y=57+15.4*i
        px,py=xy(412,y+4.0)
        fig.add_artist(Rectangle((px,py),16/w,8/h,transform=fig.transFigure,linewidth=.32,
                                 facecolor=color,edgecolor="black",zorder=2))
        text(432,y,label,fontsize=3.65,va="center")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output,metadata={
        "Title":"Figure 4J | 5-HT component blocking under 10-degree BMD",
        "Subject":"Original Notebook threshold profiles. Matched seeds 1–10. Bars show mean PI, error bars SEM."})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Destination PDF")
    draw(parser.parse_args().out)
