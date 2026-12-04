"""Neuron counts, per-cell out-degree and total absolute incident weight for the 44 TIN types."""
import argparse
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def measure(seed):
    sys.path.insert(0,str(ROOT/'tools'))
    from build_figure2_graph import build
    graph=build(seed)
    src=np.repeat(np.arange(len(graph['V'])),np.diff(graph['indptr']))
    dst=graph['indices']
    names=pd.read_csv(ROOT/'Figure2/neuron_number.csv').Type
    records=[]
    for i,name in enumerate(names[6:-2],6):
        lo,hi=graph['bounds'][i:i+2]
        outgoing=(src>=lo)&(src<hi)
        incident=outgoing|((dst>=lo)&(dst<hi))
        records.append((name,hi-lo,int(outgoing.sum()),int(incident.sum()),float(np.abs(graph['weights'][src[incident]]).sum())))
    frame=pd.DataFrame(records,columns=['morphotype','cells','outgoing_edges','incident_edges','absolute_incident_weight']).set_index('morphotype')
    frame['mean_out_degree_per_cell']=frame.outgoing_edges/frame.cells
    return frame

def draw(df,here):
    plt.rcParams.update({
        'font.family': 'Arial', 'pdf.fonttype': 42, 'font.size': 9,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .8,
    })
    fig, axes = plt.subplots(3, 1, figsize=(12.8, 8.6))
    fig.subplots_adjust(left=.093, right=.982, bottom=.138, top=.947, hspace=.77)

    groups = [('E_', 'e-TIN', '#ff00ff'), ('I_', 'i-TIN', '#00a500')]
    legend_handles = [
        Line2D([], [], marker='o', linestyle='none', markerfacecolor='white',
               markeredgecolor=color, markeredgewidth=1.2, markersize=4.6, label=label)
        for _, label, color in groups
    ]
    panels = [
        ('A', 'cells', 'Neurons per morphotype', 1, [0, 1000, 2000, 3000]),
        ('B', 'mean_out_degree_per_cell', 'Mean out-degree per cell', 1, [0, 200, 400, 600, 800]),
        ('C', 'absolute_incident_weight', 'Total absolute weight removed\nper morphotype (×10$^{6}$)', 1e6, [0, 2, 4, 6, 8]),
    ]
    for ax, (letter, field, ylabel, scale, ticks) in zip(axes, panels):
        # Preserve the source matrix order for ties.
        values = df[field].sort_values(kind='stable') / scale
        x = np.arange(len(values))
        labels = ['SIN' if t == 'I_SIN' else t[0].lower() + t[1:].replace('_', '-')
                  for t in values.index]
        for prefix, _, color in groups:
            selected = values.index.str.startswith(prefix)
            ax.scatter(x[selected], values[selected], s=19, facecolors='white', edgecolors=color,
                       linewidths=1.15, clip_on=False, zorder=3)
        ax.set_xlim(-.8, len(values)-.2)
        ax.set_ylim(0, max(ticks[-1], values.max()) * 1.045)
        ax.set_yticks(ticks)
        ax.set_xticks(x, labels, rotation=48, ha='right', rotation_mode='anchor')
        ax.set_ylabel(ylabel, labelpad=9)
        ax.tick_params(axis='x', labelsize=7.5, length=2.5, pad=2.5)
        ax.tick_params(axis='y', labelsize=8, length=3)
        ax.text(-.085, 1.10, letter, transform=ax.transAxes, fontsize=13, fontweight='bold')
        ax.legend(handles=legend_handles, loc='lower right', bbox_to_anchor=(1, 1.025),
                  borderaxespad=0, frameon=False, ncol=2, handlelength=.8,
                  handletextpad=.35, columnspacing=1.1, fontsize=8)

    fig.text(.093, .019,
             '2 μm model · 11,448 TINs. Out-degree includes all modeled targets. '
             'Each connection incident to a deleted morphotype contributes its absolute weight once.',
             fontsize=8, color='.23')
    fig.savefig(here / 'TIN44_structural_profile.pdf')
    fig.savefig(here / 'TIN44_structural_profile.png', dpi=175)
    plt.close(fig)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('results/Figure3/TIN44'))
    cli.add_argument('--seed',type=int,help='Regenerate the structural measurements on this graph')
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    data=measure(args.seed) if args.seed is not None else pd.read_csv(HERE/'data/TIN44_structural_profile.csv',index_col='morphotype')
    if args.seed is not None: data.to_csv(args.out/'TIN44_structural_profile.csv')
    draw(data,args.out)
