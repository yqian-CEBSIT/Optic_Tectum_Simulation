from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd
import numpy as np
OUT=Path('results/Figure3/TIN44')
OUT.mkdir(parents=True,exist_ok=True)
summary=pd.read_csv(Path(__file__).resolve().parent/'data/TIN44_current_summary.csv',index_col='type')
plt.rcParams.update({'font.family':'Arial', 'font.size':8, 'pdf.fonttype':42, 'axes.spines.top':False, 'axes.spines.right':False})
fig = plt.figure(figsize=(7.48, 10.2))
axes = [fig.add_axes([.23,.105,.235,.82]), fig.add_axes([.73,.105,.235,.82])]
colors = {'eTIN':'#FF00FF', 'iTIN':'#00A500'}
for ax, letter, metric, title in zip(axes, 'AB', ['in_TIN', 'out_TIN'], ['Recurrent in-degree', 'Recurrent out-degree']):
    s = summary.sort_values(metric, ascending=False, kind='stable'); y = np.arange(44)
    ax.barh(y, s[metric], height=.68, color=[colors[x] for x in s.cell_class], lw=0)
    ax.hlines(y, s[metric+'_p05'], s[metric+'_p95'], color='black', lw=.5)
    ax.set(yticks=y, yticklabels=s.index, ylim=(43.7,-.7), xlabel='Connections per TIN cell', xlim=(0, float(s[metric+'_p95'].max())*1.08))
    ax.set_title(title, loc='left', fontsize=8.5, pad=10)
    ax.text(-.84,1.02,letter,transform=ax.transAxes,fontsize=11,fontweight='bold',va='bottom')
    ax.tick_params(axis='y', labelsize=7.2, length=0, pad=3); ax.tick_params(axis='x', labelsize=7, length=2.5)
fig.legend(handles=[Patch(facecolor=colors[k],label=v) for k,v in [('eTIN','e-TIN (20 types)'),('iTIN','i-TIN (24 types)')]],loc='upper center',bbox_to_anchor=(.5,.99),frameon=False,ncol=2,fontsize=7.3)
fig.text(.025,.025,'Accepted Figure2 graphs; 15 computational seeds. Bars: mean degree per cell; black lines: mean within-seed P5-P95.\nTIN-to-TIN connections only; individual autapses excluded; same-type connections retained.\nExact lesion edge counts and weights (including autapses) are reported separately in the source table.',fontsize=6.5,va='bottom',linespacing=1.3)
fig.canvas.draw(); renderer = fig.canvas.get_renderer()
for ax in axes:
    b = ax.get_tightbbox(renderer)
    assert b.x0>=0 and b.y0>=0 and b.x1<=fig.bbox.width and b.y1<=fig.bbox.height
pdf = OUT/'TIN44_current_in_out_degree.pdf'; fig.savefig(pdf); fig.savefig(pdf.with_suffix('.png'), dpi=200); plt.close(fig)
