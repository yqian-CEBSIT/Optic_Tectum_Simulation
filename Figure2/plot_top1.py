"""Display-only change to accepted Figure2; all points and tests unchanged."""
from pathlib import Path
import hashlib,importlib.util,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

O = Path('results/Figure2/Top1')
SOURCE = Path(__file__).resolve().with_name('verified_results_20261130')
spec=importlib.util.spec_from_file_location('accepted_plot',SOURCE/'replot_from_tables.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    data=pd.read_csv(SOURCE/'all_plotted_values_15seeds.csv')
    tests=pd.read_csv(SOURCE/'paired_statistics_Holm4.csv')
    assert data.groupby(['task','condition']).seed.nunique().eq(15).all()
    clipped=[]
    def draw(ax,task):
        old.draw(ax,data,task,tests,annotation=True)
        ax.set_ylim(.6,1.17);ax.set_yticks([.6,.7,.8,.9,1.])
        for x,condition in enumerate(old.COND):
            values=data[(data.task==task)&data.condition.eq(condition)].accuracy.to_numpy()
            below=values<.6
            if below.any():
                # Never move the original points up to the axis boundary.
                # A separate downward marker and text disclose the offscale data.
                ax.scatter([x],[.604],marker='v',s=28,color=old.DOT[condition],clip_on=False,zorder=7)
                ax.text(x,.616,f'{values.mean():.3f} (below axis)',ha='center',va='bottom',fontsize=8,color=old.DOT[condition])
                clipped.append(dict(task=task,condition=condition,below_axis_n=int(below.sum()),n=len(values),
                    actual_mean=float(values.mean()),actual_min=float(values.min()),actual_max=float(values.max())))
    out=O/'output/pdf';out.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.8))
    fig.subplots_adjust(left=.075,right=.985,bottom=.25,top=.80,wspace=.29)
    for i,task in enumerate(['looming','smd']):
        draw(axes[i],task)
        axes[i].text(-.15,1.07,'A' if i==0 else 'B',transform=axes[i].transAxes,fontsize=12,weight='bold')
    fig.savefig(out/'Figure2_Top1_I_ns_ymin0p6.pdf')
    fig.savefig(O/'Figure2_Top1_I_ns_ymin0p6.png',dpi=400)
    plt.close(fig)
    for task in ['looming','smd']:
        f,ax=plt.subplots(figsize=(4.65,3.7));f.subplots_adjust(left=.15,right=.98,bottom=.25,top=.79)
        draw(ax,task)
        f.savefig(out/f'Figure2_{task}_ymin0p6.pdf');f.savefig(O/f'Figure2_{task}_ymin0p6.png',dpi=400);plt.close(f)
    report=dict(y_axis_min=.6,y_axis_max=1.17,y_ticks=[.6,.7,.8,.9,1.],
        source_data_sha256=sha(SOURCE/'all_plotted_values_15seeds.csv'),
        source_statistics_sha256=sha(SOURCE/'paired_statistics_Holm4.csv'),
        source_plot_sha256=sha(SOURCE/'replot_from_tables.py'),
        all_values_and_statistics_unchanged=True,offscale_groups=clipped[:1],
        offscale_representation='Original values remain below range. Separate downward marker and actual mean identify the offscale group.')
    (O/'DISPLAY_CHANGE.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
