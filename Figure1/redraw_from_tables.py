"""Redraw the release G/I/J plots directly from the original figure tables."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.linewidth':.7,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
data = Path(__file__).with_name('verified_results_20261130')
figdir = Path('results/Figure1')
figdir.mkdir(parents=True,exist_ok=True)
CASES = ['sgc_sac_p','so_a','all_rgc']
DISPLAY_NAMES = ['S56/SGC/SAC-P RGCs','SO-A RGCs','All RGCs']
areas = pd.read_csv(data/'Figure1J_AUC_source_data_n5.csv').set_index('condition').loc[CASES].reset_index().to_dict('records')
scales = pd.read_csv(data/'Figure1I_display_scales.csv').set_index('condition').common_scale_Hz
traces = pd.read_csv(data/'Figure1I_mean_curve_source_data_n5.csv')
curves = {k:(g.time_ms,g.raw_rate_E_Hz,g.raw_rate_O_Hz,scales[k]) for k,g in traces.groupby('condition')}
def save(fig,name):
    fig.savefig(figdir/(name+'.pdf'));fig.savefig(figdir/(name+'.png'),dpi=400);plt.close(fig)
def draw_curve(ax,case,raw=False):
    t,e,o,scale=curves[case];scale=1. if raw else scale
    ax.plot(t,e/scale,color='#f16913',lw=1,label='TPN-E');ax.plot(t,o/scale,color='#4292c6',lw=1,label='TPN-O')
    ax.set_xlim(0,100);ax.set_ylim(bottom=0)
    if not raw:ax.set_ylim(0,1.06)
    ax.set_xlabel('Time (ms)');ax.set_ylabel('Mean firing rate (Hz)' if raw else 'Norm. firing rate')
    ax.set_title('Activation of\n'+DISPLAY_NAMES[CASES.index(case)],fontsize=8)
    ax.legend(frameon=False,fontsize=6,ncol=2,loc='lower right' if case=='all_rgc' else 'upper right',handlelength=1.1,columnspacing=.7)
def draw_J(ax):
    a=np.array([[r['fraction_E'],r['fraction_O']] for r in areas]);im=ax.imshow(a,cmap='inferno',vmin=0,vmax=1,aspect='auto')
    ax.set_xticks([0,1],['TPN-E','TPN-O']);ax.set_yticks(range(3),['S56/SGC/SAC-P','SO-A','All RGCs']);ax.tick_params(length=0,labelsize=7)
    for i in range(3):
        for j in range(2):ax.text(j,i,f'{a[i,j]:.2f}',ha='center',va='center',color='black' if a[i,j]>.68 else 'white',fontsize=8)
    ax.set_title('AUC fraction',fontsize=9);return im
g=pd.read_csv(data/'Figure1G_probability_source_data.csv',index_col=0)

fig,ax=plt.subplots(figsize=(3.2,2.7));fig.subplots_adjust(left=.36,right=.88,bottom=.19,top=.85)
im=ax.imshow(g.to_numpy(),cmap='inferno',vmin=0,vmax=.07,aspect='auto');ax.set_xticks([0,1],['TPN-E','TPN-O']);ax.set_yticks(range(3),['S56/SGC/SAC-P','SO-A','Other RGCs']);ax.tick_params(length=0,labelsize=7)
for i in range(3):
    for j in range(2):v=g.iloc[i,j];ax.text(j,i,f'{v:.3f}',ha='center',va='center',fontsize=8,color='black' if v>.0476 else 'white')
ax.set_title('G  Connection probability',fontsize=9);fig.colorbar(im,ax=ax,fraction=.05,pad=.05);save(fig,'Figure1G_CUBA_final')
for raw in [False,True]:
    fig,axs=plt.subplots(1,3,figsize=(7.0,2.45));fig.subplots_adjust(left=.075,right=.985,bottom=.23,top=.75,wspace=.45)
    for ax,case in zip(axs,CASES):draw_curve(ax,case,raw)
    axs[0].text(-.32,1.20,'I',transform=axs[0].transAxes,fontsize=12,weight='bold')
    save(fig,'Figure1I_CUBA_final'+('_raw_Hz' if raw else ''))
fig,ax=plt.subplots(figsize=(3.2,2.7));fig.subplots_adjust(left=.36,right=.88,bottom=.19,top=.85);im=draw_J(ax);fig.colorbar(im,ax=ax,fraction=.05,pad=.05);save(fig,'Figure1J_CUBA_final')
fig=plt.figure(figsize=(10.0,2.8));gs=fig.add_gridspec(1,4,width_ratios=[1.3,1.3,1.3,1.0],left=.055,right=.96,bottom=.23,top=.76,wspace=.55)
for i,case in enumerate(CASES):
    ax=fig.add_subplot(gs[0,i]);draw_curve(ax,case)
    if i==0:ax.text(-.30,1.20,'I',transform=ax.transAxes,fontsize=12,weight='bold')
ax=fig.add_subplot(gs[0,3]);im=draw_J(ax);ax.text(-.48,1.20,'J',transform=ax.transAxes,fontsize=12,weight='bold');fig.colorbar(im,ax=ax,fraction=.05,pad=.05)
save(fig,'Figure1_IJ_CUBA_final')
