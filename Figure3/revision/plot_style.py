"""Redraw all replacement PDFs from the CSVs in this bundle. No model installation required."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

TASKS = {'looming': ('Looming', 'TPN-E', 'EFG', '#ea7000'),
         'smd': ('SMD', 'TPN-O', 'LMN', '#009dcb')}
COLORS = {'E':'#ff00ff', 'I':'#00cc00'}
MARK = 'E_S12_S56'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'font.size':9, 'pdf.fonttype':42, 'axes.linewidth':.8, 'axes.spines.top':False,
    'axes.spines.right':False, 'xtick.major.width':.7,'ytick.major.width':.7})


def display(t):
    return 'SIN' if t == 'I_SIN' else t[0].lower()+t[1:].replace('_','-')


def letter(ax, text, x=-.058):
    ax.text(x, 1.13, text, transform=ax.transAxes, fontsize=15, fontweight='bold', va='bottom')


def rank_plot(ax, frame, col, sem, ref, ylabel, highlight=None, small=False):
    sort_key = frame[col].round(12)
    data = frame.assign(value_for_order=sort_key).sort_values(['value_for_order','matrix_order'])
    x = np.arange(len(data))
    ax.axhline(ref,ls=(0,(2.3,2.3)),lw=.65,color='.46',zorder=0)
    ax.errorbar(x,data[col],yerr=data[sem],fmt='none',ecolor='.20',elinewidth=.7,capsize=1.2,zorder=2)
    for k,color in COLORS.items():
        typed = data.arm.str.startswith(k+'_').to_numpy()
        fills = [color if t==highlight else 'white' for t in data.arm[typed]]
        ax.scatter(x[typed],data.loc[typed,col],s=18 if small else 19,facecolors=fills,
                   edgecolors=color,linewidths=.8 if small else 1.1,zorder=3,clip_on=False)
    ax.set_xlim(-.75,len(data)-.25)
    ax.set_xticks(x,[display(t) for t in data.arm],rotation=53,ha='right',rotation_mode='anchor',
                  fontsize=5.6 if small else 7.3)
    for t,lbl in zip(data.arm,ax.get_xticklabels()):
        if t==highlight:
            lbl.set_fontweight('bold')
    ax.set_ylabel(ylabel)
    ax.margins(y=.13)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4 if small else 5))
    ax.tick_params(axis='x',length=2,pad=2)


def key(ax, highlighted=False):
    entries=[(k.lower()+'-TIN',color,'white') for k,color in COLORS.items()]
    if highlighted:
        entries.append((display(MARK),COLORS['E'],COLORS['E']))
    handles=[Line2D([],[],ls='none',marker='o',ms=4,mec=c,mfc=f,label=l) for l,c,f in entries]
    ax.legend(handles=handles,loc='lower right',bbox_to_anchor=(1,1.09),ncol=len(entries),
              handlelength=.8,handletextpad=.3,columnspacing=.95,frameon=False,fontsize=7.8)


# Coordinates follow the submitted figure plate, measured from its upper left.
W, H = 12.2, 10.84
MX, MY = 10, 6
STIMULUS_COLOR = {'looming':'#ff7900', 'smd':'#00b6e8'}
FAMILY_COLOR = {'only_e':'#ff00ff', 'only_i':'#00bf00'}


def plate_axes(fig, x, y, w, h):
    return fig.add_axes([(x+MX)/(W*100),1-(y+h+MY)/(H*100),w/(W*100),h/(H*100)])


def plate_text(fig, x, y, text, **kwargs):
    return fig.text((x+MX)/(W*100),1-(y+MY)/(H*100),text,va='top',**kwargs)


def panel_letter(fig, x, y, text):
    return plate_text(fig,x,y,text,fontsize=12,weight='bold')


def curve_panel(ax, curve, family, task):
    levels = [0,.01,.05,.1,.2,.5]
    x = np.arange(6)
    colors = FAMILY_COLOR if family else {'TPN_E':'#ff7400','TPN_O':'#238acc'}
    tags = {'only_e':'Only e-TINs','only_i':'Only i-TINs','TPN_E':'TPN-E','TPN_O':'TPN-O'}
    for series,color in colors.items():
        data=curve[curve.series==series].set_index('nl').loc[levels]
        valid=data['mean'].notna()
        ax.plot(x,data['mean'],lw=1.08,color=color,label=tags[series])
        ax.errorbar(x[valid],data.loc[valid,'mean'],yerr=data.loc[valid,'sem'],fmt='none',
                    ecolor='black',elinewidth=.7,capsize=1.45,capthick=.7)
    ax.axhline(1 if family else 0,color='.25',lw=.75,ls=':',zorder=0)
    ax.set_xlim(-.40,5.45)
    ax.set_xticks(x,[f'{v:g}' for v in levels],fontsize=6.6)
    ax.set_xlabel('Noise level',fontsize=8,labelpad=2)
    ax.set_ylabel('Fold of SNR (vs. without TIN)' if family else 'TPN response (norm.)',fontsize=8,labelpad=2)
    ax.set_ylim((0,3.15) if family else (-.09,1.04))
    ax.set_yticks([0,1,2,3] if family else [0,.2,.4,.6,.8,1])
    ax.legend(loc='upper right',frameon=False,fontsize=6.4,handlelength=1.25,handletextpad=.32,
              borderaxespad=.12,labelspacing=.28)
    if family and task=='smd':
        ax.text(5,.10,'n.e.',fontsize=6,color='.32',ha='center')


def bracket(ax, a, b, y, text):
    ax.plot([a,b],[y,y],color='black',lw=.7,solid_capstyle='butt')
    ax.annotate(text,((a+b)/2,y),xytext=(0,.7),textcoords='offset points',
                ha='center',va='bottom',fontsize=7.3,weight='bold' if '*' in text else 'regular')


def significance(p):
    return '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'ns'


def bars_and_points(ax, xs, data, stroke, points, width):
    ax.bar(xs,data.mean(axis=0),width=width,color='white',edgecolor=stroke,linewidth=1.18,zorder=1)
    # Identical seed offsets are used in the two conditions.
    jitter=np.linspace(-width*.32,width*.32,len(data))
    for j,x in enumerate(xs):
        ax.scatter(x+jitter,data[:,j],s=7,facecolors='white',edgecolors=points[j],
                   linewidths=.6,zorder=3)
    ax.errorbar(xs,data.mean(axis=0),yerr=data.std(axis=0,ddof=1)/np.sqrt(len(data)),fmt='none',
                ecolor='.12',elinewidth=.62,capsize=1.55,zorder=4)


def activity_panel(fig, dy, group, stats, task, pop):
    high=plate_axes(fig,1036,307+dy,157,102)
    low=plate_axes(fig,1036,423+dy,157,45)
    xs=[0,.8,2.0,2.8]
    data=group[['stimulus_AUC_intact','stimulus_AUC_delete','baseline_AUC_intact','baseline_AUC_delete']].to_numpy()
    stim=data[:,:2]; base=data[:,2:]
    smin,smax=stim.min(),stim.max()
    span=max(smax-smin,smax*.05)
    high.set_ylim(smin-.18*span,smax+.40*span)
    low.set_ylim(0,base.max()*1.55)
    points=['black','#f000eb','black','#f000eb']
    for ax in (high,low):
        bars_and_points(ax,xs,data,STIMULUS_COLOR[task],points,.60)
        ax.set_xlim(-.45,3.25)
        ax.tick_params(axis='y',labelsize=6.2,pad=1.5)
    high.yaxis.set_major_locator(MaxNLocator(nbins=3))
    high.yaxis.set_major_formatter(lambda x,pos:f'{x/1e6:.2f}')
    high.text(-.04,1.005,'×10$^6$',ha='right',va='bottom',transform=high.transAxes,fontsize=6)
    high.spines['bottom'].set_visible(False)
    high.set_xticks([])
    low.yaxis.set_major_locator(MaxNLocator(nbins=2))
    low.set_xticks(xs,['Intact','Deleted','Intact','Deleted'],fontsize=5.8)
    low.tick_params(axis='x',length=0,pad=2)
    for a,b,label in [(xs[0],xs[1],'Evoked response'),(xs[2],xs[3],'Baseline activity')]:
        tr=low.get_xaxis_transform()
        low.plot([a-.32,b+.32],[-.49,-.49],transform=tr,clip_on=False,color='black',lw=.55)
        low.text((a+b)/2,-.56,label,transform=tr,va='top',ha='center',fontsize=6.45)
    for ax,y in [(high,0),(low,1)]:
        ax.plot([0],[y],marker=[(-1,-.6),(1,.6)],markersize=4.3,ls='none',mec='black',
                mew=.65,transform=ax.transAxes,clip_on=False)
    bracket(high,xs[0],xs[1],smax+.13*span,significance(stats.loc[(task,'stimulus_AUC'),'p_holm']))
    bracket(low,xs[2],xs[3],base.max()*1.14,significance(stats.loc[(task,'baseline_AUC'),'p_holm']))
    plate_text(fig,1111,271+dy,f'{pop} activity under low noise',ha='center',fontsize=8.0)
    plate_text(fig,971,390+dy,f'{pop} activity (AUC)',ha='center',rotation=90,rotation_mode='anchor',fontsize=7.8)


