from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Circle,FancyArrowPatch
from scipy.stats import wilcoxon

src = Path(__file__).resolve().parents[1]
out = Path('results/Figure4')
out.mkdir(parents=True, exist_ok=True)
audit = pd.read_csv(src/'replay/results/Figure4_BMD10_recheck_20261206.csv')
assert audit.matches_full_TPN_trace.all() and len(audit)==110
ca=pd.read_excel(src/'BD_10.xlsx',header=None, names=['Time', 'RGC_SO', 'RGC_S12', 'RGC_S34', 'RGC_S56', 'RGC_SGC', 'RGC_SAC'], sheet_name='Sheet1')
layers=['SO','S12','S34','S56','SGC','SAC']
assert ca.columns.tolist()==['Time']+['RGC_'+s for s in layers] and ca.shape==(300,7)
trace=pd.read_csv(src/'replay/results/traces_100ms.csv.gz').query("degrees==10 and sheet=='Sheet1' and profile in ['shared','notebook']")
acts=['control','DL','SL']
seq=['none','TPN_E','TPN_O','e_TIN','i_TIN']
labels=['No block','TPN-E','TPN-O','e-TIN','i-TIN']
swatches=['#e5e5e5','#fccebf','#b4e3f5','#f7aaf8','#d3f7d3']
orange='#e77817'; blue='#4195bf'; brown='#a76a11'; cyan='#1887b6'; gray='#494949'
arr={};raw=[];peaks={}
for act in acts:
    times=None; stack=[]
    for ch in ['E_mean_Hz','O_mean_Hz']:
        piv=trace.query('activation==@act').pivot(index='time_s',columns='seed',values=ch).sort_index()
        assert list(piv.columns)==list(range(1,6)) and piv.shape==(600,5)
        stack.append(piv.to_numpy())
        times=piv.index.to_numpy()
    means=np.column_stack([a.mean(axis=1) for a in stack]); peak=means[times>=20].max()
    arr[act]=[times-30,means/peak];peaks[act]=peak
    for t,e,o in zip(times,*stack):raw.append([t,act,*e,*o])
base=audit.query("activation=='control'").set_index('seed').sort_index()
runs=[];groups={}
for act in acts:
    for blk in (['none'] if act=='control' else seq):
        d=audit[(audit.activation==act)&(audit.block==blk)].set_index('seed').sort_index()
        assert d.index.tolist()==list(range(1,11))
        np.testing.assert_allclose(d.PI,(d.E_AUC-d.O_AUC)/(d.E_AUC+d.O_AUC),atol=1e-13)
        for ch in 'EO':np.testing.assert_allclose(d[ch+'_fold'],d[ch+'_AUC']/base[ch+'_AUC'],atol=1e-12)
        groups[act,blk]=d
        runs.extend([[s,act,blk,r.E_AUC,r.O_AUC] for s,r in d.iterrows()])
stats=[]
def add(panel,act,blk,metric,test=''):
    v=groups[act,blk][metric].to_numpy()
    ref=1 if panel=='4H' else base.PI.to_numpy()
    p=float(wilcoxon(v-ref,method='exact',alternative='two-sided').pvalue) if test else None
    stats.append([panel,act,blk,metric,len(v),v.mean(),v.std(ddof=1)/np.sqrt(len(v)),test,p])
for a in acts[1:]:
    for m in ['E_fold','O_fold']:add('4H',a,'none',m,'Fold = 1')
for a in acts:add('4I',a,'none','PI','Paired control PI' if a!='control' else '')
for a in acts[1:]:
    for b in seq:add('4J',a,b,'PI')
assert all(abs(row[-1]-.001953125)<1e-12 for row in stats if row[-1] is not None)
plt.rcParams.update({'font.family':'Arial','font.size':8,'pdf.fonttype':42,'axes.linewidth':.85,'axes.spines.top':False,'axes.spines.right':False,'xtick.major.size':3,'ytick.major.size':3,'xtick.major.pad':3,'ytick.major.pad':3,'legend.frameon':False})
fig=plt.figure(figsize=(11.6,7.55))
def ax(x,y,w,h):return fig.add_axes([x,y,w,h])
def letter(x,y,s):fig.text(x,y,s,fontsize=16,weight='bold',ha='left',va='top')
def title(x,y,s):fig.text(x,y,s,fontsize=10.5,weight='bold',va='top')
letter(.043,.96,'F'); title(.075,.953,'10° BMD-evoked RGC input')
letter(.426,.96,'G');title(.458,.953,'TPN responses to 10° BMD')
f=ax(.122,.567,.242,.316)
ta=ca.Time-30
for i,l in enumerate(layers):
    f.plot(ta,ca['RGC_'+l]+(5-i)*1.13,color='#262626',lw=1.15)
f.axvspan(0,15,color='#f0f0f0',zorder=-3); f.set(xlim=(-10,30),ylim=(-.3,6.51),yticks=np.arange(6)*1.13,yticklabels=layers[::-1],xticks=[-10,0,15,30],xlabel='Time from stimulus onset (s)')
f.spines['left'].set_visible(False);f.tick_params(axis='y',length=0,pad=6)
f.plot([22,22],[5.8,6.2],color='black',lw=1.2);f.text(22.8,6.0,r'0.4 $\Delta F/F_0$',fontsize=7,va='center')
# Schematic and three trace panels occupy the same positions as the submission.
schem=ax(.459,.755,.20,.131);schem.set_axis_off()
schem.set_xlim(0,1);schem.set_ylim(0,1);schem.text(.5,.94,'Big moving dot (10°)',ha='center',fontsize=9)
schem.scatter([.12,.89],[.56,.56],s=62,fc=['black','white'],ec=['black','.45'],linewidth=.8)
schem.add_patch(FancyArrowPatch((.18,.56),(.83,.56),arrowstyle='<->',mutation_scale=10,color='.25',lw=.85))
schem.legend(handles=[Line2D([],[],color=orange,lw=1.6,label='TPN-E'),Line2D([],[],color=blue,lw=1.6,label='TPN-O')],loc='lower center',ncol=2,fontsize=8,columnspacing=1.4,handlelength=1.4,borderpad=0)
for act,(x,y),lab in zip(acts,[(.464,.563),(.747,.756),(.747,.563)],['Control','DL 5-HT activation','SL 5-HT activation']):
    g=ax(x,y,.209,.115);t,z=arr[act]
    g.axvspan(0,15,color='#f0f0f0',zorder=-3)
    for xx in [0,15]:g.axvline(xx,color='#8a8a8a',lw=.65,ls=(0,(3,3)))
    g.plot(t,z[:,0],color=orange,lw=1.3);g.plot(t,z[:,1],color=blue,lw=1.3)
    g.set(xlim=(-10,30),ylim=(-.025,1.06),xticks=[-10,0,10,20,30],yticks=[0,.5,1])
    g.set_title(lab,fontsize=9,pad=4)
    if act=='control':g.set_ylabel('Norm. firing rate',fontsize=8)
    if act!='DL':g.set_xlabel('Time from onset (s)',fontsize=8)
    g.tick_params(labelsize=7.2)
def bar(a,x,vals,fc,ec,pc=None,width=.64):
    vals=np.asarray(vals);m=vals.mean();sem=vals.std(ddof=1)/np.sqrt(len(vals))
    a.bar(x,m,width,fc=fc,ec=ec,lw=1.15,zorder=2)
    a.scatter(x+np.linspace(-.28,.28,len(vals))*width,vals,s=9,facecolors='white',edgecolors=pc or ec,lw=.55,zorder=3)
    a.errorbar(x,m,sem,fmt='none',ecolor='#222222',capsize=2.4,elinewidth=.9,zorder=4)
top=.447
for x,l,txt in [(.043,'H','Evoked response'),(.318,'I','Output preference'),(.548,'J','5-HT target blocking')]:
    letter(x,top,l);title(x+.031,top-.006,txt)
h=ax(.095,.172,.185,.214);i=ax(.357,.172,.15,.214);j=ax(.585,.172,.377,.214)
for pos,(a,ch) in zip([0,.78,2.15,2.93],[(a,ch) for a in acts[1:] for ch in 'EO']):
    v=groups[a,'none'][ch+'_fold'];c=orange if ch=='E' else blue
    bar(h,pos,v,'white',c);h.text(pos,v.max()+.19,'**',ha='center',fontsize=8.5,weight='bold')
h.axhline(1,c='.35',ls=':',lw=.85);h.set(xlim=(-.55,3.55),ylim=(0,8.1),xticks=[.39,2.54],xticklabels=['DL 5-HT','SL 5-HT'],yticks=[0,2,4,6,8],ylabel='AUC fold vs. control')
h.legend(handles=[Patch(fc='white',ec=orange,label='TPN-E'),Patch(fc='white',ec=blue,label='TPN-O')],loc='upper right',fontsize=7,labelspacing=.25,handlelength=1)
for k,(a,col) in enumerate(zip(acts,[gray,brown,cyan])):bar(i,k,groups[a,'none'].PI,'white','#222222',col,.64)
for x,y in [(1,1.008),(2,1.22)]:
    i.plot([0,0,x,x],[y-.03,y,y,y-.03],lw=.68,c='k');i.text(x/2,y+.005,'**',ha='center',fontsize=8.2)
i.axhline(0,c='.4',ls=':',lw=.8);i.set(xlim=(-.52,2.5),ylim=(-1,1.4),yticks=[-1,-.5,0,.5,1],xticks=[0,1,2],xticklabels=['Control','DL 5-HT','SL 5-HT'],ylabel='Preference index')
i.spines['left'].set_bounds(-1,1)
for k,a in enumerate(acts[1:]):
    for n,b in enumerate(seq):bar(j,k*6+n,groups[a,b].PI,swatches[n],'#3e3e3e',brown if k==0 else cyan,width=.67)
j.axhline(0,c='.4',ls=':',lw=.8);j.set(xlim=(-.68,10.68),ylim=(-1,1.03),yticks=[-1,-.5,0,.5,1],xticks=[2,8],xticklabels=['DL 5-HT activation','SL 5-HT activation'],ylabel='Preference index')
j.legend(handles=[Patch(fc=c,ec='#444444',lw=.7,label=l) for c,l in zip(swatches,labels)],loc='upper center',bbox_to_anchor=(.50,-.135),ncol=5,columnspacing=1,handlelength=1,handletextpad=.35,fontsize=7.2)
fig.text(.046,.072,'F shows mean RGC calcium traces. Shading in F and G marks the 15 s stimulus. G averages seeds 1–5 and uses a shared peak for both TPNs within each condition.',fontsize=8)
fig.text(.046,.047,'H–J show means ± SEM and 10 paired seeds. AUC integrates per-cell firing rate over 30–45 s. PI = (E AUC − O AUC) / (E AUC + O AUC).',fontsize=8)
fig.text(.046,.022,'H tests fold against 1. I compares each activation with control. ** P = 0.001953 (two-sided exact Wilcoxon signed-rank tests). J restores the indicated class to its baseline threshold.',fontsize=8)
fig.savefig(out/'Figure4F-J_BMD10.pdf',metadata={'Title':'Figure 4F–J | 10° BMD','Subject':'Matched optic tectum simulation readouts and RGC calcium input'});plt.close(fig)
