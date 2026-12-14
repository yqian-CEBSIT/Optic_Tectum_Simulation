"""Run one published Figure 3 condition, preserving the graph, clock, and cohort of that panel."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

HERE=Path(__file__).resolve().parent
F3=HERE.parent
sys.path.insert(0,str(F3.parent/'tools'))
from fixed_graph import rgc_events, simulate, rates
from build_figure2_graph import build

LEVELS={0:'0', .01:'001', .05:'005', .1:'01', .2:'02', .5:'05'}


def drive(task, nl, historical):
    file=('NLooming' if task=='looming' else 'NSD')+LEVELS[nl]+'.xlsx'
    path=HERE/'legacy_DK'/file
    if not (historical and path.is_file()):
        path=F3/file
    data=pd.read_excel(path, header=None, names=['Time', 'RGC_SO', 'RGC_S12', 'RGC_S34', 'RGC_S56', 'RGC_SGC', 'RGC_SAC'])
    t=data.Time.to_numpy()
    x=data.iloc[:,1:7].to_numpy(float)
    dt=np.median(np.diff(t))
    deconv=np.zeros_like(x)
    estimate=np.zeros(6)
    for i in range(1,len(t)):
        predict=estimate*np.exp(-dt/.5)
        deconv[i]=np.maximum(0,(x[i]-predict)/max(dt/.5,1e-6))
        estimate=predict+deconv[i]*max(dt/.5,1e-6)
    smooth=gaussian_filter1d(deconv,max(.1/dt,1.),axis=0)
    xs=t*1000+(0 if historical else 2000)
    return interp1d(xs,smooth,axis=0,bounds_error=False,fill_value=(smooth[0],smooth[-1]))(np.arange(0,30000,.1))*np.array([1,1,1,3,3,1])*65


def revised_graph(g,names,task,arm,seed):
    if arm=='intact':
        return g
    src=np.repeat(np.arange(len(g['V']),dtype=np.int32),np.diff(g['indptr']))
    dst=g['indices']
    cat=np.repeat(names,np.diff(g['bounds']))
    no_tin=(src<g['bounds'][6])&(dst>=g['bounds'][-3])
    groups=json.loads((HERE/'data/design.json').read_text())['groups'][task]
    if arm=='no_TIN':
        keep=no_tin
    elif arm=='I_ns_ablated':
        # Remove both incoming and outgoing I_ns edges on the paired intact graph.
        # Passing the morphotype name alone selects the S4 single-type assay.
        keep=(cat[src]!='I_ns') & (cat[dst]!='I_ns')
    elif arm in names[6:-2]:
        keep=no_tin | (cat[src]==arm) | (cat[dst]==arm)
    elif arm in groups or arm in ('exact_1','exact_2','exact_3'):
        group=groups.get(arm,groups['target3'])
        hit=np.isin(cat,group)
        keep=~(hit[src]|hit[dst])
        if arm.startswith('exact_'):
            kind=np.repeat([0]*6+[1]*20+[2]*24+[3,4],np.diff(g['bounds']))
            blocks=5*kind[src]+kind[dst]
            need=np.bincount(blocks[~keep],minlength=25)
            gid=hashlib.sha256('|'.join(sorted(group)).encode()).hexdigest()[:16]
            salt=f'20261201:variable:{seed}:{task}:{gid}:{arm[-1]}'
            rng=np.random.default_rng(int.from_bytes(hashlib.sha256(salt.encode()).digest()[:16],'little'))
            keep[:]=True
            for k,n in enumerate(need):
                if n:
                    keep[rng.choice(np.flatnonzero(blocks==k),int(n),replace=False)]=False
    else:
        raise ValueError(f'Unknown arm {arm}')
    prefix=np.r_[0,np.cumsum(keep,dtype=np.int64)]
    return dict(g,indices=dst[keep],indptr=prefix[g['indptr']])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=['looming','smd'],required=True)
    p.add_argument('--nl',type=float,choices=LEVELS,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arm',required=True,help='intact, no_TIN, a morphotype, I_ns_ablated, target3, remaining17, zero_gain3 or exact_1..3')
    p.add_argument('--historical-dk',action='store_true',help='Use independent family graph seed (only_e, only_i, no_TIN) from the D/K manifest.')
    p.add_argument('--graph',type=Path,help='Optional previously exported intact Figure 2 graph, for revised panels')
    p.add_argument('--out',type=Path,required=True,help='Compressed two-population spike-count series')
    a=p.parse_args()
    if a.historical_dk:
        if a.graph is not None:p.error('Historical families use their own graphs')
        suffix={'only_e':'E','only_i':'I','no_TIN':'N'}[a.arm]
        folder=HERE/'legacy_DK'
        nums=pd.read_csv(folder/f'neuron_number_{suffix}.csv').set_index('Type').number.to_dict()
        matrix=pd.read_csv(folder/f'neuron_connections_whole_{suffix}.csv',index_col=0)
        g=build(a.seed,2,population_counts=nums,probabilities=matrix.to_numpy(),book=F3/'F3_SNR_TIN_all.ipynb')
    else:
        names=pd.read_csv(F3/'neuron_number.csv').Type.to_numpy()
        base=dict(np.load(a.graph)) if a.graph else build(a.seed)
        g=revised_graph(base,names,a.task,a.arm,a.seed)
    u=drive(a.task,a.nl,a.historical_dk)
    cnt=simulate(g,rgc_events(g,u),np.full(len(g['bounds'])-1,-50.))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.out,counts=cnt)
    cut=130000 if a.historical_dk else 150000
    r=rates(cnt,np.diff(g['bounds'])[-2:])
    b,s=r[:cut].sum(0)*.0001,r[cut:].sum(0)*.0001
    j=int(a.task=='smd')
    floor=1/np.diff(g['bounds'])[-2:][j]
    snr=(float(s[j]/b[j]) if b[j] else None) if a.historical_dk else float(s[j]/max(b[j],floor))
    print(json.dumps(dict(E_O_baseline=b.tolist(),E_O_stimulus=s.tolist(),target_SNR=snr)))

if __name__=='__main__':
    main()
