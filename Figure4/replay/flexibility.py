"""Compute 30–45 s AUC and (E − O)/(E + O) in paired 60 s BMD runs."""
import argparse
import hashlib
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
F4 = HERE.parent
sys.path.insert(0, str(F4.parent/'tools'))
from fixed_graph import rates, rgc_events, simulate


def drive(degrees, sheet=None, *, workbook=None):
    # The Figure 4 16° sensitivity input repairs 24.6–29.7 s from pre-20 s baseline,
    # smooths with a 9-point Hann window and blends onset at 29.7–31.1 s (power 1.8).
    sheet = sheet or ('Sheet1' if degrees==10 else 'smoothed_repaired')
    raw = pd.read_excel(workbook if workbook is not None else F4/f'BD_{degrees}.xlsx', header=None, names=['Time', 'RGC_SO', 'RGC_S12', 'RGC_S34', 'RGC_S56', 'RGC_SGC', 'RGC_SAC'], sheet_name=sheet)
    t = raw.Time.to_numpy(float)
    calcium = raw.iloc[:,1:7].to_numpy(float)
    if not np.isfinite(calcium).all() or not (np.diff(t)>0).all():
        raise ValueError('Invalid calcium input')
    dt = np.median(np.diff(t))
    spikes = np.zeros_like(calcium)
    estimate = np.zeros(6)
    alpha, beta = np.exp(-dt/.5), max(dt/.5, 1e-6)
    for i in range(1,len(t)):
        prediction = estimate*alpha
        spikes[i] = np.maximum(0,(calcium[i]-prediction)/beta)
        estimate = prediction + spikes[i]*beta
    smooth = gaussian_filter1d(spikes, max(.1/dt,1.), axis=0)
    u = interp1d(t*1000, smooth, axis=0, bounds_error=False,
                 fill_value=(smooth[0],smooth[-1]))(np.arange(0,60000,.1))
    return u * np.array([1,1,1,3,3,1]) * 65


def profiles(degrees):
    names = pd.read_csv(F4/'neuron_number.csv').Type
    normal = np.full(len(names),-50.)
    yield 'shared','control','none',normal
    table = pd.read_csv(F4/'serotonergic_connections.csv').set_index('Type').reindex(names)
    if table.iloc[6:].isna().any().any():
        raise ValueError('Missing Table S3 target')
    table = table.fillna(0)
    literal = pd.read_csv(HERE/'notebook_thresholds.csv').pivot(index='population',columns='profile',values='threshold_mV').loc[names]
    for method in ['notebook','methods']:
        for subtype in ['DL','SL']:
            col = subtype+'_5HT'
            full = literal[col+'_activation'].to_numpy() if method=='notebook' else normal-9*table[col].to_numpy()/table[col].max()
            for block,mask in [('none',np.zeros(len(names),bool)),('TPN_E',names.eq('TPN_E')),('TPN_O',names.eq('TPN_O')),
                               ('e_TIN',names.str.startswith('E_')),('i_TIN',names.str.startswith('I_'))]:
                yield method,subtype,block,np.where(mask,normal,full)
    if degrees==10:
        scale = 9/table.to_numpy().max()
        for d in [-1,-.5,0,.5,1]:
            yield '10deg_proxy',str(d),'none',normal-scale*((1+d)*table.DL_5HT.to_numpy()+(1-d)*table.SL_5HT.to_numpy())


def run(item):
    seed, degrees, graph_pattern, out, original_sheet = item
    path = Path(graph_pattern.format(seed=seed))
    g = dict(np.load(path))
    counts = pd.read_csv(F4/'neuron_number.csv').number.to_numpy()
    np.testing.assert_array_equal(np.diff(g['bounds']),counts)
    sheet = 'original_reference' if original_sheet else ('Sheet1' if degrees==10 else 'smoothed_repaired')
    u = drive(degrees,sheet)
    ev = rgc_events(g,u)
    rows, traces = [], {}
    graph_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    for method,subtype,block,threshold in profiles(degrees):
        if original_sheet and block!='none':
            continue
        spikes = simulate(g,ev,threshold)
        r = rates(spikes,counts[-2:])
        auc = r[300000:450000].sum(axis=0)*.0001
        pi = (auc[0]-auc[1])/auc.sum() if auc.sum() else np.nan
        rows.append(dict(seed=seed,degrees=degrees,sheet=sheet,profile=method,activation=subtype,block=block,
                         E_AUC=auc[0],O_AUC=auc[1],PI=pi,graph_sha256=graph_hash,
                         counts_sha256=hashlib.sha256(spikes.tobytes()).hexdigest()))
        if block=='none' and method!='10deg_proxy' and seed<=5:
            traces[method+'_'+subtype] = r.reshape(600,1000,2).mean(axis=1)
    name=f'BMD{degrees}_seed{seed:02}'
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    if traces:
        np.savez_compressed(out/(name+'_rates_100ms.npz'),**traces)
    print(name,len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original-16',action='store_true',help='Use the original_reference sheet for a 16-degree preprocessing sensitivity check')
    p.add_argument('--graphs',required=True,help='Graph path with a {seed:03d} placeholder')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seeds',nargs='+',type=int,default=range(1,11))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    jobs=[(s,d,a.graphs,a.out,a.original_16) for s in a.seeds for d in ([16] if a.original_16 else [10,16])]
    with ProcessPoolExecutor(a.workers) as workers:
        list(workers.map(run,jobs))
