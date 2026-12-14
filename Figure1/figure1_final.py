"""Native final Figure1 runner and G/I/J export. No dependency on historical outputs.

Run: python figure1_final.py --output results/Figure1_CUBA_final --workers 4
Replot: python figure1_final.py --output results/Figure1_CUBA_final --plot-only
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import brainpy as bp
import brainpy.math as bm
from brainpy._src.math.object_transform.naming import clear_name_cache
from figure1_model import CONFIG,CONNECTIONS,OR2O,R2O,R2E

HERE=Path(__file__).resolve().parent
CASES=['sgc_sac_p','so_a','all_rgc']
DISPLAY_NAMES=['S56/SGC/SAC-P RGCs','SO-A RGCs','All RGCs']
NEURONS=['rgc_other','rgc_so','rgc_sg','tpn_e','tpn_o','mcell','nmlf']
PROJECTIONS=['or2tpn_o','or2tpn_e','ro2tpn_o','ro2tpn_e','rg2tpn_o','rg2tpn_e','tpn_o2nmlf','tpn_e2mcell']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(path)


def source_hashes():
    return {name:sha(HERE/name) for name in ['figure1_final.py','figure1_model.py','figure1_config.json',CONFIG['connection_csv']]}


def validate_sources():
    assert CONFIG['synapse']=='CUBA' and CONFIG['LIF_method']=='exp_auto'
    assert CONFIG['synapse_weight']==.6*(0-(-55))==33
    assert sha(HERE/CONFIG['connection_csv'])==CONFIG['connection_csv_sha256']
    assert bp.__version__=='2.4.4'


def graph_snapshot(net):
    values={}
    for name in NEURONS:
        if hasattr(net,name):
            values[name+'__initial_V']=np.asarray(getattr(net,name).V)
    for name in PROJECTIONS:
        if hasattr(net,name):
            proj=getattr(net,name).proj
            assert isinstance(proj.refs['out'],bp.dyn.CUBA),name
            values[name+'__indices']=np.asarray(proj.comm.indices)
            values[name+'__indptr']=np.asarray(proj.comm.indptr)
    return values


def simulate(net,case,seed,out,initial_graph):
    input_pop='rgc_other' if case=='all_rgc' else 'rgc_so' if case=='so_a' else 'rgc_sg'
    monitors=[name+'.spike' for name in NEURONS if hasattr(net,name)]
    runner=bp.DSRunner(net,monitors=monitors,progress_bar=False)
    inputs=np.ones(round(CONFIG['duration_ms']/CONFIG['dt_ms']))*CONFIG['input_current']
    runner.run(inputs=inputs)
    arrays={'time_ms':np.asarray(runner.mon['ts']),'input':inputs}
    for name in monitors:arrays[name]=np.asarray(runner.mon[name])
    for name in NEURONS:
        if hasattr(net,name):arrays[name+'__final_V']=np.asarray(getattr(net,name).V)
    for tag,pop in [('E','tpn_e'),('O','tpn_o')]:
        arrays['rate_'+tag]=np.asarray(bp.measure.firing_rate(arrays[pop+'.spike'],width=CONFIG['rate_smoothing_ms'],dt=CONFIG['dt_ms']))
    arrays['input_rate']=np.asarray(bp.measure.firing_rate(arrays[input_pop+'.spike'],width=CONFIG['rate_smoothing_ms'],dt=CONFIG['dt_ms']))
    dt_sec=CONFIG['dt_ms']/1000
    ae=float(arrays['rate_E'].sum()*dt_sec);ao=float(arrays['rate_O'].sum()*dt_sec)
    total=ae+ao
    folder=out/f'runs/seed_{seed:03d}';folder.mkdir(parents=True,exist_ok=True)
    raw=folder/f'{case}.npz';graph=folder/f'{case}_graph.npz'
    for path,data in [(raw,arrays),(graph,initial_graph)]:
        temp=path.with_suffix('.npz.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,**data)
        temp.replace(path)
    result=dict(seed=seed,condition=case,AUC_E=ae,AUC_O=ao,AUC_total=total,
                fraction_E=ae/total if total>0 else None,fraction_O=ao/total if total>0 else None,
                raw_sha256=sha(raw),graph_sha256=sha(graph),source_hashes=source_hashes(),
                synapse='CUBA',method='exp_auto',weight=33.,clock='DSRunner physical ms',
                dt_ms=CONFIG['dt_ms'],duration_ms=CONFIG['duration_ms'],input_current=CONFIG['input_current'],
                cell_counts={name:int(getattr(net,name).num) for name in NEURONS if hasattr(net,name)},
                projection_realized_edges={name:int(len(initial_graph[name+'__indices'])) for name in PROJECTIONS if name+'__indices' in initial_graph})
    save_json(raw.with_suffix('.json'),result)
    print('FINAL FIGURE1',seed,case,result['fraction_E'],result['fraction_O'],flush=True)
    return result


def run_seed(seed,out):
    validate_sources();bm.enable_x64();bm.set_platform('cpu');bm.set_dt(CONFIG['dt_ms'])
    np.random.seed(seed);bm.random.seed(seed);clear_name_cache()
    gc.disable();gc.collect=lambda *args,**kwargs:0
    c=CONFIG['counts']
    net=OR2O(c['rgc_so'],c['rgc_sg'],c['rgc_other'],c['tpn_e'],c['tpn_o'],c['mcell'],c['nmlf'],method=CONFIG['LIF_method'])
    simulate(net,'all_rgc',seed,out,graph_snapshot(net))
    # Keep the original construction/random-number order explicitly.
    net_o=R2O(c['rgc_so'],c['rgc_sg'],c['tpn_e'],c['tpn_o'],c['mcell'],c['nmlf'],method=CONFIG['LIF_method'])
    graph_o=graph_snapshot(net_o)
    net_e=R2E(c['rgc_so'],c['rgc_sg'],c['tpn_e'],c['tpn_o'],c['mcell'],c['nmlf'],method=CONFIG['LIF_method'])
    graph_e=graph_snapshot(net_e)
    simulate(net_o,'so_a',seed,out,graph_o)
    simulate(net_e,'sgc_sac_p',seed,out,graph_e)
    save_json(out/f'runs/seed_{seed:03d}/COMPLETE.json',dict(complete=True,seed=seed,source_hashes=source_hashes()))


def run_all(out,workers=4):
    validate_sources();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    protocol=dict(config=CONFIG,source_hashes=source_hashes(),paper_seeds=CONFIG['paper_seeds'],
                  main_J='AUC fraction of fixed-first5 mean unscaled curves; same samples as I.',
                  all15_seeds_retained=True)
    p=out/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol,'Source/config changed; choose a NEW output directory.'
    else:save_json(p,protocol)
    def one(seed):
        flag=out/f'runs/seed_{seed:03d}/COMPLETE.json'
        if flag.exists():
            d=json.loads(flag.read_text());assert d['source_hashes']==source_hashes()
            for case in CASES:
                raw=flag.parent/f'{case}.npz';d=json.loads(raw.with_suffix('.json').read_text());assert sha(raw)==d['raw_sha256'] and sha(raw.with_name(case+'_graph.npz'))==d['graph_sha256']
            return
        log=out/f'logs/seed_{seed:03d}.log';log.parent.mkdir(exist_ok=True)
        with log.open('ab',buffering=0) as f:
            subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--output',str(out),'--seed',str(seed)],cwd=HERE,stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n,f in enumerate(as_completed([pool.submit(one,s) for s in CONFIG['seeds']]),1):
            f.result();save_json(out/'progress.json',dict(completed_seeds=n,total_seeds=len(CONFIG['seeds'])))
    save_json(out/'ALL15_COMPLETE.json',dict(complete=True,conditions=45,seeds=15,source_hashes=source_hashes()))
    export_figures(out)
    return out


def export_figures(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.linewidth':.7,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    out=Path(out);figdir=out/'figures';figdir.mkdir(exist_ok=True)
    records=[];values={};hash_index=[]
    for seed in CONFIG['seeds']:
        for case in CASES:
            p=out/f'runs/seed_{seed:03d}/{case}.npz';d=json.loads(p.with_suffix('.json').read_text())
            assert d['source_hashes']==source_hashes() and sha(p)==d['raw_sha256']
            assert sha(p.with_name(case+'_graph.npz'))==d['graph_sha256']
            with np.load(p) as z:a={k:z[k] for k in z.files}
            assert np.all(a['input']==25.)
            # Independently verify the original 51-sample smoothing convention.
            for tag,pop in [('E','tpn_e'),('O','tpn_o')]:
                spikes=a[pop+'.spike'];count=spikes.sum(axis=1,dtype=np.int64);prefix=np.r_[0,np.cumsum(count,dtype=np.int64)];k=np.arange(len(count))
                native=(prefix[np.minimum(k+26,len(k))]-prefix[np.maximum(k-25,0)])/spikes.shape[1]*200
                assert np.allclose(native,a['rate_'+tag],rtol=1e-12,atol=1e-10)
            values[(seed,case)]=a
            records.append({k:d[k] for k in ['seed','condition','AUC_E','AUC_O','AUC_total','fraction_E','fraction_O']})
            hash_index.append(dict(path=str(p),raw_sha256=d['raw_sha256'],graph_sha256=d['graph_sha256']))
    pd.DataFrame(records).to_csv(out/'all15_seed_AUC_and_fractions.csv',index=False)
    areas=[];scales=[];curve_rows=[];curves={}
    for case in CASES:
        trials=[values[(s,case)] for s in CONFIG['paper_seeds']]
        e=np.mean([a['rate_E'] for a in trials],axis=0);o=np.mean([a['rate_O'] for a in trials],axis=0);t=trials[0]['time_ms']
        scale=float(max(e.max(),o.max()));assert scale>0
        ae=float(e.sum()*CONFIG['dt_ms']/1000);ao=float(o.sum()*CONFIG['dt_ms']/1000)
        assert np.isclose(ae/(ae+ao),(e/scale).sum()/((e/scale).sum()+(o/scale).sum()),rtol=0,atol=1e-14)
        curves[case]=(t,e,o,scale)
        areas.append(dict(condition=case,n=len(trials),AUC_E=ae,AUC_O=ao,AUC_total=ae+ao,fraction_E=ae/(ae+ao),fraction_O=ao/(ae+ao),aggregation='AUC of fixed-first5 mean raw curves'))
        scales.append(dict(condition=case,common_scale_Hz=scale,same_scale_for_E_and_O=True,used_for_I_display_only=True,J_uses_raw_AUC=True))
        curve_rows.extend(dict(condition=case,time_ms=float(t[i]),raw_rate_E_Hz=float(e[i]),raw_rate_O_Hz=float(o[i]),display_E=float(e[i]/scale),display_O=float(o[i]/scale)) for i in range(len(t)))
    pd.DataFrame(areas).to_csv(out/'Figure1J_AUC_source_data_n5.csv',index=False)
    pd.DataFrame(scales).to_csv(out/'Figure1I_display_scales.csv',index=False)
    pd.DataFrame(curve_rows).to_csv(out/'Figure1I_mean_curve_source_data_n5.csv',index=False)
    save_json(out/'ALL45_RAW_RESULTS_VERIFIED.json',hash_index)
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
    g=CONNECTIONS.loc[['SGC_SAC_P_RGC','SO_A_RGC','other_RGC'],['TPN-E','TPN-O']]
    g.to_csv(out/'Figure1G_probability_source_data.csv')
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
    save_json(out/'EXPORT_COMPLETE.json',dict(complete=True,source_hashes=source_hashes(),seeds=15,
        paper_seeds=CONFIG['paper_seeds'],changed_panels=['G','I','J'],J_calculated_before_display_scaling=True,
        main_J_aggregation='AUC fraction of the first five mean traces',all45_raw_results_verified=True))
    return pd.DataFrame(areas)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=HERE/'results/Figure1_CUBA_final')
    parser.add_argument('--workers',type=int,default=4);parser.add_argument('--seed',type=int);parser.add_argument('--plot-only',action='store_true');args=parser.parse_args()
    out=args.output.resolve()
    if args.seed is not None:
        run_seed(args.seed,out);os._exit(0)
    if args.plot_only:export_figures(out)
    else:run_all(out,args.workers)
