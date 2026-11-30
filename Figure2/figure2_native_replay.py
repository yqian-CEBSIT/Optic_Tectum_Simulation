"""Native Figure2 replay using the accepted Notebook model and mean-cell AUC.

Example: python figure2_native_replay.py --task looming --condition top1_I_ns --seed 1
Default 600000 steps is the complete 60-second run. --steps 10000 is a 1-second
implementation diagnostic only. No dependency on the original audit workspace.
"""
from pathlib import Path
import argparse
import ast
import contextlib
import gc
import hashlib
import io
import json
import os
import time

import brainpy as bp
import brainpy.math as bm
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from brainpy._src.math.object_transform.naming import clear_name_cache

HERE = Path(__file__).resolve().parent
SNAP = HERE


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(args):
    started=time.perf_counter()
    bm.enable_x64()
    bm.set_platform('cpu')
    book=SNAP/f'Figure2_Simulation_WholeOT_{"L" if args.task=="looming" else "S"}.ipynb'
    nb=json.loads(book.read_text())
    source=next(''.join(c.get('source',[])) for c in nb['cells']
                if c.get('cell_type')=='code' and 'class Whole_OT' in ''.join(c.get('source',[])))
    tree=ast.parse(source)
    first=next(n.lineno for n in tree.body if isinstance(n,ast.ClassDef))
    nodes=[n for n in tree.body if n.lineno<first or isinstance(n,ast.ClassDef) and n.name in ['Exponential','Whole_OT']]
    env=dict(bp=bp,bm=bm,np=np,pd=pd,interp1d=interp1d)
    cwd=Path.cwd()
    os.chdir(SNAP)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(book),'exec'),env)
    finally:
        os.chdir(cwd)
    assert env['input_gain_coeff']==65
    names=env['neuron_types']
    numbers=env['neuron_numbers']
    matrix_files = {
        'intact': 'neuron_connections_whole.csv',
        'no_TIN': 'neuron_connections_whole_ab.csv',
        'specific': 'neuron_connections_whole_cri_L_test.csv' if args.task == 'looming' else 'neuron_connections_whole_cri_S_test.csv',
        'nonspecific': 'neuron_connections_whole_noncri_L.csv' if args.task == 'looming' else 'neuron_connections_whole_noncri_S.csv',
        'top1_I_ns': 'neuron_connections_whole_top1_I_ns.csv',
    }
    matrix_path = SNAP / matrix_files[args.condition]
    original = pd.read_csv(SNAP / 'neuron_connections_whole.csv', index_col=0)
    matrix = pd.read_csv(matrix_path, index_col=0)
    assert names == original.index.tolist() == original.columns.tolist() == matrix.index.tolist() == matrix.columns.tolist()
    if args.condition == 'top1_I_ns':
        assert (matrix.loc['I_ns'] == 0).all() and (matrix['I_ns'] == 0).all()
        assert np.array_equal(matrix.drop(index='I_ns', columns='I_ns').to_numpy(float),
                              original.drop(index='I_ns', columns='I_ns').to_numpy(float))
    env['conn_matrix']=matrix.to_numpy(float).round(3)
    np.random.seed(args.seed)
    bm.random.seed(args.seed)
    clear_name_cache()
    gc.disable()
    # Avoid BrainPy's explicit gc.collect on thousands of objects during exit;
    # this changes no graph generation, random seed or numerical operator.
    gc.collect=lambda *a,**kw:0
    with contextlib.redirect_stdout(io.StringIO()):
        net=env['Whole_OT']()
    inputs=np.column_stack([np.asarray(env[f'inp{i}']) for i in range(1,7)])
    assert inputs.shape==(600000,6)
    def step(t,*channels):
        bp.share.save(t=t)
        out=net(*channels)
        return bm.stack((bm.sum(out[1]),bm.sum(out[0])))
    chunks=[]
    with bm.environment(dt=.1):
        for first in range(0,args.steps,60000):
            end=min(first+60000,args.steps)
            vals=tuple(bm.asarray(inputs[first:end,j]) for j in range(6))
            chunks.append(np.asarray(bm.for_loop(step,(bm.arange(first,end),*vals))))
            print(args.task,args.seed,end,'/',args.steps,'steps',round(time.perf_counter()-started,1),'s',flush=True)
    counts=np.concatenate(chunks)
    args.output.mkdir(parents=True,exist_ok=True)
    out=args.output/f'{args.task}_{args.condition}_seed{args.seed:03d}_steps{args.steps}.npz'
    np.savez_compressed(out,counts=counts,final_V=np.concatenate([np.asarray(net.neurons[n].V) for n in names]))
    result=dict(task=args.task,condition=args.condition,seed=args.seed,steps=args.steps,gain=65,dt_ms=.1,
                original_step_index_clock=True,matrix_probability_decimals=3,matrix_sha256=sha(matrix_path),
                source_notebook_sha256=sha(book),native_BrainPy=True,raw_sha256=sha(out),
                is_full_Figure2_run=args.steps==600000,seconds_elapsed=time.perf_counter()-started)
    if args.steps==600000:
        k=np.arange(len(counts))
        prefix=np.vstack([np.zeros((1,2),np.int64),np.cumsum(counts,axis=0,dtype=np.int64)])
        rates=(prefix[np.minimum(k+5001,len(counts))]-prefix[np.maximum(k-5000,0)])/np.array([numbers['TPN_E'],numbers['TPN_O']])
        a=rates[300000:450000].sum(0)
        result.update(E_auc_sample_sum=float(a[0]),O_auc_sample_sum=float(a[1]),
                      accuracy=float(a[int(args.task=='smd')]/a.sum()) if a.sum()>0 else None,
                      window_s=[30,45],readout='1000ms smoothed mean-per-cell rate AUC fraction')
    out.with_suffix('.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=['looming','smd'],required=True)
    p.add_argument('--condition',choices=['intact','no_TIN','specific','nonspecific','top1_I_ns'],default='intact')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--steps',type=int,default=600000)
    p.add_argument('--output',type=Path,default=HERE/'results/native_replay')
    args=p.parse_args()
    assert 1<=args.steps<=600000
    main(args)
    os._exit(0)
