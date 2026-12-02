"""Export the adjacency, original voltage initialization and population bounds from Figure 2."""
from pathlib import Path
import argparse
import ast
import contextlib
import gc
import io
import json
import os
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.interpolate import interp1d
from numba import njit
F2 = Path(__file__).resolve().parents[1]/'Figure2'


@njit(cache=True)
def original_fixedprob_targets(npre,npost,k,numpy_seed):
    np.random.seed(numpy_seed)
    out=np.empty((npre,k),np.int32)
    for i in range(npre):
        out[i]=np.random.choice(npost,k,replace=False)
    return out.ravel()


def notebook_model(book=None):
    import brainpy as bp
    import brainpy.math as bm
    bm.enable_x64()
    bm.set_platform('cpu')
    if book is None:
        book=F2/'Figure2_Simulation_WholeOT_L.ipynb'
    nb=json.loads(book.read_text())
    source=next(''.join(c.get('source',[])) for c in nb['cells']
                if c.get('cell_type')=='code' and 'class Whole_OT' in ''.join(c.get('source',[])))
    tree=ast.parse(source)
    first=next(n.lineno for n in tree.body if isinstance(n,ast.ClassDef))
    nodes=[n for n in tree.body if n.lineno<first or isinstance(n,ast.ClassDef) and n.name in ['Exponential','Whole_OT']]
    env=dict(bp=bp,bm=bm,np=np,pd=pd,interp1d=interp1d)
    cwd=Path.cwd()
    os.chdir(book.parent)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(book),'exec'),env)
    finally:
        os.chdir(cwd)
    return env

def build(seed, decimals=3, *, population_counts=None, probabilities=None, book=None):
    import brainpy as bp
    import brainpy.math as bm
    from brainpy._src.math.object_transform.naming import clear_name_cache
    env=notebook_model(book)
    names=env["neuron_types"]
    if population_counts is not None:
        env["neuron_numbers"]=population_counts
    sizes=[env["neuron_numbers"][name] for name in names]
    bounds=np.r_[0,np.cumsum(sizes)]
    if probabilities is None:
        probabilities=pd.read_csv(F2/"neuron_connections_whole.csv",index_col=0).to_numpy()
    env["conn_matrix"]=probabilities.round(decimals)
    if population_counts is not None:
        # Public WholeOT skips projections with empty source or target groups.
        empty=np.asarray(sizes)==0
        env["conn_matrix"][empty,:]=0
        env["conn_matrix"][:,empty]=0
    # Run the actual notebook's neuron and synapse loops. Retain each native
    # FixedProb draw as CSR and run the previously validated event-based solver.
    blocks={}
    def capture(pre,post,prob,g_max,tau):
        connector=bp.conn.FixedProb(prob,pre=pre.num,post=post.num)
        k=int(post.num*prob)
        ix=original_fixedprob_targets(pre.num,post.num,k,int(connector._nprand.randint(0,int(1e8))))
        blocks[id(pre),id(post)] = sparse.csr_matrix((np.ones(len(ix),np.uint8),ix,np.arange(pre.num+1)*k),shape=(pre.num,post.num))
        assert (g_max,tau) in ((.6,5.),(-6.7,10.))
    env["Exponential"]=capture
    np.random.seed(seed)
    bm.random.seed(seed)
    clear_name_cache()
    with contextlib.redirect_stdout(io.StringIO()):
        net=env["Whole_OT"]()
    ids=[id(net.neurons[name]) for name in names]
    rows=[]
    for i,src in enumerate(ids):
        pieces=[blocks.get((src,dst),sparse.csr_matrix((sizes[i],sizes[j]),dtype=np.uint8)) for j,dst in enumerate(ids)]
        rows.append(sparse.hstack(pieces,format="csr"))
    mat=sparse.vstack(rows,format="csr")
    return dict(indices=mat.indices,indptr=mat.indptr.astype(np.int64),bounds=bounds,weights=np.repeat(
        [-6.7 if n.startswith("I") or "I_" in n else .6 for n in names],sizes),V=np.concatenate([np.asarray(net.neurons[n].V) for n in names]),
        t_last=np.concatenate([np.asarray(net.neurons[n].t_last_spike) for n in names]),
        ge=np.zeros(bounds[-1]),gi=np.zeros(bounds[-1]),spike=np.zeros(bounds[-1],bool))

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.out,**build(a.seed))
