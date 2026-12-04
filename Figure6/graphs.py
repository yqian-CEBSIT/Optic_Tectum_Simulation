"""Recurrent TIN graph controls. Keep the initial state and all boundary edges within seed."""
from pathlib import Path
import random
import numpy as np
import pandas as pd
from numba import njit
ROOT=Path(__file__).resolve().parents[1]

def recurrent(g):
    src = np.repeat(np.arange(len(g['V']), dtype=np.int32), np.diff(g['indptr']))
    lo, hi = map(int, (g['bounds'][6], g['bounds'][-3]))
    mask = (src >= lo) & (src < hi) & (g['indices'] >= lo) & (g['indices'] < hi)
    return src, mask, src[mask]-lo, g['indices'][mask]-lo, lo, hi

def block_counts(s, t, inhibitory):
    return {a+b: int(np.sum((inhibitory[s] == (a == 'I')) &
                            (inhibitory[t] == (b == 'I'))))
            for a in 'EI' for b in 'EI'}

def rng_for(seed,tag):return np.random.default_rng(np.random.SeedSequence([20261201,seed,tag,48819]))

def uniform_undirected(n,m,rng):
    """Uniform simple G(n,m), sampled without replacement, no loops."""
    assert 0<=m<=n*(n-1)//2
    keys=np.empty(0,np.int64)
    while len(keys)<m:
        take=int((m-len(keys))*1.15)+64
        a=rng.integers(n,size=take);b=rng.integers(n,size=take);keep=a!=b
        keys=np.union1d(keys,np.minimum(a[keep],b[keep])*n+np.maximum(a[keep],b[keep]))
    keys=rng.choice(keys,m,replace=False)
    return keys//n,keys%n

def ba_undirected(n,m,seed,rng):
    """Standard preferential attachment, initial(m+1)-node star, no repairs."""
    assert 1<=m<n
    prng=random.Random(int(seed));s=[0]*m;t=list(range(1,m+1));repeated=s+t
    for new in range(m+1,n):
        targets=set()
        while len(targets)<m:targets.add(repeated[prng.randrange(len(repeated))])
        targets=sorted(targets);s.extend([new]*m);t.extend(targets)
        repeated.extend(targets);repeated.extend([new]*m)
    assert len(s)==m*(n-m)
    # Random labels prevent early growth/hub status being assigned to the first
    # excitatory types merely because of the CSV ordering.
    perm=rng.permutation(n);a=perm[np.asarray(s)];b=perm[np.asarray(t)]
    return np.minimum(a,b),np.maximum(a,b)

def closest_ba_m(n,target_directed_edges):
    return min(range(1,n//2+1),key=lambda m:(abs(2*m*(n-m)-target_directed_edges),m))

@njit(cache=True)
def original_fixedprob_targets(npre,npost,k,numpy_seed):
    """Same Numba choice-without-replacement as BrainPy2.4.4 FixedProb._iii."""
    np.random.seed(numpy_seed)
    targets=np.empty((npre,k),np.int32)
    for i in range(npre):targets[i]=np.random.choice(npost,k,replace=False)
    return targets.ravel()

def sample_type_edges(g,prob,seed):
    b=g['bounds'];lo=int(b[6]);n=int(b[-3]-lo);parts=[]
    for i in range(6,50):
        for j in range(6,50):
            p=float(prob[i,j]);npre=int(b[i+1]-b[i]);npost=int(b[j+1]-b[j]);k=int(npost*p)
            if k==0:continue
            connseed=int(np.random.SeedSequence([20261201,seed,i,j,413]).generate_state(1)[0]%(2**31-1))
            native_seed=int(np.random.RandomState(connseed).randint(0,int(1e8)))
            t=original_fixedprob_targets(npre,npost,k,native_seed)+int(b[j]-lo)
            s=np.repeat(np.arange(int(b[i]-lo),int(b[i+1]-lo),dtype=np.int64),k)
            parts.append(s*n+t)
    return np.concatenate(parts) if parts else np.empty(0,np.int64)

def rebuild(g,keys):
    src,mask,os,ot,lo,hi=recurrent(g);n=hi-lo;keys=np.sort(keys)
    assert len(np.unique(keys))==len(keys)
    s=keys//n;t=keys%n
    ext=g['indices'][~mask];es=src[~mask];ep=np.r_[0,np.cumsum(np.bincount(es,minlength=len(g['V'])))]
    rp=np.r_[0,np.cumsum(np.bincount(s,minlength=n))];rows=[];lens=[]
    for cell in range(len(g['V'])):
        old=ext[ep[cell]:ep[cell+1]]
        if lo<=cell<hi:
            row=np.r_[old[old<lo],t[rp[cell-lo]:rp[cell-lo+1]]+lo,old[old>=hi]].astype(np.int32)
        else:row=old
        rows.append(row);lens.append(len(row))
    new=dict(g);new['indices']=np.concatenate(rows);new['indptr']=np.r_[0,np.cumsum(lens)].astype(g['indptr'].dtype)
    ns,nm,ss,tt,_,_=recurrent(new)
    assert np.array_equal(ns[~nm],src[~mask]) and np.array_equal(new['indices'][~nm],g['indices'][~mask])
    for k in set(g)-{'indices','indptr'}:assert np.array_equal(new[k],g[k]),k
    color=g['weights'][lo:hi]<0
    return new,dict(cells=len(g['V']),TIN_cells=n,TIN_E=int((~color).sum()),TIN_I=int(color.sum()),
        recurrent_edges=len(keys),biological_recurrent_edges=len(os),edge_count_relative_difference=float(len(keys)/len(os)-1),
        cell_pair_density=float(len(keys)/(n*n)),individual_autapses=int(np.sum(s==t)),
        EE_EI_IE_II=block_counts(s,t,color),absolute_recurrent_weight=float(np.abs(g['weights'][lo+s]).sum()),
        signed_recurrent_weight=float(g['weights'][lo+s].sum()),
        four_block_counts_not_forced=True,all_boundary_edges_exactly_preserved=True,all_states_counts_and_source_weights_exactly_preserved=True)


def rewire(g, seed, percent):
    _,_,s,t,lo,hi=recurrent(g);n=hi-lo;keys=s*n+t
    original=set(map(int,keys));available=s!=t;negative=g['weights'][lo+s]<0
    pools=[np.flatnonzero(available&(~negative)),np.flatnonzero(available&negative)]
    rng=np.random.default_rng(np.random.SeedSequence([20261201,7319,seed,percent]));selected=set();new=[];newset=set()
    pairs=round(len(keys)*(percent/100)/2);by_class=[round(pairs*len(pools[0])/sum(map(len,pools))),0];by_class[1]=pairs-by_class[0]
    for pool,count in zip(pools,by_class):
        accepted=attempts=0
        while accepted<count:
            attempts+=1;assert attempts<max(10000,count*100)
            a,b=map(int,rng.choice(pool,2,replace=False))
            if a in selected or b in selected or s[a]==s[b] or t[a]==t[b]:continue
            if s[a]==t[b] or s[b]==t[a]:continue
            x=int(s[a]*n+t[b]);y=int(s[b]*n+t[a])
            if x in original or y in original or x in newset or y in newset:continue
            selected.update([a,b]);new.extend([x,y]);newset.update([x,y]);accepted+=1
    keep=np.ones(len(keys),bool);keep[list(selected)]=False;updated=np.r_[keys[keep],np.asarray(new,np.int64)]
    ns=updated//n;nt=updated%n
    assert len(updated)==len(keys) and len(np.unique(updated))==len(keys)
    assert np.array_equal(np.bincount(s,minlength=n),np.bincount(ns,minlength=n))
    assert np.array_equal(np.bincount(t,minlength=n),np.bincount(nt,minlength=n))
    for sign in [False,True]:
        a=(g['weights'][lo+s]<0)==sign;b=(g['weights'][lo+ns]<0)==sign
        assert np.array_equal(np.bincount(t[a],minlength=n),np.bincount(nt[b],minlength=n))
    graph,audit=rebuild(g,updated)
    assert block_counts(s,t,g['weights'][lo:hi]<0)==block_counts(ns,nt,g['weights'][lo:hi]<0)
    audit.update(four_block_counts_not_forced=False,four_block_counts_exactly_preserved=True)
    assert int((ns==nt).sum())==int((s==t).sum())
    return graph


def graph_for(intact, seed, architecture):
    """Modify only the recurrent block, or remove all incident TIN edges for no_TIN."""
    if architecture == 'biological':
        return intact
    if architecture.startswith('rewire_'):
        return rewire(intact, seed, int(architecture.split('_')[1].removesuffix('pct')))
    _, _, source, target, lo, hi = recurrent(intact)
    n = hi-lo
    if architecture in ('ER_cell','BA_cell'):
        rng = rng_for(seed, 21 if architecture=='ER_cell' else 22)
        if architecture=='ER_cell':
            a,b=uniform_undirected(n, round(len(source)/2), rng)
        else:
            a,b=ba_undirected(n, closest_ba_m(n,len(source)), 20261201+seed*7919+22, rng)
        keys=np.r_[a*n+b,b*n+a]
    elif architecture=='no_TIN':
        src=np.repeat(np.arange(len(intact['V'])),np.diff(intact['indptr']))
        dst=intact['indices']
        keep=~(((src>=lo)&(src<hi))|((dst>=lo)&(dst<hi)))
        prefix=np.r_[0,np.cumsum(keep,dtype=np.int64)]
        return dict(intact,indices=dst[keep],indptr=prefix[intact['indptr']])
    else:
        matrix=pd.read_csv(ROOT/'Figure2/neuron_connections_whole.csv',index_col=0).astype(float)
        types=matrix.index[6:-2]
        if architecture=='matrix_shuffled':
            block=matrix.loc[types,types].to_numpy()
            matrix.loc[types,types]=rng_for(seed,13).permutation(block.ravel()).reshape(block.shape)
        elif architecture in ('threshold_1um','threshold_4um'):
            folder = ROOT/'Figure6/data' if architecture=='threshold_4um' else ROOT/'reviewer_controls/source_inputs'
            block=pd.read_csv(folder/f'{architecture}_tin.csv',index_col=0)
            matrix.loc[types,types]=block.loc[types,types]
        else:
            raise ValueError(f'Unknown architecture {architecture}')
        keys=sample_type_edges(intact,matrix.to_numpy().round(3),seed)
    return rebuild(intact,keys)[0]


def shuffle_thresholds(values,bounds,seed,rep,percent):
    """Move SL/DL together within each biological pool, with nested 50% and 100% shuffles."""
    if percent==0: return values
    if percent not in (50,100) or rep not in (1,2,3): raise ValueError('Invalid shuffle or repetition')
    result=values.copy()
    rng=np.random.default_rng(np.random.SeedSequence([20261201,seed,rep,58831]))
    edges=bounds[[6,26,50,52]]
    for i,(lo,hi) in enumerate(zip(edges,edges[1:])):
        n=hi-lo
        perm=rng.permutation(n)
        if percent==100:
            result[lo:hi]=values[lo+perm]
        else:
            selector=np.random.default_rng(np.random.SeedSequence([20261201,seed,rep,58831,50,i]))
            keep=selector.choice(n,n//2,replace=False)
            mask=np.zeros(n,bool)
            mask[keep]=True
            source=perm[keep].copy()
            while np.any(~mask[source]):
                outside=~mask[source]
                source[outside]=perm[source[outside]]
            np.testing.assert_array_equal(np.sort(source),np.sort(keep))
            result[lo+keep]=values[lo+source]
    return result
