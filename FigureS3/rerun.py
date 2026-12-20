"""Current 44 TINs. Legacy Bernoulli reservoir and two count-matched controls."""
from pathlib import Path
import os, random, time, ctypes as ct, csv, hashlib, sys
import numpy as np, pandas as pd, networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from concurrent.futures import ProcessPoolExecutor
lib=ct.CDLL('./reach.so')
lib.metrics.argtypes=[ct.c_int]+[np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')]*2+[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]
def load():
 p=pd.read_csv('P44.csv',index_col=0)
 k=pd.read_csv('N44.csv',index_col=0).iloc[:,0]
 assert len(k)==44 and k.sum()==11448 and k.iloc[:20].sum()==3352
 assert p.index.equals(k.index) and p.columns.equals(k.index)
 assert (k.index[:20].str.startswith('E_')).all() and (k.index[20:].str.startswith('I_')).all()
 assert np.all((p.values>=0)&(p.values<=1))
 return p.values,k.to_numpy()
def tin(p,k,rng):
 start=np.r_[0,k.cumsum()];s=[];t=[]
 for i,j in zip(*np.where(p>0)):
  x,y=np.where(rng.random_sample((k[i],k[j]))<p[i,j])
  s.append(x+start[i]);t.append(y+start[j])
 return np.concatenate(s).astype('int32'),np.concatenate(t).astype('int32')
def control(name,n,m,rng,prng):
 # Same NetworkX generators as reservoir.ipynb and unbiased adjustment to the exact TIN edge count.
 if name=='ER':
  g=nx.fast_gnp_random_graph(n,m/(n*(n-1)),directed=True,seed=prng)
  ba_m=0
 else:
  ba_m=int(round(m/n))
  g=nx.barabasi_albert_graph(n,ba_m,seed=prng)
 raw_m=g.number_of_edges()
 keys=np.fromiter((i*n+j for i,j in g.edges()),np.int64,count=raw_m)
 del g
 if name=='BA':
  flip=rng.random_sample(raw_m)>=0.5
  keys[flip]=keys[flip]%n*n+keys[flip]//n
 if len(keys)>m:
  rng.shuffle(keys)
  keys=keys[:m]
 elif len(keys)<m:
  # Uniform sampling without replacement among missing ordered pairs, excluding loops.
  # Avoid constructing a Python list of over 130 million non-edges.
  mask=np.zeros(n*n,dtype=bool);mask[keys]=True;mask[::n+1]=True
  add=[]
  while len(add)<m-raw_m:
   code=rng.randint(0,n*n)
   if not mask[code]:add.append(code);mask[code]=True
  keys=np.r_[keys,add]
 assert len(keys)==m
 s=(keys//n).astype('int32');t=(keys%n).astype('int32')
 assert not (s==t).any()
 return s,t,raw_m,ba_m
def undirected(a):
 u=a.maximum(a.T);u.setdiag(0);u.eliminate_zeros()
 _,labels=connected_components(u,directed=False)
 ix=np.flatnonzero(labels==np.bincount(labels).argmax())
 u=u[ix][:,ix].tocsr();u.sort_indices()
 res=np.zeros(4);lib.metrics(u.shape[0],u.indptr,u.indices,res)
 assert np.isclose(res[2],1.)
 return len(ix),res[0],res[1]
def analyze(name,n,s,t,seed,raw_m,ba_m):
 m=len(s)
 a=csr_matrix((np.ones(m),(s,t)),shape=(n,n))
 assert a.nnz==m and a.max()==1
 do=np.bincount(s,minlength=n);di=np.bincount(t,minlength=n);d=do+di
 keep=s!=t
 r=np.corrcoef(do[s],do[t])[0,1]
 x=do-np.average(do,weights=do);y=do-np.average(do,weights=di)
 np.testing.assert_allclose(r,x@(a@y)/np.sqrt((do@(x*x))*(di@(y*y))),atol=1.e-11)
 ds=np.bincount(s[keep],minlength=n)
 r2=np.corrcoef(ds[s[keep]],ds[t[keep]])[0,1]
 nmax,cc,path=undirected(a)
 rec=dict(seed=seed,network=name,n=n,m=m,before_matching=raw_m,ba_m=ba_m,loops=m-keep.sum(),largest_component=nmax,
          clustering=cc,path=path,out_out=r,density=m/(n*(n-1)),out_out_no_loops=r2,density_no_loops=keep.sum()/(n*(n-1)),
          total_total=np.corrcoef(d[s],d[t])[0,1],out_in=np.corrcoef(do[s],di[t])[0,1],mean_total_degree=d.mean(),max_degree=d.max(),
          edge_sha256=hashlib.sha256(np.sort(s.astype(np.int64)*n+t).astype('<i8').tobytes()).hexdigest())
 hist=[]
 for grp,ds in [('all',d)]+([('E',d[:3352]),('I',d[3352:])] if name=='TIN' else []):
  h=np.bincount(ds)
  hist.extend((seed,name,grp,i,h[i],len(ds),h[i]/len(ds)) for i in np.flatnonzero(h))
 if name=='TIN':
  counts=np.bincount(2*(s>=3352)+(t>=3352),minlength=4)
  for tag,f in zip(['EE','EI','IE','II'],counts):
   rec[tag]=f/m;rec[tag+'_n']=f
 return rec,hist
def run(seed):
 p,k=load();n=int(k.sum());rng=np.random.RandomState(seed);prng=random.Random(seed)
 s,t=tin(p,k,rng);m=len(s)
 R=[];H=[]
 for label in ['TIN','ER','BA']:
  if label=='TIN':raw_m=m;ba_m=0
  else:s,t,raw_m,ba_m=control(label,n,m,rng,prng)
  rec,hist=analyze(label,n,s,t,seed,raw_m,ba_m)
  H.extend(hist);R.append(rec)
  print(seed,label,m,rec['out_out'],rec['path'],flush=True)
 pd.DataFrame(R).to_csv(f'cache/metrics{seed}.csv',index=False)
 pd.DataFrame(H,columns=['seed','network','population','degree','count','population_size','probability']).to_csv(f'cache/dist{seed}.csv',index=False)
def pool(tag):
 return pd.concat([pd.read_csv(f'cache/{tag}{i}.csv')for i in range(1,16)],ignore_index=True)
if __name__=='__main__':
 Path("cache").mkdir(exist_ok=True)
 with ProcessPoolExecutor(max_workers=int(os.environ.get("JOBS",2))) as ex:list(ex.map(run,range(1,16)))
 z=pool('metrics')
 assert len(z)==45 and (z.groupby('seed').m.nunique()==1).all()
 assert z.edge_sha256.nunique()==45
 z.to_csv('network_metrics.csv',index=False)
 h=pool('dist');h.to_csv('degree_histograms.csv',index=False)
 np.testing.assert_allclose(h.groupby(['seed','network','population']).probability.sum(),1.)
 j=h.groupby(['network','population','degree'],as_index=False).probability.sum();j.probability/=15
 j.to_csv('mean_distribution.csv',index=False)
 print(z.groupby('network')[['out_out','out_out_no_loops','path','clustering','total_total','density','mean_total_degree']].agg(['mean','min','max']).T.to_string(),flush=True)
