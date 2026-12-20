from rerun import *
import json
def verify():
 for i in range(2):
  g=nx.gnp_random_graph(120,.05+.13*i,seed=i,directed=True)
  a=nx.to_scipy_sparse_array(g,format='csr')
  a=csr_matrix(a,dtype=float)
  a.indices=a.indices.astype('int32');a.indptr=a.indptr.astype('int32')
  l,c,p=undirected(a)
  u=g.to_undirected()
  u=u.subgraph(max(nx.connected_components(u),key=len))
  assert len(u)==l
  np.testing.assert_allclose([c,p],[nx.average_clustering(u),nx.average_shortest_path_length(u)],atol=1.e-12)
 p,k=load();seed=1;n=int(k.sum());rng=np.random.RandomState(seed);prng=random.Random(seed)
 s,t=tin(p,k,rng);m=len(s)
 z=pd.read_csv('network_metrics.csv')
 vals={}
 for label in ['TIN','ER','BA']:
  if label!='TIN':s,t,_,_=control(label,n,m,rng,prng)
  g=nx.DiGraph();g.add_nodes_from(range(n));g.add_edges_from(zip(s.tolist(),t.tolist()))
  row=z.loc[(z.network==label)&(z.seed==seed)].iloc[0]
  r=nx.degree_assortativity_coefficient(g,x='out',y='out')
  assert g.number_of_edges()==row.m
  np.testing.assert_allclose([r,nx.density(g)],[row.out_out,row.density],atol=1.e-11)
  print('NetworkX seed 1',label,r,row.out_out,flush=True)
  vals[label]=r
  del g
 assert all(z.groupby('seed').n.nunique()==1) and all(z.groupby('seed').m.nunique()==1)
 out=z.pivot(index='seed',columns='network',values='out_out')
 for k in ['ER','BA']:
  out['TIN_minus_'+k]=out.TIN-out[k]
 out.to_csv('out_out_by_seed.csv')
 with open('validation.json','w')as f:
  json.dump(dict(networkx=nx.__version__,seed_1_networkx=vals,network_size_matches=True,small_graph_check=True),f,indent=2)
 print(out.agg(['mean','min','max']))
if __name__=='__main__':verify()
