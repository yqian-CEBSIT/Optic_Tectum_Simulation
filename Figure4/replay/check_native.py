"""Compare the fixed-graph evaluator with native BrainPy operators on initialization and evoked input."""
import argparse
import numpy as np
from flexibility import drive, profiles, rgc_events, simulate
STATES=('V','t_last','ge','gi','spike')

def run_native(g,u,threshold):
    import brainpy as bp
    import brainpy.math as bm
    from brainpy._src.math.object_transform.naming import clear_name_cache
    bm.enable_x64();bm.set_platform('cpu');clear_name_cache()
    n=len(g['V']);b=g['bounds']
    lif=bp.dyn.LifRef(n,V_rest=-60.,V_th=bm.asarray(threshold),V_reset=-60.,tau=20.,tau_ref=5.,R=1.,
        V_initializer=bp.init.Constant(0.),method='exp_auto')
    lif.V.value=bm.asarray(g['V']);lif.t_last_spike.value=bm.asarray(g['t_last']);lif.spike.value=bm.asarray(g['spike'])
    ge=bp.dyn.Expon(n,tau=5.,method='exp_auto');gi=bp.dyn.Expon(n,tau=10.,method='exp_auto')
    ge.g.value=bm.asarray(g['ge']);gi.g.value=bm.asarray(g['gi']);blocks=[]
    for k in range(52):
        lo,hi=b[k:k+2];start,end=g['indptr'][lo],g['indptr'][hi]
        assert np.all(g['weights'][lo:hi]==g['weights'][lo])
        if start==end:continue
        blocks.append((int(lo),int(hi),bm.asarray(g['indices'][start:end],dtype=bm.int32),
            bm.asarray(g['indptr'][lo:hi+1]-start,dtype=bm.int32),float(g['weights'][lo])))
    def step(t,x):
        bp.share.save(t=t);ge();gi();current=bm.zeros(n,dtype=bm.float64)
        for k in range(6):current=current.at[b[k]:b[k+1]].set(x[k])
        spike=lif(current+ge.g+gi.g)
        for lo,hi,ix,ptr,w in blocks:
            received=bm.event.csrmv(w,ix,ptr,spike[lo:hi],shape=(hi-lo,n),transpose=True)
            if w<0:gi.g.value+=received
            else:ge.g.value+=received
        return bm.stack((bm.sum(spike[b[-3]:b[-2]],dtype=bm.int32),bm.sum(spike[b[-2]:b[-1]],dtype=bm.int32)))
    @bm.jit
    def advance(start,x):return bm.for_loop(step,(bm.arange(len(x))+start,x))
    chunks=[]
    with bm.environment(dt=.1):
        for first in range(0,len(u),10000):chunks.append(np.asarray(advance(bm.asarray(first),bm.asarray(u[first:first+10000]))))
    return np.concatenate(chunks),dict(zip(('final_'+k for k in STATES),
        [np.asarray(v).copy() for v in (lif.V,lif.t_last_spike,ge.g,gi.g,lif.spike)]))



if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph',required=True)
    g=dict(np.load(parser.parse_args().graph))
    for degree,method,activation in [(10,'methods','DL'),(16,'methods','SL'),(10,'10deg_proxy','1')]:
        u=drive(degree)
        sample=np.concatenate((u[:2500],u[350000:357500]))
        threshold=next(v for m,a,b,v in profiles(degree) if (m,a,b)==(method,activation,'none'))
        fast=simulate(g,rgc_events(g,sample),threshold)
        original,_=run_native(g,sample,np.repeat(threshold,np.diff(g['bounds'])))
        np.testing.assert_array_equal(fast,original)
        print(degree,method,activation,len(fast),'time steps identical',flush=True)
