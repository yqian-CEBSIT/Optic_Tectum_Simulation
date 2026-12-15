"""Figure 1G, I, J. RGC input, TPN rates and AUC fractions."""
from pathlib import Path
import sys
import brainpy as bp
import brainpy.math as bm
from brainpy._src.math.object_transform.naming import clear_name_cache
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import matrix, save

# Probability rows/columns: other RGC, E, M-cell, O, NMLF, other TPN, SGC/SAC, SO.

P = matrix(1,'probability')
CASES = ('all_rgc','so_a','sgc_sac_p')


class Network(bp.DynSysGroup):
    def __init__(self, case):
        super().__init__()
        self.case = case

        def cells(n, rest=-60., reset=-60., ref=5.):
            return bp.dyn.LifRef(n, V_rest=rest, V_th=-50., V_reset=reset, tau=20.,
                                tau_ref=ref, V_initializer=bp.init.Normal(-55., 2.), method='exp_auto')

        if case == 0:
            self.other = cells(3325)
        self.so, self.sg = cells(75), cells(120)
        self.e, self.o = cells(2525), cells(690)
        self.m = cells(2, (-63.,-63.,-61.)[case], (-62.,-63.,-61.)[case], 10.)
        self.n = cells(40, (-60.,-61.,-62.)[case], (-62.,-61.,-62.)[case])

        def link(pre, post, prob):
            conn = bp.conn.FixedProb(prob, pre=pre.num, post=post.num)
            return bp.dyn.ProjAlignPostMg2(pre=pre, delay=None, comm=bp.dnn.EventCSRLinear(conn, 33.),
                    syn=bp.dyn.Expon.desc(post.num, tau=5.), out=bp.dyn.CUBA.desc(), post=post)

        if case == 0:
            self.oo, self.oe = link(self.other,self.o,P[0,3]), link(self.other,self.e,P[0,1])
        self.so_o, self.so_e = link(self.so,self.o,P[7,3]), link(self.so,self.e,P[7,1])
        self.sg_o, self.sg_e = link(self.sg,self.o,P[6,3]), link(self.sg,self.e,P[6,1])
        self.on, self.em = link(self.o,self.n,P[3,4]), link(self.e,self.m,P[1,2])

    def update(self, x):
        if self.case == 0:
            self.other(x)
        if self.case == 2:
            self.sg(x)
            self.so()
        else:
            self.so(x)
            self.sg(x if self.case == 0 else 0.)
        self.e()
        self.o()
        self.m()
        self.n()
        self.so_o()
        self.so_e()
        self.sg_o()
        self.sg_e()
        if self.case == 0:
            self.oo()
            self.oe()
        self.on()
        self.em()


def rates(net):
    keys = ['e.spike','o.spike']
    runner = bp.DSRunner(net, monitors=keys, progress_bar=False)
    runner.run(inputs=np.full(1000, 25.))
    return np.column_stack([bp.measure.firing_rate(runner.mon[k], width=5., dt=.1) for k in keys])


def trial(seed):
    np.random.seed(seed)
    bm.random.seed(seed)
    clear_name_cache()
    full = rates(Network(0))
    so, sg = Network(1), Network(2)
    return np.stack([full,rates(so),rates(sg)])


if __name__ == '__main__':
    bm.set_dt(.1)
    n = int(sys.argv[1]) if len(sys.argv)>1 else 5
    trials = np.stack([trial(i+1) for i in range(n)])
    data, areas = [], []
    for name, y in zip(CASES, trials.mean(0)):
        e, o = y.sum(0)*.0001
        areas.append([name,n,e,o,e+o,e/(e+o),o/(e+o)])
        data.extend((name,i/10,*row,*scaled) for i,(row,scaled) in enumerate(zip(y,y/y.max())))
    save({'1G':pd.DataFrame({'RGC':['SGC_SAC_P_RGC','SO_A_RGC','other_RGC'],
                            'TPN-E':P[[6,7,0],1],'TPN-O':P[[6,7,0],3]}),
          '1I':pd.DataFrame(data,columns='condition time_ms raw_rate_E_Hz raw_rate_O_Hz display_E display_O'.split()),
          '1J':pd.DataFrame(areas,columns='condition n AUC_E AUC_O AUC_total fraction_E fraction_O'.split())})
