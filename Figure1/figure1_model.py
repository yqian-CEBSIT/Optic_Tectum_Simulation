"""Final Figure1 native BrainPy model. Configuration/CSV are authoritative.

Synaptic output and LIF solver match later Figure code: CUBA + exp_auto.
Figure1 uses declared fixed-reference current weight33; this is not the later
code's numerical0.6 coupling. No parameter search is performed at run time.
The three original source network classes/population sets are kept explicitly.
"""
from pathlib import Path
import json
import brainpy as bp
import brainpy.math as bm
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
CONFIG=json.loads((HERE/'figure1_config.json').read_text())
CONNECTIONS=pd.read_csv(HERE/CONFIG['connection_csv'],index_col=0)
SYNAPTIC_WEIGHT=float(CONFIG['synapse_weight'])
SYNAPTIC_TAU=float(CONFIG['synapse_tau_ms'])

def probability(source,target):
    return float(CONNECTIONS.loc[source,target])

class Exponential(bp.Projection):

    def __init__(self, pre, post, prob, g_max, tau):
        super().__init__()
        self.proj = bp.dyn.ProjAlignPostMg2(pre=pre, delay=None, comm=bp.dnn.EventCSRLinear(bp.conn.FixedProb(prob, pre=pre.num, post=post.num), g_max), syn=bp.dyn.Expon.desc(post.num, tau=tau), out=bp.dyn.CUBA.desc(), post=post)

class OR2O(bp.DynSysGroup):

    def __init__(self, num_rgc_so, num_rgc_sg, num_rgc_other, num_tpn_e, num_tpn_o, num_mcell, num_nmlf, method='exp_auto'):
        super().__init__()
        pars = dict(V_rest=-60.0, V_th=-50.0, V_reset=-60.0, tau=20.0, tau_ref=5.0, V_initializer=bp.init.Normal(-55.0, 2.0), method=method)
        self.rgc_other = bp.dyn.LifRef(num_rgc_other, **pars)
        self.rgc_so = bp.dyn.LifRef(num_rgc_so, **pars)
        self.rgc_sg = bp.dyn.LifRef(num_rgc_sg, **pars)
        self.tpn_e = bp.dyn.LifRef(num_tpn_e, **pars)
        self.tpn_o = bp.dyn.LifRef(num_tpn_o, **pars)
        pars1 = dict(V_rest=-63.0, V_th=-50.0, V_reset=-62.0, tau=20.0, tau_ref=10.0, V_initializer=bp.init.Normal(-55.0, 2.0), method=method)
        pars2 = dict(V_rest=-60.0, V_th=-50.0, V_reset=-62.0, tau=20.0, tau_ref=5.0, V_initializer=bp.init.Normal(-55.0, 2.0), method=method)
        self.mcell = bp.dyn.LifRef(num_mcell, **pars1)
        self.nmlf = bp.dyn.LifRef(num_nmlf, **pars2)
        self.or2tpn_o = Exponential(self.rgc_other, self.tpn_o, probability('other_RGC', 'TPN-O'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.or2tpn_e = Exponential(self.rgc_other, self.tpn_e, probability('other_RGC', 'TPN-E'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.ro2tpn_o = Exponential(self.rgc_so, self.tpn_o, probability('SO_A_RGC', 'TPN-O'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.ro2tpn_e = Exponential(self.rgc_so, self.tpn_e, probability('SO_A_RGC', 'TPN-E'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.rg2tpn_o = Exponential(self.rgc_sg, self.tpn_o, probability('SGC_SAC_P_RGC', 'TPN-O'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.rg2tpn_e = Exponential(self.rgc_sg, self.tpn_e, probability('SGC_SAC_P_RGC', 'TPN-E'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.tpn_o2nmlf = Exponential(self.tpn_o, self.nmlf, probability('TPN-O', 'NMLF'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.tpn_e2mcell = Exponential(self.tpn_e, self.mcell, probability('TPN-E', 'M-cell'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)

    def update(self, inp):
        self.rgc_other(inp)
        self.rgc_so(inp)
        self.rgc_sg(inp)
        self.tpn_e()
        self.tpn_o()
        self.mcell()
        self.nmlf()
        self.ro2tpn_o()
        self.ro2tpn_e()
        self.rg2tpn_o()
        self.rg2tpn_e()
        self.or2tpn_o()
        self.or2tpn_e()
        self.tpn_o2nmlf()
        self.tpn_e2mcell()

class R2O(bp.DynSysGroup):

    def __init__(self, num_rgc_so, num_rgc_sg, num_tpn_e, num_tpn_o, num_mcell, num_nmlf, method='exp_auto'):
        super().__init__()
        pars = dict(V_rest=-60.0, V_th=-50.0, V_reset=-60.0, tau=20.0, tau_ref=5.0, V_initializer=bp.init.Normal(-55.0, 2.0), method=method)
        self.rgc_so = bp.dyn.LifRef(num_rgc_so, **pars)
        self.rgc_sg = bp.dyn.LifRef(num_rgc_sg, **pars)
        self.tpn_e = bp.dyn.LifRef(num_tpn_e, **pars)
        self.tpn_o = bp.dyn.LifRef(num_tpn_o, **pars)
        pars1 = dict(V_rest=-63.0, V_th=-50.0, V_reset=-63.0, tau=20.0, tau_ref=10.0, V_initializer=bp.init.Normal(-55.0, 2.0), method=method)
        pars2 = dict(V_rest=-61.0, V_th=-50.0, V_reset=-61.0, tau=20.0, tau_ref=5.0, V_initializer=bp.init.Normal(-55.0, 2.0), method=method)
        self.mcell = bp.dyn.LifRef(num_mcell, **pars1)
        self.nmlf = bp.dyn.LifRef(num_nmlf, **pars2)
        self.ro2tpn_o = Exponential(self.rgc_so, self.tpn_o, probability('SO_A_RGC', 'TPN-O'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.ro2tpn_e = Exponential(self.rgc_so, self.tpn_e, probability('SO_A_RGC', 'TPN-E'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.rg2tpn_o = Exponential(self.rgc_sg, self.tpn_o, probability('SGC_SAC_P_RGC', 'TPN-O'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.rg2tpn_e = Exponential(self.rgc_sg, self.tpn_e, probability('SGC_SAC_P_RGC', 'TPN-E'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.tpn_o2nmlf = Exponential(self.tpn_o, self.nmlf, probability('TPN-O', 'NMLF'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.tpn_e2mcell = Exponential(self.tpn_e, self.mcell, probability('TPN-E', 'M-cell'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)

    def update(self, inp):
        self.rgc_so(inp)
        self.rgc_sg()
        self.tpn_e()
        self.tpn_o()
        self.mcell()
        self.nmlf()
        self.ro2tpn_o()
        self.ro2tpn_e()
        self.rg2tpn_o()
        self.rg2tpn_e()
        self.tpn_o2nmlf()
        self.tpn_e2mcell()

class R2E(bp.DynSysGroup):

    def __init__(self, num_rgc_so, num_rgc_sg, num_tpn_e, num_tpn_o, num_mcell, num_nmlf, method='exp_auto'):
        super().__init__()
        pars = dict(V_rest=-60.0, V_th=-50.0, V_reset=-60.0, tau=20.0, tau_ref=5.0, V_initializer=bp.init.Normal(-55.0, 2.0), method=method)
        self.rgc_so = bp.dyn.LifRef(num_rgc_so, **pars)
        self.rgc_sg = bp.dyn.LifRef(num_rgc_sg, **pars)
        self.tpn_e = bp.dyn.LifRef(num_tpn_e, **pars)
        self.tpn_o = bp.dyn.LifRef(num_tpn_o, **pars)
        pars1 = dict(V_rest=-61.0, V_th=-50.0, V_reset=-61.0, tau=20.0, tau_ref=10.0, V_initializer=bp.init.Normal(-55.0, 2.0), method=method)
        pars2 = dict(V_rest=-62.0, V_th=-50.0, V_reset=-62.0, tau=20.0, tau_ref=5.0, V_initializer=bp.init.Normal(-55.0, 2.0), method=method)
        self.mcell = bp.dyn.LifRef(num_mcell, **pars1)
        self.nmlf = bp.dyn.LifRef(num_nmlf, **pars2)
        self.ro2tpn_o = Exponential(self.rgc_so, self.tpn_o, probability('SO_A_RGC', 'TPN-O'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.ro2tpn_e = Exponential(self.rgc_so, self.tpn_e, probability('SO_A_RGC', 'TPN-E'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.rg2tpn_o = Exponential(self.rgc_sg, self.tpn_o, probability('SGC_SAC_P_RGC', 'TPN-O'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.rg2tpn_e = Exponential(self.rgc_sg, self.tpn_e, probability('SGC_SAC_P_RGC', 'TPN-E'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.tpn_o2nmlf = Exponential(self.tpn_o, self.nmlf, probability('TPN-O', 'NMLF'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)
        self.tpn_e2mcell = Exponential(self.tpn_e, self.mcell, probability('TPN-E', 'M-cell'), g_max=SYNAPTIC_WEIGHT, tau=SYNAPTIC_TAU)

    def update(self, inp):
        self.rgc_sg(inp)
        self.rgc_so()
        self.tpn_e()
        self.tpn_o()
        self.mcell()
        self.nmlf()
        self.ro2tpn_o()
        self.ro2tpn_e()
        self.rg2tpn_o()
        self.rg2tpn_e()
        self.tpn_o2nmlf()
        self.tpn_e2mcell()
