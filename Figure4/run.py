"""Figure 4F–J. 10° BMD, serotonin activation and selective blockade."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import auc, blocks, build, calcium, matrix, pi, profiles, response, rgc_events, save


def run(n=10):
    tables, curves = [], {}
    u = calcium(4,'BD_10')
    for seed in range(1,n+1):
        g = build(seed)
        ev = rgc_events(g,u)
        for condition, full in profiles().items():
            for block, th in blocks(full):
                hz = response(g,ev,th)
                y = auc(hz)
                if condition == 'control':
                    ref = y
                tables.append([seed,condition,block,*y,pi(*y),*(y/ref)])
                if block == 'none' and seed <= 5:
                    curves.setdefault(condition,[]).append(hz.reshape(600,1000,2).mean(1))
                if condition == 'control':
                    break
    traces = []
    for act, stack in curves.items():
        mean = np.mean(stack,axis=0)
        norm = mean/mean[200:].max()
        traces.extend((act,(i+.5)/10-30,*m,*y) for i,(m,y) in enumerate(zip(mean,norm)))
    return {'4F':pd.DataFrame(matrix(4,'BD_10'),columns='time_s SO S12 S34 S56 SGC SAC'.split()),
            '4G':pd.DataFrame(traces,columns='activation time_from_onset_s E_Hz O_Hz E_norm O_norm'.split()),
            '4HIJ':pd.DataFrame(tables,columns='seed activation block E_AUC O_AUC PI E_fold O_fold'.split())}


if __name__ == '__main__':
    save(run(int(sys.argv[1]) if len(sys.argv)>1 else 10))
