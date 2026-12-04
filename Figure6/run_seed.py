"""Rerun all displayed Figure 6 conditions for one seed. Independent seeds can run on separate workers."""
import argparse
from functools import lru_cache
import os
from pathlib import Path
import tempfile
import pandas as pd
from simulate import build, graph_for, inputs, evaluate
from analysis import TASKS, NETWORKS, CUTOFFS, REWIRES, LEVELS

@lru_cache(maxsize=16)
def drive(endpoint, task=None, noise=None):
    return inputs(endpoint, task, noise)


def jobs(seed):
    if seed>=416:
        for arch in REWIRES.values():
            for profile in ('SL','DL'):
                yield arch,'flexibility',None,None,profile,0,1
        return
    arches=dict.fromkeys([*NETWORKS,*CUTOFFS.values(),*REWIRES.values(),'no_TIN'])
    for arch in arches:
        for task in TASKS:
            yield arch,'accuracy',task,None,'baseline',0,1
            for nl in [0,*LEVELS]:
                yield arch,'robustness',task,nl,'baseline',0,1
        for profile in ('SL','DL'):
            yield arch,'flexibility',None,None,profile,0,1
            if arch=='biological':
                for shuffle in (50,100):
                    for rep in (1,2,3):
                        yield arch,'flexibility',None,None,profile,shuffle,rep


def run(seed,out):
    intact=build(seed)
    last=None
    rows=[]
    for arch,endpoint,task,nl,profile,shuffle,rep in jobs(seed):
        if arch!=last:
            graph=graph_for(intact,seed,arch)
            last=arch
        rows.append(evaluate(graph,drive(endpoint,task,nl),seed,arch,endpoint,task,nl,profile,shuffle,rep))
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=out,delete=False) as f:
        pd.DataFrame(rows).to_csv(f,index=False)
    os.replace(f.name,out/f'seed_{seed}.csv')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seeds',type=int,nargs='+',default=[*range(1,16),*range(416,431)])
    cli.add_argument('--out',type=Path,default=Path('results/Figure6/trials'))
    args=cli.parse_args()
    for seed in args.seeds:
        if seed not in (*range(1,16),*range(416,431)): cli.error('Expected seeds 1–15 or 416–430.')
        run(seed,args.out)
