"""Reproduce the two Figure 6 cohorts with the original inputs and state per seed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
import tempfile

import pandas as pd

from analysis import ARCHES, TASKS, NETWORKS, CUTOFFS, REWIRES, LEVELS, SEEDS
from simulate import build, graph_for, inputs, evaluate
from fixed_graph import rgc_events

ORIGINAL = list(range(1, 16))


@lru_cache(maxsize=8)
def drive(endpoint, task, nl):
    return inputs(endpoint, task, nl)


def jobs(seed, arch):
    if seed in SEEDS:
        for task in TASKS:
            for nl in LEVELS:
                yield 'robustness', task, nl, 'baseline', 0, 1
        if arch not in REWIRES.values():
            return
    for task in TASKS:
        yield 'accuracy', task, None, 'baseline', 0, 1
    for profile in ('DL', 'SL'):
        yield 'flexibility', None, None, profile, 0, 1
        if seed in ORIGINAL and arch == 'biological':
            for shuffle in (50, 100):
                for rep in (1, 2, 3):
                    yield 'flexibility', None, None, profile, shuffle, rep
    if seed in ORIGINAL and arch in NETWORKS:
        yield 'flexibility', None, None, 'baseline', 0, 1


def run(seed, out, workers):
    intact = build(seed)
    original_arches = dict.fromkeys([*NETWORKS, *CUTOFFS.values(), 'no_TIN'])
    arches = ARCHES if seed in SEEDS else original_arches
    rows, pending, events = [], [], {}
    with ThreadPoolExecutor(workers) as pool:
        for arch in arches:
            graph = graph_for(intact, seed, arch)
            for endpoint, task, nl, profile, shuffle, rep in jobs(seed, arch):
                k = endpoint, task, nl
                u = drive(*k)
                if k not in events:
                    events[k] = rgc_events(intact, u)
                pending.append(pool.submit(evaluate, graph, u, seed, arch, endpoint, task,
                                           nl, profile, shuffle, rep, events[k]))
                if len(pending) >= 2 * workers:
                    rows.append(pending.pop(0).result())
        rows.extend(f.result() for f in pending)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=out, delete=False) as f:
        pd.DataFrame(rows).to_csv(f, index=False)
    os.replace(f.name, out / f'seed_{seed}.csv')
    print(f'{seed}: saved {len(rows)} runs', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seeds', type=int, nargs='+', default=ORIGINAL + SEEDS)
    cli.add_argument('--workers', type=int, default=1)
    cli.add_argument('--out', type=Path, default=Path('results/Figure6/trials'))
    args = cli.parse_args()
    if args.workers < 1 or not set(args.seeds) <= set(ORIGINAL + SEEDS):
        cli.error('Expected a positive worker count and seeds 1–15 or the recorded recurrent cohort.')
    for seed in args.seeds:
        run(seed, args.out, args.workers)
