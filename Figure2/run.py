"""Figure 2. Target TPN share and specific ablation / intact AUC."""
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import TASKS, auc, build, matrix, response, rgc_events, save, visual


def run(n=15):
    data, ratios = [], []
    drives = [visual(task) for task in TASKS]
    for seed in range(1, n+1):
        intact = {}
        for arm in ('intact', 'no_TIN', 'specific', 'nonspecific', 'top1_I_ns'):
            for j, task in enumerate(TASKS):
                sheet = arm + ('_L','_S')[j] if arm.endswith('specific') else arm
                g = build(seed, matrix(2,sheet))
                y = auc(response(g, rgc_events(g, drives[j])))
                data.append((seed,task,arm,*y,y[j]/y.sum()))
                if arm == 'intact':
                    intact[task] = y
                if arm == 'specific':
                    for pop, fold in zip(('E','O'), y/intact[task]):
                        ratios.append((seed,task,pop,fold))
    return {'2EGJ':pd.DataFrame(data,columns='seed task condition E_AUC O_AUC accuracy'.split()),
            '2HK':pd.DataFrame(ratios,columns='seed task TPN after_before'.split())}


if __name__ == '__main__':
    save(run(int(sys.argv[1]) if len(sys.argv)>1 else 15))
