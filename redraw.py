"""Run python redraw.py to calculate and plot Figures 1–6, S4 and S6 from the saved tables."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
COMMANDS = [
    ['Figure1/redraw_from_tables.py'],
    ['Figure2/plot_accuracy.py'],
    ['Figure2/plot_top1.py'],
    ['Figure3/revision/check_sources.py'],
    ['Figure3/revision/fixed_dk.py'],
    ['Figure3/revision/plot_figure3.py', '--out', 'results/Figure3'],
    ['Figure3/revision/plot_in_out.py'],
    ['Figure3/revision/plot_cdjk_from_tables.py'],
    ['Figure4/replay/plot_F_to_J.py'],
    ['Figure5/revision/plot_panels.py', '--out', 'results/Figure5'],
    ['Figure5/revision/related_accuracy.py'],
    ['Figure6/plot_panels.py'],
]


def main():
    out = ROOT / 'results/Figure5'
    out.mkdir(exist_ok=True, parents=True)
    for name in ('BMD_per_seed.csv', 'IJ_per_seed.csv', 'S6B_mean_traces.csv'):
        shutil.copyfile(ROOT / 'Figure5/revision/results' / name, out / name)
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1')
    for args in COMMANDS:
        print('Running', *args, flush=True)
        subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)
    print('Complete. Model plots are in', ROOT / 'results')


if __name__ == '__main__':
    main()
