"""Low-noise ablations in F/M (target SNR) and G/N (evoked and baseline AUC)."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from plot_style import TASKS, STIMULUS_COLOR, bars_and_points, significance

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from statistical_reporting import exact_paired_wilcoxon, holm_adjust

WORKBOOK = HERE / "data" / "FGMN_ablation.xlsx"
ARMS = ("Intact", "Top 3 e-TINs", "Other 17 e-TINs", "I_ns")
ACTIVITY_ARMS = (ARMS[0], ARMS[1], ARMS[3])
AUC = ("stimulus_AUC", "baseline_AUC")
COLORS = ["#333333", "#e300d6", "#828282", "#8064a2"]


def read_ablation_data():
    """One Excel row per task, seed, noise level and arm, in population AUC units."""
    # Columns are task (0 Looming, 1 SMD), seed, noise, arm (0–3 in ARMS order), evoked and baseline AUC.
    raw = pd.read_excel(WORKBOOK, header=None, names=["task","seed","nl","arm",*AUC])
    raw["task"] = raw.task.map({0: "looming", 1: "smd"})
    raw["arm"] = raw.arm.map(dict(enumerate(ARMS)))
    keys = ["task", "seed", "nl", "arm"]
    expected = pd.MultiIndex.from_product([TASKS, range(401, 416), [.01, .05], ARMS], names=keys)
    raw = raw.set_index(keys, verify_integrity=True)
    if len(raw) != len(expected) or len(expected.difference(raw.index)):
        raise ValueError("Expected both low noise levels in every paired seed and arm")
    if not np.isfinite(raw[list(AUC)]).all().all() or (raw[list(AUC)] < 0).any().any():
        raise ValueError("Invalid population AUC")
    # Floor the denominator within each noise condition, then average SNRs within seed.
    raw["SNR"] = raw.stimulus_AUC / raw.baseline_AUC.clip(lower=1)
    return raw.groupby(["task", "seed", "arm"]).mean()


def comparisons(means, metrics, arms):
    """One Holm family per figure pair, with all 12 pairwise tests in each family."""
    tests = {}
    for task in TASKS:
        for metric in metrics:
            wide = means.loc[task, metric].unstack("arm")
            for left, right in combinations(arms, 2):
                difference = wide[right] - wide[left]
                if metric in AUC:
                    # AUCs integrate integer counts. Preserve tied values at acquisition precision.
                    difference = difference.round(8)
                p = exact_paired_wilcoxon(difference, np.zeros(len(difference))).pvalue
                tests[task, metric, left, right] = p
    return dict(zip(tests, holm_adjust(tests.values())))


def draw_snr(ax, means, tests, task, compact=False):
    stim, pop, _, _ = TASKS[task]
    values = means.loc[task, "SNR"].unstack("arm").loc[:, ARMS].to_numpy()
    ticks = [50000, 75000, 100000, 125000, 150000, 180000] if task == "looming" else list(range(50000, 400001, 50000))
    labels = ["Intact", "Top 3", "Other 17", "I_ns"] if compact else [
        "Intact", "Top 3 e-TINs\nablated", "Other 17 e-TINs\nablated", "I_ns\nablated"]
    bars_and_points(ax, np.arange(4), values, STIMULUS_COLOR[task], COLORS, .57)
    ax.set(xticks=np.arange(4), xticklabels=labels, yticks=ticks, ylim=(ticks[0], ticks[-1]), xlim=(-.51, 3.51))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_ylabel("Robustness", fontsize=7.5 if compact else 10)
    ax.set_title(f"{stim}-evoked {pop} response", fontsize=7.4 if compact else 11,
                 color=STIMULUS_COLOR[task], pad=5 if compact else 9)
    ax.tick_params(axis="x", labelsize=6.1 if compact else 8, length=0, pad=3 if compact else 4)
    if compact:
        ax.tick_params(axis="y", labelsize=6.1)
    for x, arm in enumerate(ARMS[1:], 1):
        mark = significance(tests[task, "SNR", "Intact", arm])
        ax.text(x, values[:, x].max() + (ticks[-1] - ticks[0]) * .034, mark,
                ha="center", va="bottom", fontsize=6.5 if compact else 9)


def draw_activity(high, low, means, tests, task, compact=False):
    stim, pop, _, _ = TASKS[task]
    xs = np.r_[np.arange(3), 3.9 + np.arange(3)]
    evoked, baseline = [means.loc[task, key].unstack("arm").loc[:, ACTIVITY_ARMS].to_numpy() for key in AUC]
    # Keep the baseline in its original units. Only the upper axis is scaled by a million.
    upper = evoked / 1e6
    span = max(np.ptp(upper), .027 * upper.mean())
    high.set_ylim(upper.min() - .23 * span, upper.max() + .38 * span)
    high.yaxis.set_major_locator(MaxNLocator(nbins=3 if compact else 4))
    high.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    top = baseline.max()
    low.set_ylim(0, top * 1.42)
    low.yaxis.set_major_locator(MaxNLocator(nbins=2 if compact else 3, integer=True))
    color = STIMULUS_COLOR[task]
    dots = ["#222222", COLORS[1], COLORS[3]]
    bars_and_points(high, xs[:3], upper, color, dots, .67)
    low.bar(xs[:3], evoked.mean(axis=0), width=.67, color="white", edgecolor=color, lw=1.18)
    bars_and_points(low, xs[3:], baseline, color, dots, .67)
    for ax, metric, x, vals, bump in [(high, AUC[0], xs[:3], upper, .075 * span),
                                       (low, AUC[1], xs[3:], baseline, .06 * top)]:
        for k, arm in enumerate(ACTIVITY_ARMS[1:], 1):
            mark = significance(tests[task, metric, "Intact", arm])
            ax.text(x[k], vals[:, k].max() + bump, mark, ha="center", va="bottom", fontsize=6 if compact else 8)
        if compact:
            ax.tick_params(axis="y", labelsize=6)
    high.set_title(f"{stim}-evoked {pop} activity", fontsize=7.4 if compact else 12,
                   color=color, pad=6 if compact else 13)
    high.text(-.02, 1.02, r"$\times10^6$", transform=high.transAxes, fontsize=6 if compact else 8, ha="right")
    high.set_xlim(xs.min() - .55, xs.max() + .55)
    high.spines["bottom"].set_visible(False)
    high.tick_params(axis="x", bottom=False, labelbottom=False)
    for ax, height in [(high, 0), (low, 1)]:
        ax.plot([-.013, .013], [height-.024, height+.024], transform=ax.transAxes,
                c=".15", lw=.9, clip_on=False)
    labels = ["Intact", "Top 3", "I_ns"] if compact else ["Intact", "Top 3 e-TINs\nablated", "I_ns\nablated"]
    low.set_xticks(xs, labels * 2, fontsize=5.8 if compact else 7.2)
    low.tick_params(axis="x", length=0, pad=3)
    for offset, title in [(0, "Evoked response"), (3, "Baseline activity")]:
        start, stop = xs[offset]-.32, xs[offset+2]+.32
        trans = low.get_xaxis_transform()
        low.plot([start, stop], [-.43, -.43], transform=trans, c=".35", lw=.7, clip_on=False)
        low.text((start+stop)/2, -.49, title, transform=trans, ha="center", va="top", fontsize=6 if compact else 8.2)


def export_pairs(out, means, snr_tests, auc_tests):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    fig.subplots_adjust(left=.105, right=.985, bottom=.37, top=.84, wspace=.38)
    for ax, task in zip(axes, TASKS):
        draw_snr(ax, means, snr_tests, task)
        ax.text(-.20, 1.08, TASKS[task][2][1], transform=ax.transAxes, fontsize=14, weight="bold")
    fig.text(.06, .205, "Robustness is the target-population signal-to-noise ratio (SNR): stimulus AUC (15–30 s) / max[baseline AUC (0–15 s), 1].", fontsize=8)
    fig.text(.06, .151, "Each point is one network’s mean SNR at noise levels 0.01 and 0.05. Bars show mean ± SEM across 15 paired networks.", fontsize=8)
    fig.text(.06, .097, "Symbols compare each ablation with Intact (two-sided paired signed-rank tests, Holm-adjusted across 12 pairwise tests).", fontsize=8)
    fig.text(.06, .043, "*** P < 0.001.  ns, P ≥ 0.05.", fontsize=8)
    fig.savefig(out / "Figure3_F_M_Robustness_4groups.pdf")
    plt.close(fig)

    fig = plt.figure(figsize=(9, 4.9))
    grid = fig.add_gridspec(2, 2, left=.09, right=.97, bottom=.30, top=.86,
                           hspace=.06, wspace=.26, height_ratios=[1.9, 1.05])
    for col, task in enumerate(TASKS):
        high = fig.add_subplot(grid[0, col])
        low = fig.add_subplot(grid[1, col], sharex=high)
        draw_activity(high, low, means, auc_tests, task)
        high.text(-.15, 1.12, TASKS[task][2][2], transform=high.transAxes, fontsize=15, weight="bold")
        fig.text(high.get_position().x0-.065, .57, f"{TASKS[task][1]} activity (AUC)", rotation=90, va="center", fontsize=10)
    fig.text(.09, .115, "Paired network seeds (n = 15), mean ± SEM. Each point averages input noise levels 0.01 and 0.05 within one seed.", fontsize=8)
    fig.text(.09, .069, "Symbols compare each ablation with intact (two-sided paired signed-rank, Holm across all 12 pairwise tests).", fontsize=8)
    fig.savefig(out / "Figure3_G_N_I_ns_ablation.pdf")
    plt.close(fig)
