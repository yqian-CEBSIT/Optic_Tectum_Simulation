from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class PairedWilcoxonResult:
    n_pairs: int
    n_nonzero: int
    statistic: float
    pvalue: float
    min_attainable_two_sided_p: float
    method: str


def min_attainable_two_sided_p(n_nonzero: int) -> float:
    """Smallest two-sided sign-flip P value for n non-zero paired differences."""
    if n_nonzero <= 0:
        return 1.0
    return min(1.0, 2.0 ** (1 - int(n_nonzero)))


def exact_paired_wilcoxon(values: Iterable[float], reference: Iterable[float]) -> PairedWilcoxonResult:
    paired = np.column_stack(
        [np.asarray(list(values), dtype=float), np.asarray(list(reference), dtype=float)]
    )
    paired = paired[np.isfinite(paired).all(axis=1)]
    differences = paired[:, 0] - paired[:, 1] if len(paired) else np.asarray([], dtype=float)
    nonzero = differences[differences != 0]
    n_nonzero = int(nonzero.size)
    if n_nonzero == 0:
        return PairedWilcoxonResult(
            n_pairs=int(len(paired)),
            n_nonzero=0,
            statistic=0.0,
            pvalue=1.0,
            min_attainable_two_sided_p=1.0,
            method="all_differences_zero",
        )

    if n_nonzero <= 20:
        ranks = stats.rankdata(np.abs(nonzero), method="average")
        rank_sum = float(ranks.sum())
        observed_positive = float(ranks[nonzero > 0].sum())
        observed_statistic = min(observed_positive, rank_sum - observed_positive)
        subset_sums = np.zeros(1, dtype=float)
        for rank in ranks:
            subset_sums = np.concatenate([subset_sums, subset_sums + rank])
        null_statistics = np.minimum(subset_sums, rank_sum - subset_sums)
        pvalue = float(np.mean(null_statistics <= observed_statistic + 1e-12))
        statistic = observed_statistic
        method = "exact_sign_flip_enumeration_with_average_ranks"
    else:
        nonzero_pairs = paired[differences != 0]
        result = stats.wilcoxon(
            nonzero_pairs[:, 0],
            nonzero_pairs[:, 1],
            alternative="two-sided",
            zero_method="wilcox",
            correction=False,
            method="asymptotic",
        )
        statistic = float(result.statistic)
        pvalue = float(result.pvalue)
        method = "asymptotic_normal_approximation"
    return PairedWilcoxonResult(
        n_pairs=int(len(paired)),
        n_nonzero=n_nonzero,
        statistic=statistic,
        pvalue=pvalue,
        min_attainable_two_sided_p=min_attainable_two_sided_p(n_nonzero),
        method=method,
    )


def holm_adjust(pvalues: Iterable[float]) -> list[float]:
    values = np.asarray(list(pvalues), dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    finite_indices = np.flatnonzero(np.isfinite(values))
    if finite_indices.size == 0:
        return adjusted.tolist()

    order = finite_indices[np.argsort(values[finite_indices])]
    running_max = 0.0
    m = len(order)
    for rank, index in enumerate(order):
        candidate = min(1.0, float(values[index]) * (m - rank))
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted.tolist()


def benjamini_hochberg_adjust(pvalues: Iterable[float]) -> list[float]:
    """Return monotone Benjamini-Hochberg FDR-adjusted P values."""
    values = np.asarray(list(pvalues), dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    finite_indices = np.flatnonzero(np.isfinite(values))
    if finite_indices.size == 0:
        return adjusted.tolist()

    order = finite_indices[np.argsort(values[finite_indices])]
    running_min = 1.0
    m = len(order)
    for reverse_rank in range(m - 1, -1, -1):
        index = order[reverse_rank]
        rank = reverse_rank + 1
        candidate = min(1.0, float(values[index]) * m / rank)
        running_min = min(running_min, candidate)
        adjusted[index] = running_min
    return adjusted.tolist()


def significance_label(pvalue: float) -> str:
    if not np.isfinite(pvalue):
        return "not_estimable"
    if pvalue < 0.001:
        return "***"
    if pvalue < 0.01:
        return "**"
    if pvalue < 0.05:
        return "*"
    return "ns"
