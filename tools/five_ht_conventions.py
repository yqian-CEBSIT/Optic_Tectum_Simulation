from __future__ import annotations

from collections.abc import Iterable


BASELINE_THRESHOLD_MV = -50.0

# Ordered prefix rules reproduce the active branches in F4_BD_Total.ipynb.
FIVE_HT_THRESHOLD_RULES: dict[str, tuple[tuple[float, tuple[str, ...]], ...]] = {
    "SL_5HT_activation": (
        (-58.0, ("TPN_O",)),
        (-52.0, ("I_SO_S12_S56", "I_S12_S56", "TPN_E", "I_S34_SGC_SAC")),
    ),
    "DL_5HT_activation": (
        (-59.0, ("TPN_E",)),
        (-55.0, ("E_SO_S56_SGC", "I_SO_S12_S56", "I_S34_SGC_SAC", "I_SO_S12", "I_S12_SGC")),
        (
            -52.0,
            (
                "TPN_O",
                "E_S12_SGC",
                "E_ns",
                "E_S12_S56",
                "E_S12_S56_SGC",
                "I_ns",
                "E_S34_S56_SGC",
                "I_SIN",
                "E_SAC",
                "E_SO_S56_SGC",
            ),
        ),
    ),
}


def threshold_for_population(population: str, profile: str) -> float:
    if profile == "baseline":
        return BASELINE_THRESHOLD_MV
    if profile not in FIVE_HT_THRESHOLD_RULES:
        raise ValueError(f"Unknown 5-HT threshold profile: {profile}")
    for threshold, prefixes in FIVE_HT_THRESHOLD_RULES[profile]:
        if any(population.startswith(prefix) for prefix in prefixes):
            return threshold
    return BASELINE_THRESHOLD_MV


def expand_threshold_profile(populations: Iterable[str], profile: str) -> list[dict[str, object]]:
    return [
        {"profile": profile, "population": population, "threshold_mV": threshold_for_population(population, profile)}
        for population in populations
    ]
