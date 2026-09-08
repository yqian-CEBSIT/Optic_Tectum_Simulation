from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from snn_tasks import run_snr_task
from statistical_reporting import exact_paired_wilcoxon, holm_adjust, significance_label


ROOT = Path(__file__).resolve().parents[1]
NOISE_INPUTS = {
    "looming": {0.01: "NLooming001.xlsx", 0.05: "NLooming005.xlsx"},
    "smd": {0.01: "NSD001.xlsx", 0.05: "NSD005.xlsx"},
}
TARGET_PREFIX = {"looming": "tpn_e", "smd": "tpn_o"}
LESION_CONDITIONS = ("specific_top4", "complement_16_e_tins")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run held-out SNN validation of Figure 3 ablation candidates."
    )
    parser.add_argument("--recovery-dir", type=Path, required=True)
    parser.add_argument("--figure3-dir", type=Path, default=ROOT / "Figure3")
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--baseline-source", choices=("existing", "direct"), default="existing")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--stimuli", nargs="+", choices=sorted(NOISE_INPUTS), default=sorted(NOISE_INPUTS))
    parser.add_argument("--noise-levels", type=float, nargs="+", default=[0.01, 0.05])
    parser.add_argument("--noise-floor-auc", type=float, default=1.0)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--max-tasks-per-worker", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def result_path(output_dir: Path, spec: dict[str, object]) -> Path:
    noise = str(spec["noise_level"]).replace(".", "p")
    return output_dir / "results" / (
        f"{spec['stimulus']}__{spec['condition']}__noise{noise}__seed{int(spec['seed']):03d}.json"
    )


def run_one(spec: dict[str, object]) -> dict[str, object]:
    output_dir = Path(str(spec["output_dir"]))
    destination = result_path(output_dir, spec)
    if destination.exists() and not bool(spec["overwrite"]):
        payload = json.loads(destination.read_text(encoding="utf-8"))
        if payload.get("matrix_source") == "raster_recovered_candidate_ablation":
            payload["matrix_source"] = "discovery_selected_candidate_ablation"
            destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
    destination.parent.mkdir(parents=True, exist_ok=True)
    connection_csv = Path(str(spec["connection_csv"]))
    input_excel = Path(str(spec["input_excel"]))
    neuron_number_csv = Path(str(spec["neuron_number_csv"]))
    started = time.monotonic()
    row: dict[str, object] = {
        "stimulus": spec["stimulus"],
        "condition": spec["condition"],
        "noise_level": spec["noise_level"],
        "seed": spec["seed"],
        "matrix_seed": None,
        "matrix_source": "discovery_selected_candidate_ablation",
        "snn_seed": spec["seed"],
        "matrix_csv": str(connection_csv),
        "matrix_sha256": sha256(connection_csv),
        "input_excel": str(input_excel),
        "input_sha256": sha256(input_excel),
        "neuron_number_csv": str(neuron_number_csv),
        "neuron_number_sha256": sha256(neuron_number_csv),
        "returncode": 1,
    }
    try:
        row.update(
            run_snr_task(
                neuron_number_csv=neuron_number_csv,
                connection_csv=connection_csv,
                input_excel=input_excel,
                seed=int(spec["seed"]),
                noise_floor_auc=float(spec["noise_floor_auc"]),
            )
        )
        row["returncode"] = 0
    except Exception as exc:  # noqa: BLE001 - preserve failed runs for audit.
        row["error"] = repr(exc)
    row["duration_seconds"] = time.monotonic() - started
    destination.write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def load_baseline(path: Path, seeds: list[int], stimuli: list[str], noise_levels: list[float]) -> pd.DataFrame:
    baseline = pd.read_csv(path / "figure3_snr_seed_level.csv")
    baseline = baseline[
        baseline["seed"].isin(seeds)
        & baseline["stimulus"].isin(stimuli)
        & baseline["noise_level"].isin(noise_levels)
    ].copy()
    expected = len(seeds) * len(stimuli) * len(noise_levels)
    if len(baseline) != expected:
        raise SystemExit(f"Expected {expected} paired baseline rows, found {len(baseline)}")
    return baseline


def paired_endpoints(lesions: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        "tpn_e_signal",
        "tpn_e_baseline",
        "tpn_e_snr",
        "tpn_o_signal",
        "tpn_o_baseline",
        "tpn_o_snr",
    ]
    reference = baseline[["stimulus", "noise_level", "seed", *metric_columns]].copy()
    reference = reference.rename(columns={column: f"original_{column}" for column in metric_columns})
    merged = lesions.merge(reference, on=["stimulus", "noise_level", "seed"], validate="many_to_one")
    for stimulus, prefix in TARGET_PREFIX.items():
        mask = merged["stimulus"] == stimulus
        merged.loc[mask, "target_snr"] = merged.loc[mask, f"{prefix}_snr"]
        merged.loc[mask, "target_signal"] = merged.loc[mask, f"{prefix}_signal"]
        merged.loc[mask, "target_baseline"] = merged.loc[mask, f"{prefix}_baseline"]
        merged.loc[mask, "original_target_snr"] = merged.loc[mask, f"original_{prefix}_snr"]
        merged.loc[mask, "original_target_signal"] = merged.loc[mask, f"original_{prefix}_signal"]
        merged.loc[mask, "original_target_baseline"] = merged.loc[mask, f"original_{prefix}_baseline"]
    merged["target_snr_fold_vs_original"] = merged["target_snr"] / merged["original_target_snr"]
    merged["target_signal_fold_vs_original"] = merged["target_signal"] / merged["original_target_signal"]
    merged["target_baseline_fold_vs_original"] = merged["target_baseline"] / merged[
        "original_target_baseline"
    ].replace(0, np.nan)
    return merged


def per_seed_low_noise_means(paired: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "target_snr",
        "target_signal",
        "target_baseline",
        "original_target_snr",
        "original_target_signal",
        "original_target_baseline",
        "target_snr_fold_vs_original",
        "target_signal_fold_vs_original",
        "target_baseline_fold_vs_original",
    ]
    return paired.groupby(["stimulus", "condition", "seed"], as_index=False)[metrics].mean()


def statistical_tests(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for stimulus in sorted(per_seed["stimulus"].unique()):
        subset = per_seed[per_seed["stimulus"] == stimulus]
        pivot = subset.pivot(index="seed", columns="condition", values="target_snr_fold_vs_original").dropna()
        test = exact_paired_wilcoxon(pivot["specific_top4"], pivot["complement_16_e_tins"])
        rows.append(
            {
                "statistical_family": "primary_specific_vs_complement_snr",
                "stimulus": stimulus,
                "metric": "target_snr_fold_vs_original",
                "comparison": "specific_top4 vs complement_16_e_tins",
                "n_paired_seeds": len(pivot),
                "wilcoxon_statistic": test.statistic,
                "wilcoxon_exact_pvalue": test.pvalue,
                "minimum_attainable_two_sided_p": test.min_attainable_two_sided_p,
                "wilcoxon_method": test.method,
            }
        )
        specific = subset[subset["condition"] == "specific_top4"].set_index("seed")
        for metric in ("target_signal", "target_baseline"):
            original_metric = f"original_{metric}"
            paired = specific[[metric, original_metric]].dropna()
            test = exact_paired_wilcoxon(paired[metric], paired[original_metric])
            rows.append(
                {
                    "statistical_family": f"secondary_{stimulus}_specific_decomposition",
                    "stimulus": stimulus,
                    "metric": metric,
                    "comparison": "specific_top4 vs original",
                    "n_paired_seeds": len(paired),
                    "wilcoxon_statistic": test.statistic,
                    "wilcoxon_exact_pvalue": test.pvalue,
                    "minimum_attainable_two_sided_p": test.min_attainable_two_sided_p,
                    "wilcoxon_method": test.method,
                }
            )
    stats = pd.DataFrame(rows)
    stats["pvalue_holm"] = np.nan
    for _, indexes in stats.groupby("statistical_family").groups.items():
        stats.loc[indexes, "pvalue_holm"] = holm_adjust(stats.loc[indexes, "wilcoxon_exact_pvalue"])
    stats["significance_holm"] = stats["pvalue_holm"].map(significance_label)
    return stats


def summarize(per_seed: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "target_snr_fold_vs_original",
        "target_signal_fold_vs_original",
        "target_baseline_fold_vs_original",
    ]
    summary = per_seed.groupby(["stimulus", "condition"])[metrics].agg(["count", "mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary = summary.reset_index()
    for metric in metrics:
        summary[f"{metric}_sem"] = summary[f"{metric}_std"] / np.sqrt(
            summary[f"{metric}_count"].clip(lower=1)
        )
    return summary


def validate_seed_partition(recovery_dir: Path, validation_seeds: list[int]) -> list[int]:
    metadata_path = recovery_dir / "single_morphotype_screen_metadata.json"
    if not metadata_path.exists():
        return []
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    discovery_seeds = [int(seed) for seed in metadata.get("discovery_seeds", [])]
    overlap = sorted(set(discovery_seeds) & set(validation_seeds))
    if overlap:
        raise SystemExit(
            "Discovery and validation seeds must be disjoint; overlapping seeds: "
            + ", ".join(map(str, overlap))
        )
    return discovery_seeds


def main() -> None:
    args = parse_args()
    if args.noise_floor_auc <= 0:
        raise SystemExit("--noise-floor-auc must be positive")
    unsupported = [
        value
        for value in args.noise_levels
        if any(value not in NOISE_INPUTS[stimulus] for stimulus in args.stimuli)
    ]
    if unsupported:
        raise SystemExit(f"Unsupported low-noise levels: {unsupported}")
    output_dir = args.output_dir.resolve()
    recovery_dir = args.recovery_dir.resolve()
    figure3_dir = args.figure3_dir.resolve()
    discovery_seeds = validate_seed_partition(recovery_dir, args.seeds)
    matrix_manifest = pd.read_csv(recovery_dir / "figure3_recovered_ablation_matrix_manifest.csv")
    matrix_lookup = {
        (row.stimulus, row.condition): Path(row.matrix_csv)
        for row in matrix_manifest.itertuples(index=False)
    }
    conditions = ("original", *LESION_CONDITIONS) if args.baseline_source == "direct" else LESION_CONDITIONS
    specs = [
        {
            "stimulus": stimulus,
            "condition": condition,
            "noise_level": noise,
            "seed": seed,
            "connection_csv": str(matrix_lookup[(stimulus, condition)]),
            "neuron_number_csv": str(figure3_dir / "neuron_number.csv"),
            "input_excel": str(figure3_dir / NOISE_INPUTS[stimulus][noise]),
            "noise_floor_auc": args.noise_floor_auc,
            "output_dir": str(output_dir),
            "overwrite": args.overwrite,
        }
        for stimulus in args.stimuli
        for condition in conditions
        for seed in args.seeds
        for noise in args.noise_levels
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(specs).to_csv(output_dir / "figure3_recovered_ablation_run_plan.csv", index=False)
    if args.dry_run:
        print(f"Dry run only; planned {len(specs)} tasks.")
        return
    jobs = max(1, min(args.jobs, len(specs)))
    if jobs == 1:
        results = list(map(run_one, specs))
    else:
        context = mp.get_context("spawn")
        with context.Pool(
            processes=jobs,
            maxtasksperchild=max(1, args.max_tasks_per_worker),
        ) as pool:
            results = list(pool.imap(run_one, specs))
    all_runs = pd.DataFrame(results).sort_values(["stimulus", "condition", "seed", "noise_level"])
    all_runs.to_csv(output_dir / "figure3_recovered_ablation_seed_level.csv", index=False)
    if (all_runs["returncode"] != 0).any():
        raise SystemExit("At least one recovered Figure 3 ablation task failed.")
    if args.baseline_source == "direct":
        baseline = all_runs[all_runs["condition"] == "original"].drop(columns="condition").copy()
        lesions = all_runs[all_runs["condition"] != "original"].copy()
    else:
        baseline = load_baseline(args.baseline_dir.resolve(), args.seeds, args.stimuli, args.noise_levels)
        lesions = all_runs
    paired = paired_endpoints(lesions, baseline)
    paired.to_csv(output_dir / "figure3_recovered_ablation_paired_noise_level.csv", index=False)
    per_seed = per_seed_low_noise_means(paired)
    per_seed.to_csv(output_dir / "figure3_recovered_ablation_per_seed.csv", index=False)
    summarize(per_seed).to_csv(output_dir / "figure3_recovered_ablation_summary.csv", index=False)
    statistical_tests(per_seed).to_csv(output_dir / "figure3_recovered_ablation_stats.csv", index=False)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_identity_status": "selected by single-morphotype SNN discovery and tested on non-overlapping held-out seeds",
        "discovery_seeds": discovery_seeds,
        "seeds": args.seeds,
        "stimuli": args.stimuli,
        "noise_levels": args.noise_levels,
        "jobs": jobs,
        "snr_definition": f"signal_auc / max(baseline_auc, {args.noise_floor_auc})",
        "low_noise_seed_endpoint": "mean across noise levels within each seed",
        "baseline_source_mode": args.baseline_source,
        "baseline_source": (
            "direct original-matrix runs in this output directory"
            if args.baseline_source == "direct"
            else str(args.baseline_dir.resolve() / "figure3_snr_seed_level.csv")
        ),
    }
    (output_dir / "figure3_recovered_ablation_run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(all_runs)} direct recovered-ablation task outputs to {output_dir}")


if __name__ == "__main__":
    main()
