from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from statistical_reporting import (
    benjamini_hochberg_adjust,
    exact_paired_wilcoxon,
    holm_adjust,
    significance_label,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASKS = [
    "fig2_looming_accuracy",
    "fig2_smd_accuracy",
    "fig3_looming_snr0",
    "fig3_smd_snr0",
    "fig3_looming_snr005",
    "fig3_smd_snr005",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full SNN tasks for 1/2/4 um thresholds and graded 2 um rewiring."
    )
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument(
        "--threshold-1",
        type=Path,
        default=ROOT / "reviewer_controls" / "source_inputs" / "threshold_1um_tin.csv",
    )
    parser.add_argument(
        "--threshold-4",
        type=Path,
        default=ROOT / "reviewer_controls" / "source_inputs" / "threshold_4um_tin.csv",
    )
    parser.add_argument(
        "--base-connections",
        type=Path,
        default=ROOT / "Figure2" / "neuron_connections_whole.csv",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 16)))
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.10])
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reviewer_controls" / "threshold_rewiring_snn",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Number of seed-level subprocess pipelines to run concurrently.",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the 15-seed run plan without generating matrices or launching SNN tasks.",
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def controls_for_fractions(fractions: list[float]) -> list[str]:
    controls = ["original", "threshold_1um", "threshold_4um"]
    for fraction in sorted(set(fractions)):
        percent = fraction * 100
        if not np.isclose(percent, round(percent)):
            raise ValueError(f"Fraction {fraction} does not map to an integer percentage label.")
        controls.append(f"rewire_{int(round(percent))}pct")
    return controls


def prepare_command(args: argparse.Namespace, seed: int, seed_dir: Path) -> list[str]:
    return [
        str(args.python),
        str(ROOT / "tools" / "prepare_threshold_rewiring_controls.py"),
        "--base-connections",
        str(args.base_connections.resolve()),
        "--threshold-1",
        str(args.threshold_1.resolve()),
        "--threshold-4",
        str(args.threshold_4.resolve()),
        "--fractions",
        *[str(value) for value in args.fractions],
        "--seed",
        str(seed),
        "--output-dir",
        str(seed_dir / "control_matrices"),
    ]


def runner_command(
    args: argparse.Namespace,
    seed: int,
    seed_dir: Path,
    tasks: list[str],
) -> list[str]:
    control_dir = seed_dir / "control_matrices"
    command = [
        str(args.python),
        str(ROOT / "tools" / "run_connectivity_task_controls.py"),
        "--engine",
        "module",
        "--seed",
        str(seed),
        "--snr-noise-floor-auc",
        "1.0",
        "--control-summary",
        str(control_dir / f"threshold_rewiring_control_summary__seed{seed}.csv"),
        "--base-connections",
        str(control_dir / "source_inputs" / "threshold_2um_full__full.csv"),
        "--output-dir",
        str(seed_dir),
        "--controls",
        *controls_for_fractions(args.fractions),
        "--tasks",
        *tasks,
    ]
    if args.overwrite:
        command.append("--overwrite")
    return command


def write_plan(args: argparse.Namespace, output_dir: Path) -> None:
    rows = []
    for seed in args.seeds:
        seed_dir = output_dir / f"seed_{seed:03d}"
        rows.append(
            {
                "seed": seed,
                "prepare_command": " ".join(prepare_command(args, seed, seed_dir)),
                "task_commands_json": json.dumps(
                    [" ".join(runner_command(args, seed, seed_dir, [task])) for task in args.tasks]
                ),
                "aggregate_command": " ".join(runner_command(args, seed, seed_dir, args.tasks)),
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "run_plan.csv", index=False)


def validate_seed_results(seed_dir: Path, tasks: list[str], controls: list[str]) -> None:
    expected_paths = {
        seed_dir / "results" / f"{task}__{control}.json"
        for task in tasks
        for control in controls
    }
    failures = []
    for path in sorted(expected_paths):
        if not path.exists():
            failures.append(path)
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("returncode") != 0 or payload.get("target_value") is None:
            failures.append(path)
    if failures:
        raise RuntimeError(f"{seed_dir} has missing or failed expected results: {failures}")


def run_seed(args: argparse.Namespace, output_dir: Path, seed: int) -> int:
    seed_dir = output_dir / f"seed_{seed:03d}"
    subprocess.run(prepare_command(args, seed, seed_dir), check=True)
    if args.prepare_only:
        return seed
    for task in args.tasks:
        subprocess.run(runner_command(args, seed, seed_dir, [task]), check=True)
    subprocess.run(runner_command(args, seed, seed_dir, args.tasks), check=True)
    validate_seed_results(seed_dir, args.tasks, controls_for_fractions(args.fractions))
    return seed


def endpoint_family(task: str) -> str:
    if task in {"fig2_looming_accuracy", "fig2_smd_accuracy"}:
        return "primary_direct_accuracy"
    if task.startswith("fig3_"):
        return "secondary_snr"
    return "derived_dual_task"


def paired_statistics(results: pd.DataFrame) -> pd.DataFrame:
    """Compare every threshold/rewiring condition with 2 um within SNN seed."""
    if results.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for task, task_frame in results.groupby("task"):
        baseline = (
            task_frame[task_frame["condition"] == "threshold_2um"]
            .set_index("replicate_seed")["target_value"]
        )
        for condition, condition_frame in task_frame.groupby("condition"):
            if condition == "threshold_2um":
                continue
            values = condition_frame.set_index("replicate_seed")["target_value"]
            paired = pd.concat(
                [
                    pd.to_numeric(values, errors="coerce").rename("condition_value"),
                    pd.to_numeric(baseline, errors="coerce").rename("threshold_2um_value"),
                ],
                axis=1,
                join="inner",
            ).dropna()
            result = (
                exact_paired_wilcoxon(
                    paired["condition_value"], paired["threshold_2um_value"]
                )
                if len(paired) >= 2
                else None
            )
            differences = paired["condition_value"] - paired["threshold_2um_value"]
            comparison_kind = (
                "threshold_discretization"
                if str(condition).startswith("threshold_")
                else "graded_rewiring"
            )
            rows.append(
                {
                    "task": task,
                    "target_metric": condition_frame.iloc[0].get("target_metric"),
                    "condition": condition,
                    "comparison": f"{condition} vs threshold_2um",
                    "comparison_kind": comparison_kind,
                    "statistical_family": f"{endpoint_family(str(task))}__{comparison_kind}",
                    "n_paired_seeds": int(len(paired)),
                    "n_nonzero_differences": result.n_nonzero if result else 0,
                    "mean_paired_delta": float(differences.mean()) if len(paired) else np.nan,
                    "median_paired_delta": float(differences.median()) if len(paired) else np.nan,
                    "wilcoxon_statistic": result.statistic if result else np.nan,
                    "wilcoxon_exact_pvalue": result.pvalue if result else np.nan,
                    "minimum_attainable_two_sided_p": (
                        result.min_attainable_two_sided_p if result else np.nan
                    ),
                    "wilcoxon_method": result.method if result else "not_run",
                    "status": "ready" if result else "needs_at_least_two_completed_seeds",
                }
            )

    stats = pd.DataFrame(rows)
    if stats.empty:
        return stats
    stats["pvalue_holm"] = np.nan
    stats["qvalue_bh"] = np.nan
    for _, indexes in stats.groupby("statistical_family").groups.items():
        pvalues = stats.loc[indexes, "wilcoxon_exact_pvalue"]
        stats.loc[indexes, "pvalue_holm"] = holm_adjust(pvalues)
        stats.loc[indexes, "qvalue_bh"] = benjamini_hochberg_adjust(pvalues)
    stats["significance_holm"] = stats["pvalue_holm"].map(significance_label)
    stats["significance_fdr"] = stats["qvalue_bh"].map(significance_label)
    return stats


def collect_results(args: argparse.Namespace, output_dir: Path) -> pd.DataFrame:
    frames = []
    for seed in args.seeds:
        path = output_dir / f"seed_{seed:03d}" / "connectivity_task_summary_with_relative.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame["replicate_seed"] = seed
        frame["condition"] = frame["control"].replace({"original": "threshold_2um"})
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def append_dual_accuracy(results: pd.DataFrame) -> pd.DataFrame:
    required = {"fig2_looming_accuracy", "fig2_smd_accuracy"}
    if results.empty or not required.issubset(set(results["task"])):
        return results
    pivot = results[results["task"].isin(required)].pivot_table(
        index=["replicate_seed", "condition", "control"],
        columns="task",
        values="target_value",
        aggfunc="first",
    )
    rows = []
    for index, row in pivot.dropna().iterrows():
        seed, condition, control = index
        values = [float(row[task]) for task in sorted(required)]
        for task, value in (
            ("dual_task_mean_accuracy", float(np.mean(values))),
            ("dual_task_min_accuracy", float(np.min(values))),
        ):
            rows.append(
                {
                    "replicate_seed": seed,
                    "condition": condition,
                    "control": control,
                    "task": task,
                    "target_metric": "accuracy",
                    "target_value": value,
                    "engine": "derived_from_two_direct_snn_task_outputs",
                }
            )
    return pd.concat([results, pd.DataFrame(rows)], ignore_index=True)


def summarize(args: argparse.Namespace, output_dir: Path) -> None:
    results = append_dual_accuracy(collect_results(args, output_dir))
    results.to_csv(output_dir / "threshold_rewiring_snn_replicates_long.csv", index=False)
    if results.empty:
        return

    summary = (
        results.groupby(["task", "condition", "target_metric"], dropna=False)["target_value"]
        .agg(n="count", mean="mean", sd="std", median="median", minimum="min", maximum="max")
        .reset_index()
    )
    summary["sem"] = summary["sd"] / np.sqrt(summary["n"])
    summary.to_csv(output_dir / "threshold_rewiring_snn_summary.csv", index=False)

    baseline = results[results["condition"] == "threshold_2um"][[
        "replicate_seed", "task", "target_value"
    ]].rename(columns={"target_value": "threshold_2um_value"})
    relative = results.merge(baseline, on=["replicate_seed", "task"], how="left")
    relative["delta_from_2um"] = relative["target_value"] - relative["threshold_2um_value"]
    relative["relative_to_2um"] = relative["target_value"] / relative["threshold_2um_value"]
    relative.to_csv(output_dir / "threshold_rewiring_snn_relative_to_2um.csv", index=False)
    relative_summary = (
        relative.groupby(["task", "condition", "target_metric"], dropna=False)[
            ["delta_from_2um", "relative_to_2um"]
        ]
        .agg(["count", "mean", "std"])
        .reset_index()
    )
    relative_summary.columns = [
        "_".join(str(part) for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else str(column)
        for column in relative_summary.columns
    ]
    relative_summary["delta_from_2um_sem"] = (
        relative_summary["delta_from_2um_std"]
        / np.sqrt(relative_summary["delta_from_2um_count"])
    )
    relative_summary["relative_to_2um_sem"] = (
        relative_summary["relative_to_2um_std"]
        / np.sqrt(relative_summary["relative_to_2um_count"])
    )
    relative_summary.to_csv(
        output_dir / "threshold_rewiring_snn_relative_summary.csv", index=False
    )
    paired_statistics(results).to_csv(
        output_dir / "threshold_rewiring_snn_paired_stats.csv", index=False
    )

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": str(args.python.resolve()),
        "python_sha256": file_sha256(args.python.resolve()),
        "seeds": args.seeds,
        "completed_seeds": sorted(
            int(value) for value in results["replicate_seed"].dropna().unique()
        ),
        "jobs": args.jobs,
        "tasks": args.tasks,
        "fractions": sorted(set(args.fractions)),
        "snr_noise_floor_auc": 1.0,
        "comparison_design": (
            "1/4 um replace only the TIN recurrent block; 2 um rewiring preserves each source "
            "row's probability multiset and all non-TIN edges."
        ),
        "statistical_test": (
            "two-sided exact paired Wilcoxon across independent SNN seeds, with Holm FWER "
            "and Benjamini-Hochberg FDR correction within endpoint-by-control families"
        ),
        "runner_sha256": file_sha256(ROOT / "tools" / "run_connectivity_task_controls.py"),
        "task_module_sha256": file_sha256(ROOT / "tools" / "snn_tasks.py"),
        "preparation_script_sha256": file_sha256(ROOT / "tools" / "prepare_threshold_rewiring_controls.py"),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    write_plan(args, output_dir)
    if args.dry_run:
        print(f"Dry run only; wrote 15-seed-capable plan to {output_dir / 'run_plan.csv'}")
        return
    if not args.summarize_only:
        jobs = max(1, min(args.jobs, len(args.seeds)))
        if jobs == 1:
            for seed in args.seeds:
                run_seed(args, output_dir, seed)
        else:
            with ThreadPoolExecutor(max_workers=jobs) as executor:
                for seed in executor.map(lambda value: run_seed(args, output_dir, value), args.seeds):
                    print(f"Completed seed {seed}", flush=True)
    summarize(args, output_dir)
    print(f"Wrote threshold/rewiring SNN outputs to {output_dir}")


if __name__ == "__main__":
    main()
