from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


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
    parser.add_argument("--threshold-1", type=Path, required=True)
    parser.add_argument("--threshold-4", type=Path, required=True)
    parser.add_argument(
        "--base-connections",
        type=Path,
        default=ROOT / "Figure2" / "neuron_connections_whole.csv",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.10])
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reviewer_controls" / "threshold_rewiring_snn",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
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


def run_seed(args: argparse.Namespace, output_dir: Path, seed: int) -> None:
    seed_dir = output_dir / f"seed_{seed:03d}"
    subprocess.run(prepare_command(args, seed, seed_dir), check=True)
    if args.prepare_only:
        return
    for task in args.tasks:
        subprocess.run(runner_command(args, seed, seed_dir, [task]), check=True)
    subprocess.run(runner_command(args, seed, seed_dir, args.tasks), check=True)
    validate_seed_results(seed_dir, args.tasks, controls_for_fractions(args.fractions))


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

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": str(args.python.resolve()),
        "python_sha256": file_sha256(args.python.resolve()),
        "seeds": args.seeds,
        "tasks": args.tasks,
        "fractions": sorted(set(args.fractions)),
        "snr_noise_floor_auc": 1.0,
        "comparison_design": (
            "1/4 um replace only the TIN recurrent block; 2 um rewiring preserves each source "
            "row's probability multiset and all non-TIN edges."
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
    if not args.summarize_only:
        for seed in args.seeds:
            run_seed(args, output_dir, seed)
    summarize(args, output_dir)
    print(f"Wrote threshold/rewiring SNN outputs to {output_dir}")


if __name__ == "__main__":
    main()
