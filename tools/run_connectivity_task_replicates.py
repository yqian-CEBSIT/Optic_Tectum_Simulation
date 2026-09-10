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

from statistical_reporting import exact_paired_wilcoxon, holm_adjust, significance_label


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reviewer_controls" / "connectivity_task_replicates"
FIGURE3_REUSE_MAP = {
    "fig3_looming_snr0": ("looming", "noise0p0", "tpn_e_snr"),
    "fig3_looming_snr005": ("looming", "noise0p05", "tpn_e_snr"),
    "fig3_smd_snr0": ("smd", "noise0p0", "tpn_o_snr"),
    "fig3_smd_snr005": ("smd", "noise0p05", "tpn_o_snr"),
}
FIGURE3_INPUT_MAP = {
    "fig3_looming_snr0": "NLooming0.xlsx",
    "fig3_looming_snr005": "NLooming005.xlsx",
    "fig3_smd_snr0": "NSD0.xlsx",
    "fig3_smd_snr005": "NSD005.xlsx",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run connectivity-control SNN tasks across multiple random seeds and "
            "summarize control-vs-original statistics."
        )
    )
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 16)))
    parser.add_argument(
        "--controls",
        nargs="+",
        default=[
            "original",
            "weight_shuffle_dynamics_matched",
            "degree_preserving_shuffle_dynamics_matched",
            "er_density_dynamics_matched",
            "ba_scale_free_dynamics_matched",
        ],
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=[
            "fig2_looming_accuracy",
            "fig2_smd_accuracy",
            "fig3_looming_snr0",
            "fig3_looming_snr005",
            "fig3_smd_snr0",
            "fig3_smd_snr005",
            "fig4_bmd10_dl_preference",
            "fig4_bmd10_sl_preference",
        ],
    )
    parser.add_argument("--engine", choices=("module", "notebook"), default="module")
    parser.add_argument(
        "--base-connections",
        type=Path,
        default=ROOT / "Figure2" / "neuron_connections_whole.csv",
    )
    parser.add_argument("--snr-noise-floor-auc", type=float, default=1.0)
    reuse_group = parser.add_mutually_exclusive_group()
    reuse_group.add_argument(
        "--figure3-snr-dir",
        type=Path,
        default=None,
        help="Optional completed Figure 3 seed run used to hash-validate and reuse biological-original SNR outputs.",
    )
    reuse_group.add_argument(
        "--original-snr-table",
        type=Path,
        default=None,
        help=(
            "Optional path-free CSV of archived biological-original Figure 3 SNR outputs. "
            "Rows are reused only when their current input, neuron-config, and matrix hashes match."
        ),
    )
    parser.add_argument("--timeout-minutes", type=float, default=15.0)
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Number of seed-level subprocesses to run concurrently.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepopulate_original_snr_results(args: argparse.Namespace, output_dir: Path) -> int:
    if args.figure3_snr_dir is None or args.overwrite or "original" not in args.controls:
        return 0
    source_dir = args.figure3_snr_dir.resolve()
    base_matrix = args.base_connections.resolve()
    base_hash = file_sha256(base_matrix)
    reused = 0
    for seed in args.seeds:
        for task, (stimulus, noise_token, target_metric) in FIGURE3_REUSE_MAP.items():
            if task not in args.tasks:
                continue
            destination = output_dir / f"seed_{seed:03d}" / "results" / f"{task}__original.json"
            if destination.exists():
                cached = json.loads(destination.read_text(encoding="utf-8"))
                if cached.get("returncode") == 0:
                    continue
            source = source_dir / "results" / f"{stimulus}__{noise_token}__seed{seed:03d}.json"
            if not source.exists():
                continue
            source_payload = json.loads(source.read_text(encoding="utf-8"))
            if (
                source_payload.get("returncode") != 0
                or int(source_payload.get("seed", -1)) != seed
                or source_payload.get("matrix_sha256") != base_hash
                or target_metric not in source_payload
            ):
                raise SystemExit(f"Figure 3 result failed reuse validation: {source}")
            summary_keys = [
                key
                for key in source_payload
                if key.startswith("tpn_") or key == "snr_noise_floor_auc"
            ]
            payload = {
                "task": task,
                "control": "original",
                "matrix_csv": str(base_matrix),
                "matrix_sha256": base_hash,
                "matrix_seed": None,
                "control_generation_seed": None,
                "matrix_source": "fixed_biological_probability_matrix",
                "returncode": 0,
                "duration_seconds": source_payload.get("duration_seconds"),
                "target_metric": target_metric,
                "target_value": source_payload[target_metric],
                "engine": "validated_reuse_of_direct_figure3_snn_run",
                "seed": seed,
                "snn_seed": seed,
                "input_excel": source_payload["input_excel"],
                "input_sha256": source_payload["input_sha256"],
                "neuron_number_csv": source_payload["neuron_number_csv"],
                "neuron_number_sha256": source_payload["neuron_number_sha256"],
                "source_notebook": str((ROOT / "Figure3" / "F3_SNR_TIN_all.ipynb").resolve()),
                "execution_source": "validated_reuse_of_figure3_seed_run",
                "reused_from_json": str(source),
                "summaries": {key: source_payload[key] for key in summary_keys},
            }
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            reused += 1
    return reused


def prepopulate_original_snr_results_from_table(args: argparse.Namespace, output_dir: Path) -> int:
    if args.original_snr_table is None or args.overwrite or "original" not in args.controls:
        return 0

    source_path = args.original_snr_table.resolve()
    source = pd.read_csv(source_path)
    required_columns = {
        "task",
        "seed",
        "target_metric",
        "target_value",
        "matrix_sha256",
        "input_sha256",
        "neuron_number_sha256",
        "archive_source",
        "archive_source_sha256",
        "duration_seconds",
    }
    missing_columns = sorted(required_columns - set(source.columns))
    if missing_columns:
        raise SystemExit(f"Original-SNR table is missing columns: {missing_columns}")

    figure3_dir = ROOT / "Figure3"
    base_matrix = args.base_connections.resolve()
    neuron_number = (figure3_dir / "neuron_number.csv").resolve()
    base_hash = file_sha256(base_matrix)
    neuron_hash = file_sha256(neuron_number)
    summary_keys = [
        "tpn_e_signal",
        "tpn_e_baseline",
        "tpn_e_denominator_used",
        "tpn_o_signal",
        "tpn_o_baseline",
        "tpn_o_denominator_used",
        "snr_noise_floor_auc",
        "tpn_e_noise_floor_applied",
        "tpn_o_noise_floor_applied",
        "tpn_e_snr",
        "tpn_o_snr",
    ]

    reused = 0
    requested_tasks = [task for task in args.tasks if task in FIGURE3_INPUT_MAP]
    for seed in args.seeds:
        for task in requested_tasks:
            destination = output_dir / f"seed_{seed:03d}" / "results" / f"{task}__original.json"
            input_excel = (figure3_dir / FIGURE3_INPUT_MAP[task]).resolve()
            current_hashes = {
                "matrix_sha256": base_hash,
                "input_sha256": file_sha256(input_excel),
                "neuron_number_sha256": neuron_hash,
            }
            matches = source[(source["task"] == task) & (source["seed"] == seed)]
            if len(matches) != 1:
                raise SystemExit(
                    f"Expected exactly one archived original-SNR row for task={task}, seed={seed}; "
                    f"found {len(matches)}"
                )
            row = matches.iloc[0]
            for key, current_value in current_hashes.items():
                if str(row[key]) != current_value:
                    raise SystemExit(
                        f"Original-SNR reuse hash mismatch for task={task}, seed={seed}, {key}: "
                        f"table={row[key]} current={current_value}"
                    )
            if destination.exists():
                cached = json.loads(destination.read_text(encoding="utf-8"))
                if (
                    cached.get("returncode") == 0
                    and cached.get("task") == task
                    and cached.get("control") == "original"
                    and cached.get("seed") == seed
                    and all(cached.get(key) == value for key, value in current_hashes.items())
                ):
                    continue

            summaries = {
                key: row[key].item() if isinstance(row[key], np.generic) else row[key]
                for key in summary_keys
                if key in source.columns and pd.notna(row[key])
            }
            target_metric = str(row["target_metric"])
            target_value = float(row["target_value"])
            if target_metric not in summaries:
                summaries[target_metric] = target_value
            elif not np.isclose(float(summaries[target_metric]), target_value, rtol=0, atol=1e-12):
                raise SystemExit(
                    f"Original-SNR target mismatch for task={task}, seed={seed}: "
                    f"target_value={target_value}, summaries[{target_metric}]={summaries[target_metric]}"
                )

            payload = {
                "task": task,
                "control": "original",
                "matrix_csv": str(base_matrix),
                "matrix_sha256": base_hash,
                "matrix_seed": None,
                "control_generation_seed": None,
                "matrix_source": "fixed_biological_probability_matrix",
                "returncode": 0,
                "duration_seconds": float(row["duration_seconds"]),
                "target_metric": target_metric,
                "target_value": target_value,
                "engine": "validated_reuse_of_archived_direct_figure3_snn_run",
                "seed": seed,
                "snn_seed": seed,
                "input_excel": str(input_excel),
                "input_sha256": current_hashes["input_sha256"],
                "neuron_number_csv": str(neuron_number),
                "neuron_number_sha256": neuron_hash,
                "source_notebook": str((figure3_dir / "F3_SNR_TIN_all.ipynb").resolve()),
                "execution_source": "validated_archived_direct_snn_output",
                "reused_from_csv": str(source_path),
                "archive_source": str(row["archive_source"]),
                "archive_source_sha256": str(row["archive_source_sha256"]),
                "summaries": summaries,
            }
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            reused += 1
    return reused


def command_for_seed(
    args: argparse.Namespace,
    seed: int,
    seed_dir: Path,
    tasks: list[str] | None = None,
) -> list[str]:
    matrix_dir = seed_dir / "control_matrices"
    control_summary = matrix_dir / f"neuron_connections_whole__control_summary__seed{seed}.csv"
    command = [
        str(args.python),
        str(ROOT / "tools" / "run_connectivity_task_controls.py"),
        "--engine",
        args.engine,
        "--timeout-minutes",
        str(args.timeout_minutes),
        "--seed",
        str(seed),
        "--control-summary",
        str(control_summary),
        "--base-connections",
        str(args.base_connections.resolve()),
        "--snr-noise-floor-auc",
        str(args.snr_noise_floor_auc),
        "--output-dir",
        str(seed_dir),
        "--controls",
        *args.controls,
        "--tasks",
        *(tasks if tasks is not None else args.tasks),
    ]
    if args.overwrite:
        command.append("--overwrite")
    return command


def generator_command_for_seed(args: argparse.Namespace, seed: int, seed_dir: Path) -> list[str]:
    return [
        str(args.python),
        str(ROOT / "tools" / "generate_connectivity_controls.py"),
        "--connections",
        str(args.base_connections.resolve()),
        "--output-dir",
        str(seed_dir / "control_matrices"),
        "--seed",
        str(seed),
        "--include-dynamics-matched",
    ]


def run_seed(args: argparse.Namespace, output_dir: Path, seed: int) -> int:
    seed_dir = output_dir / f"seed_{seed:03d}"
    generator_command = generator_command_for_seed(args, seed, seed_dir)
    print("Generating", " ".join(generator_command), flush=True)
    subprocess.run(generator_command, check=True)
    for task in args.tasks:
        command = command_for_seed(args, seed, seed_dir, [task])
        print("Running", " ".join(command), flush=True)
        subprocess.run(command, check=True)

    # All task JSON files are now cached. This final pass only assembles one
    # complete per-seed summary and does not launch another simulation.
    aggregate_command = command_for_seed(args, seed, seed_dir)
    print("Aggregating", " ".join(aggregate_command), flush=True)
    subprocess.run(aggregate_command, check=True)
    return seed


def write_plan(args: argparse.Namespace, output_dir: Path) -> Path:
    rows = []
    for seed in args.seeds:
        seed_dir = output_dir / f"seed_{seed:03d}"
        rows.append(
            {
                "seed": seed,
                "output_dir": str(seed_dir),
                "control_generation_seed": seed,
                "snn_seed": seed,
                "generate_controls_command": " ".join(generator_command_for_seed(args, seed, seed_dir)),
                "run_task_commands_json": json.dumps(
                    [" ".join(command_for_seed(args, seed, seed_dir, [task])) for task in args.tasks]
                ),
                "aggregate_cached_results_command": " ".join(command_for_seed(args, seed, seed_dir)),
            }
        )
    plan = pd.DataFrame(rows)
    path = output_dir / "connectivity_task_replicate_plan.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    plan.to_csv(path, index=False)
    return path


def collect_replicates(output_dir: Path) -> pd.DataFrame:
    frames = []
    for summary_path in sorted(output_dir.glob("seed_*/connectivity_task_summary_with_relative.csv")):
        seed_text = summary_path.parent.name.replace("seed_", "")
        try:
            seed = int(seed_text)
        except ValueError:
            seed = np.nan
        frame = pd.read_csv(summary_path)
        frame["seed"] = seed
        generated = frame["control"] != "original"
        frame["matrix_seed"] = np.where(generated, seed, np.nan)
        frame["control_generation_seed"] = np.where(generated, seed, np.nan)
        frame["matrix_source"] = np.where(
            generated,
            "seed_generated_tin_connectivity_control",
            "fixed_biological_probability_matrix",
        )
        frame["snn_seed"] = seed
        frame["seed_output_dir"] = str(summary_path.parent)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def append_dual_task_metrics(replicates: pd.DataFrame) -> pd.DataFrame:
    required = {"fig2_looming_accuracy", "fig2_smd_accuracy"}
    if replicates.empty:
        return replicates
    rows: list[dict[str, object]] = []
    if required.issubset(set(replicates["task"])):
        source = replicates[replicates["task"].isin(required)].copy()
        pivot = source.pivot_table(index=["seed", "control"], columns="task", values="target_value", aggfunc="first")
        pivot = pivot.dropna(subset=sorted(required)).reset_index()
        for _, row in pivot.iterrows():
            values = [float(row[task]) for task in sorted(required)]
            for task, value in (
                ("dual_task_mean_accuracy", float(np.mean(values))),
                ("dual_task_min_accuracy", float(np.min(values))),
            ):
                rows.append(
                    {
                        "seed": int(row["seed"]),
                        "control": row["control"],
                        "task": task,
                        "target_metric": "accuracy",
                        "target_value": value,
                        "engine": "derived_from_two_direct_task_outputs",
                    }
                )
    flexibility_tasks = {"fig4_bmd10_dl_preference", "fig4_bmd10_sl_preference"}
    if flexibility_tasks.issubset(set(replicates["task"])):
        source = replicates[replicates["task"].isin(flexibility_tasks)].copy()
        pivot = source.pivot_table(index=["seed", "control"], columns="task", values="target_value", aggfunc="first")
        pivot = pivot.dropna(subset=sorted(flexibility_tasks)).reset_index()
        for _, row in pivot.iterrows():
            rows.append(
                {
                    "seed": int(row["seed"]),
                    "control": row["control"],
                    "task": "fig4_bmd10_modulation_span",
                    "target_metric": "preference_index_span",
                    "target_value": float(
                        row["fig4_bmd10_dl_preference"] - row["fig4_bmd10_sl_preference"]
                    ),
                    "engine": "derived_from_two_direct_task_outputs",
                }
            )
    return pd.concat([replicates, pd.DataFrame(rows)], ignore_index=True)


def summarize_stats(replicates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if replicates.empty:
        return pd.DataFrame(), pd.DataFrame()

    value_col = "target_value"
    group_cols = ["task", "control", "target_metric"]
    summary = (
        replicates.groupby(group_cols, dropna=False)[value_col]
        .agg(["count", "mean", "std"])
        .reset_index()
        .rename(columns={"count": "n", "std": "sd"})
    )
    summary["sem"] = summary["sd"] / np.sqrt(summary["n"].clip(lower=1))

    stats_rows = []
    for task, task_df in replicates.groupby("task"):
        if "original" not in set(task_df["control"]):
            continue
        original = task_df[task_df["control"] == "original"].set_index("seed")[value_col]
        for control, control_df in task_df.groupby("control"):
            if control == "original":
                continue
            values = control_df.set_index("seed")[value_col]
            paired = pd.concat([values, original], axis=1, join="inner").dropna()
            if len(paired) < 2:
                result = None
            else:
                result = exact_paired_wilcoxon(paired.iloc[:, 0], paired.iloc[:, 1])
            stats_rows.append(
                {
                    "task": task,
                    "statistical_family": (
                        "primary_direct_task_accuracy"
                        if task in {"fig2_looming_accuracy", "fig2_smd_accuracy"}
                        else (
                            "connectivity_snr_endpoints"
                            if task.startswith("fig3_")
                            else (
                                "connectivity_flexibility_endpoints"
                                if task.startswith("fig4_")
                                else "dual_task_sensitivity"
                            )
                        )
                    ),
                    "control": control,
                    "comparison": f"{control} vs original",
                    "n_paired_seeds": int(len(paired)),
                    "n_nonzero_differences": result.n_nonzero if result else 0,
                    "wilcoxon_statistic": result.statistic if result else np.nan,
                    "wilcoxon_exact_pvalue": result.pvalue if result else np.nan,
                    "minimum_attainable_two_sided_p": (
                        result.min_attainable_two_sided_p if result else np.nan
                    ),
                    "wilcoxon_method": result.method if result else "not_run",
                    "status": "ready" if result else "needs_at_least_two_completed_seeds",
                }
            )
    stats_frame = pd.DataFrame(stats_rows)
    if not stats_frame.empty:
        stats_frame["pvalue_holm"] = np.nan
        for _, indexes in stats_frame.groupby("statistical_family").groups.items():
            stats_frame.loc[indexes, "pvalue_holm"] = holm_adjust(
                stats_frame.loc[indexes, "wilcoxon_exact_pvalue"]
            )
        stats_frame["significance_holm"] = stats_frame["pvalue_holm"].map(significance_label)
    return summary, stats_frame


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    plan_path = write_plan(args, output_dir)
    print(f"Wrote replicate plan to {plan_path}")
    if args.dry_run:
        print("Dry run only; no SNN task launched.")
        return

    if not args.summarize_only:
        reused = prepopulate_original_snr_results(args, output_dir)
        if reused:
            print(f"Prepopulated {reused} hash-validated biological-original SNR results.", flush=True)
        reused_from_table = prepopulate_original_snr_results_from_table(args, output_dir)
        if reused_from_table:
            print(
                f"Prepopulated {reused_from_table} hash-validated archived biological-original SNR results.",
                flush=True,
            )
        jobs = max(1, min(args.jobs, len(args.seeds)))
        if jobs == 1:
            for seed in args.seeds:
                run_seed(args, output_dir, seed)
        else:
            with ThreadPoolExecutor(max_workers=jobs) as executor:
                for seed in executor.map(lambda value: run_seed(args, output_dir, value), args.seeds):
                    print(f"Completed seed {seed}", flush=True)

    replicates = collect_replicates(output_dir)
    replicates = append_dual_task_metrics(replicates)
    replicate_path = output_dir / "connectivity_task_replicates_long.csv"
    replicates.to_csv(replicate_path, index=False)
    summary, stats = summarize_stats(replicates)
    summary.to_csv(output_dir / "connectivity_task_replicate_summary.csv", index=False)
    stats.to_csv(output_dir / "connectivity_task_replicate_stats.csv", index=False)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": args.seeds,
        "controls": args.controls,
        "tasks": args.tasks,
        "jobs": args.jobs,
        "engine": args.engine,
        "base_connections": str(args.base_connections.resolve()),
        "snr_noise_floor_auc": args.snr_noise_floor_auc,
        "statistical_test": "paired two-sided exact Wilcoxon signed-rank with Holm correction",
        "multiple_testing_families": {
            "primary_direct_task_accuracy": "2 direct tasks x 4 controls",
            "connectivity_snr_endpoints": "4 predeclared SNR tasks x 4 controls",
            "connectivity_flexibility_endpoints": "2 BMD preference tasks plus their derived span x 4 controls",
            "dual_task_sensitivity": "2 derived dual-task metrics x 4 controls",
        },
        "pairing": (
            "generated-control matrix_seed equals SNN seed within each paired replicate; "
            "the biological probability matrix is fixed and has no matrix-generation seed"
        ),
        "execution_chunking": "one task x all five controls per subprocess, followed by a cached aggregate pass",
        "figure3_original_snr_reuse_source": (
            str(args.figure3_snr_dir.resolve()) if args.figure3_snr_dir is not None else None
        ),
        "figure3_original_snr_table": (
            str(args.original_snr_table.resolve()) if args.original_snr_table is not None else None
        ),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote replicate long table to {replicate_path}")
    print(f"Wrote replicate summary/statistics to {output_dir}")


if __name__ == "__main__":
    main()
