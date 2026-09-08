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
CRITICAL_SOURCES = (
    "neuron_connections_whole_cri_L_test",
    "neuron_connections_whole_cri_S_test",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a fresh matched lesion for every SNN seed, run only the critical-L/S "
            "accuracy endpoints, and perform paired seed-level inference."
        )
    )
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 16)))
    parser.add_argument("--replicates-per-family", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent seed-level pipelines.")
    parser.add_argument(
        "--matrix-jobs",
        type=int,
        default=1,
        help="Concurrent SNN matrices within each seed; keep at one on memory-limited systems.",
    )
    parser.add_argument("--timeout-minutes", type=float, default=15.0)
    parser.add_argument(
        "--base-connections",
        type=Path,
        default=ROOT / "Figure2" / "neuron_connections_whole.csv",
    )
    parser.add_argument(
        "--neuron-counts", type=Path, default=ROOT / "Figure2" / "neuron_number.csv"
    )
    parser.add_argument("--figure2-dir", type=Path, default=ROOT / "Figure2")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reviewer_controls" / "matched_ablation_task_replicates",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_paths(args: argparse.Namespace) -> list[Path]:
    return [args.figure2_dir.resolve() / f"{source}.csv" for source in CRITICAL_SOURCES]


def generator_command(args: argparse.Namespace, seed: int, seed_dir: Path) -> list[str]:
    return [
        str(args.python),
        str(ROOT / "tools" / "generate_matched_ablation_controls.py"),
        "--base",
        str(args.base_connections.resolve()),
        "--counts",
        str(args.neuron_counts.resolve()),
        "--ablations",
        *[str(path) for path in source_paths(args)],
        "--output-dir",
        str(seed_dir / "control_matrices"),
        "--seed",
        str(seed),
        "--replicates",
        str(args.replicates_per_family),
    ]


def runner_command(args: argparse.Namespace, seed: int, seed_dir: Path) -> list[str]:
    command = [
        str(args.python),
        str(ROOT / "tools" / "run_matched_ablation_task_controls.py"),
        "--matched-summary",
        str(seed_dir / "control_matrices" / f"matched_ablation_summary__seed{seed}.csv"),
        "--base-connections",
        str(args.base_connections.resolve()),
        "--figure2-dir",
        str(args.figure2_dir.resolve()),
        "--output-dir",
        str(seed_dir),
        "--python",
        str(args.python),
        "--engine",
        "module",
        "--timeout-minutes",
        str(args.timeout_minutes),
        "--jobs",
        str(args.matrix_jobs),
        "--seed",
        str(seed),
        "--sources",
        *CRITICAL_SOURCES,
    ]
    if args.overwrite:
        command.append("--overwrite")
    return command


def write_plan(args: argparse.Namespace, output_dir: Path) -> Path:
    rows = []
    for seed in args.seeds:
        seed_dir = output_dir / f"seed_{seed:03d}"
        rows.append(
            {
                "replicate_seed": seed,
                "matrix_generation_seed": seed,
                "snn_seed": seed,
                "sources": ";".join(CRITICAL_SOURCES),
                "replicates_per_source_and_family": args.replicates_per_family,
                "generate_command": " ".join(generator_command(args, seed, seed_dir)),
                "run_command": " ".join(runner_command(args, seed, seed_dir)),
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "matched_ablation_replicate_plan.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def validate_seed(seed_dir: Path) -> None:
    path = seed_dir / "matched_ablation_task_summary.csv"
    if not path.exists():
        raise RuntimeError(f"Missing matched-ablation summary: {path}")
    frame = pd.read_csv(path)
    required_columns = {"returncode", "run_kind"}
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise RuntimeError(f"{path} lacks required columns: {sorted(missing_columns)}")
    required = {"original_baseline", "observed_ablation", "matched_random_ablation"}
    completed = frame[pd.to_numeric(frame["returncode"], errors="coerce") == 0]
    observed_kinds = set(completed["run_kind"].dropna())
    if not required.issubset(observed_kinds):
        raise RuntimeError(
            f"{path} lacks successful rows for {sorted(required - observed_kinds)}"
        )


def run_seed(args: argparse.Namespace, output_dir: Path, seed: int) -> int:
    seed_dir = output_dir / f"seed_{seed:03d}"
    subprocess.run(generator_command(args, seed, seed_dir), check=True)
    if args.prepare_only:
        return seed
    subprocess.run(runner_command(args, seed, seed_dir), check=True)
    validate_seed(seed_dir)
    return seed


def collect_results(output_dir: Path, requested_seeds: list[int]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for seed in requested_seeds:
        path = output_dir / f"seed_{seed:03d}" / "matched_ablation_task_summary.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame["replicate_seed"] = seed
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_seed_level_losses(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()
    valid = results[pd.to_numeric(results["target_value"], errors="coerce").notna()].copy()
    valid["target_value"] = pd.to_numeric(valid["target_value"], errors="coerce")
    rows: list[dict[str, object]] = []
    for seed, seed_frame in valid.groupby("replicate_seed"):
        originals = (
            seed_frame[seed_frame["run_kind"] == "original_baseline"]
            .set_index("task")["target_value"]
        )
        for source in CRITICAL_SOURCES:
            source_frame = seed_frame[seed_frame["source_ablation"] == source]
            observed = source_frame[source_frame["run_kind"] == "observed_ablation"]
            if observed.empty:
                continue
            task = str(observed.iloc[0]["task"])
            if task not in originals:
                continue
            original_accuracy = float(originals[task])
            observed_accuracy = float(observed.iloc[0]["target_value"])
            matched_all = source_frame[source_frame["run_kind"] == "matched_random_ablation"]
            for match_family, matched in matched_all.groupby("match_family"):
                matched_values = pd.to_numeric(matched["target_value"], errors="coerce").dropna()
                if matched_values.empty:
                    continue
                matched_accuracy = float(matched_values.mean())
                observed_loss = original_accuracy - observed_accuracy
                matched_loss = original_accuracy - matched_accuracy
                rows.append(
                    {
                        "replicate_seed": int(seed),
                        "source_ablation": source,
                        "task": task,
                        "match_family": match_family,
                        "matched_controls_averaged_within_seed": int(len(matched_values)),
                        "original_accuracy": original_accuracy,
                        "observed_accuracy": observed_accuracy,
                        "matched_mean_accuracy": matched_accuracy,
                        "observed_loss": observed_loss,
                        "matched_mean_loss": matched_loss,
                        "excess_observed_loss": observed_loss - matched_loss,
                    }
                )
    return pd.DataFrame(rows)


def summarize_losses(seed_level: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if seed_level.empty:
        return pd.DataFrame(), pd.DataFrame()
    group_cols = ["source_ablation", "task", "match_family"]
    summary = (
        seed_level.groupby(group_cols, dropna=False)
        .agg(
            n_independent_seeds=("replicate_seed", "nunique"),
            observed_loss_mean=("observed_loss", "mean"),
            observed_loss_sd=("observed_loss", "std"),
            matched_loss_mean=("matched_mean_loss", "mean"),
            matched_loss_sd=("matched_mean_loss", "std"),
            excess_observed_loss_mean=("excess_observed_loss", "mean"),
            excess_observed_loss_median=("excess_observed_loss", "median"),
        )
        .reset_index()
    )

    rows: list[dict[str, object]] = []
    for keys, frame in seed_level.groupby(group_cols, dropna=False):
        source, task, match_family = keys
        paired = frame[["observed_loss", "matched_mean_loss"]].dropna()
        result = (
            exact_paired_wilcoxon(paired["observed_loss"], paired["matched_mean_loss"])
            if len(paired) >= 2
            else None
        )
        rows.append(
            {
                "source_ablation": source,
                "task": task,
                "match_family": match_family,
                "comparison": "observed lesion loss vs within-seed mean matched-lesion loss",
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
    stats = pd.DataFrame(rows)
    stats["pvalue_holm"] = holm_adjust(stats["wilcoxon_exact_pvalue"])
    stats["qvalue_bh"] = benjamini_hochberg_adjust(stats["wilcoxon_exact_pvalue"])
    stats["significance_holm"] = stats["pvalue_holm"].map(significance_label)
    stats["significance_fdr"] = stats["qvalue_bh"].map(significance_label)
    return summary, stats


def summarize(args: argparse.Namespace, output_dir: Path) -> None:
    results = collect_results(output_dir, args.seeds)
    results.to_csv(output_dir / "matched_ablation_replicates_long.csv", index=False)
    seed_level = build_seed_level_losses(results)
    seed_level.to_csv(output_dir / "matched_ablation_seed_level_losses.csv", index=False)
    summary, stats = summarize_losses(seed_level)
    summary.to_csv(output_dir / "matched_ablation_replicate_summary.csv", index=False)
    stats.to_csv(output_dir / "matched_ablation_paired_stats.csv", index=False)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_seeds": args.seeds,
        "completed_seeds": (
            sorted(int(value) for value in seed_level["replicate_seed"].unique())
            if not seed_level.empty
            else []
        ),
        "critical_sources": list(CRITICAL_SOURCES),
        "replicates_per_source_and_family": args.replicates_per_family,
        "jobs": args.jobs,
        "matrix_jobs": args.matrix_jobs,
        "pairing": (
            "matrix generation seed equals SNN seed; matched controls are averaged within seed "
            "before seed-level paired inference"
        ),
        "statistical_test": (
            "two-sided exact paired Wilcoxon across independent seeds with Holm FWER and "
            "Benjamini-Hochberg FDR correction across critical-L/S x two match families"
        ),
        "base_connections_sha256": file_sha256(args.base_connections.resolve()),
        "neuron_counts_sha256": file_sha256(args.neuron_counts.resolve()),
    }
    (output_dir / "matched_ablation_replicate_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    plan_path = write_plan(args, output_dir)
    print(f"Wrote matched-ablation replicate plan to {plan_path}")
    if args.dry_run:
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
    if not args.prepare_only:
        summarize(args, output_dir)
        print(f"Wrote matched-ablation replicate summaries to {output_dir}")


if __name__ == "__main__":
    main()
