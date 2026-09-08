from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import numpy as np

from statistical_reporting import holm_adjust, significance_label

from run_connectivity_task_controls import (
    ROOT,
    TASKS,
    flatten_result,
    result_paths,
    run_task,
    write_relative_summary,
    write_summary,
)


DEFAULT_SOURCE_TASK_MAP = {
    "neuron_connections_whole_cri_L_test": "fig2_looming_accuracy",
    "neuron_connections_whole_noncri_L": "fig2_looming_accuracy",
    "neuron_connections_whole_cri_S_test": "fig2_smd_accuracy",
    "neuron_connections_whole_noncri_S": "fig2_smd_accuracy",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run matched random ablation matrices through the actual Figure 2 SNN "
            "accuracy tasks, instead of stopping at matrix-level controls."
        )
    )
    parser.add_argument(
        "--matched-summary",
        type=Path,
        default=ROOT / "reviewer_controls" / "matched_ablation_controls_unique_dual" / "matched_ablation_summary__seed1.csv",
    )
    parser.add_argument("--base-connections", type=Path, default=ROOT / "Figure2" / "neuron_connections_whole.csv")
    parser.add_argument("--figure2-dir", type=Path, default=ROOT / "Figure2")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reviewer_controls" / "matched_ablation_task_runs",
    )
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--engine", choices=("module", "notebook"), default="module")
    parser.add_argument("--timeout-minutes", type=float, default=15.0)
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Number of independent matrix-level SNN tasks to run concurrently.",
    )
    parser.add_argument(
        "--max-tasks-per-worker",
        type=int,
        default=4,
        help="Recycle each worker after this many JAX tasks to release compiled graphs.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-workdirs", action="store_true")
    parser.add_argument("--skip-observed", action="store_true", help="Do not run the observed ablation matrices.")
    parser.add_argument(
        "--max-replicates",
        type=int,
        default=None,
        help="Optional cap per source ablation for smoke tests.",
    )
    parser.add_argument(
        "--sources",
        nargs="*",
        default=None,
        help="Subset of source_ablation names to run. Defaults to all four known observed lesions.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the planned task matrix without launching SNN simulations.",
    )
    return parser.parse_args()


def planned_runs(args: argparse.Namespace) -> list[dict[str, object]]:
    matched_summary = args.matched_summary.resolve()
    if not matched_summary.exists():
        raise SystemExit(f"Matched-ablation summary not found: {matched_summary}")

    summary = pd.read_csv(matched_summary)
    if summary.empty:
        raise SystemExit(f"Matched-ablation summary is empty: {matched_summary}")
    matrix_hashes = summary["matrix_sha256"] if "matrix_sha256" in summary else summary["output_csv"].map(lambda p: file_sha256(Path(p)))
    duplicates = matrix_hashes[matrix_hashes.duplicated(keep=False)]
    if not duplicates.empty:
        raise SystemExit(
            f"Matched-ablation summary contains {duplicates.size} duplicate matrix rows; "
            "regenerate unique controls before running inference."
        )

    # Run every observed lesion even when a lesion has no feasible matched-null
    # matrices. This keeps the source-data chain complete while leaving its
    # randomization inference explicitly non-estimable.
    requested_sources = set(args.sources or DEFAULT_SOURCE_TASK_MAP)
    unknown_sources = sorted(source for source in requested_sources if source not in DEFAULT_SOURCE_TASK_MAP)
    if unknown_sources:
        known = ", ".join(sorted(DEFAULT_SOURCE_TASK_MAP))
        raise SystemExit(f"Unknown source_ablation value(s): {unknown_sources}. Known values: {known}")

    plan: list[dict[str, object]] = []
    task_names = sorted({DEFAULT_SOURCE_TASK_MAP[source] for source in requested_sources})
    for task_name in task_names:
        plan.append(
            {
                "task": task_name,
                "control": "original",
                "matrix_csv": str(args.base_connections.resolve()),
                "source_ablation": "",
                "replicate": "",
                "run_kind": "original_baseline",
                "matrix_generation_seed": None,
                "matrix_source": "fixed_biological_probability_matrix",
            }
        )

    for source in sorted(requested_sources):
        task_name = DEFAULT_SOURCE_TASK_MAP[source]
        observed_matrix = args.figure2_dir.resolve() / f"{source}.csv"
        if not args.skip_observed:
            plan.append(
                {
                    "task": task_name,
                    "control": f"{source}__observed",
                    "matrix_csv": str(observed_matrix),
                    "source_ablation": source,
                    "replicate": "",
                    "run_kind": "observed_ablation",
                    "matrix_generation_seed": None,
                    "matrix_source": "fixed_observed_ablation_matrix",
                }
            )

        source_rows = summary[summary["source_ablation"] == source].sort_values("replicate")
        if args.max_replicates is not None:
            source_rows = source_rows.head(max(0, args.max_replicates))
        for _, row in source_rows.iterrows():
            replicate = int(row["replicate"])
            match_family = str(row["match_family"])
            metric_fields = {
                key: row[key]
                for key in row.index
                if key.startswith("observed_")
                or key.startswith("matched_")
                or key.endswith("_relative_error")
            }
            plan.append(
                {
                    "task": task_name,
                    "control": f"{source}__{match_family}__matched_rep{replicate:03d}",
                    "matrix_csv": str(Path(str(row["output_csv"])).resolve()),
                    "source_ablation": source,
                    "match_family": match_family,
                    "replicate": replicate,
                    "run_kind": "matched_random_ablation",
                    "matrix_generation_seed": row.get("matrix_generation_seed", 1),
                    "matrix_source": "seed_generated_unique_matched_ablation_matrix",
                    "observed_labels": row.get("observed_labels", ""),
                    "matched_labels": row.get("matched_labels", ""),
                    **metric_fields,
                }
            )
    return plan


def write_plan(output_dir: Path, plan: list[dict[str, object]]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = output_dir / "matched_ablation_task_plan.csv"
    fields: list[str] = []
    for row in plan:
        for key in row:
            if key not in fields:
                fields.append(key)
    with plan_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(plan)
    return plan_path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_cached_payload(output_dir: Path, task_name: str, control_name: str, payload: dict[str, object]) -> None:
    result_json, stdout_log, stderr_log = result_paths(output_dir, task_name, control_name)
    for path in (result_json.parent, stdout_log.parent, stderr_log.parent):
        path.mkdir(parents=True, exist_ok=True)
    stdout_log.write_text(
        f"Reused cached SNN result from {payload.get('cached_from_control')}.\n",
        encoding="utf-8",
    )
    stderr_log.write_text("", encoding="utf-8")
    payload["stdout_log"] = str(stdout_log)
    payload["stderr_log"] = str(stderr_log)
    result_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def enrich_plan_payload(
    payload: dict[str, object],
    *,
    item: dict[str, object],
    matrix_path: Path,
    snn_seed: int | None,
) -> dict[str, object]:
    """Write the full matched-control plan provenance into each result JSON."""
    raw_generation_seed = item.get("matrix_generation_seed")
    generation_seed = (
        None
        if raw_generation_seed is None or pd.isna(raw_generation_seed)
        else int(raw_generation_seed)
    )
    for key, value in item.items():
        payload.setdefault(key, value)
    payload.update(
        {
            "task": item["task"],
            "control": item["control"],
            "matrix_csv": str(matrix_path.resolve()),
            "matrix_sha256": file_sha256(matrix_path),
            "seed": snn_seed,
            "snn_seed": snn_seed,
            "matrix_seed": generation_seed,
            "matrix_generation_seed": generation_seed,
            "control_generation_seed": generation_seed,
            "matrix_source": item.get("matrix_source"),
        }
    )
    return payload


def execute_plan_item(spec: dict[str, object]) -> tuple[dict[str, object], dict[str, object]]:
    item = dict(spec["item"])
    task = TASKS[str(item["task"])]
    matrix_path = Path(str(item["matrix_csv"]))
    payload = run_task(
        engine=str(spec["engine"]),
        python_exe=Path(str(spec["python_exe"])),
        task=task,
        control_name=str(item["control"]),
        matrix_path=matrix_path,
        output_dir=Path(str(spec["output_dir"])),
        timeout_minutes=float(spec["timeout_minutes"]),
        overwrite=bool(spec["overwrite"]),
        keep_workdirs=bool(spec["keep_workdirs"]),
        seed=None if spec["seed"] is None else int(spec["seed"]),
        snr_noise_floor_auc=1.0,
    )
    snn_seed = None if spec["seed"] is None else int(spec["seed"])
    payload = enrich_plan_payload(
        payload,
        item=item,
        matrix_path=matrix_path,
        snn_seed=snn_seed,
    )
    result_json = result_paths(
        Path(str(spec["output_dir"])), str(item["task"]), str(item["control"])
    )[0]
    result_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    row = flatten_result(payload)
    return row, payload


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    plan = planned_runs(args)
    plan_path = write_plan(output_dir, plan)
    print(f"Wrote matched-ablation task plan to {plan_path}")
    if args.dry_run:
        print(f"Dry run only; planned {len(plan)} SNN task runs.")
        return

    rows: list[dict[str, object]] = []
    total = len(plan)
    specs = [
        {
            "item": item,
            "engine": args.engine,
            "python_exe": str(args.python),
            "output_dir": str(output_dir),
            "timeout_minutes": args.timeout_minutes,
            "overwrite": args.overwrite,
            "keep_workdirs": args.keep_workdirs,
            "seed": args.seed,
        }
        for item in plan
    ]
    jobs = max(1, min(args.jobs, total))
    if jobs == 1:
        results = map(execute_plan_item, specs)
        pool = None
    else:
        context = mp.get_context("spawn")
        pool = context.Pool(
            processes=jobs,
            maxtasksperchild=max(1, args.max_tasks_per_worker),
        )
        results = pool.imap(execute_plan_item, specs)
    try:
        for index, (row, payload) in enumerate(results, start=1):
            print(f"[{index}/{total}] {row['task']} with {row['control']}", flush=True)
            rows.append(row)
            write_summary(output_dir, rows)
            if payload.get("returncode") != 0:
                print(f"  FAILED returncode={payload.get('returncode')}", flush=True)
            else:
                print(f"  target={payload.get('target_metric')} value={payload.get('target_value')}", flush=True)
        if pool is not None:
            pool.close()
    except BaseException:
        if pool is not None:
            pool.terminate()
        raise
    finally:
        if pool is not None:
            pool.join()

    summary_path = write_summary(output_dir, rows)
    relative_summary_path = write_relative_summary(output_dir, rows)
    matched_summary_path = output_dir / "matched_ablation_task_summary.csv"
    matched_relative_path = output_dir / "matched_ablation_task_summary_with_relative.csv"
    shutil.copy2(summary_path, matched_summary_path)
    shutil.copy2(relative_summary_path, matched_relative_path)
    completed = pd.DataFrame(rows)
    inference_rows: list[dict[str, object]] = []
    for source in sorted(completed.get("source_ablation", pd.Series(dtype=str)).dropna().unique()):
        if not source:
            continue
        source_rows = completed[completed["source_ablation"] == source]
        observed = source_rows[source_rows["run_kind"] == "observed_ablation"]
        matched_all = source_rows[source_rows["run_kind"] == "matched_random_ablation"].copy()
        if observed.empty or matched_all.empty:
            continue
        observed_value = float(observed.iloc[0]["target_value"])
        for match_family, matched in matched_all.groupby("match_family"):
            matched = matched[pd.to_numeric(matched["target_value"], errors="coerce").notna()]
            matched_values = pd.to_numeric(matched["target_value"], errors="coerce")
            unique_n = int(matched["matrix_sha256"].nunique())
            p_lower = (1 + int((matched_values <= observed_value).sum())) / (unique_n + 1)
            p_upper = (1 + int((matched_values >= observed_value).sum())) / (unique_n + 1)
            inference_rows.append(
                {
                    "statistical_family": (
                        "critical_matched_ablation_primary"
                        if source in {
                            "neuron_connections_whole_cri_L_test",
                            "neuron_connections_whole_cri_S_test",
                        }
                        else "noncritical_negative_control_secondary"
                    ),
                    "source_ablation": source,
                    "match_family": match_family,
                    "task": observed.iloc[0]["task"],
                    "observed_accuracy": observed_value,
                    "matched_unique_n": unique_n,
                    "matched_mean": float(matched_values.mean()),
                    "matched_sd": float(matched_values.std(ddof=1)) if unique_n > 1 else float("nan"),
                    "empirical_p_lower_one_sided": p_lower,
                    "empirical_p_upper_one_sided": p_upper,
                    "empirical_p_two_sided": min(1.0, 2 * min(p_lower, p_upper)),
                    "test": "empirical randomization test with plus-one correction",
                }
            )
    inference = pd.DataFrame(inference_rows)
    if not inference.empty:
        inference["primary_alternative"] = np.where(
            inference["statistical_family"] == "critical_matched_ablation_primary",
            "observed_accuracy_lower_than_matched_null",
            "two_sided_secondary",
        )
        inference["primary_pvalue"] = np.where(
            inference["statistical_family"] == "critical_matched_ablation_primary",
            inference["empirical_p_lower_one_sided"],
            inference["empirical_p_two_sided"],
        )
        inference["pvalue_holm"] = np.nan
        for _, indexes in inference.groupby("statistical_family").groups.items():
            inference.loc[indexes, "pvalue_holm"] = holm_adjust(
                inference.loc[indexes, "primary_pvalue"]
            )
        inference["significance_holm"] = inference["pvalue_holm"].map(significance_label)
    inference.to_csv(output_dir / "matched_ablation_inference.csv", index=False)
    generation_seeds = (
        sorted(
            int(value)
            for value in pd.to_numeric(
                completed.get("matrix_generation_seed", pd.Series(dtype=float)), errors="coerce"
            ).dropna().unique()
        )
        if not completed.empty
        else []
    )
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "matrix_generation_seeds": generation_seeds,
        "snn_seed": args.seed,
        "jobs": jobs,
        "max_tasks_per_worker": args.max_tasks_per_worker,
        "planned_tasks": total,
        "completed_rows": len(rows),
        "engine": args.engine,
        "match_families": {
            "population_outconnectivity": "population count + out-degree + outgoing probability strength",
            "outweight_outdegree": "out-degree + expected absolute outgoing synaptic weight",
        },
        "matching_tolerances": "25% relative error for every metric defining each family",
        "randomization_test": (
            "critical primary: plus-one lower-tail directional empirical test with Holm across "
            "L/S x two match families; two-sided P retained as secondary"
        ),
    }
    (output_dir / "matched_ablation_run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Wrote summary to {matched_summary_path}")
    print(f"Wrote relative summary to {matched_relative_path}")


if __name__ == "__main__":
    main()
