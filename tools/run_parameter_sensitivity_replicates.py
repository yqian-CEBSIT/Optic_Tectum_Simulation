from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import multiprocessing as mp
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from run_connectivity_task_controls import ROOT, TASKS
from statistical_reporting import (
    benjamini_hochberg_adjust,
    exact_paired_wilcoxon,
    holm_adjust,
    significance_label,
)


DEFAULT_TASKS = (
    "fig2_looming_accuracy",
    "fig2_smd_accuracy",
    "fig4_bmd10_dl_preference",
    "fig4_bmd10_sl_preference",
)
BASE_PARAMETERS = {
    "input_gain_coeff": 65.0,
    "excitatory_weight": 0.6,
    "inhibitory_weight": -6.7,
    "calcium_tau_s": 0.5,
    "smoothing_window_s": 0.1,
    "five_ht_modulation_strength": 1.0,
}
PERTURBATIONS = {
    "input_gain_coeff": (0.8, 1.2),
    "excitatory_weight": (0.8, 1.2),
    "inhibitory_weight": (0.8, 1.2),
    "calcium_tau_s": (0.8, 1.2),
    "smoothing_window_s": (0.8, 1.2),
    "five_ht_modulation_strength": (0.5, 1.5),
}
STABILITY_MARGINS = {
    "accuracy": 0.05,
    "preference_index": 0.10,
    "preference_index_span": 0.10,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one-factor-at-a-time SNN sensitivity analyses for input gain, E/I weights, "
            "calcium preprocessing, and 5-HT threshold modulation."
        )
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 16)))
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASKS), default=list(DEFAULT_TASKS))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--max-tasks-per-worker",
        type=int,
        default=1,
        help="Recycle workers regularly so JAX compilations do not accumulate in memory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reviewer_controls" / "parameter_sensitivity_replicates",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_scenarios() -> list[dict[str, object]]:
    scenarios: list[dict[str, object]] = [
        {
            "scenario": "baseline",
            "factor": "baseline",
            "level": "reference",
            "factor_value": 1.0,
            "parameters": dict(BASE_PARAMETERS),
            "task_scope": "all",
        }
    ]
    for factor, multipliers in PERTURBATIONS.items():
        for multiplier in multipliers:
            parameters = dict(BASE_PARAMETERS)
            parameters[factor] = BASE_PARAMETERS[factor] * multiplier
            level = f"{int(round(multiplier * 100))}pct"
            scenarios.append(
                {
                    "scenario": f"{factor}__{level}",
                    "factor": factor,
                    "level": level,
                    "factor_value": parameters[factor],
                    "parameters": parameters,
                    "task_scope": "figure4_only" if factor == "five_ht_modulation_strength" else "all",
                }
            )
    return scenarios


def planned_items(args: argparse.Namespace, output_dir: Path) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for scenario in build_scenarios():
        tasks = list(args.tasks)
        if scenario["task_scope"] == "figure4_only":
            tasks = [task for task in tasks if task.startswith("fig4_")]
        for seed in args.seeds:
            for task_name in tasks:
                task = TASKS[task_name]
                result_path = (
                    output_dir
                    / "results"
                    / str(scenario["scenario"])
                    / f"seed_{seed:03d}"
                    / f"{task_name}.json"
                )
                items.append(
                    {
                        **{key: value for key, value in scenario.items() if key != "parameters"},
                        "parameters": dict(scenario["parameters"]),
                        "seed": seed,
                        "task": task_name,
                        "target_metric": task.target_metric,
                        "result_json": str(result_path),
                    }
                )
    return items


def write_plan(output_dir: Path, items: list[dict[str, object]]) -> Path:
    rows = []
    for item in items:
        row = {key: value for key, value in item.items() if key != "parameters"}
        row.update({f"parameter_{key}": value for key, value in item["parameters"].items()})
        rows.append(row)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "parameter_sensitivity_plan.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def cached_result(item: dict[str, object], provenance: dict[str, object]) -> dict[str, object] | None:
    result_path = Path(str(item["result_json"]))
    if not result_path.exists():
        return None
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    required_matches = {
        "seed": item["seed"],
        "task": item["task"],
        "scenario": item["scenario"],
        "parameters": item["parameters"],
        **provenance,
    }
    if payload.get("returncode") == 0 and all(
        payload.get(key) == value for key, value in required_matches.items()
    ):
        return payload
    return None


def execute_item(spec: dict[str, object]) -> dict[str, object]:
    item = dict(spec["item"])
    overwrite = bool(spec["overwrite"])
    task = TASKS[str(item["task"])]
    matrix_path = (task.source_dir / "neuron_connections_whole.csv").resolve()
    neuron_number_csv = (task.source_dir / "neuron_number.csv").resolve()
    input_excel = (task.source_dir / task.required_inputs[1]).resolve()
    provenance = {
        "matrix_csv": str(matrix_path),
        "matrix_sha256": file_sha256(matrix_path),
        "neuron_number_csv": str(neuron_number_csv),
        "neuron_number_sha256": file_sha256(neuron_number_csv),
        "input_excel": str(input_excel),
        "input_sha256": file_sha256(input_excel),
        "snn_tasks_sha256": file_sha256(ROOT / "tools" / "snn_tasks.py"),
    }
    if not overwrite:
        cached = cached_result(item, provenance)
        if cached is not None:
            return cached

    result_path = Path(str(item["result_json"]))
    result_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = result_path.parents[3] / "logs" / str(item["scenario"]) / result_path.parent.name
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / f"{item['task']}.stdout.txt"
    stderr_path = log_dir / f"{item['task']}.stderr.txt"
    payload: dict[str, object] = {
        **item,
        **provenance,
        "returncode": 1,
        "engine": "module",
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
    }
    started = time.monotonic()
    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    try:
        from snn_tasks import run_accuracy_task, run_five_ht_task, run_snr_task

        parameters = {key: float(value) for key, value in dict(item["parameters"]).items()}
        with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(stderr_buffer):
            if task.module_runner == "accuracy":
                summaries = run_accuracy_task(
                    neuron_number_csv=neuron_number_csv,
                    connection_csv=matrix_path,
                    input_excel=input_excel,
                    stimulus=task.stimulus,  # type: ignore[arg-type]
                    seed=int(item["seed"]),
                    **parameters,
                )
            elif task.module_runner == "snr":
                summaries = run_snr_task(
                    neuron_number_csv=neuron_number_csv,
                    connection_csv=matrix_path,
                    input_excel=input_excel,
                    seed=int(item["seed"]),
                    noise_floor_auc=1.0,
                    **parameters,
                )
            elif task.module_runner == "five_ht":
                summaries = run_five_ht_task(
                    neuron_number_csv=neuron_number_csv,
                    connection_csv=matrix_path,
                    input_excel=input_excel,
                    input_sheet=task.input_sheet,
                    threshold_profile=task.threshold_profile,
                    seed=int(item["seed"]),
                    **parameters,
                )
            else:
                raise ValueError(f"Unsupported module runner: {task.module_runner}")
        payload["returncode"] = 0
        payload["summaries"] = summaries
        payload["target_value"] = summaries.get(task.target_metric)
    except Exception as exc:  # noqa: BLE001 - retain failures for resumable batches.
        payload["error"] = repr(exc)
        stderr_buffer.write(f"{type(exc).__name__}: {exc}\n")
    finally:
        payload["duration_seconds"] = time.monotonic() - started
        stdout_path.write_text(stdout_buffer.getvalue(), encoding="utf-8")
        stderr_path.write_text(stderr_buffer.getvalue(), encoding="utf-8")
        result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def flatten_payload(payload: dict[str, object]) -> dict[str, object]:
    row = {key: value for key, value in payload.items() if key not in {"summaries", "parameters"}}
    row.update({f"parameter_{key}": value for key, value in dict(payload["parameters"]).items()})
    summaries = payload.get("summaries", {})
    if isinstance(summaries, dict):
        row.update(summaries)
    return row


def collect_results(items: list[dict[str, object]]) -> pd.DataFrame:
    rows = []
    for item in items:
        path = Path(str(item["result_json"]))
        if not path.exists():
            continue
        rows.append(flatten_payload(json.loads(path.read_text(encoding="utf-8"))))
    return pd.DataFrame(rows)


def append_derived_endpoints(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return results
    rows: list[dict[str, object]] = []
    definitions = (
        (
            {"fig2_looming_accuracy", "fig2_smd_accuracy"},
            (
                ("dual_task_mean_accuracy", "accuracy", np.mean),
                ("dual_task_min_accuracy", "accuracy", np.min),
            ),
        ),
        (
            {"fig4_bmd10_dl_preference", "fig4_bmd10_sl_preference"},
            (("fig4_bmd10_modulation_span", "preference_index_span", None),),
        ),
    )
    valid = results[pd.to_numeric(results["target_value"], errors="coerce").notna()]
    for required, derived in definitions:
        source = valid[valid["task"].isin(required)]
        pivot = source.pivot_table(
            index=["seed", "scenario", "factor", "level", "factor_value"],
            columns="task",
            values="target_value",
            aggfunc="first",
        ).dropna(subset=sorted(required))
        for index, values in pivot.iterrows():
            seed, scenario, factor, level, factor_value = index
            task_values = [float(values[task]) for task in sorted(required)]
            for name, metric, reducer in derived:
                value = (
                    float(reducer(task_values))
                    if reducer is not None
                    else float(
                        values["fig4_bmd10_dl_preference"]
                        - values["fig4_bmd10_sl_preference"]
                    )
                )
                rows.append(
                    {
                        "seed": seed,
                        "scenario": scenario,
                        "factor": factor,
                        "level": level,
                        "factor_value": factor_value,
                        "task": name,
                        "target_metric": metric,
                        "target_value": value,
                        "returncode": 0,
                        "engine": "derived_within_seed",
                    }
                )
    return pd.concat([results, pd.DataFrame(rows)], ignore_index=True)


def sensitivity_statistics(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()
    valid = results[pd.to_numeric(results["target_value"], errors="coerce").notna()].copy()
    valid["target_value"] = pd.to_numeric(valid["target_value"], errors="coerce")
    rows: list[dict[str, object]] = []
    for task, task_frame in valid.groupby("task"):
        baseline = task_frame[task_frame["scenario"] == "baseline"].set_index("seed")["target_value"]
        metric = str(task_frame.iloc[0]["target_metric"])
        margin = STABILITY_MARGINS.get(metric, np.nan)
        for scenario, scenario_frame in task_frame.groupby("scenario"):
            if scenario == "baseline":
                continue
            values = scenario_frame.set_index("seed")["target_value"]
            paired = pd.concat(
                [values.rename("perturbed"), baseline.rename("baseline")], axis=1, join="inner"
            ).dropna()
            differences = paired["perturbed"] - paired["baseline"]
            result = (
                exact_paired_wilcoxon(paired["perturbed"], paired["baseline"])
                if len(paired) >= 2
                else None
            )
            rows.append(
                {
                    "task": task,
                    "target_metric": metric,
                    "scenario": scenario,
                    "factor": scenario_frame.iloc[0]["factor"],
                    "level": scenario_frame.iloc[0]["level"],
                    "factor_value": scenario_frame.iloc[0]["factor_value"],
                    "n_paired_seeds": int(len(paired)),
                    "mean_paired_delta": float(differences.mean()) if len(paired) else np.nan,
                    "median_paired_delta": float(differences.median()) if len(paired) else np.nan,
                    "mean_absolute_paired_delta": (
                        float(differences.abs().mean()) if len(paired) else np.nan
                    ),
                    "maximum_absolute_paired_delta": (
                        float(differences.abs().max()) if len(paired) else np.nan
                    ),
                    "predeclared_absolute_stability_margin": margin,
                    "fraction_seeds_within_margin": (
                        float((differences.abs() <= margin).mean())
                        if len(paired) and np.isfinite(margin)
                        else np.nan
                    ),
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
    for _, indexes in stats.groupby("target_metric").groups.items():
        values = stats.loc[indexes, "wilcoxon_exact_pvalue"]
        stats.loc[indexes, "pvalue_holm"] = holm_adjust(values)
        stats.loc[indexes, "qvalue_bh"] = benjamini_hochberg_adjust(values)
    stats["significance_holm"] = stats["pvalue_holm"].map(significance_label)
    stats["significance_fdr"] = stats["qvalue_bh"].map(significance_label)
    return stats


def summarize(args: argparse.Namespace, output_dir: Path, items: list[dict[str, object]]) -> None:
    raw = collect_results(items)
    raw.to_csv(output_dir / "parameter_sensitivity_results_long.csv", index=False)
    results = append_derived_endpoints(raw)
    results.to_csv(output_dir / "parameter_sensitivity_with_derived.csv", index=False)
    stats = sensitivity_statistics(results)
    stats.to_csv(output_dir / "parameter_sensitivity_paired_stats.csv", index=False)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_seeds": args.seeds,
        "completed_seeds": (
            sorted(int(value) for value in raw.loc[raw["returncode"] == 0, "seed"].unique())
            if not raw.empty
            else []
        ),
        "tasks": args.tasks,
        "baseline_parameters": BASE_PARAMETERS,
        "one_factor_at_a_time_multipliers": PERTURBATIONS,
        "stability_margins": STABILITY_MARGINS,
        "interpretation": (
            "Wilcoxon tests detect parameter sensitivity; lack of significance is not evidence "
            "of equivalence. Absolute paired deltas are reported against predeclared margins."
        ),
    }
    (output_dir / "parameter_sensitivity_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    items = planned_items(args, output_dir)
    plan_path = write_plan(output_dir, items)
    print(f"Wrote {len(items)} planned parameter-sensitivity tasks to {plan_path}")
    if args.dry_run:
        return
    if not args.summarize_only:
        specs = [{"item": item, "overwrite": args.overwrite} for item in items]
        jobs = max(1, min(args.jobs, len(specs)))
        context = mp.get_context("spawn")
        with context.Pool(
            processes=jobs, maxtasksperchild=max(1, args.max_tasks_per_worker)
        ) as pool:
            for index, payload in enumerate(pool.imap_unordered(execute_item, specs), start=1):
                status = "ok" if payload.get("returncode") == 0 else "FAILED"
                print(
                    f"[{index}/{len(specs)}] {payload['scenario']} seed={payload['seed']} "
                    f"task={payload['task']} {status}",
                    flush=True,
                )
    summarize(args, output_dir, items)
    print(f"Wrote parameter-sensitivity summaries to {output_dir}")


if __name__ == "__main__":
    main()
