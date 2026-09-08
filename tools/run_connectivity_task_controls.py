from __future__ import annotations

import argparse
import csv
import contextlib
import hashlib
import io
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TaskSpec:
    name: str
    notebook: Path
    source_dir: Path
    cells: str
    required_inputs: tuple[str, ...]
    summaries: tuple[str, ...]
    target_metric: str
    module_runner: str
    stimulus: str | None = None
    input_sheet: str = "Sheet1"
    threshold_profile: str = "baseline"


TASKS: dict[str, TaskSpec] = {
    "fig2_looming_accuracy": TaskSpec(
        name="fig2_looming_accuracy",
        notebook=ROOT / "Figure2" / "Figure2_Simulation_WholeOT_L.ipynb",
        source_dir=ROOT / "Figure2",
        cells="1,2,6",
        required_inputs=("neuron_number.csv", "Looming_Ex.xlsx"),
        summaries=(
            "accuracy=acc",
            "tpn_e_auc=rate1[analysis_slice].sum()",
            "tpn_o_auc=rate2[analysis_slice].sum()",
        ),
        target_metric="accuracy",
        module_runner="accuracy",
        stimulus="looming",
    ),
    "fig2_smd_accuracy": TaskSpec(
        name="fig2_smd_accuracy",
        notebook=ROOT / "Figure2" / "Figure2_Simulation_WholeOT_S.ipynb",
        source_dir=ROOT / "Figure2",
        cells="1,2,4",
        required_inputs=("neuron_number.csv", "SD_Ex.xlsx"),
        summaries=(
            "accuracy=acc",
            "tpn_e_auc=rate1[analysis_slice].sum()",
            "tpn_o_auc=rate2[analysis_slice].sum()",
        ),
        target_metric="accuracy",
        module_runner="accuracy",
        stimulus="smd",
    ),
    "fig3_looming_snr0": TaskSpec(
        name="fig3_looming_snr0",
        notebook=ROOT / "Figure3" / "F3_SNR_TIN_all.ipynb",
        source_dir=ROOT / "Figure3",
        cells="1,4",
        required_inputs=("neuron_number.csv", "NLooming0.xlsx"),
        summaries=(
            "tpn_e_signal=rate1[signal_slice].sum()",
            "tpn_e_baseline=rate1[baseline_slice].sum()",
            "tpn_o_signal=rate2[signal_slice].sum()",
            "tpn_o_baseline=rate2[baseline_slice].sum()",
            "tpn_e_snr=compute_snr(rate1[signal_slice].sum(), rate1[baseline_slice].sum())",
            "tpn_o_snr=compute_snr(rate2[signal_slice].sum(), rate2[baseline_slice].sum())",
        ),
        target_metric="tpn_e_snr",
        module_runner="snr",
    ),
    "fig3_smd_snr0": TaskSpec(
        name="fig3_smd_snr0",
        notebook=ROOT / "Figure3" / "F3_SNR_TIN_all.ipynb",
        source_dir=ROOT / "Figure3",
        cells="1,10",
        required_inputs=("neuron_number.csv", "NSD0.xlsx"),
        summaries=(
            "tpn_e_signal=rate1[signal_slice].sum()",
            "tpn_e_baseline=rate1[baseline_slice].sum()",
            "tpn_o_signal=rate2[signal_slice].sum()",
            "tpn_o_baseline=rate2[baseline_slice].sum()",
            "tpn_e_snr=compute_snr(rate1[signal_slice].sum(), rate1[baseline_slice].sum())",
            "tpn_o_snr=compute_snr(rate2[signal_slice].sum(), rate2[baseline_slice].sum())",
        ),
        target_metric="tpn_o_snr",
        module_runner="snr",
    ),
    "fig3_looming_snr005": TaskSpec(
        name="fig3_looming_snr005",
        notebook=ROOT / "Figure3" / "F3_SNR_TIN_all.ipynb",
        source_dir=ROOT / "Figure3",
        cells="1,6",
        required_inputs=("neuron_number.csv", "NLooming005.xlsx"),
        summaries=(
            "tpn_e_signal=rate1[signal_slice].sum()",
            "tpn_e_baseline=rate1[baseline_slice].sum()",
            "tpn_o_signal=rate2[signal_slice].sum()",
            "tpn_o_baseline=rate2[baseline_slice].sum()",
            "tpn_e_snr=compute_snr(rate1[signal_slice].sum(), rate1[baseline_slice].sum())",
            "tpn_o_snr=compute_snr(rate2[signal_slice].sum(), rate2[baseline_slice].sum())",
        ),
        target_metric="tpn_e_snr",
        module_runner="snr",
    ),
    "fig3_smd_snr005": TaskSpec(
        name="fig3_smd_snr005",
        notebook=ROOT / "Figure3" / "F3_SNR_TIN_all.ipynb",
        source_dir=ROOT / "Figure3",
        cells="1,12",
        required_inputs=("neuron_number.csv", "NSD005.xlsx"),
        summaries=(
            "tpn_e_signal=rate1[signal_slice].sum()",
            "tpn_e_baseline=rate1[baseline_slice].sum()",
            "tpn_o_signal=rate2[signal_slice].sum()",
            "tpn_o_baseline=rate2[baseline_slice].sum()",
            "tpn_e_snr=compute_snr(rate1[signal_slice].sum(), rate1[baseline_slice].sum())",
            "tpn_o_snr=compute_snr(rate2[signal_slice].sum(), rate2[baseline_slice].sum())",
        ),
        target_metric="tpn_o_snr",
        module_runner="snr",
    ),
    "fig4_bmd10_dl_preference": TaskSpec(
        name="fig4_bmd10_dl_preference",
        notebook=ROOT / "Figure4" / "F4_BD_Total.ipynb",
        source_dir=ROOT / "Figure4",
        cells="",
        required_inputs=("neuron_number.csv", "BD_10.xlsx"),
        summaries=("preference_index=preference_index",),
        target_metric="preference_index",
        module_runner="five_ht",
        input_sheet="Sheet1",
        threshold_profile="DL_5HT_activation",
    ),
    "fig4_bmd10_sl_preference": TaskSpec(
        name="fig4_bmd10_sl_preference",
        notebook=ROOT / "Figure4" / "F4_BD_Total.ipynb",
        source_dir=ROOT / "Figure4",
        cells="",
        required_inputs=("neuron_number.csv", "BD_10.xlsx"),
        summaries=("preference_index=preference_index",),
        target_metric="preference_index",
        module_runner="five_ht",
        input_sheet="Sheet1",
        threshold_profile="SL_5HT_activation",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run figure-level SNN task smoke tests with connectivity-control matrices "
            "substituted as neuron_connections_whole.csv."
        )
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Python executable with the project modeling dependencies installed.",
    )
    parser.add_argument(
        "--controls",
        nargs="*",
        default=None,
        help="Controls to run. Defaults to original plus all generated connectivity controls.",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=list(TASKS),
        choices=sorted(TASKS),
        help="Task names to run.",
    )
    parser.add_argument(
        "--control-summary",
        type=Path,
        default=ROOT / "reviewer_controls" / "connectivity_controls" / "neuron_connections_whole__control_summary__seed1.csv",
    )
    parser.add_argument(
        "--base-connections",
        type=Path,
        default=ROOT / "Figure2" / "neuron_connections_whole.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reviewer_controls" / "connectivity_task_runs",
    )
    parser.add_argument("--timeout-minutes", type=float, default=15.0)
    parser.add_argument(
        "--engine",
        choices=("module", "notebook"),
        default="module",
        help="Use the refactored Python task module, or fall back to notebook cell execution.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional seed for NumPy and BrainPy random state.")
    parser.add_argument(
        "--snr-noise-floor-auc",
        type=float,
        default=1.0,
        help="Predeclared minimum baseline AUC denominator; defaults to one AUC unit.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-run tasks even if a result JSON already exists.")
    parser.add_argument("--keep-workdirs", action="store_true", help="Keep per-task temporary work directories.")
    return parser.parse_args()


def read_control_matrices(summary_path: Path, base_connections: Path) -> dict[str, Path]:
    controls = {"original": base_connections.resolve()}
    if summary_path.exists():
        with summary_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                name = row.get("control", "").strip()
                output_csv = row.get("output_csv", "").strip()
                if not output_csv or name == "original":
                    continue
                controls[name] = Path(output_csv).resolve()
    return controls


def read_control_metadata(summary_path: Path) -> dict[str, dict[str, object]]:
    """Read optional provenance columns without changing legacy summary files."""
    metadata: dict[str, dict[str, object]] = {}
    if not summary_path.exists():
        return metadata

    integer_fields = {"matrix_seed", "control_generation_seed", "rewired_edges", "threshold_um"}
    float_fields = {"rewire_fraction"}
    with summary_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = row.get("control", "").strip()
            if not name:
                continue
            parsed: dict[str, object] = {}
            for key, raw_value in row.items():
                if key in {"control", "output_csv"} or raw_value is None:
                    continue
                value = raw_value.strip()
                if not value:
                    continue
                if key in integer_fields:
                    parsed[key] = int(float(value))
                elif key in float_fields:
                    parsed[key] = float(value)
                elif value.lower() in {"true", "false"}:
                    parsed[key] = value.lower() == "true"
                else:
                    parsed[key] = value
            metadata[name] = parsed
    return metadata


def select_controls(all_controls: dict[str, Path], requested: Iterable[str] | None) -> dict[str, Path]:
    if requested is None:
        return all_controls
    selected: dict[str, Path] = {}
    for name in requested:
        if name not in all_controls:
            available = ", ".join(sorted(all_controls))
            raise SystemExit(f"Unknown control {name!r}. Available controls: {available}")
        selected[name] = all_controls[name]
    return selected


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_workdir(task: TaskSpec, control_name: str, matrix_path: Path, output_dir: Path) -> Path:
    workdir = output_dir / "workdirs" / f"{task.name}__{control_name}"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    for rel_path in task.required_inputs:
        shutil.copy2(task.source_dir / rel_path, workdir / rel_path)
    shutil.copy2(matrix_path, workdir / "neuron_connections_whole.csv")
    return workdir


def result_paths(output_dir: Path, task_name: str, control_name: str) -> tuple[Path, Path, Path]:
    stem = f"{task_name}__{control_name}"
    return (
        output_dir / "results" / f"{stem}.json",
        output_dir / "logs" / f"{stem}.stdout.txt",
        output_dir / "logs" / f"{stem}.stderr.txt",
    )


def run_notebook_task(
    python_exe: Path,
    task: TaskSpec,
    control_name: str,
    matrix_path: Path,
    output_dir: Path,
    timeout_minutes: float,
    overwrite: bool,
    keep_workdirs: bool,
) -> dict[str, object]:
    result_json, stdout_log, stderr_log = result_paths(output_dir, task.name, control_name)
    input_excel = (task.source_dir / task.required_inputs[1]).resolve()
    neuron_number_csv = (task.source_dir / "neuron_number.csv").resolve()
    provenance = {
        "input_excel": str(input_excel),
        "input_sha256": file_sha256(input_excel),
        "neuron_number_csv": str(neuron_number_csv),
        "neuron_number_sha256": file_sha256(neuron_number_csv),
        "matrix_sha256": file_sha256(matrix_path),
        "source_notebook": str(task.notebook.resolve()),
    }
    if result_json.exists() and not overwrite:
        cached = json.loads(result_json.read_text(encoding="utf-8"))
        if (
            cached.get("returncode") == 0
            and cached.get("task") == task.name
            and cached.get("control") == control_name
            and all(
                cached.get(key) == provenance[key]
                for key in ("input_sha256", "neuron_number_sha256", "matrix_sha256")
            )
        ):
            cached.update(provenance)
            result_json.write_text(json.dumps(cached, indent=2, ensure_ascii=False), encoding="utf-8")
            return cached

    for path in (result_json.parent, stdout_log.parent, stderr_log.parent):
        path.mkdir(parents=True, exist_ok=True)

    workdir = prepare_workdir(task, control_name, matrix_path, output_dir)
    command = [
        str(python_exe),
        str(ROOT / "tools" / "notebook_smoke_runner.py"),
        "--notebook",
        str(task.notebook),
        "--workdir",
        str(workdir),
        "--cells",
        task.cells,
        "--quiet",
    ]
    for item in task.summaries:
        command.extend(["--summary", item])

    started = time.monotonic()
    completed = subprocess.run(
        command,
        text=True,
        capture_output=True,
        timeout=timeout_minutes * 60,
        check=False,
    )
    duration = time.monotonic() - started
    stdout_log.write_text(completed.stdout, encoding="utf-8")
    stderr_log.write_text(completed.stderr, encoding="utf-8")

    payload: dict[str, object] = {
        "task": task.name,
        "control": control_name,
        "matrix_csv": str(matrix_path),
        "workdir": str(workdir),
        "returncode": completed.returncode,
        "duration_seconds": duration,
        "target_metric": task.target_metric,
        "stdout_log": str(stdout_log),
        "stderr_log": str(stderr_log),
        **provenance,
    }
    if completed.returncode == 0:
        try:
            report = json.loads(completed.stdout)
            payload["summaries"] = report.get("summaries", {})
            summaries = payload["summaries"]
            if isinstance(summaries, dict):
                payload["target_value"] = summaries.get(task.target_metric)
        except json.JSONDecodeError as exc:
            payload["parse_error"] = str(exc)
            payload["stdout_excerpt"] = completed.stdout[-2000:]
    else:
        payload["stdout_excerpt"] = completed.stdout[-2000:]
        payload["stderr_excerpt"] = completed.stderr[-2000:]

    result_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if not keep_workdirs:
        shutil.rmtree(workdir, ignore_errors=True)
        payload["workdir_removed"] = True
        result_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def run_module_task(
    task: TaskSpec,
    control_name: str,
    matrix_path: Path,
    output_dir: Path,
    overwrite: bool,
    seed: int | None,
    snr_noise_floor_auc: float,
) -> dict[str, object]:
    result_json, stdout_log, stderr_log = result_paths(output_dir, task.name, control_name)
    input_excel = (task.source_dir / task.required_inputs[1]).resolve()
    neuron_number_csv = (task.source_dir / "neuron_number.csv").resolve()
    provenance = {
        "input_excel": str(input_excel),
        "input_sha256": file_sha256(input_excel),
        "neuron_number_csv": str(neuron_number_csv),
        "neuron_number_sha256": file_sha256(neuron_number_csv),
        "matrix_sha256": file_sha256(matrix_path),
        "source_notebook": str(task.notebook.resolve()),
    }
    if result_json.exists() and not overwrite:
        cached = json.loads(result_json.read_text(encoding="utf-8"))
        if (
            cached.get("returncode") == 0
            and cached.get("task") == task.name
            and cached.get("control") == control_name
            and cached.get("seed") == seed
            and all(
                cached.get(key) == provenance[key]
                for key in ("input_sha256", "neuron_number_sha256", "matrix_sha256")
            )
        ):
            cached.update(provenance)
            result_json.write_text(json.dumps(cached, indent=2, ensure_ascii=False), encoding="utf-8")
            return cached

    for path in (result_json.parent, stdout_log.parent, stderr_log.parent):
        path.mkdir(parents=True, exist_ok=True)

    from snn_tasks import run_accuracy_task, run_five_ht_task, run_snr_task

    started = time.monotonic()
    payload: dict[str, object] = {
        "task": task.name,
        "control": control_name,
        "matrix_csv": str(matrix_path),
        "returncode": 1,
        "target_metric": task.target_metric,
        "stdout_log": str(stdout_log),
        "stderr_log": str(stderr_log),
        "engine": "module",
        "seed": seed,
        **provenance,
    }

    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(stderr_buffer):
            if task.module_runner == "accuracy":
                summaries = run_accuracy_task(
                    neuron_number_csv=neuron_number_csv,
                    connection_csv=matrix_path,
                    input_excel=input_excel,
                    stimulus=task.stimulus,  # type: ignore[arg-type]
                    seed=seed,
                )
            elif task.module_runner == "snr":
                summaries = run_snr_task(
                    neuron_number_csv=neuron_number_csv,
                    connection_csv=matrix_path,
                    input_excel=input_excel,
                    seed=seed,
                    noise_floor_auc=snr_noise_floor_auc,
                )
            elif task.module_runner == "five_ht":
                summaries = run_five_ht_task(
                    neuron_number_csv=neuron_number_csv,
                    connection_csv=matrix_path,
                    input_excel=input_excel,
                    input_sheet=task.input_sheet,
                    threshold_profile=task.threshold_profile,
                    seed=seed,
                )
            else:
                raise ValueError(f"Unknown module runner: {task.module_runner}")
        payload["returncode"] = 0
        payload["summaries"] = summaries
        payload["target_value"] = summaries.get(task.target_metric)
    except Exception as exc:  # noqa: BLE001 - keep batch runs auditable instead of aborting.
        payload["error"] = repr(exc)
        stderr_buffer.write(f"{type(exc).__name__}: {exc}\n")
    finally:
        payload["duration_seconds"] = time.monotonic() - started
        stdout_log.write_text(stdout_buffer.getvalue(), encoding="utf-8")
        stderr_log.write_text(stderr_buffer.getvalue(), encoding="utf-8")
        result_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return payload


def run_task(
    *,
    engine: str,
    python_exe: Path,
    task: TaskSpec,
    control_name: str,
    matrix_path: Path,
    output_dir: Path,
    timeout_minutes: float,
    overwrite: bool,
    keep_workdirs: bool,
    seed: int | None,
    snr_noise_floor_auc: float,
) -> dict[str, object]:
    if engine == "module":
        return run_module_task(
            task,
            control_name,
            matrix_path,
            output_dir,
            overwrite,
            seed,
            snr_noise_floor_auc,
        )
    if not task.cells.strip():
        raise ValueError(
            f"Task {task.name} is module-only because it has no validated notebook cell selection. "
            "Run it with --engine module."
        )
    return run_notebook_task(
        python_exe,
        task,
        control_name,
        matrix_path,
        output_dir,
        timeout_minutes,
        overwrite,
        keep_workdirs,
    )


def flatten_result(payload: dict[str, object]) -> dict[str, object]:
    row = {key: value for key, value in payload.items() if key != "summaries"}
    summaries = payload.get("summaries", {})
    if isinstance(summaries, dict):
        for key, value in summaries.items():
            row[key] = value
    return row


def enrich_result_provenance(
    payload: dict[str, object],
    *,
    task: TaskSpec,
    control_name: str,
    matrix_path: Path,
    seed: int | None,
    control_metadata: dict[str, object] | None = None,
) -> dict[str, object]:
    """Normalize provenance for new and cached task JSONs before aggregation."""
    generated = control_name != "original"
    metadata_source = str((control_metadata or {}).get("matrix_source", ""))
    seed_generated = generated and not metadata_source.startswith("empirical_threshold_")
    payload.update(
        {
            "task": task.name,
            "control": control_name,
            "matrix_csv": str(matrix_path.resolve()),
            "matrix_sha256": file_sha256(matrix_path),
            "seed": seed,
            "snn_seed": seed,
            "matrix_seed": seed if seed_generated else None,
            "control_generation_seed": seed if seed_generated else None,
            "matrix_source": (
                "seed_generated_tin_connectivity_control"
                if seed_generated
                else "fixed_biological_probability_matrix"
            ),
        }
    )
    if control_metadata:
        payload.update(control_metadata)
    return payload


def write_summary(output_dir: Path, rows: list[dict[str, object]]) -> Path:
    summary_path = output_dir / "connectivity_task_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        summary_path.write_text("", encoding="utf-8")
        return summary_path
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return summary_path


def write_relative_summary(output_dir: Path, rows: list[dict[str, object]]) -> Path:
    summary_path = output_dir / "connectivity_task_summary_with_relative.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        summary_path.write_text("", encoding="utf-8")
        return summary_path

    original_by_task: dict[object, float] = {}
    for row in rows:
        if row.get("control") != "original":
            continue
        task = row.get("task")
        value = row.get("target_value")
        if task is None or value in (None, ""):
            continue
        original_by_task[task] = float(value)

    relative_rows: list[dict[str, object]] = []
    for row in rows:
        relative_row = dict(row)
        task = row.get("task")
        value = row.get("target_value")
        original = original_by_task.get(task)
        if original not in (None, 0) and value not in (None, ""):
            value_float = float(value)
            relative_row["target_delta_from_original"] = value_float - original
            relative_row["target_relative_to_original"] = value_float / original
        relative_rows.append(relative_row)

    fields: list[str] = []
    for row in relative_rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(relative_rows)
    return summary_path


def main() -> None:
    args = parse_args()
    control_summary = args.control_summary.resolve()
    all_controls = read_control_matrices(control_summary, args.base_connections.resolve())
    control_metadata = read_control_metadata(control_summary)
    controls = select_controls(all_controls, args.controls)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    total = len(controls) * len(args.tasks)
    count = 0
    for control_name, matrix_path in controls.items():
        for task_name in args.tasks:
            count += 1
            task = TASKS[task_name]
            print(f"[{count}/{total}] {task.name} with {control_name}", flush=True)
            payload = run_task(
                engine=args.engine,
                python_exe=args.python,
                task=task,
                control_name=control_name,
                matrix_path=matrix_path,
                output_dir=output_dir,
                timeout_minutes=args.timeout_minutes,
                overwrite=args.overwrite,
                keep_workdirs=args.keep_workdirs,
                seed=args.seed,
                snr_noise_floor_auc=args.snr_noise_floor_auc,
            )
            payload = enrich_result_provenance(
                payload,
                task=task,
                control_name=control_name,
                matrix_path=matrix_path,
                seed=args.seed,
                control_metadata=control_metadata.get(control_name),
            )
            result_json = result_paths(output_dir, task.name, control_name)[0]
            result_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            rows.append(flatten_result(payload))
            write_summary(output_dir, rows)
            if payload.get("returncode") != 0:
                print(f"  FAILED returncode={payload.get('returncode')}", flush=True)
            else:
                print(f"  target={payload.get('target_metric')} value={payload.get('target_value')}", flush=True)

    summary_path = write_summary(output_dir, rows)
    relative_summary_path = write_relative_summary(output_dir, rows)
    print(f"Wrote summary to {summary_path}")
    print(f"Wrote relative summary to {relative_summary_path}")


if __name__ == "__main__":
    main()
