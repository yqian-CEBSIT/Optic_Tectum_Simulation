from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent


def latest_audit_dir() -> Path | None:
    marker = PROJECT_ROOT / "outputs" / "latest_full_repro_audit_dir.txt"
    if not marker.exists():
        return None
    text = marker.read_text(encoding="utf-8").strip()
    if not text:
        return None
    path = Path(text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path if path.exists() else None


def default_summary_paths() -> tuple[Path, Path]:
    candidate_dirs: list[Path] = []
    marker_dir = latest_audit_dir()
    if marker_dir is not None:
        candidate_dirs.append(marker_dir)
    outputs_dir = PROJECT_ROOT / "outputs"
    if outputs_dir.exists():
        candidate_dirs.extend(
            sorted(
                [path for path in outputs_dir.glob("full_repro_audit*") if path.is_dir()],
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
        )

    seen: set[Path] = set()
    for audit_dir in candidate_dirs:
        audit_dir = audit_dir.resolve()
        if audit_dir in seen:
            continue
        seen.add(audit_dir)
        module = audit_dir / "connectivity_task_runs_module" / "connectivity_task_summary_with_relative.csv"
        notebook = audit_dir / "connectivity_task_runs_notebook" / "connectivity_task_summary_with_relative.csv"
        if module.exists() and notebook.exists():
            return module, notebook

    base = ROOT / "reviewer_controls" / "connectivity_task_runs" / "connectivity_task_summary_with_relative.csv"
    return base, base


def parse_args() -> argparse.Namespace:
    module_default, notebook_default = default_summary_paths()
    parser = argparse.ArgumentParser(
        description=(
            "Compare module-engine and notebook-engine SNR outputs under the same "
            "predeclared baseline-floor convention."
        )
    )
    parser.add_argument("--module-summary", type=Path, default=module_default)
    parser.add_argument("--notebook-summary", type=Path, default=notebook_default)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reviewer_controls" / "snr_helper_alignment",
    )
    parser.add_argument("--abs-tolerance", type=float, default=1e-6)
    parser.add_argument("--relative-tolerance", type=float, default=0.05)
    parser.add_argument("--noise-floor-auc", type=float, default=1.0)
    return parser.parse_args()


def signal_and_baseline_columns(task: str, target_metric: str) -> tuple[str, str]:
    if target_metric == "tpn_e_snr" or (task == "fig3_looming_snr0" and not target_metric):
        return "tpn_e_signal", "tpn_e_baseline"
    if target_metric == "tpn_o_snr" or (task == "fig3_smd_snr0" and not target_metric):
        return "tpn_o_signal", "tpn_o_baseline"
    raise ValueError(f"Cannot infer signal/baseline columns for task={task!r}, target_metric={target_metric!r}")


def main() -> None:
    args = parse_args()
    if not args.module_summary.exists():
        raise SystemExit(f"Module summary not found: {args.module_summary}")
    if not args.notebook_summary.exists():
        raise SystemExit(f"Notebook summary not found: {args.notebook_summary}")

    module = pd.read_csv(args.module_summary)
    notebook = pd.read_csv(args.notebook_summary)
    module_snr = module[module["task"].astype(str).str.contains("snr", case=False, na=False)].copy()
    notebook_snr = notebook[notebook["task"].astype(str).str.contains("snr", case=False, na=False)].copy()
    joined = module_snr.merge(
        notebook_snr,
        on=["task", "control"],
        suffixes=("_module", "_notebook"),
        how="inner",
    )

    rows: list[dict[str, object]] = []
    for _, row in joined.iterrows():
        task = str(row["task"])
        control = str(row["control"])
        target_metric = str(row.get("target_metric_module") or row.get("target_metric_notebook") or "")
        signal_col, baseline_col = signal_and_baseline_columns(task, target_metric)
        signal = float(row.get(f"{signal_col}_module", np.nan))
        baseline = float(row.get(f"{baseline_col}_module", np.nan))
        module_value = float(row.get("target_value_module", np.nan))
        notebook_value = float(row.get("target_value_notebook", np.nan))
        abs_diff = abs(notebook_value - module_value)
        relative_diff = abs_diff / abs(notebook_value) if notebook_value else np.nan
        expected_denominator = max(baseline, args.noise_floor_auc)
        status = (
            "pass"
            if abs_diff <= args.abs_tolerance or (np.isfinite(relative_diff) and relative_diff <= args.relative_tolerance)
            else "review"
        )
        rows.append(
            {
                "task": task,
                "control": control,
                "target_metric": target_metric,
                "module_value": module_value,
                "notebook_value": notebook_value,
                "abs_diff": abs_diff,
                "relative_diff_vs_notebook": relative_diff,
                "module_signal": signal,
                "module_baseline": baseline,
                "predeclared_noise_floor_auc": args.noise_floor_auc,
                "expected_denominator": expected_denominator,
                "noise_floor_applied": baseline < args.noise_floor_auc,
                "status": status,
                "note": (
                    "No parameter is fitted to the notebook or plotted target. A review "
                    "status indicates remaining timing or implementation differences."
                ),
            }
        )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "snr_helper_alignment_summary.csv"
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Wrote {len(rows)} SNR alignment rows to {output_path}")


if __name__ == "__main__":
    main()
