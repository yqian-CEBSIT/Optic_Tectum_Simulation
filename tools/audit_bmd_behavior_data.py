from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

REQUIRED_COLUMNS = (
    "fish_id",
    "trial_id",
    "stimulus",
    "radius_deg",
    "condition",
    "baseline_window_s",
    "response_window_s",
    "baseline_speed",
    "response_distance",
    "escape_probability",
    "preference_index",
    "source_file",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and summarize real BMD behavior data for reviewer responses. "
            "If no data file is provided, write a template plus a status file instead "
            "of fabricating behavior evidence."
        )
    )
    parser.add_argument(
        "--behavior-data",
        type=Path,
        default=None,
        help="Optional real behavior CSV/XLSX file to audit.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reviewer_controls" / "bmd_behavior_audit",
    )
    return parser.parse_args()


def write_template(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    template = pd.DataFrame(
        [
            {
                "fish_id": "fish_001",
                "trial_id": "trial_001",
                "stimulus": "BMD",
                "radius_deg": 10,
                "condition": "baseline_or_experimental_condition",
                "baseline_window_s": "0-15",
                "response_window_s": "15-30",
                "baseline_speed": np.nan,
                "response_distance": np.nan,
                "escape_probability": np.nan,
                "preference_index": np.nan,
                "source_file": "replace_with_raw_tracking_or_behavior_file",
            }
        ],
        columns=REQUIRED_COLUMNS,
    )
    path = output_dir / "bmd_behavior_template.csv"
    template.to_csv(path, index=False)
    return path


def read_behavior_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def audit_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    present = set(df.columns)
    missing = [column for column in REQUIRED_COLUMNS if column not in present]
    extras = [column for column in df.columns if column not in REQUIRED_COLUMNS]
    return missing, extras


def summarize_behavior(df: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = ["baseline_speed", "response_distance", "escape_probability", "preference_index"]
    for column in numeric_columns + ["radius_deg"]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    group_columns = [column for column in ["stimulus", "radius_deg", "condition"] if column in df.columns]
    if not group_columns:
        return pd.DataFrame()

    summary = (
        df.groupby(group_columns, dropna=False)
        .agg(
            n_trials=("trial_id", "count"),
            n_fish=("fish_id", "nunique"),
            baseline_speed_mean=("baseline_speed", "mean"),
            baseline_speed_sem=("baseline_speed", lambda x: x.sem()),
            response_distance_mean=("response_distance", "mean"),
            response_distance_sem=("response_distance", lambda x: x.sem()),
            escape_probability_mean=("escape_probability", "mean"),
            escape_probability_sem=("escape_probability", lambda x: x.sem()),
            preference_index_mean=("preference_index", "mean"),
            preference_index_sem=("preference_index", lambda x: x.sem()),
        )
        .reset_index()
    )
    return summary


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    template_path = write_template(output_dir)

    status_rows: list[dict[str, object]] = [
        {
            "check": "template",
            "status": "ready",
            "detail": f"Template written to {template_path}",
        }
    ]

    if args.behavior_data is None:
        status_rows.append(
            {
                "check": "real_behavior_data",
                "status": "missing_real_behavior_data",
                "detail": (
                    "No behavior-data file was provided. Do not use BMD simulation or reconstructed "
                    "source-data tables as behavioral evidence in the rebuttal."
                ),
            }
        )
        pd.DataFrame(status_rows).to_csv(output_dir / "bmd_behavior_audit_summary.csv", index=False)
        print(f"Wrote BMD behavior template and missing-data status to {output_dir}")
        return

    behavior_path = args.behavior_data.resolve()
    if not behavior_path.exists():
        raise SystemExit(f"Behavior-data file not found: {behavior_path}")

    df = read_behavior_table(behavior_path)
    missing, extras = audit_columns(df)
    status_rows.append(
        {
            "check": "required_columns",
            "status": "pass" if not missing else "review",
            "detail": "missing=" + ";".join(missing) if missing else "all required columns present",
        }
    )
    if extras:
        status_rows.append(
            {
                "check": "extra_columns",
                "status": "note",
                "detail": ";".join(extras),
            }
        )

    df.to_csv(output_dir / "bmd_behavior_normalized_input.csv", index=False)
    if not missing:
        group_summary = summarize_behavior(df)
        group_summary.to_csv(output_dir / "bmd_behavior_group_summary.csv", index=False)
        status_rows.append(
            {
                "check": "group_summary",
                "status": "ready",
                "detail": f"{len(group_summary)} grouped BMD behavior rows written",
            }
        )
    else:
        status_rows.append(
            {
                "check": "group_summary",
                "status": "blocked",
                "detail": "Cannot summarize until required behavior columns are present.",
            }
        )

    pd.DataFrame(status_rows).to_csv(output_dir / "bmd_behavior_audit_summary.csv", index=False)
    print(f"Wrote BMD behavior audit outputs to {output_dir}")


if __name__ == "__main__":
    main()
