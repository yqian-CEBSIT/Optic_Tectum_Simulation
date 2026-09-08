from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_ABLATION_FILES = [
    "neuron_connections_whole_ab.csv",
    "neuron_connections_whole_cri_L_test.csv",
    "neuron_connections_whole_noncri_L.csv",
    "neuron_connections_whole_cri_S_test.csv",
    "neuron_connections_whole_noncri_S.csv",
]


def load_matrix(path: Path, template: pd.DataFrame | None = None) -> pd.DataFrame:
    matrix = pd.read_csv(path, index_col=0).astype(float)
    if template is not None:
        matrix = matrix.reindex(index=template.index, columns=template.columns)
        if matrix.isna().any().any():
            raise ValueError(f"{path} does not contain the same labels as the base matrix.")
    return matrix


def load_counts(path: Path) -> dict[str, int]:
    counts = pd.read_csv(path)
    if not {"Type", "number"}.issubset(counts.columns):
        raise ValueError(f"{path} must contain Type and number columns.")
    return {str(row.Type): int(row.number) for row in counts.itertuples(index=False)}


def label_metrics(
    base: pd.DataFrame,
    variant: pd.DataFrame,
    counts: dict[str, int],
    variant_name: str,
    tolerance: float,
) -> pd.DataFrame:
    base_values = base.to_numpy(dtype=float)
    variant_values = variant.to_numpy(dtype=float)
    decrease = np.clip(base_values - variant_values, 0, None)
    increase = np.clip(variant_values - base_values, 0, None)
    removed_edges = (base_values > tolerance) & (variant_values <= tolerance)
    added_edges = (variant_values > tolerance) & (base_values <= tolerance)

    rows: list[dict[str, object]] = []
    labels = list(base.index)
    for idx, label in enumerate(labels):
        base_out = base_values[idx, :]
        base_in = base_values[:, idx]
        variant_out = variant_values[idx, :]
        variant_in = variant_values[:, idx]
        base_incident_strength = float(base_out.sum() + base_in.sum())
        variant_incident_strength = float(variant_out.sum() + variant_in.sum())
        rows.append(
            {
                "variant": variant_name,
                "label": label,
                "neuron_count": counts.get(label, 0),
                "base_out_degree": int((base_out > tolerance).sum()),
                "base_in_degree": int((base_in > tolerance).sum()),
                "base_out_strength": float(base_out.sum()),
                "base_in_strength": float(base_in.sum()),
                "removed_out_edges": int(removed_edges[idx, :].sum()),
                "removed_in_edges": int(removed_edges[:, idx].sum()),
                "added_out_edges": int(added_edges[idx, :].sum()),
                "added_in_edges": int(added_edges[:, idx].sum()),
                "removed_out_strength": float(decrease[idx, :].sum()),
                "removed_in_strength": float(decrease[:, idx].sum()),
                "added_out_strength": float(increase[idx, :].sum()),
                "added_in_strength": float(increase[:, idx].sum()),
                "base_incident_strength": base_incident_strength,
                "variant_incident_strength": variant_incident_strength,
                "fully_removed_label": bool(
                    base_incident_strength > tolerance and variant_incident_strength <= tolerance
                ),
            }
        )
    return pd.DataFrame(rows)


def variant_summary(label_table: pd.DataFrame, base: pd.DataFrame, variant: pd.DataFrame, tolerance: float) -> dict[str, object]:
    base_values = base.to_numpy(dtype=float)
    variant_values = variant.to_numpy(dtype=float)
    decrease = np.clip(base_values - variant_values, 0, None)
    increase = np.clip(variant_values - base_values, 0, None)
    changed = np.abs(base_values - variant_values) > tolerance
    removed_edges = (base_values > tolerance) & (variant_values <= tolerance)
    added_edges = (variant_values > tolerance) & (base_values <= tolerance)
    removed_labels = label_table.loc[label_table["fully_removed_label"], "label"].astype(str).tolist()
    removed_population = int(label_table.loc[label_table["fully_removed_label"], "neuron_count"].sum())
    return {
        "variant": str(label_table["variant"].iloc[0]),
        "changed_entries": int(changed.sum()),
        "removed_edges": int(removed_edges.sum()),
        "added_edges": int(added_edges.sum()),
        "removed_weight_sum": float(decrease.sum()),
        "added_weight_sum": float(increase.sum()),
        "fully_removed_label_count": len(removed_labels),
        "fully_removed_population_count": removed_population,
        "fully_removed_labels": ";".join(removed_labels),
    }


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    figure2 = root / "Figure2"
    parser = argparse.ArgumentParser(
        description="Quantify neuron-count and connectivity confounds in ablation matrices."
    )
    parser.add_argument("--base", type=Path, default=figure2 / "neuron_connections_whole.csv")
    parser.add_argument("--counts", type=Path, default=figure2 / "neuron_number.csv")
    parser.add_argument(
        "--ablations",
        type=Path,
        nargs="*",
        default=[figure2 / name for name in DEFAULT_ABLATION_FILES],
        help="Ablation matrices to compare against the base matrix.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "reviewer_controls" / "ablation_confound_audit",
    )
    parser.add_argument("--tolerance", type=float, default=1e-12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = load_matrix(args.base.resolve())
    counts = load_counts(args.counts.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_label_tables: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []
    for ablation_path in args.ablations:
        variant = load_matrix(ablation_path.resolve(), template=base)
        table = label_metrics(base, variant, counts, ablation_path.stem, args.tolerance)
        all_label_tables.append(table)
        summary_rows.append(variant_summary(table, base, variant, args.tolerance))

    label_metrics_df = pd.concat(all_label_tables, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)
    label_path = args.output_dir / "ablation_label_metrics.csv"
    summary_path = args.output_dir / "ablation_confound_summary.csv"
    label_metrics_df.to_csv(label_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    print(f"Wrote {summary_path}")
    print(f"Wrote {label_path}")


if __name__ == "__main__":
    main()
