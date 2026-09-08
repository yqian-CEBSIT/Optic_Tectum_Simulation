from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from audit_ablation_confounders import DEFAULT_ABLATION_FILES, load_counts, load_matrix


def identify_fully_removed_labels(base: pd.DataFrame, variant: pd.DataFrame, tolerance: float) -> list[str]:
    labels: list[str] = []
    for label in base.index:
        base_incident = float(base.loc[label, :].sum() + base.loc[:, label].sum())
        variant_incident = float(variant.loc[label, :].sum() + variant.loc[:, label].sum())
        if base_incident > tolerance and variant_incident <= tolerance:
            labels.append(str(label))
    return labels


def candidate_labels(base: pd.DataFrame, include_outputs: bool) -> list[str]:
    labels = []
    for label in base.index:
        if label.startswith("RGC_"):
            continue
        if not include_outputs and label in {"TPN_E", "TPN_O"}:
            continue
        labels.append(str(label))
    return labels


MATCH_FAMILIES = ("population_outconnectivity", "outweight_outdegree")


def relative_error(value: float, target: float) -> float:
    return abs(float(value) - float(target)) / max(abs(float(target)), 1e-12)


def enumerate_matched_labels(
    candidates: list[str],
    metrics: dict[str, dict[str, float]],
    targets: dict[str, float],
    min_label_count: int,
    max_label_count: int,
    population_relative_tolerance: float,
    out_degree_relative_tolerance: float,
    out_probability_relative_tolerance: float,
    out_weight_relative_tolerance: float,
) -> dict[str, list[dict[str, object]]]:
    matches: dict[str, list[dict[str, object]]] = {family: [] for family in MATCH_FAMILIES}
    max_label_count = min(max_label_count, len(candidates))
    for label_count in range(max(1, min_label_count), max_label_count + 1):
        for chosen in combinations(candidates, label_count):
            values = {
                metric: float(sum(metric_values.get(label, 0.0) for label in chosen))
                for metric, metric_values in metrics.items()
            }
            errors = {metric: relative_error(values[metric], targets[metric]) for metric in targets}
            row = {
                "labels": tuple(sorted(chosen)),
                **values,
                **{f"{metric}_relative_error": value for metric, value in errors.items()},
            }
            if (
                errors["population_count"] <= population_relative_tolerance
                and errors["out_degree"] <= out_degree_relative_tolerance
                and errors["out_probability_strength"] <= out_probability_relative_tolerance
            ):
                candidate = dict(row)
                candidate["match_score"] = (
                    errors["population_count"]
                    + errors["out_degree"]
                    + errors["out_probability_strength"]
                )
                matches["population_outconnectivity"].append(candidate)
            if (
                errors["out_degree"] <= out_degree_relative_tolerance
                and errors["expected_abs_outgoing_synaptic_weight"] <= out_weight_relative_tolerance
            ):
                candidate = dict(row)
                candidate["match_score"] = (
                    errors["out_degree"] + errors["expected_abs_outgoing_synaptic_weight"]
                )
                matches["outweight_outdegree"].append(candidate)
    return {
        family: sorted(rows, key=lambda row: (float(row["match_score"]), row["labels"]))
        for family, rows in matches.items()
    }


def zero_labels(matrix: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    out = matrix.copy()
    for label in labels:
        out.loc[label, :] = 0
        out.loc[:, label] = 0
    return out


def outgoing_metrics(base: pd.DataFrame, counts: dict[str, int]) -> dict[str, dict[str, float]]:
    labels = list(base.index)
    probability = base.to_numpy(dtype=float)
    neuron_counts = np.asarray([counts.get(label, 0) for label in labels], dtype=float)
    abs_gmax = np.asarray(
        [6.7 if label.startswith("I") or "I_" in label else 0.6 for label in labels],
        dtype=float,
    )
    expected_abs_weight = (
        probability
        * neuron_counts[:, None]
        * neuron_counts[None, :]
        * abs_gmax[:, None]
    )
    return {
        "population_count": {label: float(neuron_counts[index]) for index, label in enumerate(labels)},
        "out_degree": {label: float((probability[index] > 0).sum()) for index, label in enumerate(labels)},
        "out_probability_strength": {label: float(probability[index].sum()) for index, label in enumerate(labels)},
        "expected_abs_outgoing_synaptic_weight": {
            label: float(expected_abs_weight[index].sum()) for index, label in enumerate(labels)
        },
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    figure2 = root / "Figure2"
    parser = argparse.ArgumentParser(
        description="Generate neuron-count-matched random ablation matrices for reviewer controls."
    )
    parser.add_argument("--base", type=Path, default=figure2 / "neuron_connections_whole.csv")
    parser.add_argument("--counts", type=Path, default=figure2 / "neuron_number.csv")
    parser.add_argument(
        "--ablations",
        type=Path,
        nargs="*",
        default=[figure2 / name for name in DEFAULT_ABLATION_FILES if "_ab." not in name],
        help="Observed ablation matrices to match.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "reviewer_controls" / "matched_ablation_controls_unique_dual",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--replicates",
        type=int,
        default=80,
        help=(
            "Requested unique controls per observed ablation and match family. Eighty controls "
            "give a minimum plus-one directional P of 1/81, allowing four-test Holm resolution."
        ),
    )
    parser.add_argument("--min-label-count", type=int, default=1)
    parser.add_argument("--max-label-count", type=int, default=5)
    parser.add_argument("--population-relative-tolerance", type=float, default=0.25)
    parser.add_argument("--out-degree-relative-tolerance", type=float, default=0.25)
    parser.add_argument("--out-probability-relative-tolerance", type=float, default=0.25)
    parser.add_argument("--out-weight-relative-tolerance", type=float, default=0.25)
    parser.add_argument("--tolerance", type=float, default=1e-12)
    parser.add_argument("--include-outputs", action="store_true", help="Allow TPN_E/TPN_O as random ablation targets.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    base = load_matrix(args.base.resolve())
    counts = load_counts(args.counts.resolve())
    metrics = outgoing_metrics(base, counts)
    all_candidates = candidate_labels(base, include_outputs=args.include_outputs)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, object]] = []
    feasibility_rows: list[dict[str, object]] = []
    globally_selected_label_sets: set[tuple[str, ...]] = set()
    for ablation_path in args.ablations:
        variant = load_matrix(ablation_path.resolve(), template=base)
        observed_labels = identify_fully_removed_labels(base, variant, args.tolerance)
        target_n = len(observed_labels)
        targets = {
            metric: float(sum(values.get(label, 0.0) for label in observed_labels))
            for metric, values in metrics.items()
        }
        if target_n == 0:
            continue

        candidates = [label for label in all_candidates if label not in set(observed_labels)]
        matches_by_family = enumerate_matched_labels(
            candidates,
            metrics,
            targets,
            args.min_label_count,
            args.max_label_count,
            args.population_relative_tolerance,
            args.out_degree_relative_tolerance,
            args.out_probability_relative_tolerance,
            args.out_weight_relative_tolerance,
        )
        # Select the smaller feasible family first so global uniqueness does not
        # consume its scarce label sets through overlap with the larger family.
        for family in sorted(MATCH_FAMILIES, key=lambda name: len(matches_by_family[name])):
            matches = matches_by_family[family]
            available = [row for row in matches if tuple(row["labels"]) not in globally_selected_label_sets]
            selected_count = min(args.replicates, len(available))
            selected_indices = (
                rng.choice(len(available), size=selected_count, replace=False).tolist() if selected_count else []
            )
            selected = [available[int(index)] for index in selected_indices]
            globally_selected_label_sets.update(tuple(row["labels"]) for row in selected)
            feasibility_rows.append(
                {
                    "source_ablation": ablation_path.stem,
                    "match_family": family,
                    "matrix_generation_seed": args.seed,
                    "requested_unique_controls": args.replicates,
                    "eligible_unique_label_sets": len(matches),
                    "eligible_after_global_dedup": len(available),
                    "generated_unique_controls": selected_count,
                    "status": "ready" if selected_count == args.replicates else "insufficient_unique_matches",
                    "population_relative_tolerance": args.population_relative_tolerance,
                    "out_degree_relative_tolerance": args.out_degree_relative_tolerance,
                    "out_probability_relative_tolerance": args.out_probability_relative_tolerance,
                    "out_weight_relative_tolerance": args.out_weight_relative_tolerance,
                    "min_label_count": args.min_label_count,
                    "max_label_count": args.max_label_count,
                    "observed_labels": ";".join(observed_labels),
                    **{f"observed_{metric}": value for metric, value in targets.items()},
                }
            )
            for rep, match in enumerate(selected, start=1):
                labels = list(match["labels"])
                control = zero_labels(base, labels)
                output_path = args.output_dir / (
                    f"{ablation_path.stem}__{family}__matched_random_rep{rep:03d}_seed{args.seed}.csv"
                )
                control.to_csv(output_path, float_format="%.9g")
                summary_rows.append(
                    {
                        "source_ablation": ablation_path.stem,
                        "match_family": family,
                        "matrix_generation_seed": args.seed,
                        "replicate": rep,
                        "output_csv": str(output_path),
                        "observed_label_count": target_n,
                        "matched_label_count": len(labels),
                        **{f"observed_{metric}": value for metric, value in targets.items()},
                        **{f"matched_{metric}": match[metric] for metric in metrics},
                        **{
                            f"{metric}_relative_error": match[f"{metric}_relative_error"]
                            for metric in metrics
                        },
                        "match_score": match["match_score"],
                        "eligible_unique_label_sets": len(matches),
                        "matrix_sha256": file_sha256(output_path),
                        "observed_labels": ";".join(observed_labels),
                        "matched_labels": ";".join(labels),
                    }
                )

    summary = pd.DataFrame(summary_rows)
    summary_path = args.output_dir / f"matched_ablation_summary__seed{args.seed}.csv"
    summary.to_csv(summary_path, index=False)
    feasibility_path = args.output_dir / f"matched_ablation_feasibility__seed{args.seed}.csv"
    pd.DataFrame(feasibility_rows).to_csv(feasibility_path, index=False)
    metadata = {
        "matrix_generation_seed": args.seed,
        "requested_unique_controls_per_source_and_family": args.replicates,
        "candidate_label_count_range": [args.min_label_count, args.max_label_count],
        "excluded_candidate_classes": ["RGC", "TPN_E", "TPN_O"] if not args.include_outputs else ["RGC"],
        "global_label_set_and_matrix_uniqueness_enforced": True,
        "match_families": {
            "population_outconnectivity": [
                "population_count",
                "population_level_out_degree",
                "outgoing_probability_strength",
            ],
            "outweight_outdegree": [
                "population_level_out_degree",
                "expected_absolute_outgoing_synaptic_weight",
            ],
        },
        "expected_absolute_outgoing_synaptic_weight": (
            "sum_j connection_probability_ij * n_pre_i * n_post_j * abs(g_max_i); "
            "BrainPy FixedProb include_self=True"
        ),
        "absolute_gmax": {"excitatory_source": 0.6, "inhibitory_source": 6.7},
        "relative_tolerances": {
            "population_count": args.population_relative_tolerance,
            "out_degree": args.out_degree_relative_tolerance,
            "outgoing_probability_strength": args.out_probability_relative_tolerance,
            "expected_absolute_outgoing_synaptic_weight": args.out_weight_relative_tolerance,
        },
        "generated_unique_controls": len(summary_rows),
    }
    (args.output_dir / "matched_ablation_generation_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(summary_rows)} matched random ablation controls to {args.output_dir}")
    print(f"Wrote summary to {summary_path}")
    print(f"Wrote feasibility audit to {feasibility_path}")


if __name__ == "__main__":
    main()
