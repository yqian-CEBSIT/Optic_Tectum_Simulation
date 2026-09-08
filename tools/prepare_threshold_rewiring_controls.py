from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from generate_connectivity_controls import infer_block_labels, load_square_matrix, validate_fixed_readout


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create full-network 1/2/4 um threshold matrices and source-strength-preserving "
            "2 um TIN rewiring controls."
        )
    )
    parser.add_argument(
        "--base-connections",
        type=Path,
        default=ROOT / "Figure2" / "neuron_connections_whole.csv",
    )
    parser.add_argument("--threshold-1", type=Path, required=True)
    parser.add_argument("--threshold-4", type=Path, required=True)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.10])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_probability_matrix(matrix: pd.DataFrame, path: Path) -> None:
    values = matrix.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path} contains non-finite values.")
    if (values < 0).any() or (values > 1).any():
        raise ValueError(f"{path} contains probabilities outside [0, 1].")


def load_threshold_block(path: Path, tin_labels: list[str]) -> pd.DataFrame:
    block = load_square_matrix(path.resolve())
    validate_probability_matrix(block, path)
    if set(block.index) != set(tin_labels):
        missing = sorted(set(tin_labels) - set(block.index))
        extra = sorted(set(block.index) - set(tin_labels))
        raise ValueError(f"{path} TIN labels differ from the SNN matrix; missing={missing}, extra={extra}")
    return block.loc[tin_labels, tin_labels]


def insert_tin_block(base: pd.DataFrame, block: pd.DataFrame, tin_labels: list[str]) -> pd.DataFrame:
    output = base.copy()
    output.loc[tin_labels, tin_labels] = block.to_numpy(dtype=float)
    validate_fixed_readout(base, output, tin_labels)
    return output


def off_diagonal_edge_mask(block: np.ndarray) -> np.ndarray:
    mask = block > 0
    np.fill_diagonal(mask, False)
    return mask


def rewire_by_source(
    block: np.ndarray,
    *,
    fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, object]]:
    """Move selected edges to new targets while preserving every source row's weights."""
    if not 0 < fraction < 1:
        raise ValueError(f"Rewiring fraction must be in (0, 1), got {fraction}.")

    n = block.shape[0]
    edge_mask = off_diagonal_edge_mask(block)
    edges = [tuple(map(int, edge)) for edge in np.argwhere(edge_mask)]
    target_count = max(1, int(round(len(edges) * fraction)))
    original_zero_targets = {
        row: [col for col in range(n) if col != row and not edge_mask[row, col] and block[row, col] == 0]
        for row in range(n)
    }

    selected: list[tuple[int, int]] = []
    selected_per_row: dict[int, int] = defaultdict(int)
    for edge_index in rng.permutation(len(edges)):
        row, col = edges[int(edge_index)]
        if selected_per_row[row] >= len(original_zero_targets[row]):
            continue
        selected.append((row, col))
        selected_per_row[row] += 1
        if len(selected) == target_count:
            break
    if len(selected) != target_count:
        raise RuntimeError(f"Could only select {len(selected)} of {target_count} rewiring edges.")

    output = block.copy()
    selected_by_row: dict[int, list[int]] = defaultdict(list)
    for row, col in selected:
        selected_by_row[row].append(col)

    for row, old_targets in selected_by_row.items():
        values = output[row, old_targets].copy()
        output[row, old_targets] = 0.0
        new_targets = rng.choice(
            original_zero_targets[row], size=len(old_targets), replace=False
        ).astype(int)
        rng.shuffle(values)
        output[row, new_targets] = values

    output_mask = off_diagonal_edge_mask(output)
    original_edges = set(zip(*np.nonzero(edge_mask)))
    output_edges = set(zip(*np.nonzero(output_mask)))
    metrics = {
        "rewired_edges": len(selected),
        "edge_count_preserved": len(original_edges) == len(output_edges),
        "source_row_strength_preserved": bool(np.allclose(block.sum(axis=1), output.sum(axis=1))),
        "diagonal_preserved": bool(np.array_equal(np.diag(block), np.diag(output))),
        "edge_jaccard_vs_2um": len(original_edges & output_edges) / len(original_edges | output_edges),
    }
    if not all(metrics[key] for key in ("edge_count_preserved", "source_row_strength_preserved", "diagonal_preserved")):
        raise RuntimeError(f"Rewiring validation failed: {metrics}")
    return output, metrics


def fraction_token(fraction: float) -> str:
    percent = fraction * 100
    if not np.isclose(percent, round(percent)):
        raise ValueError(f"Fraction {fraction} does not map to an integer percentage label.")
    return f"{int(round(percent))}pct"


def summarize_block(matrix: pd.DataFrame, tin_labels: list[str]) -> dict[str, float | int]:
    block = matrix.loc[tin_labels, tin_labels].to_numpy(dtype=float)
    mask = block > 0
    nonzero = block[mask]
    return {
        "tin_block_size": len(tin_labels),
        "tin_edge_count": int(mask.sum()),
        "tin_density": float(mask.mean()),
        "tin_probability_sum": float(block.sum()),
        "tin_nonzero_probability_mean": float(nonzero.mean()) if nonzero.size else 0.0,
    }


def write_matrix(path: Path, matrix: pd.DataFrame) -> None:
    matrix.to_csv(path, float_format="%.10g")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    matrix_dir = output_dir / "matrices"
    source_dir = output_dir / "source_inputs"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    source_dir.mkdir(parents=True, exist_ok=True)

    source_paths = {
        "threshold_1um_tin": args.threshold_1.resolve(),
        "threshold_2um_full": args.base_connections.resolve(),
        "threshold_4um_tin": args.threshold_4.resolve(),
    }
    copied_sources: dict[str, Path] = {}
    for name, source in source_paths.items():
        suffix = "full" if name == "threshold_2um_full" else "tin"
        destination = source_dir / f"{name}__{suffix}.csv"
        if not destination.exists() or file_sha256(source) != file_sha256(destination):
            if destination.exists():
                destination.unlink()
            shutil.copyfile(source, destination)
            destination.chmod(0o644)
        copied_sources[name] = destination

    base = load_square_matrix(copied_sources["threshold_2um_full"])
    validate_probability_matrix(base, copied_sources["threshold_2um_full"])
    tin_labels = infer_block_labels(list(base.index), None)
    threshold_1 = load_threshold_block(copied_sources["threshold_1um_tin"], tin_labels)
    threshold_4 = load_threshold_block(copied_sources["threshold_4um_tin"], tin_labels)

    matrices: dict[str, pd.DataFrame] = {
        "threshold_1um": insert_tin_block(base, threshold_1, tin_labels),
        "threshold_4um": insert_tin_block(base, threshold_4, tin_labels),
    }
    rows: list[dict[str, object]] = [
        {
            "control": "original",
            "matrix_source": "empirical_threshold_2um_full_network",
            "threshold_um": 2,
            "fixed_external_edges_validated": True,
            **summarize_block(base, tin_labels),
        }
    ]

    for threshold in (1, 4):
        name = f"threshold_{threshold}um"
        path = matrix_dir / f"neuron_connections_whole__{name}.csv"
        write_matrix(path, matrices[name])
        rows.append(
            {
                "control": name,
                "matrix_source": f"empirical_threshold_{threshold}um_tin_block_plus_fixed_external_edges",
                "threshold_um": threshold,
                "fixed_external_edges_validated": True,
                "output_csv": str(path),
                **summarize_block(matrices[name], tin_labels),
            }
        )

    base_block = base.loc[tin_labels, tin_labels].to_numpy(dtype=float)
    for fraction in sorted(set(args.fractions)):
        token = fraction_token(fraction)
        name = f"rewire_{token}"
        child_seed = np.random.SeedSequence([args.seed, int(round(fraction * 1_000_000))])
        rewired_block, metrics = rewire_by_source(
            base_block, fraction=fraction, rng=np.random.default_rng(child_seed)
        )
        matrix = base.copy()
        matrix.loc[tin_labels, tin_labels] = rewired_block
        validate_fixed_readout(base, matrix, tin_labels)
        path = matrix_dir / f"neuron_connections_whole__2um_{name}__seed{args.seed}.csv"
        write_matrix(path, matrix)
        rows.append(
            {
                "control": name,
                "matrix_source": "seed_generated_2um_tin_target_rewiring",
                "threshold_um": 2,
                "matrix_seed": args.seed,
                "control_generation_seed": args.seed,
                "rewire_fraction": fraction,
                "rewiring_method": "source_row_probability_preserving_target_reassignment",
                "fixed_external_edges_validated": True,
                "output_csv": str(path),
                **metrics,
                **summarize_block(matrix, tin_labels),
            }
        )

    summary = pd.DataFrame(rows)
    summary_path = output_dir / f"threshold_rewiring_control_summary__seed{args.seed}.csv"
    summary.to_csv(summary_path, index=False)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "fractions": sorted(set(args.fractions)),
        "tin_labels": tin_labels,
        "fixed_edges": "all entries outside the 44x44 TIN-to-TIN block",
        "rewiring_method": (
            "Select off-diagonal nonzero 2 um TIN-to-TIN edges, move each probability to a "
            "previously absent target in the same source row, and preserve diagonal entries."
        ),
        "source_files": {
            name: {
                "original_path": str(source_paths[name]),
                "copied_path": str(copied_sources[name]),
                "sha256": file_sha256(copied_sources[name]),
            }
            for name in source_paths
        },
        "output_matrices": {
            row["control"]: {
                "path": row.get("output_csv", str(copied_sources["threshold_2um_full"])),
                "sha256": file_sha256(Path(row.get("output_csv", copied_sources["threshold_2um_full"]))),
            }
            for row in rows
        },
        "control_summary": str(summary_path),
    }
    manifest_path = output_dir / f"threshold_rewiring_manifest__seed{args.seed}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} conditions to {summary_path}")
    print(f"Wrote provenance manifest to {manifest_path}")


if __name__ == "__main__":
    main()
