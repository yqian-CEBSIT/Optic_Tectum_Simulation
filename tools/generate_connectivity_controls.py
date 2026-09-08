from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_square_matrix(path: Path) -> pd.DataFrame:
    matrix = pd.read_csv(path, index_col=0)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{path} is not square: {matrix.shape}")
    if list(matrix.index) != list(matrix.columns):
        raise ValueError(f"{path} row and column labels do not match.")
    return matrix.astype(float)


def infer_block_labels(labels: list[str], start_label: str | None) -> list[str]:
    """Return TIN labels only; TPN output/readout nodes are never randomized."""
    if start_label is not None:
        if start_label not in labels:
            raise ValueError(f"Block start label {start_label!r} is not present.")
        labels = labels[labels.index(start_label) :]

    tin_labels = [
        label for label in labels if not label.startswith("RGC_") and label not in {"TPN_E", "TPN_O"}
    ]
    if not tin_labels:
        raise ValueError("Could not infer a TIN recurrent block.")
    return tin_labels


def edge_mask(block: np.ndarray, allow_self: bool) -> np.ndarray:
    mask = block > 0
    if not allow_self:
        np.fill_diagonal(mask, False)
    return mask


def source_groups_for_labels(labels: list[str]) -> np.ndarray:
    return np.asarray(["inhibitory" if label.startswith("I") else "excitatory" for label in labels])


def load_neuron_counts(path: Path) -> dict[str, float]:
    frame = pd.read_csv(path)
    if not {"Type", "number"}.issubset(frame.columns):
        raise ValueError(f"{path} must contain Type and number columns.")
    return dict(zip(frame["Type"].astype(str), frame["number"].astype(float)))


def effective_recurrent_radius(
    block: np.ndarray,
    labels: list[str],
    neuron_counts: dict[str, float],
) -> float:
    """Spectral radius of the signed population-level expected recurrent gain.

    For source population i and target population j the linearized expected
    gain is n_i * p_ij * g_i.  This is a matching diagnostic, not a claim that
    the nonlinear spiking network itself is a linear system.
    """
    counts = np.asarray([neuron_counts[label] for label in labels], dtype=float)
    source_weights = np.asarray(
        [-6.7 if label.startswith("I") else 0.6 for label in labels], dtype=float
    )
    operator = (block * (counts * source_weights)[:, None]).T
    eigenvalues = np.linalg.eigvals(operator)
    return float(np.max(np.abs(eigenvalues))) if eigenvalues.size else 0.0


def dynamics_match_block(
    original_block: np.ndarray,
    control_block: np.ndarray,
    labels: list[str],
    neuron_counts: dict[str, float],
) -> tuple[np.ndarray, float, float, float]:
    """Uniformly scale a control block to the biological effective radius."""
    target = effective_recurrent_radius(original_block, labels, neuron_counts)
    current = effective_recurrent_radius(control_block, labels, neuron_counts)
    if target <= 0 or current <= 0:
        raise ValueError("Cannot dynamics-match a recurrent block with zero spectral radius.")
    scale = target / current
    matched = control_block * scale
    if matched.max(initial=0.0) > 1.0 + 1e-12:
        raise ValueError(
            f"Dynamics matching would create probability > 1 (scale={scale:.6g}, max={matched.max():.6g})."
        )
    achieved = effective_recurrent_radius(matched, labels, neuron_counts)
    return matched, float(scale), float(target), float(achieved)


def row_group_mask(shape: tuple[int, int], source_groups: np.ndarray, group: str) -> np.ndarray:
    return np.broadcast_to((source_groups == group)[:, None], shape)


def shuffled_weights(
    block: np.ndarray,
    rng: np.random.Generator,
    allow_self: bool,
    source_groups: np.ndarray,
) -> np.ndarray:
    out = block.copy()
    mask = edge_mask(block, allow_self)
    for group in np.unique(source_groups):
        group_mask = mask & row_group_mask(block.shape, source_groups, str(group))
        values = out[group_mask].copy()
        rng.shuffle(values)
        out[group_mask] = values
    return out


def assign_values(out: np.ndarray, values: np.ndarray, positions: list[tuple[int, int]]) -> None:
    if len(values) != len(positions):
        raise ValueError(f"Cannot assign {len(values)} values to {len(positions)} positions.")
    for index, value in enumerate(values):
        row, col = positions[index]
        out[row, col] = value


def degree_preserving_shuffle(
    block: np.ndarray,
    rng: np.random.Generator,
    allow_self: bool,
    swap_factor: int,
    source_groups: np.ndarray,
) -> tuple[np.ndarray, int]:
    mask = edge_mask(block, allow_self)
    edges = [tuple(edge) for edge in np.argwhere(mask)]
    edge_set = set(edges)
    if len(edges) < 2:
        return block.copy(), 0

    target_swaps = max(1, len(edges) * swap_factor)
    attempts = target_swaps * 20
    swaps_done = 0

    for _ in range(attempts):
        first, second = rng.choice(len(edges), size=2, replace=False)
        a, b = edges[first]
        c, d = edges[second]
        if a == c or b == d:
            continue
        proposed_1 = (a, d)
        proposed_2 = (c, b)
        if not allow_self and (a == d or c == b):
            continue
        if proposed_1 in edge_set or proposed_2 in edge_set:
            continue

        edge_set.remove((a, b))
        edge_set.remove((c, d))
        edge_set.add(proposed_1)
        edge_set.add(proposed_2)
        edges[first] = proposed_1
        edges[second] = proposed_2
        swaps_done += 1
        if swaps_done >= target_swaps:
            break

    out = block.copy()
    out[mask] = 0
    shuffled_edges = sorted(edge_set)
    for group in np.unique(source_groups):
        group_rows = set(np.flatnonzero(source_groups == group).tolist())
        group_mask = mask & row_group_mask(block.shape, source_groups, str(group))
        values = block[group_mask].copy()
        rng.shuffle(values)
        positions = [(row, col) for row, col in shuffled_edges if row in group_rows]
        assign_values(out, values, positions)
    return out, swaps_done


def er_density_control(
    block: np.ndarray,
    rng: np.random.Generator,
    allow_self: bool,
    source_groups: np.ndarray,
) -> np.ndarray:
    mask = edge_mask(block, allow_self)
    out = block.copy()
    out[mask] = 0
    for group in np.unique(source_groups):
        group_rows = np.flatnonzero(source_groups == group).tolist()
        group_mask = mask & row_group_mask(block.shape, source_groups, str(group))
        values = block[group_mask].copy()
        rng.shuffle(values)
        candidates = [(row, col) for row in group_rows for col in range(block.shape[1])]
        if not allow_self:
            candidates = [(row, col) for row, col in candidates if row != col]
        if len(values) > len(candidates):
            raise ValueError(f"More {group} edges than available candidate positions.")
        chosen_indices = rng.choice(len(candidates), size=len(values), replace=False)
        positions = [candidates[int(idx)] for idx in chosen_indices]
        assign_values(out, values, positions)
    return out


def gini(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return 0.0
    values = np.abs(values)
    total = values.sum()
    if total == 0:
        return 0.0
    sorted_values = np.sort(values)
    index = np.arange(1, values.size + 1)
    return float((2 * np.sum(index * sorted_values) / (values.size * total)) - ((values.size + 1) / values.size))


def weighted_choice(rng: np.random.Generator, candidates: list[int], weights: np.ndarray) -> int:
    if not candidates:
        raise ValueError("Cannot choose from an empty candidate list.")
    candidate_weights = np.asarray([weights[idx] for idx in candidates], dtype=float)
    if not np.isfinite(candidate_weights).all() or candidate_weights.sum() <= 0:
        candidate_weights = np.ones(len(candidates), dtype=float)
    probabilities = candidate_weights / candidate_weights.sum()
    return int(rng.choice(candidates, p=probabilities))


def ba_scale_free_control(
    block: np.ndarray,
    rng: np.random.Generator,
    allow_self: bool,
    initial_nodes: int,
    edges_per_new_node: int | None,
    source_groups: np.ndarray,
) -> np.ndarray:
    """Generate a directed Barabasi-Albert-like recurrent block.

    The control preserves the recurrent edge count and reuses the original
    non-zero weights, but places them on a preferential-attachment topology.
    """
    mask = edge_mask(block, allow_self)
    values = block[mask].copy()
    edge_count = int(values.size)
    n_nodes = int(block.shape[0])
    out = np.zeros_like(block, dtype=float) if allow_self else np.diag(np.diag(block)).astype(float)
    if edge_count == 0 or n_nodes == 0:
        return out

    max_edges = n_nodes * n_nodes if allow_self else n_nodes * (n_nodes - 1)
    if edge_count > max_edges:
        raise ValueError("Requested more BA-control edges than possible candidate positions.")

    groups = [str(group) for group in np.unique(source_groups)]
    group_quotas = {
        group: int((mask & row_group_mask(block.shape, source_groups, group)).sum()) for group in groups
    }
    group_edges = {group: 0 for group in groups}
    m0 = min(max(2, initial_nodes), n_nodes)
    m = edges_per_new_node
    if m is None:
        m = max(1, int(round(edge_count / max(n_nodes, 1))))

    edges: set[tuple[int, int]] = set()
    in_degree = np.ones(n_nodes, dtype=float)
    out_degree = np.ones(n_nodes, dtype=float)

    def add_edge(src: int, dst: int) -> bool:
        if not allow_self and src == dst:
            return False
        edge = (int(src), int(dst))
        if edge in edges:
            return False
        group = str(source_groups[src])
        if group_edges[group] >= group_quotas[group]:
            return False
        if len(edges) >= edge_count:
            return False
        edges.add(edge)
        group_edges[group] += 1
        out_degree[src] += 1
        in_degree[dst] += 1
        return True

    # Seed a small directed core. Older nodes then have an initial advantage,
    # matching the preferential-attachment intent without adding dependencies.
    seed_nodes = list(range(m0))
    for src in seed_nodes:
        for dst in seed_nodes:
            add_edge(src, dst)
            if len(edges) >= edge_count:
                break
        if len(edges) >= edge_count:
            break

    all_nodes = list(range(n_nodes))
    nodes_by_group = {group: np.flatnonzero(source_groups == group).tolist() for group in groups}
    attempts = 0
    max_attempts = max_edges * 200
    while len(edges) < edge_count and attempts < max_attempts:
        attempts += 1
        remaining = np.asarray([group_quotas[group] - group_edges[group] for group in groups], dtype=float)
        if remaining.sum() <= 0:
            break
        group = str(rng.choice(groups, p=remaining / remaining.sum()))
        src = weighted_choice(rng, nodes_by_group[group], out_degree + in_degree)
        dst = weighted_choice(rng, all_nodes, in_degree + out_degree)
        add_edge(src, dst)

    if len(edges) < edge_count:
        for group in groups:
            remaining = [
                (src, dst)
                for src in nodes_by_group[group]
                for dst in all_nodes
                if (allow_self or src != dst) and (src, dst) not in edges
            ]
            rng.shuffle(remaining)
            needed = group_quotas[group] - group_edges[group]
            for src, dst in remaining[:needed]:
                add_edge(src, dst)

    if len(edges) != edge_count:
        raise RuntimeError(f"BA control generated {len(edges)} edges, expected {edge_count}.")

    positions = sorted(edges)
    for group in groups:
        group_mask = mask & row_group_mask(block.shape, source_groups, group)
        group_values = block[group_mask].copy()
        rng.shuffle(group_values)
        group_rows = set(nodes_by_group[group])
        group_positions = [(row, col) for row, col in positions if row in group_rows]
        assign_values(out, group_values, group_positions)
    return out


def insert_block(matrix: pd.DataFrame, block_labels: list[str], values: np.ndarray) -> pd.DataFrame:
    out = matrix.copy()
    out.loc[block_labels, block_labels] = values
    return out


def validate_fixed_readout(original: pd.DataFrame, control: pd.DataFrame, block_labels: list[str]) -> None:
    changed = ~np.isclose(original.to_numpy(dtype=float), control.to_numpy(dtype=float), rtol=0, atol=0)
    positions = {label: index for index, label in enumerate(original.index)}
    block_positions = {positions[label] for label in block_labels}
    for row, col in np.argwhere(changed):
        if row not in block_positions or col not in block_positions:
            raise ValueError(
                f"Control changed fixed edge {original.index[row]} -> {original.columns[col]}; "
                "only TIN-to-TIN entries may change."
            )

    for output in ("TPN_E", "TPN_O"):
        if output not in original.index:
            continue
        if not original.loc[output, :].equals(control.loc[output, :]):
            raise ValueError(f"Control changed the fixed {output} output row.")
        if not original.loc[:, output].equals(control.loc[:, output]):
            raise ValueError(f"Control changed the fixed {output} readout column.")


def source_group_summary(block: np.ndarray, source_groups: np.ndarray, allow_self: bool) -> dict[str, float]:
    mask = edge_mask(block, allow_self)
    metrics: dict[str, float] = {}
    for group in np.unique(source_groups):
        group_mask = mask & row_group_mask(block.shape, source_groups, str(group))
        metrics[f"{group}_edge_count"] = int(group_mask.sum())
        metrics[f"{group}_total_weight"] = float(block[group_mask].sum())
    return metrics


def validate_source_group_composition(
    original_block: np.ndarray,
    control_block: np.ndarray,
    source_groups: np.ndarray,
    allow_self: bool,
) -> None:
    if not np.allclose(np.diag(original_block), np.diag(control_block), rtol=0, atol=0):
        raise ValueError("Control changed within-morphotype diagonal probabilities.")
    original = source_group_summary(original_block, source_groups, allow_self)
    control = source_group_summary(control_block, source_groups, allow_self)
    for key, value in original.items():
        if not np.isclose(value, control[key], rtol=0, atol=1e-12):
            raise ValueError(f"Control changed source-group composition for {key}: {value} -> {control[key]}")


def summarize_matrix(
    name: str,
    matrix: pd.DataFrame,
    block_labels: list[str],
    allow_self: bool,
    neuron_counts: dict[str, float] | None = None,
) -> dict[str, object]:
    block = matrix.loc[block_labels, block_labels].to_numpy(dtype=float)
    source_groups = source_groups_for_labels(block_labels)
    mask = edge_mask(block, allow_self)
    possible_edges = mask.size - (0 if allow_self else len(block_labels))
    row_strength = block.sum(axis=1)
    col_strength = block.sum(axis=0)
    row_degree = mask.sum(axis=1)
    col_degree = mask.sum(axis=0)
    summary = {
        "control": name,
        "randomized_block": "TIN_to_TIN_only",
        "block_size": len(block_labels),
        "edge_count": int(mask.sum()),
        "density": float(mask.sum() / possible_edges) if possible_edges else 0.0,
        "total_weight": float(block[mask].sum()),
        "mean_weight": float(block[mask].mean()) if mask.any() else 0.0,
        "row_strength_sd": float(row_strength.std()),
        "col_strength_sd": float(col_strength.std()),
        "row_strength_gini": gini(row_strength),
        "col_strength_gini": gini(col_strength),
        "max_out_degree": int(row_degree.max()) if row_degree.size else 0,
        "max_in_degree": int(col_degree.max()) if col_degree.size else 0,
    }
    summary.update(source_group_summary(block, source_groups, allow_self))
    if neuron_counts is not None:
        summary["effective_recurrent_radius"] = effective_recurrent_radius(
            block, block_labels, neuron_counts
        )
    return summary


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Generate population-level connectivity controls for reviewer analyses."
    )
    parser.add_argument(
        "--connections",
        type=Path,
        default=root / "Figure2" / "neuron_connections_whole.csv",
        help="Input square connection-probability matrix.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "reviewer_controls" / "connectivity_controls",
        help="Directory for generated control matrices.",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--counts",
        type=Path,
        default=root / "Figure2" / "neuron_number.csv",
        help="Neuron counts used for the population-level recurrent-gain audit.",
    )
    parser.add_argument(
        "--include-dynamics-matched",
        action="store_true",
        help="Also emit uniformly scaled controls matched to the biological effective recurrent radius.",
    )
    parser.add_argument(
        "--block-start-label",
        default=None,
        help="First label of the recurrent block. Defaults to the first non-RGC label.",
    )
    parser.add_argument(
        "--swap-factor",
        type=int,
        default=20,
        help="Target double-edge swaps per original edge for degree-preserving controls.",
    )
    parser.add_argument("--allow-self", action="store_true", help="Allow diagonal/self edges in controls.")
    parser.add_argument(
        "--ba-initial-nodes",
        type=int,
        default=4,
        help="Initial recurrent core size for the directed BA scale-free control.",
    )
    parser.add_argument(
        "--ba-edges-per-new-node",
        type=int,
        default=None,
        help="Optional number of preferential-attachment edges added for each new BA node.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    matrix = load_square_matrix(args.connections.resolve())
    block_labels = infer_block_labels(list(matrix.index), args.block_start_label)
    block = matrix.loc[block_labels, block_labels].to_numpy(dtype=float)
    source_groups = source_groups_for_labels(block_labels)
    neuron_counts = load_neuron_counts(args.counts.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    control_names = ("weight_shuffle", "degree_preserving_shuffle", "er_density", "ba_scale_free")
    child_seeds = np.random.SeedSequence(args.seed).spawn(len(control_names))
    rngs = {name: np.random.default_rng(seed) for name, seed in zip(control_names, child_seeds)}

    controls: dict[str, pd.DataFrame] = {}
    controls["weight_shuffle"] = insert_block(
        matrix,
        block_labels,
        shuffled_weights(block, rngs["weight_shuffle"], args.allow_self, source_groups),
    )
    degree_block, swaps_done = degree_preserving_shuffle(
        block, rngs["degree_preserving_shuffle"], args.allow_self, args.swap_factor, source_groups
    )
    controls["degree_preserving_shuffle"] = insert_block(matrix, block_labels, degree_block)
    controls["er_density"] = insert_block(
        matrix,
        block_labels,
        er_density_control(block, rngs["er_density"], args.allow_self, source_groups),
    )
    ba_edge_count = int(edge_mask(block, args.allow_self).sum())
    ba_edges_per_new_node = args.ba_edges_per_new_node or max(1, int(round(ba_edge_count / max(len(block_labels), 1))))
    controls["ba_scale_free"] = insert_block(
        matrix,
        block_labels,
        ba_scale_free_control(
            block,
            rngs["ba_scale_free"],
            args.allow_self,
            args.ba_initial_nodes,
            ba_edges_per_new_node,
            source_groups,
        ),
    )

    dynamics_metadata: dict[str, dict[str, float]] = {}
    if args.include_dynamics_matched:
        for name, control in list(controls.items()):
            control_block = control.loc[block_labels, block_labels].to_numpy(dtype=float)
            matched_block, scale, target_radius, achieved_radius = dynamics_match_block(
                block, control_block, block_labels, neuron_counts
            )
            matched_name = f"{name}_dynamics_matched"
            controls[matched_name] = insert_block(matrix, block_labels, matched_block)
            dynamics_metadata[matched_name] = {
                "probability_scale": scale,
                "target_effective_recurrent_radius": target_radius,
                "achieved_effective_recurrent_radius": achieved_radius,
            }

    summary_rows = [
        summarize_matrix("original", matrix, block_labels, args.allow_self, neuron_counts)
    ]
    stem = args.connections.stem
    for name, control in controls.items():
        validate_fixed_readout(matrix, control, block_labels)
        if name not in dynamics_metadata:
            validate_source_group_composition(
                block,
                control.loc[block_labels, block_labels].to_numpy(dtype=float),
                source_groups,
                args.allow_self,
            )
        output_path = args.output_dir / f"{stem}__{name}__seed{args.seed}.csv"
        control.to_csv(output_path, float_format="%.9g")
        row = summarize_matrix(name, control, block_labels, args.allow_self, neuron_counts)
        row["matrix_seed"] = args.seed
        row["fixed_readout_validated"] = True
        row["source_group_composition_validated"] = name not in dynamics_metadata
        row["dynamics_matched"] = name in dynamics_metadata
        row.update(dynamics_metadata.get(name, {}))
        row["output_csv"] = str(output_path)
        if name.startswith("degree_preserving_shuffle"):
            row["double_edge_swaps"] = swaps_done
        if name.startswith("ba_scale_free"):
            row["ba_initial_nodes"] = args.ba_initial_nodes
            row["ba_edges_per_new_node"] = ba_edges_per_new_node
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary_path = args.output_dir / f"{stem}__control_summary__seed{args.seed}.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Wrote {len(controls)} control matrices to {args.output_dir}")
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
