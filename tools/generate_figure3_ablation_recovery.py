from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RGC_TYPES = ["RGC_SO", "RGC_S12", "RGC_S34", "RGC_S56", "RGC_SGC", "RGC_SAC"]
TPN_TYPES = ["TPN_E", "TPN_O"]

# These labels are read from the four filled magenta points at the right edge of
# the archived Figure 3E/L raster. Functional reruns are required before they
# can be treated as recovered rather than candidate identities.
RASTER_CANDIDATES = {
    "looming": ["E_S12_S34_S56_SGC", "E_S12_SGC", "E_SGC", "E_S34_S56"],
    "smd": ["E_S34_S56_SGC", "E_S12_SGC", "E_SGC", "E_S56"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate auditable Figure 3 specific/complement e-TIN ablation matrices."
    )
    parser.add_argument("--figure3-dir", type=Path, default=ROOT / "Figure3")
    parser.add_argument("--matrix-decimals", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ablate(matrix: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    result = matrix.copy()
    result.loc[labels, :] = 0.0
    result.loc[:, labels] = 0.0
    return result


def shortest_path(matrix: pd.DataFrame, source: str, target: str) -> list[str]:
    adjacency = {
        label: [column for column, value in matrix.loc[label].items() if float(value) > 0]
        for label in matrix.index
    }
    queue: deque[tuple[str, list[str]]] = deque([(source, [source])])
    visited = {source}
    while queue:
        node, path = queue.popleft()
        if node == target:
            return path
        for neighbor in adjacency.get(node, []):
            if neighbor in visited:
                continue
            visited.add(neighbor)
            queue.append((neighbor, [*path, neighbor]))
    return []


def source_sign(label: str) -> float:
    return -1.0 if label.startswith("I_") else 1.0


def structural_rows(
    matrix: pd.DataFrame,
    stimulus: str,
    labels: list[str],
    *,
    identity_source: str = "archived Figure 3 raster; four filled magenta points at right edge",
    identity_status: str = "raster_recovered_candidate_pending_functional_match",
) -> list[dict[str, object]]:
    tins = [label for label in matrix.index if label.startswith(("E_", "I_"))]
    recurrent = matrix.loc[tins, tins].to_numpy(dtype=float)
    recurrent_signed = recurrent * np.array([source_sign(label) for label in tins])[:, None]
    so_input = matrix.loc["RGC_SO", tins].to_numpy(dtype=float)
    walk_2 = so_input @ recurrent_signed
    walk_3 = walk_2 @ recurrent_signed
    rows: list[dict[str, object]] = []
    for rank, label in enumerate(labels, start=1):
        target_index = tins.index(label)
        incoming = matrix.loc[tins, label].sort_values(ascending=False)
        incoming = incoming[incoming > 0].head(5)
        direct_inputs = {f"from_{rgc}": float(matrix.loc[rgc, label]) for rgc in RGC_TYPES}
        dominant_rgc = max(direct_inputs, key=direct_inputs.get)
        dominant_rgc_label = (
            dominant_rgc.replace("from_", "") if direct_inputs[dominant_rgc] > 0 else "none"
        )
        rows.append(
            {
                "stimulus": stimulus,
                "candidate_rank_in_highlighted_set": rank,
                "label": label,
                "identity_source": identity_source,
                "identity_status": identity_status,
                **direct_inputs,
                "dominant_direct_rgc_input": dominant_rgc_label,
                "direct_to_TPN_E": float(matrix.loc[label, "TPN_E"]),
                "direct_to_TPN_O": float(matrix.loc[label, "TPN_O"]),
                "shortest_RGC_SO_path": " -> ".join(shortest_path(matrix, "RGC_SO", label)),
                "shortest_path_edges": max(0, len(shortest_path(matrix, "RGC_SO", label)) - 1),
                "signed_RGC_SO_walk_mass_2_edges": float(walk_2[target_index]),
                "signed_RGC_SO_walk_mass_3_edges": float(walk_3[target_index]),
                "top_recurrent_inputs": "; ".join(
                    f"{source}:{float(value):.9g}" for source, value in incoming.items()
                ),
            }
        )
    return rows


def validate_ablation(original: pd.DataFrame, generated: pd.DataFrame, labels: list[str]) -> None:
    if not np.allclose(generated.loc[labels, :].to_numpy(dtype=float), 0):
        raise ValueError("Ablated source rows are not all zero.")
    if not np.allclose(generated.loc[:, labels].to_numpy(dtype=float), 0):
        raise ValueError("Ablated target columns are not all zero.")
    keep = [label for label in original.index if label not in labels]
    if not np.allclose(
        generated.loc[keep, keep].to_numpy(dtype=float),
        original.loc[keep, keep].to_numpy(dtype=float),
    ):
        raise ValueError("Non-ablated matrix block changed unexpectedly.")


def main() -> None:
    args = parse_args()
    figure3_dir = args.figure3_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = figure3_dir / "neuron_connections_whole.csv"
    archived = pd.read_csv(matrix_path, index_col=0)
    original = archived.round(args.matrix_decimals) if args.matrix_decimals is not None else archived.copy()
    if list(original.index) != list(original.columns):
        raise SystemExit("Figure 3 connection matrix must have identical row/column labels.")
    e_tins = [label for label in original.index if label.startswith("E_")]
    if len(e_tins) != 20:
        raise SystemExit(f"Expected 20 e-TIN morphotypes, found {len(e_tins)}")

    effective_matrix_path = output_dir / "effective_original_matrix.csv"
    original.to_csv(effective_matrix_path)
    identity_rows: list[dict[str, object]] = []
    matrix_rows: list[dict[str, object]] = []
    structural: list[dict[str, object]] = []
    for stimulus, candidates in RASTER_CANDIDATES.items():
        missing = sorted(set(candidates) - set(e_tins))
        if missing:
            raise SystemExit(f"Candidate labels absent from matrix for {stimulus}: {missing}")
        complement = [label for label in e_tins if label not in candidates]
        if len(complement) != 16:
            raise SystemExit(f"Expected a 16-label e-TIN complement for {stimulus}")
        identity_rows.extend(
            {
                "stimulus": stimulus,
                "candidate_order_left_to_right_within_highlighted_four": rank,
                "label": label,
                "identity_source": "archived Figure 3E/L raster",
                "identity_status": "candidate_pending_functional_match",
            }
            for rank, label in enumerate(candidates, start=1)
        )
        structural.extend(structural_rows(original, stimulus, candidates))
        matrix_rows.append(
            {
                "stimulus": stimulus,
                "condition": "original",
                "ablated_n": 0,
                "ablated_labels": "",
                "matrix_csv": str(effective_matrix_path),
                "matrix_sha256": sha256(effective_matrix_path),
                "matrix_source_sha256": sha256(matrix_path),
                "nonablated_block_exact": True,
            }
        )
        for condition, labels in (("specific_top4", candidates), ("complement_16_e_tins", complement)):
            generated = ablate(original, labels)
            validate_ablation(original, generated, labels)
            destination = output_dir / f"{stimulus}__{condition}.csv"
            generated.to_csv(destination)
            matrix_rows.append(
                {
                    "stimulus": stimulus,
                    "condition": condition,
                    "ablated_n": len(labels),
                    "ablated_labels": ";".join(labels),
                    "matrix_csv": str(destination),
                    "matrix_sha256": sha256(destination),
                    "matrix_source_sha256": sha256(matrix_path),
                    "nonablated_block_exact": True,
                }
            )

    pd.DataFrame(identity_rows).to_csv(output_dir / "figure3_candidate_identity_audit.csv", index=False)
    pd.DataFrame(matrix_rows).to_csv(output_dir / "figure3_recovered_ablation_matrix_manifest.csv", index=False)
    pd.DataFrame(structural).to_csv(output_dir / "figure3_candidate_structural_paths.csv", index=False)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_matrix": str(matrix_path),
        "source_matrix_sha256": sha256(matrix_path),
        "effective_matrix": str(effective_matrix_path),
        "effective_matrix_sha256": sha256(effective_matrix_path),
        "matrix_decimals": args.matrix_decimals,
        "candidate_sets": RASTER_CANDIDATES,
        "ablation_rule": "zero every incoming and outgoing edge of each selected morphotype",
        "specific_definition": "four filled magenta labels at right edge of archived Figure 3E/L raster",
        "nonspecific_definition": "the other 16 e-TIN morphotypes",
        "status": "candidate reconstruction; promote only after direct functional output matches archived direction and scale",
    }
    (output_dir / "figure3_ablation_recovery_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Wrote four auditable Figure 3 candidate matrices to {output_dir}")


if __name__ == "__main__":
    main()
