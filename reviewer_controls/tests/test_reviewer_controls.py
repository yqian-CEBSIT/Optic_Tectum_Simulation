from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS = REPO_ROOT / "tools"
sys.path.insert(0, str(TOOLS))

from generate_connectivity_controls import (  # noqa: E402
    infer_block_labels,
    source_group_summary,
    validate_fixed_readout,
)
from generate_figure3_ablation_recovery import ablate, validate_ablation  # noqa: E402
from generate_matched_ablation_controls import enumerate_matched_labels  # noqa: E402
from run_connectivity_task_controls import (  # noqa: E402
    TASKS,
    enrich_result_provenance,
    run_module_task,
)
from run_full44_morphotype_snn_screen import build_matrices  # noqa: E402
from snn_tasks import pathway_preference_index, snr_ratio  # noqa: E402
from statistical_reporting import exact_paired_wilcoxon, min_attainable_two_sided_p  # noqa: E402


class StatisticalReportingTests(unittest.TestCase):
    def test_minimum_attainable_p(self) -> None:
        self.assertEqual(min_attainable_two_sided_p(3), 0.25)
        self.assertEqual(min_attainable_two_sided_p(10), 0.001953125)

    def test_exact_wilcoxon_with_ties(self) -> None:
        result = exact_paired_wilcoxon([1, 1, 2], [0, 0, 0])
        self.assertEqual(result.method, "exact_sign_flip_enumeration_with_average_ranks")
        self.assertAlmostEqual(result.pvalue, 0.25)


class ConnectivityBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.labels = ["RGC_SO", "E_SO", "I_S12", "TPN_E", "TPN_O"]
        self.base = pd.DataFrame(
            np.arange(25).reshape(5, 5), index=self.labels, columns=self.labels
        )

    def test_tin_block_excludes_inputs_and_outputs(self) -> None:
        self.assertEqual(infer_block_labels(self.labels, None), ["E_SO", "I_S12"])

    def test_fixed_readout_validation(self) -> None:
        valid = self.base.copy()
        valid.loc["E_SO", "I_S12"] += 1
        validate_fixed_readout(self.base, valid, ["E_SO", "I_S12"])

        invalid = self.base.copy()
        invalid.loc["E_SO", "TPN_E"] += 1
        with self.assertRaises(ValueError):
            validate_fixed_readout(self.base, invalid, ["E_SO", "I_S12"])

    def test_source_groups_keep_excitatory_and_inhibitory_edges_separate(self) -> None:
        block = np.asarray([[0.0, 0.2], [0.3, 0.0]])
        result = source_group_summary(
            block, np.asarray(["excitatory", "inhibitory"]), False
        )
        self.assertEqual(result["excitatory_edge_count"], 1)
        self.assertEqual(result["inhibitory_edge_count"], 1)

    def test_cached_module_result_gets_input_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            result = output_dir / "results" / "fig2_looming_accuracy__original.json"
            result.parent.mkdir(parents=True)
            result.write_text(
                json.dumps({"returncode": 0, "target_value": 0.5, "summaries": {"accuracy": 0.5}}),
                encoding="utf-8",
            )
            payload = run_module_task(
                TASKS["fig2_looming_accuracy"],
                "original",
                REPO_ROOT / "Figure2" / "neuron_connections_whole.csv",
                output_dir,
                False,
                1,
                1.0,
            )
            self.assertEqual(len(str(payload["input_sha256"])), 64)
            self.assertEqual(len(str(payload["neuron_number_sha256"])), 64)

    def test_result_provenance_separates_fixed_and_generated_matrices(self) -> None:
        matrix = REPO_ROOT / "Figure2" / "neuron_connections_whole.csv"
        fixed = enrich_result_provenance(
            {}, task=TASKS["fig2_looming_accuracy"], control_name="original", matrix_path=matrix, seed=7
        )
        generated = enrich_result_provenance(
            {}, task=TASKS["fig2_looming_accuracy"], control_name="er_density", matrix_path=matrix, seed=7
        )
        self.assertIsNone(fixed["matrix_seed"])
        self.assertEqual(generated["matrix_seed"], 7)


class ModelConventionTests(unittest.TestCase):
    def test_snr_floor(self) -> None:
        self.assertEqual(snr_ratio(5.0, 0.0, noise_floor_auc=1.0), (5.0, 1.0, True))
        self.assertEqual(snr_ratio(5.0, 2.0, noise_floor_auc=1.0), (2.5, 2.0, False))

    def test_preference_sign(self) -> None:
        self.assertGreater(pathway_preference_index(4.0, 1.0), 0)
        self.assertLess(pathway_preference_index(1.0, 4.0), 0)


class AblationTests(unittest.TestCase):
    def test_ablation_preserves_nonablated_entries(self) -> None:
        labels = ["RGC_SO", "E_A", "E_B", "TPN_O"]
        original = pd.DataFrame(
            np.arange(16, dtype=float).reshape(4, 4), index=labels, columns=labels
        )
        generated = ablate(original, ["E_A"])
        validate_ablation(original, generated, ["E_A"])
        self.assertEqual(generated.loc["E_B", "TPN_O"], original.loc["E_B", "TPN_O"])

    def test_public_figure3_inputs_build_all_44_single_ablation_matrices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            labels, _, matrices = build_matrices(REPO_ROOT / "Figure3", Path(tmp), None)
        self.assertEqual(len(labels), 44)
        self.assertEqual(set(labels), set(matrices))
        self.assertNotIn("TPN_E", labels)
        self.assertNotIn("TPN_O", labels)


class MatchedAblationTests(unittest.TestCase):
    def test_dual_match_families_use_declared_metrics(self) -> None:
        metrics = {
            "population_count": {"A": 100, "B": 500},
            "out_degree": {"A": 10, "B": 10},
            "out_probability_strength": {"A": 1.0, "B": 4.0},
            "expected_abs_outgoing_synaptic_weight": {"A": 1000, "B": 1000},
        }
        targets = {metric: values["A"] for metric, values in metrics.items()}
        matches = enumerate_matched_labels(
            ["A", "B"], metrics, targets, 1, 1, 0.25, 0.25, 0.25, 0.25
        )
        self.assertEqual(
            [row["labels"] for row in matches["population_outconnectivity"]], [("A",)]
        )
        self.assertEqual(
            {row["labels"] for row in matches["outweight_outdegree"]},
            {("A",), ("B",)},
        )


if __name__ == "__main__":
    unittest.main()
