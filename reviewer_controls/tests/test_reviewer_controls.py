from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS = REPO_ROOT / "tools"
sys.path.insert(0, str(TOOLS))

from generate_connectivity_controls import (  # noqa: E402
    dynamics_match_block,
    effective_recurrent_radius,
    infer_block_labels,
    source_group_summary,
    validate_fixed_readout,
)
from generate_figure3_ablation_recovery import ablate, validate_ablation  # noqa: E402
from generate_matched_ablation_controls import enumerate_matched_labels  # noqa: E402
from five_ht_conventions import scaled_threshold_for_population  # noqa: E402
from run_connectivity_task_controls import (  # noqa: E402
    TASKS,
    enrich_result_provenance,
    file_sha256,
    run_task,
    run_module_task,
)
from run_connectivity_task_replicates import (  # noqa: E402
    prepopulate_original_snr_results_from_table,
)
from run_full44_morphotype_snn_screen import build_matrices  # noqa: E402
from run_matched_ablation_task_replicates import summarize_losses  # noqa: E402
from run_parameter_sensitivity_replicates import (  # noqa: E402
    build_scenarios,
    sensitivity_statistics,
)
from run_threshold_rewiring_task_replicates import paired_statistics  # noqa: E402
from snn_tasks import pathway_preference_index, snr_ratio  # noqa: E402
from statistical_reporting import (  # noqa: E402
    benjamini_hochberg_adjust,
    exact_paired_wilcoxon,
    min_attainable_two_sided_p,
)


class StatisticalReportingTests(unittest.TestCase):
    def test_benjamini_hochberg_is_monotone_in_sorted_order(self) -> None:
        adjusted = benjamini_hochberg_adjust([0.04, 0.001, 0.03, float("nan")])
        self.assertAlmostEqual(adjusted[1], 0.003)
        self.assertAlmostEqual(adjusted[2], 0.04)
        self.assertAlmostEqual(adjusted[0], 0.04)
        self.assertTrue(np.isnan(adjusted[3]))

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

    def test_dynamics_matching_equalizes_effective_recurrent_radius(self) -> None:
        labels = ["E_SO", "I_S12"]
        counts = {"E_SO": 10.0, "I_S12": 20.0}
        original = np.asarray([[0.0, 0.1], [0.05, 0.0]])
        control = np.asarray([[0.0, 0.2], [0.1, 0.0]])
        matched, scale, target, achieved = dynamics_match_block(
            original, control, labels, counts
        )
        self.assertLess(scale, 1.0)
        self.assertAlmostEqual(target, achieved)
        self.assertAlmostEqual(
            effective_recurrent_radius(matched, labels, counts), target
        )

    def test_cached_module_result_gets_input_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            result = output_dir / "results" / "fig2_looming_accuracy__original.json"
            result.parent.mkdir(parents=True)
            task = TASKS["fig2_looming_accuracy"]
            matrix = REPO_ROOT / "Figure2" / "neuron_connections_whole.csv"
            input_excel = task.source_dir / task.required_inputs[1]
            neuron_numbers = task.source_dir / "neuron_number.csv"
            result.write_text(
                json.dumps(
                    {
                        "task": task.name,
                        "control": "original",
                        "returncode": 0,
                        "target_value": 0.5,
                        "summaries": {"accuracy": 0.5},
                        "seed": 1,
                        "input_excel": str(input_excel.resolve()),
                        "input_sha256": file_sha256(input_excel),
                        "neuron_number_csv": str(neuron_numbers.resolve()),
                        "neuron_number_sha256": file_sha256(neuron_numbers),
                        "matrix_sha256": file_sha256(matrix),
                        "source_notebook": str(task.notebook.resolve()),
                    }
                ),
                encoding="utf-8",
            )
            payload = run_module_task(
                task,
                "original",
                matrix,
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

    def test_module_only_task_rejects_notebook_engine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(
            ValueError, "module-only"
        ):
            run_task(
                engine="notebook",
                python_exe=Path(sys.executable),
                task=TASKS["fig4_bmd10_dl_preference"],
                control_name="original",
                matrix_path=REPO_ROOT / "Figure2" / "neuron_connections_whole.csv",
                output_dir=Path(tmp),
                timeout_minutes=1,
                overwrite=False,
                keep_workdirs=False,
                seed=1,
                snr_noise_floor_auc=1.0,
            )

    def test_archived_original_snr_reuse_requires_matching_current_hashes(self) -> None:
        archive = REPO_ROOT / "reviewer_controls" / "source_inputs" / "archived_original_snr_n15.csv"
        args = SimpleNamespace(
            original_snr_table=archive,
            overwrite=False,
            controls=["original"],
            tasks=["fig3_looming_snr0"],
            seeds=[1],
            base_connections=REPO_ROOT / "Figure2" / "neuron_connections_whole.csv",
        )
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            reused = prepopulate_original_snr_results_from_table(args, output_dir)
            result_path = output_dir / "seed_001" / "results" / "fig3_looming_snr0__original.json"
            payload = json.loads(result_path.read_text(encoding="utf-8"))

        self.assertEqual(reused, 1)
        self.assertEqual(payload["engine"], "validated_reuse_of_archived_direct_figure3_snn_run")
        self.assertEqual(payload["returncode"], 0)
        self.assertEqual(payload["matrix_sha256"], file_sha256(args.base_connections))


class ModelConventionTests(unittest.TestCase):
    def test_snr_floor(self) -> None:
        self.assertEqual(snr_ratio(5.0, 0.0, noise_floor_auc=1.0), (5.0, 1.0, True))
        self.assertEqual(snr_ratio(5.0, 2.0, noise_floor_auc=1.0), (2.5, 2.0, False))

    def test_preference_sign(self) -> None:
        self.assertGreater(pathway_preference_index(4.0, 1.0), 0)
        self.assertLess(pathway_preference_index(1.0, 4.0), 0)

    def test_five_ht_strength_scales_shift_from_baseline(self) -> None:
        baseline = scaled_threshold_for_population("TPN_E", "DL_5HT_activation", 0.0)
        half = scaled_threshold_for_population("TPN_E", "DL_5HT_activation", 0.5)
        full = scaled_threshold_for_population("TPN_E", "DL_5HT_activation", 1.0)
        self.assertEqual(baseline, -50.0)
        self.assertEqual(full, -59.0)
        self.assertAlmostEqual(half, -54.5)

    def test_parameter_scenarios_change_one_factor_at_a_time(self) -> None:
        scenarios = build_scenarios()
        baseline = scenarios[0]["parameters"]
        self.assertEqual(len(scenarios), 13)
        for scenario in scenarios[1:]:
            changed = [
                key
                for key, value in scenario["parameters"].items()
                if value != baseline[key]
            ]
            self.assertEqual(changed, [scenario["factor"]])

    def test_parameter_statistics_pair_scenario_with_same_seed_baseline(self) -> None:
        rows = []
        for seed, baseline, perturbed in ((1, 0.8, 0.79), (2, 0.9, 0.88), (3, 1.0, 0.97)):
            rows.extend(
                [
                    {
                        "seed": seed,
                        "task": "fig2_looming_accuracy",
                        "target_metric": "accuracy",
                        "scenario": "baseline",
                        "factor": "baseline",
                        "level": "reference",
                        "factor_value": 1.0,
                        "target_value": baseline,
                    },
                    {
                        "seed": seed,
                        "task": "fig2_looming_accuracy",
                        "target_metric": "accuracy",
                        "scenario": "input_gain_coeff__80pct",
                        "factor": "input_gain_coeff",
                        "level": "80pct",
                        "factor_value": 52.0,
                        "target_value": perturbed,
                    },
                ]
            )
        stats = sensitivity_statistics(pd.DataFrame(rows))
        self.assertEqual(int(stats.iloc[0]["n_paired_seeds"]), 3)
        self.assertEqual(float(stats.iloc[0]["fraction_seeds_within_margin"]), 1.0)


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

    def test_seed_level_matched_loss_statistics_use_independent_seeds(self) -> None:
        frame = pd.DataFrame(
            {
                "replicate_seed": [1, 2, 3],
                "source_ablation": ["critical_L"] * 3,
                "task": ["fig2_looming_accuracy"] * 3,
                "match_family": ["population_outconnectivity"] * 3,
                "observed_loss": [0.3, 0.4, 0.5],
                "matched_mean_loss": [0.1, 0.2, 0.3],
                "excess_observed_loss": [0.2, 0.2, 0.2],
            }
        )
        summary, stats = summarize_losses(frame)
        self.assertEqual(int(summary.iloc[0]["n_independent_seeds"]), 3)
        self.assertEqual(int(stats.iloc[0]["n_paired_seeds"]), 3)
        self.assertAlmostEqual(float(stats.iloc[0]["wilcoxon_exact_pvalue"]), 0.25)


class ThresholdRewiringTests(unittest.TestCase):
    def test_threshold_statistics_pair_by_seed(self) -> None:
        rows = []
        for seed, baseline, condition in ((1, 0.8, 0.7), (2, 0.9, 0.7), (3, 1.0, 0.7)):
            rows.extend(
                [
                    {
                        "replicate_seed": seed,
                        "task": "fig2_looming_accuracy",
                        "condition": "threshold_2um",
                        "target_metric": "accuracy",
                        "target_value": baseline,
                    },
                    {
                        "replicate_seed": seed,
                        "task": "fig2_looming_accuracy",
                        "condition": "threshold_1um",
                        "target_metric": "accuracy",
                        "target_value": condition,
                    },
                ]
            )
        stats = paired_statistics(pd.DataFrame(rows))
        self.assertEqual(int(stats.iloc[0]["n_paired_seeds"]), 3)
        self.assertAlmostEqual(float(stats.iloc[0]["wilcoxon_exact_pvalue"]), 0.25)


if __name__ == "__main__":
    unittest.main()
