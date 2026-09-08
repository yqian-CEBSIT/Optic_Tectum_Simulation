# Reviewer-control release

This folder is the compact public release of the connectivity and ablation controls added during revision. The reusable code is under [`../tools`](../tools); small, path-free result summaries are kept in [`example_results`](example_results), and the 1/4 micrometre threshold inputs are kept in [`source_inputs`](source_inputs). Generated matrices, task JSON files, and work directories are intentionally excluded from Git.

## Released result summaries

| File | Scope | Interpretation |
| --- | --- | --- |
| `example_results/full44_n15_summary.csv` | 44 TIN morphotypes, looming and SMD, two repeated noise levels, 15 independent SNN seeds | The primary table first averages the two noise levels within each seed, then performs inference across 15 seeds. It includes structural normalization, uncertainty, exact paired tests, and within-stimulus FDR correction. |
| `example_results/full44_n15_summary_by_noise.csv` | The same 44-morphotype screen stratified by noise level | A sensitivity table that keeps the 0.01 and 0.05 noise conditions separate. |
| `example_results/full44_n15_rank_stability.csv` | Per-seed stability of the 44-morphotype ranking | Median/IQR rank and top-4/top-10 selection frequency; useful for distinguishing stable candidates from single-run rankings. |
| `example_results/top_edge_critical_n15_summary.csv` | Original, manuscript critical-TIN lesions, and a high-degree TIN control across 15 paired seeds | Compact accuracy and SNR comparison against the same-seed original network. |
| `example_results/threshold_rewiring_n3_summary.csv` | 1, 2, and 4 micrometre threshold networks plus 1%, 2%, 5%, and 10% rewiring controls across three seeds | Descriptive robustness summary from 126 successful direct SNN runs. With only three seeds, these values should not be used to claim equivalence or a well-powered null result. |
| `example_results/threshold_rewiring_n3_paired_stats.csv` | Same-seed comparisons for the completed three-seed threshold/rewiring run | Exact paired Wilcoxon results with Holm and FDR correction. The minimum attainable two-sided P value is 0.25 at three nonzero pairs, making the present run descriptive. |

All connectivity randomizations operate on the TIN recurrent block. `TPN_E` and `TPN_O` remain fixed anatomical readouts and are never randomized. The result tables contain simulation outputs; they do not report new wet-lab experiments.

In `full44_n15_summary.csv`, `seed_n=15` is the number of independent SNN seeds. The two noise levels are repeated measurements within seed and are averaged before the primary exact paired test. `full44_n15_summary_by_noise.csv` reports the predeclared per-noise sensitivity analysis. Neither table represents biological replication.

The Figure 4 BMD/5-HT routines in `tools/snn_tasks.py` use a phenomenological threshold-modulation approximation. They support model sensitivity analysis and should not be interpreted as a completed biological manipulation.

## Main scripts

- `tools/generate_connectivity_controls.py`: weight-shuffled, degree-preserving, Erdős-Rényi, and scale-free controls with source-sign and fixed-readout validation.
- `tools/audit_ablation_confounders.py`: quantifies population and connectivity changes in the Figure 2 lesion matrices.
- `tools/generate_matched_ablation_controls.py`: creates random lesions matched to observed lesions by declared population/connectivity criteria.
- `tools/run_matched_ablation_task_controls.py`: runs matched and observed lesions through the Figure 2 SNN tasks.
- `tools/run_matched_ablation_task_replicates.py`: generates a fresh matched lesion for each independent seed, runs only critical-L/S, and compares observed and matched losses with paired exact tests.
- `tools/prepare_threshold_rewiring_controls.py`: inserts the released 1 and 4 micrometre TIN matrices into the public 52-node network and creates rewired 2 micrometre controls while preserving the RGC and TPN blocks.
- `tools/run_threshold_rewiring_task_replicates.py`: executes the threshold/rewiring conditions across 15 seeds by default, resumes completed task JSON files, and reports exact paired tests with Holm and FDR correction.
- `tools/run_connectivity_task_controls.py` and `tools/run_connectivity_task_replicates.py`: run the Figure 2 accuracy and Figure 3 SNR tasks with provenance hashes.
- `tools/run_full44_morphotype_snn_screen.py`: runs all 44 single-morphotype Figure 3 ablations, including same-seed original baselines.
- `tools/run_parameter_sensitivity_replicates.py`: runs a one-factor-at-a-time sensitivity panel for input gain, E/I weights, calcium deconvolution/smoothing, and 5-HT modulation strength.
- `tools/snn_tasks.py`: shared BrainPy implementation used by the reviewer-control runners.
- `tools/statistical_reporting.py`: paired exact sign-flip/Wilcoxon and multiplicity helpers.

## Reproduce the controls

Install the repository requirements, then run commands from the repository root.

Lightweight matrix generation and audits:

```bash
python tools/run_reviewer_controls.py --seed 1
```

Run the standard connectivity controls across 15 seeds:

```bash
python tools/run_connectivity_task_replicates.py --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
```

The replicate runner now uses dynamics-matched variants by default. Each
randomized TIN block preserves its topology/relative probability pattern but
is uniformly scaled to the biological network's signed population-level
expected recurrent radius.  This prevents a change in overall recurrent gain
from being mistaken for an effect of biological wiring.  The original
unscaled controls are still emitted by the generator for sensitivity checks.

The default task set includes looming and SMD accuracy, SNR at zero and 0.05
noise, and the DL-versus-SL BMD preference span.  The latter is derived within
each seed from two direct Figure 4 simulations.

Run the 44-morphotype screen across 15 seeds:

```bash
python tools/run_full44_morphotype_snn_screen.py \
  --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 \
  --stimuli looming smd \
  --noise-levels 0.01 0.05 \
  --output-dir reviewer_controls/full44_morphotype_runs
```

Run the 15-seed threshold and graded-rewiring panel. The released 44-by-44 1 and 4 micrometre TIN matrices are the defaults:

```bash
python tools/run_threshold_rewiring_task_replicates.py
```

Run the seed-matched critical-lesion controls. Each matched lesion is regenerated with the same seed used by its SNN simulation, and multiple controls within a seed are averaged before inference:

```bash
python tools/run_matched_ablation_task_replicates.py
```

Inspect the one-factor-at-a-time parameter sensitivity panel before launching it:

```bash
python tools/run_parameter_sensitivity_replicates.py --dry-run
```

Full BrainPy runs are CPU intensive. All three priority runners support `--dry-run`; completed task JSON files are reused unless `--overwrite` is supplied. The committed threshold result remains the completed three-seed descriptive run until the 15-seed queue finishes.

## Validate the release

```bash
python -m unittest discover -s reviewer_controls/tests -v
python tools/validate_manuscript_assets.py
```

The tests exercise the fixed-readout boundary, control metadata, paired statistics, matched-lesion criteria, and single-morphotype ablation construction.
