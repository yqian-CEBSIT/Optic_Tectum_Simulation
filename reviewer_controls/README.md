# Reviewer-control release

For the revised main Figure 6, use [Figure6/README.md](../Figure6/README.md). The tables below document earlier control protocols.

This folder contains the connectivity and ablation controls added during revision. Reusable code is under [`../tools`](../tools), compact path-free outputs are in [`example_results`](example_results), and immutable source tables are in [`source_inputs`](source_inputs). Generated matrices, task JSON files, logs, and work directories are excluded from Git.

The final reviewer-priority runs use 15 paired SNN seeds. These are independent simulation seeds, not biological replicates. All final runs completed without failed task evaluations.

## Final 15-seed result sets

| Files | Scope | Main interpretation |
| --- | --- | --- |
| `threshold_rewiring_n15_*` | Direct looming and SMD accuracy for 1, 2, and 4 µm connection thresholds plus 1%, 2%, 5%, and 10% rewiring | Accuracy is stable to modest rewiring after multiplicity correction, but changing the proximity threshold shifts the looming/SMD trade-off. |
| `matched_ablation_n15_*` | Critical looming/SMD lesions compared with within-seed random lesions matched by population/connectivity or by out-degree/expected outgoing weight | The observed critical lesions cause substantially larger accuracy loss than either matched family in all four prespecified tests. |
| `connectivity_accuracy_n15_*` | Biological TIN recurrence versus weight-shuffled, degree-preserving, ER-density, and BA controls on the two direct accuracy tasks | Every randomized network raises looming accuracy and lowers SMD accuracy. The biological network has a stronger two-task balance, but it is not uniquely best at every endpoint. |
| `connectivity_snr_n15_*` | The same five recurrent networks on four direct SNR endpoints | Weight-shuffled and degree-preserving controls are lower at all four endpoints after Holm correction. ER is lower for both SMD endpoints; BA differences do not survive correction. |
| `full44_n15_*` | All 44 TIN morphotypes across looming/SMD and two repeated noise levels | Seed-level summaries, noise-stratified sensitivity, and rank stability for the morphotype screen. |
| `top_edge_critical_n15_summary.csv` | Original, manuscript critical lesions, and a high-degree control across paired seeds | A compact legacy comparison retained for traceability alongside the stronger seed-matched lesion analysis. |

Each final result family includes a summary table, an exact paired-test table, and path-free metadata. Statistical inference uses two-sided exact paired Wilcoxon tests with Holm correction within prespecified families. The threshold and matched-ablation tables also report Benjamini-Hochberg FDR values.

All connectivity randomizations change only the 44 x 44 TIN recurrent block. RGC inputs, neuron counts, TIN-to-TPN connections, and the fixed anatomical TPN-E/TPN-O readouts remain unchanged. Dynamics-matched controls preserve each randomized topology or relative probability pattern while scaling recurrent gain to the biological network's signed population-level expected recurrent radius.

For the final SNR run, 240 randomized-control task evaluations were run directly and 60 biological-original results were reused from [`source_inputs/archived_original_snr_n15.csv`](source_inputs/archived_original_snr_n15.csv). Reuse is accepted only when the current connection matrix, task input, and neuron-number SHA-256 hashes match the archive. The combined SNR table contains 300 completed rows and no failures.

See [`REVIEWER_GAP_AUDIT.md`](REVIEWER_GAP_AUDIT.md) for the resulting claim limits, required manuscript edits, and remaining experimental work.

## Main scripts

- `tools/generate_connectivity_controls.py`: creates weight-shuffled, degree-preserving, Erdős-Rényi, and scale-free controls with source-sign and fixed-readout validation.
- `tools/run_connectivity_task_controls.py`: executes direct Figure 2 accuracy, Figure 3 SNR, and optional Figure 4 model tasks.
- `tools/run_connectivity_task_replicates.py`: runs paired connectivity controls, supports hash-validated reuse of archived biological SNR baselines, and reports exact paired statistics.
- `tools/generate_matched_ablation_controls.py`: creates lesions matched to observed lesions by declared population/connectivity criteria.
- `tools/run_matched_ablation_task_replicates.py`: regenerates a matched lesion for each seed and compares observed with matched losses.
- `tools/prepare_threshold_rewiring_controls.py`: inserts the released 1 and 4 µm TIN matrices and creates rewired 2 µm controls while preserving RGC and TPN blocks.
- `tools/run_threshold_rewiring_task_replicates.py`: runs threshold and rewiring conditions with resumable task JSON files.
- `tools/run_full44_morphotype_snn_screen.py`: runs all 44 single-morphotype Figure 3 ablations with same-seed baselines.
- `tools/run_parameter_sensitivity_replicates.py`: optional one-factor-at-a-time sensitivity runner. It was not needed for the final reviewer-priority decision.
- `tools/snn_tasks.py`: shared BrainPy task implementation.
- `tools/statistical_reporting.py`: exact paired sign-flip/Wilcoxon and multiplicity helpers.

## Reproduce the final controls

Run from the repository root after installing `requirements.txt`.

Threshold and rewiring accuracy:

```bash
python tools/run_threshold_rewiring_task_replicates.py --tasks fig2_looming_accuracy fig2_smd_accuracy
```

Seed-matched critical lesions:

```bash
python tools/run_matched_ablation_task_replicates.py
```

Dynamics-matched connectivity accuracy:

```bash
python tools/run_connectivity_task_replicates.py \
  --tasks fig2_looming_accuracy fig2_smd_accuracy
```

Dynamics-matched connectivity SNR with the released, hash-validated biological baselines:

```bash
python tools/run_connectivity_task_replicates.py \
  --tasks fig3_looming_snr0 fig3_looming_snr005 fig3_smd_snr0 fig3_smd_snr005 \
  --original-snr-table reviewer_controls/source_inputs/archived_original_snr_n15.csv
```

The runners support `--dry-run`; completed task JSON files are reused unless `--overwrite` is supplied. Full BrainPy runs are CPU intensive.

## Validate the release

```bash
python -m py_compile tools/run_connectivity_task_replicates.py
python -m unittest discover -s reviewer_controls/tests -v
python tools/validate_manuscript_assets.py
```

The tests cover fixed readout boundaries, recurrent gain matching, provenance hashes, archived SNR reuse, exact paired statistics, matched-lesion criteria, and morphotype ablation construction.
