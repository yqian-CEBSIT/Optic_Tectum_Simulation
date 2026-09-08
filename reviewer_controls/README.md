# Reviewer-control release

This folder is the compact public release of the connectivity and ablation controls added during revision. The reusable code is under [`../tools`](../tools); only small, path-free result summaries are kept in [`example_results`](example_results). Generated matrices, task JSON files, and work directories are intentionally excluded from Git.

## Released result summaries

| File | Scope | Interpretation |
| --- | --- | --- |
| `example_results/full44_n15_summary.csv` | 44 TIN morphotypes, looming and SMD, two noise levels, 15 SNN seeds | 2,700 successful task runs and 2,640 ablation-versus-baseline pairs. The table has one row per stimulus and ablated morphotype, with structural normalization and across-run uncertainty. |
| `example_results/top_edge_critical_n15_summary.csv` | Original, manuscript critical-TIN lesions, and a high-degree TIN control across 15 paired seeds | Compact accuracy and SNR comparison against the same-seed original network. |
| `example_results/threshold_rewiring_n3_summary.csv` | 1, 2, and 4 micrometre threshold networks plus 1%, 2%, 5%, and 10% rewiring controls across three seeds | Descriptive robustness summary from 126 successful direct SNN runs. With only three seeds, these values should not be used to claim equivalence or a well-powered null result. |

All connectivity randomizations operate on the TIN recurrent block. `TPN_E` and `TPN_O` remain fixed anatomical readouts and are never randomized. The result tables contain simulation outputs; they do not report new wet-lab experiments.

In `full44_n15_summary.csv`, `seed_n=15` is the number of independent SNN seeds and `paired_n=30` pools the two tested noise levels within each stimulus. The table's P and Q values are exploratory across those 30 seed-noise pairs; they should not be presented as if they came from 30 independent biological replicates.

The Figure 4 BMD/5-HT routines in `tools/snn_tasks.py` use a phenomenological threshold-modulation approximation. They support model sensitivity analysis and should not be interpreted as a completed biological manipulation.

## Main scripts

- `tools/generate_connectivity_controls.py`: weight-shuffled, degree-preserving, Erdős-Rényi, and scale-free controls with source-sign and fixed-readout validation.
- `tools/audit_ablation_confounders.py`: quantifies population and connectivity changes in the Figure 2 lesion matrices.
- `tools/generate_matched_ablation_controls.py`: creates random lesions matched to observed lesions by declared population/connectivity criteria.
- `tools/run_matched_ablation_task_controls.py`: runs matched and observed lesions through the Figure 2 SNN tasks.
- `tools/prepare_threshold_rewiring_controls.py`: inserts user-supplied 1 and 4 micrometre TIN matrices into the public 52-node network and creates rewired 2 micrometre controls while preserving the RGC and TPN blocks.
- `tools/run_threshold_rewiring_task_replicates.py`: executes threshold/rewiring conditions over explicit seeds.
- `tools/run_connectivity_task_controls.py` and `tools/run_connectivity_task_replicates.py`: run the Figure 2 accuracy and Figure 3 SNR tasks with provenance hashes.
- `tools/run_full44_morphotype_snn_screen.py`: runs all 44 single-morphotype Figure 3 ablations, including same-seed original baselines.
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

Run the 44-morphotype screen across 15 seeds:

```bash
python tools/run_full44_morphotype_snn_screen.py \
  --seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 \
  --stimuli looming smd \
  --noise-levels 0.01 0.05 \
  --output-dir reviewer_controls/full44_morphotype_runs
```

The threshold runner additionally requires the 44-by-44 1 and 4 micrometre TIN matrices:

```bash
python tools/run_threshold_rewiring_task_replicates.py \
  --threshold-1 path/to/TIN_conn_1um.csv \
  --threshold-4 path/to/TIN_conn_4um.csv \
  --seeds 1 2 3
```

Full BrainPy runs are CPU intensive. Use `--dry-run` where available to inspect the planned task matrix before starting a long run.

## Validate the release

```bash
python -m unittest discover -s reviewer_controls/tests -v
python tools/validate_manuscript_assets.py
```

The tests exercise the fixed-readout boundary, control metadata, paired statistics, matched-lesion criteria, and single-morphotype ablation construction.
