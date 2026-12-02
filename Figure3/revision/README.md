# Figure 3 and Figure S5, revised low-noise analysis

The two plates can be regenerated directly from the per-condition and per-seed source tables. All commands below start in the repository root. Use the pinned Figure 2 environment in `Figure2/requirements_figure2_verified.txt` for native graph generation.

```sh
python Figure3/revision/check_sources.py
python Figure3/revision/plot_figure3.py --out results/Figure3
```

| Panels | Input, unit and comparison |
|---|---|
| A/B and H/I | Submitted illustration and input panels, carried over as layout assets. |
| C/J | Intact, six calcium noise levels. Mean-per-cell stimulus AUC at 15–30 s following a 2 s input delay. Both outputs use the same denominator within each task, the five-seed mean clean target AUC. |
| D/K | Historical family-only / no-TIN SNR with independent graphs and initialization per arm, two-decimal family matrices, unshifted inputs and 0–13 / 13–30 s windows. These illustrative rounds were selected retrospectively. D uses outcome thresholds at the first three levels. K uses similarity to the submitted curves. `data/CDJK_selection/` records selection and full-pool comparisons. Some ratios are undefined. Use the unselected results when discussing frequency or population effects. |
| S5, E/L | On the same intact Figure 2 graph, retain direct RGC-to-TPN edges and all edges incident on one morphotype. Divide its target SNR by the no-TIN target SNR at the same seed, task and noise. The S5 plate shows the two low levels. E/L show 100 × (mean of the two folds − 1), across seeds 1–15. The tables also retain zero-noise folds and the original low-minus-clean score. |
| F/M | Delete all edges incident on the three highest-ranked e-TIN types, or on the remaining 17, from each held-out intact graph. Keep the i-TIN populations. Average the lesion/intact SNR ratios at 0.01 and 0.05 within each of seeds 401–415. |
| G/N | Compare intact and top-three lesions on paired evoked and baseline population AUCs. |

S5, E–G and L–N use 2 µm connectivity, three-decimal probabilities, the Figure 2 model and step-index clock, Gain 65, 2 s input delay, a 1 s centered smoothing window, baseline 0–15 s and stimulus 15–30 s. Target SNR is population stimulus AUC divided by max(population baseline AUC, 1). Mean-per-cell AUC uses the equivalent floor of 1/N. The source data preserve zero baselines. Error bars on the revised plates show SEM. The `validation` and `screen` rows in `conditions.csv.gz` document earlier single-type assays. The definitive top-three deletion data are in `conditions.csv`. Columns named `raw_file` identify original archive members by path and checksum.

Deletion of the top three reduces low-noise target SNR more than deletion of the other 17. For Looming the losses are approximately 7.01% versus −0.02%, and for SMD approximately 1.65% versus 0%. Random deletions with matched blockwise edge counts and weights produce similar losses. These comparisons support a contribution of these sets under the tested input conditions. The edge-matched tests leave the contribution of connectivity mass unresolved.

## Rerun a trajectory

```sh
c++ -O3 -ffp-contract=off -shared -fPIC tools/fixed_graph.cpp -o tools/libfixed_graph.so
python tools/build_figure2_graph.py --seed 1 --out results/graphs/seed_001.npz
python Figure3/revision/replay.py --task smd --nl .01 --seed 1 --arm E_S12 --graph results/graphs/seed_001.npz --out results/smd_single.npz
python Figure3/revision/replay.py --task looming --nl .05 --seed 401 --arm exact_1 --out results/edge_matched.npz
python Figure3/revision/replay.py --historical-dk --task looming --nl 0 --arm only_e --seed 419668167 --out results/D_example.npz
```

The simulator saves both TPN populations at every 0.1 ms step. Use a graph from the specified seed if passing `--graph`. The 12 current Excel inputs and canonical matrices are in the parent Figure3 directory. Historical D/K family counts, probabilities and the one workbook with floating-point differences are in `legacy_DK`. Representative complete trajectories for S5, a held-out edge-matched deletion and historical D matched their archived counts exactly at all 300,000 time steps.
