# Figure 3 and Figure S5, revised low-noise analysis

Run these commands from the repository root to draw Figure 3, Figure S5 and the separate F/M and G/N panel pairs. Redrawing uses NumPy, pandas, SciPy, Matplotlib and openpyxl. Native graph generation uses the pinned environment in `Figure2/requirements_figure2_verified.txt`.

```sh
python Figure3/revision/check_sources.py
python Figure3/revision/plot_figure3.py --out results/Figure3
python Figure3/revision/plot_paired_snr.py
```

| Panels | Input, unit and comparison |
|---|---|
| A/B and H/I | Experimental illustration and input panels remain in the manuscript. The script renders C–G and J–N. |
| C/J | Intact, six calcium noise levels. Mean-per-cell stimulus AUC at 15–30 s following a 2 s input delay. Both outputs use the same denominator within each task, the five-seed mean clean target AUC. |
| D/K | Historical family-only / no-TIN SNR with independent graphs and initialization per arm, two-decimal family matrices, unshifted inputs and 0–13 / 13–30 s windows. These illustrative rounds were selected retrospectively. D uses outcome thresholds at the first three levels. K uses similarity to the submitted curves. `data/CDJK_selection/` records selection and full-pool comparisons. Some ratios are undefined. Use the unselected results when discussing frequency or population effects. |
| S5, E/L | On the same intact Figure 2 graph, retain direct RGC-to-TPN edges and all edges incident on one morphotype. Divide its target SNR by the no-TIN target SNR at the same seed, task and noise. The S5 plate shows the two low levels. E/L show 100 × (mean of the two folds − 1), across seeds 1–15. The tables also retain zero-noise folds and the original low-minus-clean score. |
| F/M | Four bars show target SNR for Intact, top-three e-TIN ablation, remaining-17 e-TIN ablation and I_ns ablation. Calculate SNR separately at 0.01 and 0.05, then average the two values within each held-out seed (401–415). |
| G/N | Compare Intact, top-three e-TIN ablation and I_ns ablation on evoked and baseline population AUC, averaging the same two noise levels within seed. |

S5, E–G and L–N use 2 µm connectivity, three-decimal probabilities, the Figure 2 model and step-index clock, Gain 65, 2 s input delay, a 1 s centered smoothing window, baseline 0–15 s and stimulus 15–30 s. Target SNR is population stimulus AUC divided by max(population baseline AUC, 1). Mean-per-cell AUC uses the equivalent floor of 1/N. The source data preserve zero baselines. Error bars on the revised plates show SEM. The `validation` and `screen` rows in `conditions.csv.gz` document earlier single-type assays. The definitive top-three deletion data are in `conditions.csv`. Columns named `raw_file` identify original archive members by path and checksum.

The [F/M and G/N workbook](data/FGMN_ablation.xlsx) contains 240 population AUC pairs on the sheet `分噪声数据` (two tasks × 15 seeds × two noise levels × four arms). The target is TPN-E for Looming and TPN-O for SMD. The plotter reads the evoked and baseline measurements directly from this sheet. In each panel pair, symbols compare each ablation with Intact using two-sided paired signed-rank tests and Holm correction across all 12 pairwise comparisons.

Top-three ablation reduced the mean SNR from 102,853 to 96,735 for Looming and from 198,133 to 194,803 for SMD. I_ns ablation reproduced the intact target AUCs in these trials. The earlier lesion/intact ratios and edge-matched comparisons remain in the CSV tables. The matched deletions gave similar losses, leaving a contribution from the amount of connectivity removed unresolved.

## Rerun a trajectory

```sh
c++ -O3 -ffp-contract=off -shared -fPIC tools/fixed_graph.cpp -o tools/libfixed_graph.so
python tools/build_figure2_graph.py --seed 1 --out results/graphs/seed_001.npz
python Figure3/revision/replay.py --task smd --nl .01 --seed 1 --arm E_S12 --graph results/graphs/seed_001.npz --out results/smd_single.npz
python Figure3/revision/replay.py --task looming --nl .05 --seed 401 --arm exact_1 --out results/edge_matched.npz
python Figure3/revision/replay.py --task looming --nl .01 --seed 401 --arm I_ns_ablated --out results/I_ns_ablated.npz
python Figure3/revision/replay.py --historical-dk --task looming --nl 0 --arm only_e --seed 419668167 --out results/D_example.npz
```

The simulator saves both TPN populations at every 0.1 ms step. Use a graph from the specified seed if passing `--graph`. The 12 current Excel inputs and canonical matrices are in the parent Figure3 directory. Historical D/K family counts, probabilities and the one workbook with floating-point differences are in `legacy_DK`. Representative complete trajectories for S5, a held-out edge-matched deletion and historical D matched their archived counts exactly at all 300,000 time steps.

For the four F/M conditions, pass `--arm intact`, `target3`, `remaining17` or `I_ns_ablated`. Each ablation removes all incoming and outgoing edges of the specified types on the same intact graph and initialization. The separate S5 arm `I_ns` retains the edges of that single morphotype and the direct RGC-to-TPN pathway. Replay prints AUC per cell; multiply by the target population size to obtain the corresponding workbook AUC.

The [44-type structural profile](plot_structural_profile.py) shows neuron counts, mean out-degree per cell and the total absolute synaptic weight incident to each type. Run `python Figure3/revision/plot_structural_profile.py` to plot it or add `--seed 1` to recompute the measures.
