# Figure 6 · Network controls

Run `python Figure6/plot_panels.py` from the repository root after installing `requirements_plot.txt`. This writes the computational panels A–I, a separate 5-HT target shuffle for the response, and two tables of seed values and paired tests to `results/Figure6/`. Panels J/K are schematics.

| Panels | Comparison |
|---|---|
| A–C | Compare biological TINs with cell-level ER and BA networks and with a shuffled 44 × 44 probability matrix. A and B give Looming and SMD equal weight. C uses PI(DL) − PI(SL) for the 10° moving dot. |
| D–F | At each 1, 2 or 4 µm cutoff, D compares intact and TIN-ablated accuracy, E compares TPN-E and TPN-O for each stimulus, and F tests the intact PI difference against zero. The reference is 2 µm. The [12 adjustments at 4 µm](data/cutoff_4um_revisions.csv) are rule-based sensitivity estimates. |
| G–I | Rewire 0, 1, 2, 5, 10 or 50% of recurrent TIN–TIN edges. G and I compare each level with 0%. H compares TPN-E and TPN-O within each stimulus and level. |
| Response | Shuffle joint DL/SL target assignments within each cell pool. Each seed averages three replicates at 50% and 100%. |

B, E and G–I share 15 [network seeds](data/recurrent_graphs.csv). A, C, D, F and the response control use seeds 1–15. Each point represents a simulation seed. Bars show means and 95% t intervals.

- B, E and H use the unshifted 30 s calcium inputs. For each noise level (0.01, 0.05), divide mean per-cell AUC at 13–30 s by `max(AUC at 0–13 s, 1/N)`, where N is the output population size. Average the two ratios within seed. B uses TPN-E for Looming and TPN-O for SMD. Raw zeros are retained.
- G uses target AUC / (TPN-E AUC + TPN-O AUC) at 30–45 s. I uses PI(DL) − PI(SL) in the same window, with PI = (E − O)/(E + O).
- The recurrent protocol was chosen after exploring several rewiring scopes. A swap exchanges two targets, allowing sources of opposite signs. The source weights, in- and out-degrees, RGC inputs, TPN outputs and initial states are fixed within seed. The same graph is used for G, H and I.
- The two-sided paired signed-rank tests use exact sign enumeration. Holm families for B, E, H and joint G/I contain 17, 14, 12 and 15 comparisons, respectively. In `BEGHI_tests.csv`, `display` identifies the comparisons drawn. The CI columns describe paired mean differences from 10,000 bootstrap resamples. Earlier protocols are archived in `data/previous/`.

## Replay from the model

Follow the [simulation setup](../README.md#setup-for-simulations). The first command checks the 90 ordered target arrays against their stored SHA-256 hashes. The next two replay and verify one seed from each cohort.

```sh
python Figure6/recurrent.py
python Figure6/run_seed.py --seeds 31822377 1 --workers 4
python Figure6/rebuild_tables.py --seeds 31822377 1
```

Omit `--seeds` in both commands to replay all 30 seeds and export the verified tables. Then use `python Figure6/plot_panels.py --data results/Figure6/tables`. The rebuild retains the archived ancillary networks and the original A/C/D comparison tables.
