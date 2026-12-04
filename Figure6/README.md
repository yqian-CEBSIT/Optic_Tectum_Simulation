# Figure 6 reviewer controls

```sh
python Figure6/plot_panels.py
python Figure6/simulate.py --seed 1 --architecture rewire_5pct --endpoint robustness --task smd --nl .05
python Figure6/run_seed.py --seeds 1
```

The first command draws A–J from the released measurements. The second rebuilds a Figure 2 graph and replays one condition from the calcium workbook. The third reruns a seed’s full panel series. Omit `--seeds` to run all 30 seeds in their respective panels. Separate workers can take disjoint seed lists. Outputs go to `results/Figure6`.

After running the full seed series, use `python Figure6/rebuild_tables.py` and `python Figure6/plot_panels.py --data results/Figure6/tables` to plot the replay. The assembler checks the fixed-protocol data before applying the original correction families, which include additional endpoints outside A–J.

| Panels | Comparisons |
|---|---|
| A–C | TIN, ER and BA on 11,448 cells, and a permutation of the 44 × 44 TIN probability block. Accuracy and target SNR give Looming and SMD equal weight. The flexibility measure is PI(DL) − PI(SL) for the 10° moving dot. |
| D–F | Intact vs TIN-ablated accuracy at 1, 2 and 4 μm; TPN-E vs TPN-O SNR within each stimulus and cutoff; intact flexibility vs zero. The primary cutoff is 2 μm. The [4 μm input changes](data/cutoff_4um_revisions.csv) are rule-based sensitivity adjustments. |
| G–I | Graded swaps of 0%, 1%, 2%, 5% or 10% of recurrent edges. G and I compare with 0% within seed. H compares the two TPNs within each stimulus and rewiring level. |
| J | Shuffle fractions of 0%, 50% and 100% for the joint DL/SL target assignments. Each seed averages three shuffles at each nonzero fraction. |

B/E average five level-specific SNRs (0.01, 0.05, 0.1, 0.2, 0.5). H uses 0.01 and 0.05. Each SNR uses evoked AUC at 13–30 s divided by baseline AUC at 0–13 s from unshifted inputs. Zero denominators are undefined. At 0.01, intact target baseline spiking was confined to initialization. The plots show means and 95% t intervals. Paired tests use computational seeds. I shows the 416–430 follow-up with Bonferroni-29 adjustment. The released tables also retain the two earlier cohorts.
