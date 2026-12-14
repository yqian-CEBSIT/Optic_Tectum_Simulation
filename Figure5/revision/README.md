# Figure 5D/I/J/K and Figure S6A–E

[5J/K paired effects](results/IJ_summary.csv) · [S6B peak times](results/S6B_peak_times.csv)

## 16° BMD input and model interpretation

The 16° BMD panels use the `smoothed_repaired` sheet of the [updated workbook](inputs/BD_16.xlsx), SHA-256 `5461ce61b3dd788fb9bf06ef0b5ab9eafd4d3bb14f8fa721bcda0bc3ff13c0db`. Its timestamps and all six traces match the preceding layer-adjusted sensitivity run. The [original repository workbook](../../Figure4/BD_16.xlsx) is available separately. Four other sheets match between workbooks.

The processed model input derives from a sensitivity analysis that fitted layer gains to the submitted S6D/E bars. During 30–45 s the fitting procedure scaled SO and S12 by 1.33 and S34 and S56 by 0.75. The supplied traces also differ slightly from that fitted workbook (largest absolute difference below 0.0008 ΔF/F₀). S6A therefore shows the actual series delivered to the model. The workbook contains one processed trace per layer. The original S6A imaging panel reported seven larvae. Agreement of S6D/E with the submission measures agreement with the calibration targets.

5D uses ten matched network seeds, the Figure 4 notebook threshold profiles and five (DL, SL) drive pairs in order: (1, 0), (0.75, 0.25), (0, 0), (0.25, 0.75), (0, 1). Normal means zero additional serotonergic drive. AUC is the integral of per-cell firing rate over 30–45 s of a 60 s run. Each TPN fold uses its own Normal AUC. PI uses the two unscaled AUCs, (E − O)/(E + O). The submitted 5C imaging used 8°. This 5D model run uses the specified 16° input. The strong-SL TPN-O fold is 2.53 versus 4.69 in the historical plotting table.

S6B averages seeds 1–5 and bins the centered 1 s rate into 100 ms samples. Both pathways share a single scale per condition. The Normal TPN-E, DL TPN-E and SL TPN-O peaks occur 15.35, 16.05 and 14.95 s after onset. Peaks estimated from the submitted figure occur at approximately 18.80, 19.31 and 18.19 s. The plot uses actual simulation time. S6C–E use seeds 1–10. S6E blocks 5-HT action by restoring the selected populations’ baseline thresholds. The SL notebook profile gives e-TINs their baseline thresholds already.

## Stimulus-only activation in 5J and 5K

These panels use the four Figure 3 Looming/SMD input workbooks per task, the 2 s input shift, gain 65, two-decimal connectivity and fixed seeds 1–5. Each pair shares its graph, initial state and RGC drive. Both runs start with all thresholds at −50 mV. In the activated run only, thresholds switch on the same continuous timeline at 15 s, lasting until the recording ends at 30 s. Looming uses the DL profile and reads TPN-E. SMD uses the SL profile and reads TPN-O. This is a revised stimulation protocol. The archived 5-HT notebook applied its thresholds from initialization.

SNR = stimulus AUC / max(baseline AUC, 1/N), where N is the target population size. Both AUCs integrate the same centered 1 s per-cell firing rate over 15–30 and 0–15 s, respectively. The published table includes both integrals, the one-spike floor, baseline computed from pre-onset spikes alone and the overlap from post-onset spikes. Across all 40 pairs the unmodulated and activated baseline traces were identical, the overlap was zero and the floor never bound. Thus the within-seed, same-noise SNR ratio equals the evoked AUC ratio for every pair.

The PDF divides both curves by the same seed’s unactivated SNR at zero noise. The within-noise activation effects, a different comparison, are:

| Noise | Looming TPN-E, DL/control | SMD TPN-O, SL/control |
|---|---:|---:|
| 0 | 6.77 | 2.73 |
| 0.01 | 5.87 | 2.65 |
| 0.05 | 6.62 | 2.51 |
| 0.1 | 7.09 | 3.65 |

Each entry averages five paired ratios. The 0.1 Looming activated SNR is 7.09 times its same-noise control and 0.00162 times its zero-noise control. Its mean baseline AUC rises from 0.00318 at zero noise to 9.65 at 0.1 in both arms. The gated model supports stimulus-response amplification. These simulations do not independently establish the in vivo timing of 5-HT action.

## Reproduce

From the repository root with the [verified Python environment](../../Figure2/requirements_figure2_verified.txt) and a C++ compiler:

```sh
c++ -O3 -ffp-contract=off -shared -fPIC tools/fixed_graph.cpp -o tools/libfixed_graph.so
python Figure5/revision/run_bmd.py --out results/f5s6 --raw-dir results/f5s6/trials
python Figure5/revision/run_gated.py --out results/f5s6 --raw-dir results/f5s6/trials
python Figure5/revision/plot_panels.py --out results/f5s6
```

To redraw directly from the deposited tables, run `python Figure5/revision/plot_panels.py`. The BMD table includes the spike-series digest for every condition. The gated table includes full and pre-onset digests for both arms. The simulation checks the accepted Figure 3 control AUCs and checks the threshold switch against uninterrupted simulations at fixed thresholds.

For Figure 5I, run `python Figure5/revision/related_accuracy.py` to plot the paired Figure 2 task readouts, or add `--simulate` to rerun seeds 1–15. This uses the 60 s inputs and a 30–45 s readout. J/K use the separate 30 s noise-recording protocol.
