# Flexibility in the BMD simulations

This replay tests the computational claim in Figure 4G–J and Figure S6B–E that deep-layer and superficial-layer serotonergic activation shift the two competing TPN outputs in opposite directions. The revised Figure 5D graded-drive assay uses a processed 16° BMD input. The 8° measurement belongs to Figure 5C. See [Figure 5](../../Figure5/revision/README.md).

## Input and analysis

* Figure 4 uses the six RGC calcium channels in `BD_10.xlsx / Sheet1`. S6 uses `BD_16.xlsx / smoothed_repaired`. A second 16° run uses the workbook's `original_reference` sheet to test sensitivity to preprocessing. The processing notes document replacement of an anomalous interval and smoothing around stimulus onset. A recovered earlier Figure 4 Notebook explicitly requests `BD_16.xlsx / Sheet1`. Both the archived workbook and the public workbook have the same SHA-256 and lack a sheet by that name. The archive also includes four files labeled `BD_16_noise1–4`; the record does not establish them as the source used to plot S6. This leaves the original 16° input-to-figure mapping unresolved.
* Each seed (1–10) provides the same connectivity and initial voltages for its control, activation and blocking conditions. The Figure 2 and Figure 4 connection and count tables agree. Connectivity is rounded to three decimals before the original BrainPy draws. Voltage initialization is Normal(−55, 2) mV, the base threshold is −50 mV, and reset is −60 mV. The CUBA synapses, integration step (0.1 ms), notebook step-index clock, input gain (65) and channel multipliers (1,1,1,3,3,1) follow the Whole_OT code.
* Both populations are recorded throughout the 60 s run. A centered 1 s firing-rate kernel gives the per-cell rate of each output population. E and O AUCs integrate that rate over 30–45 s. The fold is calculated within seed and population relative to control. PI is (E AUC − O AUC)/(E AUC + O AUC). All observed sums are positive. The calculation follows Figure 4I's caption and uses the zero-epsilon limit of the Methods equation.
* The historical Notebook sets discrete, type-specific thresholds. The second implementation follows the STAR Methods formula with the public Figure 4 script's subtype-specific scaling, Vth = −50 − 9p/max(p). The paper leaves the numeric gain unspecified. Blocking a class restores its base threshold and retains all of its connections.
* Figure 4G/S6B trace averages use seeds 1–5. Displayed traces share a maximum within each condition and size; physical rates (Hz) are also released. The submission gives no trace-normalization constant. Fold and PI use the original physical rates. Other panels use all 10 paired seeds. Tests follow the caption's two-sided signed-rank comparison, fold against 1 or paired PI against control. The seed is the unit of replication. With ten nonzero differences all in the same direction, the exact two-sided P is 0.001953125, so the original P < 0.001 annotation cannot be reproduced by this test.

## Comparison against the submitted figure

Approximate means read from the submitted axes are in `submitted_plot_estimates.csv`. They have the graphical precision of the published-scale image. Fresh measurements at full precision are in `results/per_seed.csv`. The two columns are kept distinct in `results/original_comparison.csv`.

| Panel | Submitted figure | Complete replay, mean over seeds 1–10 |
|---|---|---|
| 4H/I, 10° | PI ≈ −0.18 control, +0.85 DL, −0.57 SL. DL increases E and decreases O; SL decreases E and increases O. | Notebook PI −0.177, +0.843, −0.620. Table S3 PI −0.177, +0.856, −0.723. All four response-fold directions agree. The original SL/O fold is ≈1.68, compared with 2.06 in the Notebook and 3.08 under Table S3 scaling. |
| 4J, 10° | DL/TPN-E and SL/TPN-O block reverse the corresponding preferences. | Both perturbations give the same qualitative result. The original DL e-TIN/i-TIN block bars read approximately +0.67/+0.83; the Notebook gives approximately +0.84/+0.68. This class-level discrepancy needs the original plot source. |
| S6C/D, 16° | PI ≈ +0.02 control, +0.82 DL, −0.64 SL. | Notebook PI +0.686, +0.968, −0.128. Table S3 PI +0.686, +0.970, −0.282. Both pathways shift in the reported direction, while control already favors E. The original-reference sheet gives Notebook PI +0.658, +0.964, −0.180. |
| S6E, 16° | Under DL activation, blocking the 5-HT action on TPN-E gives negative PI (≈−0.18). | Blocking TPN-E reduces DL bias, but the mean PI stays positive (≈+0.76 using Notebook thresholds). E and O blocks have the strongest subtype-specific effect. |
| 5D, graded | 8° BMD. PI progresses from approximately +0.82 to −0.64 and crosses zero around the central levels. | The repository provides a 10° proxy. Its default combined shifts take a TPN threshold below the −60 mV reset in four of five conditions. PI saturates near +1 for three adjacent levels. These values do not validate the submitted 8° dose-response curve. |

Figure 4G and S6B show both outputs and subtype-specific changes in their time courses. The 10° replay exhibits an onset response and strong offset responses. Detailed sample-by-sample comparison to the submitted curves requires their digital source. Figure 4A–F, S6A and the in vivo Figure 5 panels contain measured anatomy, electrophysiology or calcium data. Figure 5H–J quantify accuracy/SNR under other stimuli.

## Running from a clean checkout

Use `Figure2/requirements_figure2_verified.txt` and a C++ compiler. From the repository root:

```sh
c++ -O3 -ffp-contract=off -shared -fPIC tools/fixed_graph.cpp -o tools/libfixed_graph.so
for seed in 1 2 3 4 5 6 7 8 9 10; do
  python tools/build_figure2_graph.py --seed "$seed" --out "results/graphs/seed_$seed.npz"
done
python Figure4/replay/check_thresholds.py
python Figure4/replay/check_native.py --graph results/graphs/seed_1.npz
python Figure4/replay/flexibility.py --graphs 'results/graphs/seed_{seed}.npz' --out results/bmd/trials --workers 4
python Figure4/replay/flexibility.py --original-16 --graphs 'results/graphs/seed_{seed}.npz' --out results/bmd/original16 --workers 4
python Figure4/replay/summarize.py --trials results/bmd/trials --original16 results/bmd/original16 --out results/bmd/tables
python Figure4/replay/plot_comparison.py --out results/bmd/Flexibility_comparison.pdf
```

The plot command uses the released tables by default. Use `--tables results/bmd/tables` to plot a new run. The release contains 420 primary simulation readouts for 10°/16°, 50 additional 16° preprocessing controls and 50 graded 10° proxy readouts (520 total). Input and graph preparation are deterministic for the pinned environment. Thirty complete 10° trajectories matched the archived independent Figure 2 engine sample for sample at both TPN outputs. Additional BrainPy operator checks passed at all 10,000 tested steps for 10° DL, 16° SL and a saturated graded condition. The 46 Table S3 rows and all seven available component-blocking Notebook cells were checked. The SL e-TIN block leaves the literal SL threshold profile unchanged because that profile has no excitatory-TIN targets.
