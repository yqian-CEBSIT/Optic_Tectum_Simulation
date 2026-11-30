Figure2 accepted Notebook definition / 已核验定义 — 2026-11-30

Inputs: Looming_Ex.xlsx and SD_Ex.xlsx, 60 seconds; Gain65, channels(1,1,1,3,3,1), no input shift.
All52 populations = 6RGC +44TIN(20E/24I)+2TPN. Matrix source-target ordering follows neuron_number.csv; probabilities round(3).
CUBA, exp_auto, original Normal(-55,2) initialization and original step-index share.t clock retained for faithful reproduction.
This legacy clock is not a claim of corrected physical5ms refractory timing. F1 has a separate weight33; F2 retains +0.6/-6.7.

Accuracy = A_E/(A_E+A_O) for Looming and A_O/(A_E+A_O) for SMD.
A_E/O are AUCs of 1000ms smoothed mean-per-cell population firing rates, primary window30–45s.
Do not substitute total-population spike counts. There is no shift or favorable-window selection in this release.
All ablations set corresponding input columns and output rows to zero while retaining population counts.
Specific Looming: I_S12/I_SIN; specific SMD: I_S12_S56/I_S12_S56_SGC.
Non-specific means the other42 TIN types. Top1 I_ns is highest whole-population incident connection mass/weight, not highest per-cell degree.
Each condition rebuilds using the same seed; different connector RNG consumption means unchanged individual edges are not guaranteed.

Run native complete replay from any directory:
python Figure2/figure2_native_replay.py --task looming --condition intact --seed 1
python Figure2/figure2_native_replay.py --task smd --condition top1_I_ns --seed 1
Options: --condition intact/no_TIN/specific/nonspecific/top1_I_ns; --output PATH; --steps 10000 is only a1s diagnostic.
Alternatively open the original Figure2_Simulation_WholeOT_L/S.ipynb from the Figure2 directory.
Install requirements_figure2_verified.txt; Notebook additionally needs Jupyter/IPython.

Completed 15-seed result tables are in verified_results_20261130/.
Main means: Looming intact0.869777,noTIN0.604576,specific0.761646,nonspecific0.922905,Top1 I_ns0.868365.
SMD intact0.907276,noTIN0.627152,specific0.642942,nonspecific0.936727,Top1 I_ns0.907359.
Qualitative specificity and H/K response ratios reproduce; Looming intact (~0.87 vs paper~0.91) and non-specific (~0.923 vs~0.88) are not an exact absolute match.
Computational seeds are not biological replicates. Top1 comparisons use paired exact Wilcoxon, four-test Holm correction.
The published tables preserve all15 seeds. Full raw outputs remain in the separately retained local handoff/archive; GitHub includes plotting values and provenance hashes.
replot_from_tables.py in verified_results_20261130 re-exports the accepted Top1 comparison plots without simulation.

The retired cumulative-ablation program and duplicate inputs are removed. F/I display orders are fixed from the supplied manuscript;
the order files alone do not establish reproduction of F/I response magnitudes. The shared model is tools/whole_ot_model.py.
F3 robustness, S4 and S5 are under renewed review and are not validated by this Figure2 release.
