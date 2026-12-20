# Optic tectum simulations

This repository contains the code and data used to reproduce the simulations in *A tectal reservoir implements adaptive visuomotor transformation via serotonergically coordinated push-pull-like mechanisms*.

## Run a simulation

Use Python 3.12 and a C++17 compiler. From the repository root, run the following commands for Figure 1.

```bash
python -m pip install -r requirements.txt
python Figure1/run.py
```

For other figures, replace `Figure1` with `Figure2` through `Figure6`. The Figure 3 and Figure 5 scripts also cover Figures S4 and S6, respectively.

Figure 5D reuses the 10° BMD input from Figure 4 and normalizes each response to equal DL and SL drive (50/50). Figure S6 uses the 16° input and an unmodulated reference.

In Figure 5J–K, lines show `normalized_response` (mean ± SEM across five networks). Values below each noise level show the mean paired `snr_gain` (on/off).

The `3DK` sheet contains the historical simulations selected for the plotted curves, as described in STAR Methods. Undefined ratios are blank and excluded from the mean and SEM.

The scripts for Figures 1–6 write results to `results/Source_data.xlsx`. The [source data](Source_data.xlsx) in the repository root are provided for comparison.

## Figure S3H–K

For the topology analysis, run the following commands from the repository root.

```bash
cd FigureS3
c++ -O3 -std=c++17 -fPIC -shared reach.cpp -o reach.so
python rerun.py
python verify.py
```

The scripts use the 44 TIN morphotypes at 2 μm. Each ordered pair is sampled independently for this analysis. Compare `network_metrics.csv` with sheets `S3H` and `S3K`, and `mean_distribution.csv` with `S3IJ`. The `out_out` column gives source and target out-degree assortativity.
