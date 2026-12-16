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

In Figure 5J–K, the left axes show `normalized_response` with and without activation. The right axes show `snr_gain` (on/off, paired by seed and noise level). Points and error bars show the mean ± SEM across five networks.

Each figure folder contains a script and its input data. The scripts write results to `results/Source_data.xlsx`. The [source data](Source_data.xlsx) in the repository root are provided for comparison.
