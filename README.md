# Optic tectum simulations

This repository contains the code and data used to reproduce the simulations in *A tectal reservoir implements adaptive visuomotor transformation via serotonergically coordinated push-pull-like mechanisms*.

## Run a simulation

Use Python 3.12 and a C++17 compiler. Figures 1–6 use `c++` by default, or `cl` from an x64 Visual Studio developer shell on Windows. Set `CXX` to override the compiler. From the repository root, run the following commands for Figure 1.

```bash
python -m pip install -r requirements.txt
python Figure1/run.py
```

For the other figures, replace `Figure1` with `Figure2` through `Figure6`. Each script writes to `results/Source_data.xlsx` and replaces only its own output sheets. The reference [source data](Source_data.xlsx) in the repository root are unchanged.

## Figure 3

Run `python Figure3/run.py DK 15` to reproduce panels D and K. Each task and noise level uses the 15 seed triplets in `Figure3/inputs.xlsx` (sheet `seeds`). The columns give the task index, noise level, round ID and seeds for the no-TIN, e-TIN-only and i-TIN-only networks. The script uses these fixed rounds directly.

For each round, divide the target SNR by that of the corresponding no-TIN network. The baseline and stimulus windows each last 15 s. The minimum denominator for SNR is one spike across the population. Plot the mean and SEM of the defined ratios in `3DK`. At SMD noise level 0.5, the reference SNR is zero in every round, so both ratios are undefined.

The `CJ`, `EL` and `FM` options run the other Figure 3 analyses. `EL` also covers Figure S4. The Figure 5 script includes the Figure S6 simulations.

## Model timing

The full-network solver uses 0.1 ms time steps. After a spike, the membrane potential stays at reset for the next five steps (0.5 ms). Figure 1 uses BrainPy's separate feedforward model.

The simulation code is distributed under the [MIT License](LICENSE).
