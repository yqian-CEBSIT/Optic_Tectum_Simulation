# Optic Tectum Simulation

Code and source data for the computational panels of Figures 1–6. Run the commands below from the repository root. The Excel files supply the calcium inputs. Seed-level tables let you redraw the model panels before running the simulations.

| Figure | Question | Entry point |
|---|---|---|
| 1 | Which RGC inputs favor each TPN pathway? | `python Figure1/figure1_final.py --output results/Figure1` |
| 2 | How does TIN ablation change stimulus-specific accuracy? | `python Figure2/plot_accuracy.py` · [simulate an ablation](Figure2/README_Figure2_verified.txt) |
| 3 and S4 | Which excitatory TIN types contribute to the target response at low noise? | `python Figure3/revision/plot_figure3.py --out results/Figure3` · [paired ablations and S4](Figure3/revision/README.md) |
| 4 | How does 5-HT activation or blocking change output preference for a 10° moving dot? | `python Figure4/replay/draw_figure4j.py --out results/Figure4/4J.pdf` · [other panels and simulations](Figure4/replay/README.md) |
| 5 and S6 | How do graded or stimulus-timed 5-HT inputs affect the two outputs? | `python Figure5/revision/plot_panels.py` · [inputs and simulations](Figure5/revision/README.md) |
| 6 | How do network topology, the connection cutoff, rewiring and 5-HT target assignment affect performance? | `python Figure6/plot_panels.py` · [rerun the controls](Figure6/README.md) |

## Redraw from tables

Install the packages in `requirements_plot.txt` and run `python redraw.py`. The script checks the selected Figure 3 examples and redraws the model results from saved measurements. See [the panel index](MANUSCRIPT_PANEL_MAP.md) for experimental panels and changes in numbering.

## Setup for simulations

Use Python 3.12 and a C++ compiler. Install the verified scientific environment and build the fixed-graph solver once.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements_plot.txt
c++ -O3 -ffp-contract=off -shared -fPIC tools/fixed_graph.cpp -o tools/libfixed_graph.so
```

The reference run used macOS arm64. Figure 1 uses its own verified configuration. Figures 2–6 share the whole-tectum model. Each figure directory specifies its stimulus, analysis window and readout.
