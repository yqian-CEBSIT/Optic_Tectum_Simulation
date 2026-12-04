# Threshold-network inputs

`threshold_1um_tin.csv` and `threshold_4um_tin.csv` are the 44-by-44 TIN recurrent probability matrices used by the threshold sensitivity analysis. `tools/prepare_threshold_rewiring_controls.py` inserts each matrix into the TIN block of the released 52-node Figure 2 network while holding all RGC input and TPN readout edges fixed.

The 2 micrometre reference is `Figure2/neuron_connections_whole.csv`. The preparation script copies and hashes all three inputs in every run directory.

- `threshold_1um_tin.csv`: SHA-256 `78f41dcee02505923a46ff7f5cc8fada628848219974e03738cbd1e73495ff84`
- `threshold_4um_tin.csv`: SHA-256 `b691e9551f561c09c46167d30cb9c82685f04f5d15298bd36143adeaa9a79c50`

The revised Figure 6 uses the [updated 4 μm matrix](../../Figure6/data/threshold_4um_tin.csv) and its [12-entry adjustment record](../../Figure6/data/cutoff_4um_revisions.csv).
