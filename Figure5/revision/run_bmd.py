"""Recompute Figure 5D and S6B–E from the updated 16-degree input."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "Figure4/replay"))
from flexibility import drive, rates, rgc_events, simulate
from check_thresholds import read_thresholds
from build_figure2_graph import build

# The 16° model input uses layer gains fitted to S6D/E at 30–45 s
# (SO/S12 ×1.33, S34/S56 ×0.75) plus small trace differences from that fit.
# Figure4/BD_16.xlsx retains the pre-fit traces and the original reference.
BOOK = HERE / "inputs/BD_16.xlsx"
DRIVES = [(1, 0), (.75, .25), (0, 0), (.25, .75), (0, 1)]
BLOCKS = ["none", "TPN_E", "TPN_O", "e_TIN", "i_TIN"]
POP = pd.read_csv(ROOT / "Figure4/neuron_number.csv")

def conditions():
    normal, dl, sl = [read_thresholds("F4_BD_Total.ipynb", i, POP.Type) for i in (3,13,9)]
    modes = {}
    for idx, (a, b) in enumerate(DRIVES):
        modes["5D",str(idx),"none"] = normal + a*(dl-normal) + b*(sl-normal)
    for label, active in [("DL", dl), ("SL", sl)]:
        for block in BLOCKS:
            mask = POP.Type.str.startswith({"e_TIN":"E_", "i_TIN":"I_"}.get(block,block))
            modes["S6E",label,block] = np.where(mask,normal,active)
    return modes

def run_seed(seed, graph, inputs, modes, raw_dir):
    np.testing.assert_array_equal(np.diff(graph["bounds"]),POP.number)
    events = rgc_events(graph,inputs)
    cache, traces, measurements, timecourses = {}, {}, [], []
    for (panel, mode, block), v in modes.items():
        key = v.tobytes()
        if key not in cache:
            counts = simulate(graph,events,v)
            hz = rates(counts,POP.number.values[-2:])
            e,o = .0001*hz[300000:450000].sum(axis=0)
            assert min(e,o)>0
            cache[key] = (e,o,(e-o)/(e+o),sha256(counts.tobytes()).hexdigest())
            traces[f"{panel}_{mode}_{block}"] = counts
            if seed<=5 and panel=="5D" and mode in ("0","2","4"):
                trace = pd.DataFrame(hz.reshape(600,1000,2).mean(axis=1),columns=["TPN_E_Hz","TPN_O_Hz"])
                trace["time_from_onset_s"] = (np.arange(600)+.5)/10-30
                trace["condition"] = {"0":"DL","2":"Normal","4":"SL"}[mode]
                timecourses.append(trace)
        measurements.append((seed,panel,mode,block,*cache[key]))
    if raw_dir is not None:
        np.savez_compressed(raw_dir/f"bmd_seed{seed:02d}.npz",**traces)
    return measurements,timecourses

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--workbook",type=Path,default=BOOK)
    ap.add_argument("--graphs",help="Optional verified Figure 2 graph path with {seed:03d}")
    ap.add_argument("--raw-dir",type=Path)
    ap.add_argument("--workers",type=int,default=3)
    args = ap.parse_args()
    data = pd.read_excel(args.workbook, sheet_name="smoothed_repaired", header=None)
    # Verify the time and calcium matrix independently of Excel formatting.
    if sha256(data.to_numpy(dtype="<f8").tobytes()).hexdigest() != "892aaddc1a5f66b5a2f793a4e3c136ff320460555b8ba49e8456c70dc4325d43":
        raise ValueError("Figure 5D requires the fitted 16° matrix")
    args.out.mkdir(parents=True,exist_ok=True)
    if args.raw_dir is not None:
        args.raw_dir.mkdir(parents=True,exist_ok=True)
    inputs = drive(16,"smoothed_repaired",workbook=args.workbook)
    modes = conditions()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = []
        for seed in range(1,11):
            if args.graphs:
                with np.load(args.graphs.format(seed=seed)) as archive:
                    graph = dict(archive)
            else:
                graph = build(seed)
            jobs.append(pool.submit(run_seed,seed,graph,inputs,modes,args.raw_dir))
        results = [job.result() for job in jobs]
    data = pd.DataFrame([row for rows,_ in results for row in rows],columns=[
        "seed","panel","mode","block","E_AUC","O_AUC","PI","counts_sha256"])
    assert len(data)==150 and not data.duplicated(["seed","panel","mode","block"]).any()
    normal = data.query("panel=='5D' and mode=='2'").set_index("seed")
    for pop in ["E","O"]:
        data[pop+"_fold"] = data[pop+"_AUC"]/data.seed.map(normal[pop+"_AUC"])
    data.to_csv(args.out/"BMD_per_seed.csv",index=False)
    timecourses=pd.concat([tr for _,ts in results for tr in ts])
    means=timecourses.groupby(["condition","time_from_onset_s"])[["TPN_E_Hz","TPN_O_Hz"]].mean()
    means.to_csv(args.out/"S6B_mean_traces.csv")

if __name__=="__main__":
    main()
