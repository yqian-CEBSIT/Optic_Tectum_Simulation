"""Figure 5I/J. Apply the task-specific 5-HT thresholds only from 15 to 30 s."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/"Figure3/revision"))
from replay import build, drive, rates, rgc_events, simulate

ONSET = 150000
DT_S = .0001
LEVELS = [0., .01, .05, .1]
POP = pd.read_csv(ROOT/"Figure3/neuron_number.csv")

def measure(counts, target):
    sizes = POP.number.to_numpy()[-2:]
    hz = rates(counts,sizes)[:,target]
    baseline = hz[:ONSET].sum()*DT_S
    stimulus = hz[ONSET:].sum()*DT_S
    # In a centered 1-s kernel, early evoked spikes can contribute to the last
    # 0.5 s of the baseline. Compute that overlap directly, retaining the
    # published continuous-trace AUC as the primary measurement.
    t = np.arange(ONSET,ONSET+5000)
    spill = (counts[t,target].astype(np.int64) @ (ONSET+5000-t))*DT_S/sizes[target]
    pre = rates(counts[:ONSET],sizes)[:,target].sum()*DT_S
    np.testing.assert_allclose(baseline,pre+spill,rtol=5e-12,atol=3e-12)
    floor = 1./sizes[target]
    return dict(stimulus_auc=stimulus,baseline_auc=baseline,baseline_pre_only=pre,
        baseline_post_onset_overlap=spill,baseline_floor=floor,
        snr=stimulus/max(baseline,floor),snr_pre_only=stimulus/max(pre,floor))

def pair(seed,graph,task,level,inputs,vector,reference,raw_dir):
    target = int(task=="smd")
    normal = np.full(len(POP),-50.)
    events = rgc_events(graph,inputs)
    control = simulate(graph,events,normal)
    gated = simulate(graph,events,normal,stimulus_onset=ONSET,stimulus_thresholds=vector)
    np.testing.assert_array_equal(control[:ONSET],gated[:ONSET])
    if seed==1 and level==.01:
        np.testing.assert_array_equal(control,simulate(graph,events,normal,stimulus_onset=ONSET,stimulus_thresholds=normal))
        np.testing.assert_array_equal(simulate(graph,events,vector),
            simulate(graph,events,normal,stimulus_onset=0,stimulus_thresholds=vector))
    ref=reference.loc[(task,seed,level,["TPN_E","TPN_O"][target])]
    rows=[]
    for name,counts in [("control",control),("stimulus_only",gated)]:
        m=measure(counts,target)
        if name=="control":
            np.testing.assert_allclose([m["stimulus_auc"],m["baseline_auc"]],
                [ref.stimulus_AUC_per_cell,ref.baseline_AUC_per_cell],rtol=3e-10)
        rows.append(dict(seed=seed,task=task,noise=level,condition=name,
            pre_spike_count=int(counts[:ONSET,target].sum()),
            pre_counts_sha256=sha256(counts[:ONSET].tobytes()).hexdigest(),
            counts_sha256=sha256(counts.tobytes()).hexdigest(),**m))
    if raw_dir is not None:
        np.savez_compressed(raw_dir/f"ij_{task}_seed{seed:02d}_nl{level:g}.npz",control=control,stimulus_only=gated)
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--raw-dir",type=Path)
    ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.raw_dir is not None:
        args.raw_dir.mkdir(parents=True,exist_ok=True)
    ref=pd.read_csv(ROOT/"Figure3/revision/data/CJ_by_seed.csv").set_index(["task","seed","nl","TPN"],verify_integrity=True)
    thresholds=pd.read_csv(ROOT/"Figure4/replay/notebook_thresholds.csv").pivot(
        index="population",columns="profile",values="threshold_mV").loc[POP.Type]
    inputs={(task,level):drive(task,level,False) for task in ["looming","smd"] for level in LEVELS}
    jobs=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for seed in range(1,6):
            graph=build(seed,2,book=ROOT/"Figure3/F3_SNR_TIN_all.ipynb")
            for (task,level),u in inputs.items():
                vec=thresholds[{"looming":"DL_5HT_activation","smd":"SL_5HT_activation"}[task]].values
                jobs.append(pool.submit(pair,seed,graph,task,level,u,vec,ref,args.raw_dir))
        data=pd.DataFrame([r for job in jobs for r in job.result()])
    idx=["task","seed","noise"]
    ctrl=data[data.condition=="control"].set_index(idx,verify_integrity=True)
    for col in ["stimulus_auc","baseline_auc","snr","snr_pre_only"]:
        data[col+"_vs_same_noise_control"]=data[col]/ctrl.loc[pd.MultiIndex.from_frame(data[idx]),col].to_numpy()
    clean=ctrl.xs(0.,level="noise")
    for col in ["stimulus_auc","snr"]:
        data[col+"_vs_clean_control"]=data[col]/clean.loc[pd.MultiIndex.from_frame(data[["task","seed"]]),col].to_numpy()
    assert len(data)==80
    np.testing.assert_allclose(data.snr_pre_only_vs_same_noise_control,data.stimulus_auc_vs_same_noise_control,rtol=1e-11)
    data.to_csv(args.out/"IJ_per_seed.csv",index=False)

if __name__=="__main__":
    main()
