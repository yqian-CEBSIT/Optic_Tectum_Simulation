"""Reproduce the 15 displayed rounds per panel and noise level without resampling.

D and K were selected retrospectively. The seed lock reproduces those examples
and must not be treated as independent confirmation of the selection criterion.
"""
from pathlib import Path
import argparse
import hashlib
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
LOCK = {
    "looming": ("D_selected_seeds.csv", "4a73d1f68ea1bec425ec11ed406370b2e03a6debc7f97e0622be3b5934606b63"),
    "smd": ("DK_frozen_seeds.csv", "398443b9557c762a10f8ad148baf143ea00260fef6f7c40e69e3088fa6f88d93"),
}
KEY = ["task", "nl", "round"]
ARMS = ["no_TIN", "only_e", "only_i"]

def locked_seeds(task):
    filename, expected = LOCK[task]
    path = DATA / "CDJK_selection" / filename
    if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
        raise ValueError(f"Changed seed list: {filename}")
    z = pd.read_csv(path)
    z = z[z.task == task].copy()
    seeds = z.pivot(index=KEY, columns="arm", values="seed")[ARMS]
    if (seeds.isna().any().any() or len(seeds) != 90 or
            set(z.nl) != {0, .01, .05, .1, .2, .5} or
            not seeds.groupby(level="nl").size().eq(15).all()):
        raise ValueError("Expected three independent starts per round and 15 rounds per noise level")
    return seeds

def checked_curves():
    out = pd.read_csv(DATA / "CDJK_accepted_curves.csv")
    for task in LOCK:
        seeds = locked_seeds(task)
        df = pd.read_csv(DATA / f"DK_{task}_by_round.csv")
        actual = df.pivot(index=KEY, columns="arm", values="seed")
        actual["no_TIN"] = df.groupby(KEY).seed_noTIN.first()
        pd.testing.assert_frame_equal(actual[ARMS].sort_index(), seeds.sort_index(), check_dtype=False)
        if not df.groupby(KEY).seed_noTIN.nunique().eq(1).all():
            raise ValueError("Each pair must use its own common no-TIN reference")
        fold = df.raw_SNR / df.raw_SNR_noTIN.replace(0, np.nan)
        np.testing.assert_allclose(fold, df.fold, equal_nan=True, atol=1e-10)
        stats = df.groupby(["arm", "nl"]).fold.agg(["mean", "sem", "count"])
        idx = out.index[(out.task == task) & (out.kind == "family_fold")]
        if len(idx) != 12:
            raise ValueError("Missing D/K rows")
        for i in idx:
            v = stats.loc[(out.at[i, "series"], out.at[i, "nl"])]
            np.testing.assert_allclose(out.loc[i, ["mean","sem","n"]].astype(float),
                                       v.to_numpy(), equal_nan=True, atol=1e-10)
            out.loc[i, ["mean","sem","n"]] = v.to_numpy()
    return out

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", type=Path, help="Optional new output directory for all 540 simulations")
    args = parser.parse_args()
    checked_curves()
    print("Verified 2 tasks x 6 noise levels x 15 rounds x 3 starts. Missing folds remain undefined.")
    if args.rerun:
        args.rerun.mkdir(parents=True, exist_ok=False)
        for task in LOCK:
            for (_, nl, r), row in locked_seeds(task).iterrows():
                for arm in ARMS:
                    seed = int(row[arm])
                    dest = args.rerun / f"{task}_{nl:g}_{r}_{arm}_{seed}.npz"
                    subprocess.run([sys.executable, str(HERE / "replay.py"), "--historical-dk",
                                    "--task",task,"--nl",str(nl),"--arm",arm,"--seed",str(seed),
                                    "--out",str(dest)], check=True)
