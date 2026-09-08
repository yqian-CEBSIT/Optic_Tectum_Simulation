from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
TOOLS_DIR = SCRIPT_DIR
sys.path.insert(0, str(TOOLS_DIR))

from generate_figure3_ablation_recovery import ablate, validate_ablation  # noqa: E402
from snn_tasks import run_snr_task  # noqa: E402
from statistical_reporting import benjamini_hochberg_adjust, exact_paired_wilcoxon  # noqa: E402


NOISE_INPUTS = {
    "looming": {0.01: "NLooming001.xlsx", 0.05: "NLooming005.xlsx"},
    "smd": {0.01: "NSD001.xlsx", 0.05: "NSD005.xlsx"},
}
TARGET_PREFIX = {"looming": "tpn_e", "smd": "tpn_o"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full 44-TIN single-morphotype SNN ablation screen for Figure 3 reviewer controls."
    )
    parser.add_argument("--figure3-dir", type=Path, default=REPO_ROOT / "Figure3")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--stimuli", nargs="+", choices=sorted(NOISE_INPUTS), default=sorted(NOISE_INPUTS))
    parser.add_argument("--noise-levels", type=float, nargs="+", default=[0.01, 0.05])
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--noise-floor-auc", type=float, default=1.0)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--max-tasks-per-worker", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def noise_token(value: object) -> str:
    return str(value).replace(".", "p")


def result_path(output_dir: Path, spec: dict[str, object]) -> Path:
    label = str(spec.get("ablated_label") or "original")
    return output_dir / "results" / (
        f"{spec['stimulus']}__{label}__noise{noise_token(spec['noise_level'])}__seed{int(spec['seed']):03d}.json"
    )


def run_one(spec: dict[str, object]) -> dict[str, object]:
    output_dir = Path(str(spec["output_dir"]))
    destination = result_path(output_dir, spec)
    if destination.exists() and not bool(spec["overwrite"]):
        return json.loads(destination.read_text(encoding="utf-8"))
    destination.parent.mkdir(parents=True, exist_ok=True)

    matrix_path = Path(str(spec["matrix_csv"]))
    input_path = Path(str(spec["input_excel"]))
    neuron_number_path = Path(str(spec["neuron_number_csv"]))
    started = time.monotonic()
    row: dict[str, object] = {
        "stimulus": spec["stimulus"],
        "condition": spec["condition"],
        "ablated_label": spec.get("ablated_label", ""),
        "noise_level": spec["noise_level"],
        "seed": spec["seed"],
        "snn_seed": spec["seed"],
        "matrix_source": spec["matrix_source"],
        "matrix_csv": str(matrix_path),
        "matrix_sha256": sha256(matrix_path),
        "input_excel": str(input_path),
        "input_sha256": sha256(input_path),
        "neuron_number_csv": str(neuron_number_path),
        "neuron_number_sha256": sha256(neuron_number_path),
        "returncode": 1,
    }
    try:
        row.update(
            run_snr_task(
                neuron_number_csv=neuron_number_path,
                connection_csv=matrix_path,
                input_excel=input_path,
                seed=int(spec["seed"]),
                noise_floor_auc=float(spec["noise_floor_auc"]),
            )
        )
        row["returncode"] = 0
    except Exception as exc:  # noqa: BLE001 - failed long-run tasks remain auditable.
        row["error"] = repr(exc)
    row["duration_seconds"] = time.monotonic() - started
    destination.write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def build_matrices(figure3_dir: Path, output_dir: Path, requested_labels: list[str] | None) -> tuple[list[str], Path, dict[str, Path]]:
    source_matrix_path = figure3_dir / "neuron_connections_whole.csv"
    matrix = pd.read_csv(source_matrix_path, index_col=0)
    labels = [label for label in matrix.index.astype(str) if label.startswith(("E_", "I_"))]
    if len(labels) != 44:
        raise SystemExit(f"Expected 44 E_/I_ TIN morphotypes, found {len(labels)}")
    if requested_labels:
        unknown = sorted(set(requested_labels) - set(labels))
        if unknown:
            raise SystemExit(f"Requested labels are not 44-TIN labels: {unknown}")
        labels = [label for label in labels if label in set(requested_labels)]

    matrices_dir = output_dir / "matrices"
    matrices_dir.mkdir(parents=True, exist_ok=True)
    original_path = matrices_dir / "effective_original_matrix.csv"
    matrix.to_csv(original_path)

    matrix_by_label: dict[str, Path] = {}
    for label in labels:
        generated = ablate(matrix, [label])
        validate_ablation(matrix, generated, [label])
        destination = matrices_dir / f"single_ablation__{label}.csv"
        generated.to_csv(destination)
        matrix_by_label[label] = destination
    return labels, original_path, matrix_by_label


def build_specs(
    *,
    args: argparse.Namespace,
    labels: list[str],
    original_path: Path,
    matrix_by_label: dict[str, Path],
) -> list[dict[str, object]]:
    unsupported = [
        value
        for value in args.noise_levels
        if any(value not in NOISE_INPUTS[stimulus] for stimulus in args.stimuli)
    ]
    if unsupported:
        raise SystemExit(f"Unsupported low-noise levels: {unsupported}")

    figure3_dir = args.figure3_dir.resolve()
    output_dir = args.output_dir.resolve()
    common = {
        "neuron_number_csv": str(figure3_dir / "neuron_number.csv"),
        "noise_floor_auc": args.noise_floor_auc,
        "output_dir": str(output_dir),
        "overwrite": args.overwrite,
    }
    baseline_specs = [
        {
            **common,
            "condition": "original",
            "ablated_label": "",
            "matrix_source": "fixed_published_figure3_matrix",
            "stimulus": stimulus,
            "noise_level": noise,
            "seed": seed,
            "matrix_csv": str(original_path),
            "input_excel": str(figure3_dir / NOISE_INPUTS[stimulus][noise]),
        }
        for stimulus in args.stimuli
        for seed in args.seeds
        for noise in args.noise_levels
    ]
    ablation_specs = [
        {
            **common,
            "condition": "single_tin_ablation",
            "ablated_label": label,
            "matrix_source": "single_44_tin_morphotype_ablation",
            "stimulus": stimulus,
            "noise_level": noise,
            "seed": seed,
            "matrix_csv": str(matrix_by_label[label]),
            "input_excel": str(figure3_dir / NOISE_INPUTS[stimulus][noise]),
        }
        for stimulus in args.stimuli
        for label in labels
        for seed in args.seeds
        for noise in args.noise_levels
    ]
    return baseline_specs + ablation_specs


def summarize_results(output_dir: Path, results: list[dict[str, object]], labels: list[str]) -> None:
    data = pd.DataFrame(results).sort_values(["condition", "stimulus", "ablated_label", "seed", "noise_level"])
    data.to_csv(output_dir / "full44_morphotype_screen_seed_level.csv", index=False)
    if (data["returncode"] != 0).any():
        failures = data[data["returncode"] != 0]
        failures.to_csv(output_dir / "full44_morphotype_screen_failures.csv", index=False)
        raise SystemExit("At least one full-44 SNN task failed; inspect full44_morphotype_screen_failures.csv.")

    baseline = data[data["condition"] == "original"].copy()
    screen = data[data["condition"] == "single_tin_ablation"].copy()
    baseline.to_csv(output_dir / "full44_original_baseline_seed_level.csv", index=False)
    screen.to_csv(output_dir / "full44_single_ablation_seed_level.csv", index=False)

    baseline_metrics = baseline[["stimulus", "noise_level", "seed", "tpn_e_snr", "tpn_o_snr"]].rename(
        columns={"tpn_e_snr": "original_tpn_e_snr", "tpn_o_snr": "original_tpn_o_snr"}
    )
    paired = screen.merge(baseline_metrics, on=["stimulus", "noise_level", "seed"], validate="many_to_one")
    for stimulus, prefix in TARGET_PREFIX.items():
        mask = paired["stimulus"] == stimulus
        paired.loc[mask, "target_snr"] = paired.loc[mask, f"{prefix}_snr"]
        paired.loc[mask, "original_target_snr"] = paired.loc[mask, f"original_{prefix}_snr"]
    paired["target_snr_fold_vs_original"] = paired["target_snr"] / paired["original_target_snr"]
    paired["target_snr_loss_fraction"] = 1.0 - paired["target_snr_fold_vs_original"]
    paired.to_csv(output_dir / "full44_morphotype_screen_paired.csv", index=False)

    # Noise levels are repeated measurements within a seed.  Summarize them
    # separately and average within seed before inference so the two noise
    # conditions are not counted as independent simulation replicates.
    by_noise_rows: list[dict[str, object]] = []
    for (stimulus, noise_level, label), group in paired.groupby(
        ["stimulus", "noise_level", "ablated_label"], sort=True
    ):
        losses = group["target_snr_loss_fraction"].to_numpy(dtype=float)
        test = exact_paired_wilcoxon(losses, np.zeros_like(losses))
        sd = float(np.std(losses, ddof=1)) if len(losses) > 1 else np.nan
        sem = sd / np.sqrt(len(losses)) if len(losses) > 1 else np.nan
        by_noise_rows.append(
            {
                "stimulus": stimulus,
                "noise_level": noise_level,
                "ablated_label": label,
                "seed_n": int(group["seed"].nunique()),
                "mean_loss_fraction": float(np.mean(losses)),
                "median_loss_fraction": float(np.median(losses)),
                "std_loss_fraction": sd,
                "sem_loss_fraction": sem,
                "ci95_loss_fraction": 1.96 * sem if np.isfinite(sem) else np.nan,
                "p_value_vs_zero": test.pvalue,
                "n_nonzero_differences": test.n_nonzero,
                "wilcoxon_method": test.method,
                "positive_loss_fraction": float(np.mean(losses > 0)),
            }
        )
    by_noise = pd.DataFrame(by_noise_rows)
    by_noise["q_value_bh"] = np.nan
    for _, indexes in by_noise.groupby(["stimulus", "noise_level"]).groups.items():
        by_noise.loc[indexes, "q_value_bh"] = benjamini_hochberg_adjust(
            by_noise.loc[indexes, "p_value_vs_zero"]
        )
    by_noise.to_csv(output_dir / "full44_morphotype_screen_summary_by_noise.csv", index=False)

    seed_average = (
        paired.groupby(["stimulus", "ablated_label", "seed"], as_index=False)
        .agg(
            target_snr_loss_fraction=("target_snr_loss_fraction", "mean"),
            target_snr_fold_vs_original=("target_snr_fold_vs_original", "mean"),
            noise_level_count=("noise_level", "nunique"),
        )
    )
    seed_average.to_csv(output_dir / "full44_morphotype_screen_seed_averaged.csv", index=False)

    independent_rows: list[dict[str, object]] = []
    for (stimulus, label), group in seed_average.groupby(["stimulus", "ablated_label"], sort=True):
        losses = group["target_snr_loss_fraction"].to_numpy(dtype=float)
        test = exact_paired_wilcoxon(losses, np.zeros_like(losses))
        sd = float(np.std(losses, ddof=1)) if len(losses) > 1 else np.nan
        sem = sd / np.sqrt(len(losses)) if len(losses) > 1 else np.nan
        independent_rows.append(
            {
                "stimulus": stimulus,
                "ablated_label": label,
                "seed_n": int(group["seed"].nunique()),
                "noise_levels_per_seed": int(group["noise_level_count"].min()),
                "mean_loss_fraction": float(np.mean(losses)),
                "median_loss_fraction": float(np.median(losses)),
                "std_loss_fraction": sd,
                "sem_loss_fraction": sem,
                "ci95_loss_fraction": 1.96 * sem if np.isfinite(sem) else np.nan,
                "p_value_vs_zero": test.pvalue,
                "n_nonzero_differences": test.n_nonzero,
                "wilcoxon_method": test.method,
                "positive_loss_fraction": float(np.mean(losses > 0)),
            }
        )
    independent = pd.DataFrame(independent_rows)
    independent["q_value_bh"] = np.nan
    for _, indexes in independent.groupby("stimulus").groups.items():
        independent.loc[indexes, "q_value_bh"] = benjamini_hochberg_adjust(
            independent.loc[indexes, "p_value_vs_zero"]
        )
    independent.to_csv(
        output_dir / "full44_morphotype_screen_summary_independent_seeds.csv", index=False
    )

    ranked_seeds = seed_average.copy()
    ranked_seeds["rank_largest_snr_loss"] = ranked_seeds.groupby(["stimulus", "seed"])[
        "target_snr_loss_fraction"
    ].rank(method="average", ascending=False)
    rank_stability = (
        ranked_seeds.groupby(["stimulus", "ablated_label"], as_index=False)
        .agg(
            seed_n=("seed", "nunique"),
            median_rank=("rank_largest_snr_loss", "median"),
            rank_q25=("rank_largest_snr_loss", lambda values: float(np.quantile(values, 0.25))),
            rank_q75=("rank_largest_snr_loss", lambda values: float(np.quantile(values, 0.75))),
            top4_frequency=("rank_largest_snr_loss", lambda values: float(np.mean(values <= 4))),
            top10_frequency=("rank_largest_snr_loss", lambda values: float(np.mean(values <= 10))),
        )
        .sort_values(["stimulus", "median_rank", "ablated_label"])
    )
    ranked_seeds.to_csv(output_dir / "full44_morphotype_screen_ranks_by_seed.csv", index=False)
    rank_stability.to_csv(output_dir / "full44_morphotype_screen_rank_stability.csv", index=False)

    ranking = (
        seed_average.groupby(["stimulus", "ablated_label"])["target_snr_fold_vs_original"]
        .agg(["count", "mean", "std"])
        .reset_index()
        .sort_values(["stimulus", "mean", "ablated_label"])
    )
    ranking["target_snr_loss_fraction"] = 1.0 - ranking["mean"]
    ranking["rank_largest_snr_loss"] = ranking.groupby("stimulus")["mean"].rank(method="first").astype(int)
    ranking["label_scope"] = np.where(ranking["ablated_label"].str.startswith("E_"), "eTIN", "iTIN")
    ranking.to_csv(output_dir / "full44_morphotype_screen_ranking.csv", index=False)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "screen_scope": "44 E_/I_ TIN morphotypes",
        "labels": labels,
        "n_labels": len(labels),
        "ranking_rule": "lowest target_snr_fold_vs_original has largest SNR loss",
        "paired_outputs": "full44_morphotype_screen_paired.csv",
        "independent_unit": "SNN seed; noise levels are repeated measurements within seed",
        "primary_inference": "full44_morphotype_screen_summary_independent_seeds.csv",
        "per_noise_inference": "full44_morphotype_screen_summary_by_noise.csv",
        "rank_stability": "full44_morphotype_screen_rank_stability.csv",
        "multiple_testing": "Benjamini-Hochberg FDR within each stimulus and noise stratum",
    }
    (output_dir / "full44_morphotype_screen_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    if args.noise_floor_auc <= 0:
        raise SystemExit("--noise-floor-auc must be positive")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    labels, original_path, matrix_by_label = build_matrices(args.figure3_dir.resolve(), output_dir, args.labels)
    specs = build_specs(args=args, labels=labels, original_path=original_path, matrix_by_label=matrix_by_label)
    pd.DataFrame(specs).to_csv(output_dir / "full44_morphotype_screen_run_plan.csv", index=False)
    if args.dry_run:
        print(f"Dry run only; planned {len(specs)} tasks: {len(labels)} labels plus original baseline.")
        return

    started = time.monotonic()
    jobs = max(1, min(args.jobs, len(specs)))
    if jobs == 1:
        results = list(map(run_one, specs))
    else:
        context = mp.get_context("spawn")
        with context.Pool(processes=jobs, maxtasksperchild=max(1, args.max_tasks_per_worker)) as pool:
            results = list(pool.imap(run_one, specs))
    summarize_results(output_dir, results, labels)
    elapsed = time.monotonic() - started
    print(f"Wrote {len(results)} full-44 SNN task outputs to {output_dir} in {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()
