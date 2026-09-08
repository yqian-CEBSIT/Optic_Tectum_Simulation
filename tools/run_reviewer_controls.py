from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all lightweight reviewer-control matrix utilities.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument("--match-tries", type=int, default=5000, help=argparse.SUPPRESS)
    parser.add_argument("--matched-population-tolerance", type=float, default=0.25)
    parser.add_argument("--matched-strength-tolerance", type=float, default=0.25)
    parser.add_argument(
        "--behavior-data",
        type=Path,
        default=None,
        help="Optional real BMD behavior CSV/XLSX to validate with audit_bmd_behavior_data.py.",
    )
    parser.add_argument(
        "--skip-snr-alignment",
        action="store_true",
        help="Skip the lightweight module-vs-notebook SNR helper alignment audit.",
    )
    parser.add_argument(
        "--skip-bmd-behavior-audit",
        action="store_true",
        help="Skip writing the BMD behavior template/status audit.",
    )
    return parser.parse_args()


def run(script: Path, *args: str) -> None:
    command = [sys.executable, str(script), *args]
    print("Running", " ".join(command))
    subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    tools = Path(__file__).resolve().parent
    run(tools / "generate_connectivity_controls.py", "--seed", str(args.seed))
    run(tools / "audit_ablation_confounders.py")
    run(
        tools / "generate_matched_ablation_controls.py",
        "--seed",
        str(args.seed),
        "--replicates",
        str(args.replicates),
        "--population-relative-tolerance",
        str(args.matched_population_tolerance),
        "--out-probability-relative-tolerance",
        str(args.matched_strength_tolerance),
        "--out-weight-relative-tolerance",
        str(args.matched_strength_tolerance),
    )
    if not args.skip_snr_alignment:
        default_snr_summary = (
            tools.parent
            / "reviewer_controls"
            / "connectivity_task_runs"
            / "connectivity_task_summary_with_relative.csv"
        )
        if default_snr_summary.exists():
            run(tools / "audit_snr_helper_alignment.py")
        else:
            print(
                "Skipping SNR helper alignment: run the module and notebook task "
                "summaries first, or invoke audit_snr_helper_alignment.py with explicit paths."
            )
    if not args.skip_bmd_behavior_audit:
        bmd_args = [str(tools / "audit_bmd_behavior_data.py")]
        if args.behavior_data is not None:
            bmd_args.extend(["--behavior-data", str(args.behavior_data)])
        run(Path(bmd_args[0]), *bmd_args[1:])


if __name__ == "__main__":
    main()
