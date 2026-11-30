from __future__ import annotations

import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = ROOT.parent / "Project_code_github_ready"

FILES_TO_COPY = [
    "requirements.txt",
    "README.md",
    "README_GITHUB_BUNDLE.md",
    "MANUSCRIPT_PANEL_MAP.md",
    "tools/notebook_smoke_runner.py",
    "tools/annotate_main_notebooks.py",
    "tools/audit_ablation_confounders.py",
    "tools/audit_snr_helper_alignment.py",
    "tools/five_ht_conventions.py",
    "tools/generate_connectivity_controls.py",
    "tools/generate_figure3_ablation_recovery.py",
    "tools/generate_manuscript_assets.py",
    "tools/generate_matched_ablation_controls.py",
    "tools/prepare_github_bundle.py",
    "tools/prepare_threshold_rewiring_controls.py",
    "tools/public_model_utils.py",
    "tools/whole_ot_model.py",
    "tools/run_connectivity_task_controls.py",
    "tools/run_connectivity_task_replicates.py",
    "tools/run_default_replays.py",
    "tools/run_figure3_recovered_ablation_replicates.py",
    "tools/run_full44_morphotype_snn_screen.py",
    "tools/run_matched_ablation_task_controls.py",
    "tools/run_matched_ablation_task_replicates.py",
    "tools/run_parameter_sensitivity_replicates.py",
    "tools/run_release_examples.py",
    "tools/run_reviewer_controls.py",
    "tools/run_threshold_rewiring_task_replicates.py",
    "tools/snn_tasks.py",
    "tools/statistical_reporting.py",
    "tools/validate_manuscript_assets.py",
    "reviewer_controls/README.md",
    "Figure1/Figure1_TwoPathway.ipynb",
    "Figure1/local_connection_prob.csv",
    "Figure1/figure1_model.py",
    "Figure1/figure1_final.py",
    "Figure1/figure1_config.json",
    "Figure1/README_Figure1_CUBA_final.txt",
    "Figure1/requirements_figure1_verified.txt",
    "Figure1/VERIFIED_ENVIRONMENT.json",
    "Figure1/RELEASE_MANIFEST.json",
    "Figure2/Figure2_Simulation_WholeOT_L.ipynb",
    "Figure2/Figure2_Simulation_WholeOT_S.ipynb",
    "Figure2/Looming_Ex.xlsx",
    "Figure2/SD_Ex.xlsx",
    "Figure2/figure2_native_replay.py",
    "Figure2/neuron_connections_whole_top1_I_ns.csv",
    "Figure2/requirements_figure2_verified.txt",
    "Figure2/README_Figure2_verified.txt",

    "Figure2/neuron_number.csv",
    "Figure2/paper_order_looming.csv",
    "Figure2/paper_order_smd.csv",
    "Figure2/PAPER_ORDER_PROVENANCE.json",
    "Figure2/neuron_connections_whole.csv",
    "Figure2/neuron_connections_whole_ab.csv",
    "Figure2/neuron_connections_whole_cri_L_test.csv",
    "Figure2/neuron_connections_whole_cri_S_test.csv",
    "Figure2/neuron_connections_whole_noncri_L.csv",
    "Figure2/neuron_connections_whole_noncri_S.csv",
    "Figure3/F3_SNR_TIN_all.ipynb",
    "Figure3/figure3_s5_replay.py",
    "Figure3/results/README.md",
    "Figure3/neuron_connections_whole.csv",
    "Figure3/neuron_number.csv",
    "Figure3/NLooming0.xlsx",
    "Figure3/NLooming001.xlsx",
    "Figure3/NLooming005.xlsx",
    "Figure3/NLooming01.xlsx",
    "Figure3/NLooming02.xlsx",
    "Figure3/NLooming05.xlsx",
    "Figure3/NSD0.xlsx",
    "Figure3/NSD001.xlsx",
    "Figure3/NSD005.xlsx",
    "Figure3/NSD01.xlsx",
    "Figure3/NSD02.xlsx",
    "Figure3/NSD05.xlsx",
    "Figure4/F4_BD_Total.ipynb",
    "Figure4/F4_BD_remove.ipynb",
    "Figure4/figure4_bmd_replay.py",
    "Figure4/BD_10.xlsx",
    "Figure4/BD_16.xlsx",
    "Figure4/neuron_number.csv",
    "Figure4/neuron_connections_whole.csv",
    "Figure4/serotonergic_connections.csv",
    "Figure5/figure5_model_replay.py",
    "Figure5/results/README.md",
]

DIRS_TO_COPY = [
    "Figure1/verified_results_20261130",
    "Figure2/verified_results_20261130",
    "reviewer_controls/example_results",
    "reviewer_controls/source_inputs",
    "reviewer_controls/tests",
]


def strip_notebook_outputs(path: Path) -> None:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")


def copy_file(rel_path: str) -> None:
    src = ROOT / rel_path
    dst = BUNDLE_ROOT / rel_path
    if not src.exists():
        raise FileNotFoundError(f"Configured bundle input does not exist: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    if dst.suffix == ".ipynb":
        strip_notebook_outputs(dst)


def copy_dir(rel_path: str) -> None:
    src = ROOT / rel_path
    dst = BUNDLE_ROOT / rel_path
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def write_bundle_readme() -> None:
    target = BUNDLE_ROOT / "README_GITHUB_BUNDLE.md"
    target.write_text(
        "# GitHub-ready bundle\n\n"
        "This bundle contains the curated notebooks, scripts, and input data that are most directly connected to the manuscript figures.\n\n"
        "## Included figure workflows\n\n"
        "- Figure 1 pathway-bias demo\n"
        "- Figure 2 accuracy workflows\n"
        "- Figure 3 robustness workflows\n"
        "- Figure 4 flexibility workflows, defaulting to the 10-degree BMD input\n"
        "- Figure 5 scripted replay for the simulation-supported model panels\n\n"
        "## Notes\n\n"
        "- Notebook outputs were stripped to keep the bundle lighter and cleaner for GitHub.\n"
        "- Raw `.swc` morphology files and manuscript-unrelated benchmark code are intentionally excluded.\n"
        "- `MANUSCRIPT_PANEL_MAP.md` maps manuscript panels to the public code/data files in this release.\n"
        "- Figure 2 includes the baseline, ablated, critical, and non-critical connectivity matrices referenced by the curated notebooks.\n"
        "- Figure 3 includes the calcium-derived noisy-input tables and whole-OT connectivity table used by the robustness analyses.\n"
        "- `Figure3/figure3_s5_replay.py` adds public entry points for the Figure 3/S5 morphotype robustness analyses.\n"
        "- Figure 4 uses the manuscript sign convention for preference index: TPN-E AUC minus TPN-O AUC over their sum.\n"
        "- `Figure4/figure4_bmd_replay.py` implements the manuscript Table S3 threshold-modulation formula.\n"
        "- `Figure5/figure5_model_replay.py` covers the Figure 5 model replay workflow, including the graded BMD bias mode.\n"
        "- Use `tools/notebook_smoke_runner.py` for selected non-Jupyter smoke tests; full simulation cells can take several minutes.\n",
        encoding="utf-8",
    )


def write_gitignore() -> None:
    target = BUNDLE_ROOT / ".gitignore"
    target.write_text(
        "__pycache__/\n"
        ".ipynb_checkpoints/\n"
        "*.pyc\n"
        "*.pdf\n"
        "*.png\n"
        "*.svg\n"
        "*.swc\n"
        "*_exec_*.ipynb\n"
        "*.log\n"
        "reviewer_controls/*\n"
        "!reviewer_controls/README.md\n"
        "!reviewer_controls/example_results/\n"
        "!reviewer_controls/example_results/**\n"
        "!reviewer_controls/source_inputs/\n"
        "!reviewer_controls/source_inputs/**\n"
        "!reviewer_controls/tests/\n"
        "!reviewer_controls/tests/**\n",
        encoding="utf-8",
    )


def main() -> None:
    if ROOT.resolve() == BUNDLE_ROOT.resolve():
        raise RuntimeError(
            "Refusing to prepare a bundle in-place. Run this script from a separate source checkout, "
            "or change BUNDLE_ROOT before running."
        )

    if BUNDLE_ROOT.exists():
        shutil.rmtree(BUNDLE_ROOT)
    BUNDLE_ROOT.mkdir(parents=True, exist_ok=True)

    for rel_path in FILES_TO_COPY:
        copy_file(rel_path)

    for rel_path in DIRS_TO_COPY:
        copy_dir(rel_path)

    write_bundle_readme()
    write_gitignore()
    print(f"Prepared GitHub-ready bundle at {BUNDLE_ROOT}")


if __name__ == "__main__":
    main()
