# Historical reviewer-gap audit

For the current manuscript panels and statistical comparisons, see [Figure 6](../Figure6/README.md).

Date: 10 September 2026

## Decision on additional simulation

No additional long-running simulation is required before revising the manuscript and response letter. The highest-priority computational requests are now covered by paired 15-seed task-level controls with zero failed evaluations:

- connection-threshold and graded-rewiring sensitivity: 210 direct SNN runs;
- seed-matched critical-lesion controls: 120 direct SNN runs;
- dynamics-matched random-reservoir accuracy: 150 direct SNN runs;
- dynamics-matched random-reservoir SNR: 240 new randomized-control runs plus 60 hash-validated biological-original rows, yielding 300 complete comparisons.

These analyses answer the reviewers' main computational questions more directly than generic reservoir benchmarks or a broad parameter sweep. The remaining gaps are claim revision, figure/statistical correction, analysis of existing behavioral recordings where available, and wet-lab validation.

## Final computational conclusions

### Biological recurrence versus matched random recurrence

Only the 44 x 44 TIN recurrent block was changed. RGC inputs, neuron counts, TIN-to-TPN connections, and TPN-E/TPN-O readouts remained fixed. Random controls were scaled to the biological network's signed population-level expected recurrent radius.

- Biological mean accuracy was 0.859 for looming and 0.911 for SMD.
- All four randomized controls increased looming accuracy (means 0.893-0.916) and decreased SMD accuracy (means 0.821-0.860). Every direct accuracy comparison remained significant after Holm correction.
- The biological network therefore shows a stronger balance across the two tasks, but the data do not support unique superiority at every single endpoint.
- For SNR, weight shuffle and degree-preserving shuffle were lower than the biological network at all four prespecified endpoints after Holm correction.
- ER-density was lower for both SMD SNR endpoints, but its looming SNR differences did not survive correction.
- BA differences did not survive correction at any SNR endpoint.

The defensible conclusion is that biological TIN recurrence supports a particular multitask balance and part of the observed noise robustness. The current results do not show that the exact biological graph is the only recurrent architecture capable of good performance.

### Threshold and structural-noise sensitivity

- Rewiring 1%, 2%, 5%, or 10% of the 2 µm TIN block produced no Holm-significant change in either direct accuracy endpoint or the two derived dual-task metrics.
- The 1 µm threshold increased looming accuracy by 0.0278 and reduced SMD accuracy by 0.0395 relative to 2 µm.
- The 4 µm threshold reduced looming accuracy by 0.0560 and increased SMD accuracy by 0.0537 relative to 2 µm.
- Threshold effects are therefore task dependent. The analysis supports tolerance to modest edge rewiring, not invariance to the connection-proximity threshold.

### Critical-lesion confound controls

- The observed critical looming lesion caused a mean accuracy loss of 0.1053, compared with 0.0038 and -0.0016 for the two matched families.
- The observed critical SMD lesion caused a mean accuracy loss of 0.2866, compared with -0.0023 and 0.0007 for the two matched families.
- All four prespecified observed-versus-matched comparisons had exact P = 0.000061 and Holm P = 0.000244.

These results argue against neuron number, out-degree, connection probability, or expected outgoing weight alone explaining the critical-lesion effect. They do not establish a uniquely correct biological routing mechanism beyond the declared matching variables and tolerance.

## Why no further long run was queued

- A random-reservoir BMD run would not resolve the reviewers' main objection. The submitted manuscript does not establish BMD as an ambiguous behavioral stimulus, and the 5-HT implementation is a phenomenological threshold model. More BMD simulations would increase precision within that model without adding the missing behavioral or receptor-level evidence.
- A broad one-factor-at-a-time parameter sweep is lower priority than the completed structural tests. The explicit 1/2/4 µm threshold analysis and 1%-10% rewiring analysis directly address the stated proximity-threshold and structural-noise concern.
- Generic Lorenz, memory-capacity, or additional reservoir benchmarks are unnecessary for this revision. The reviewer explicitly requested comparison on the actual looming/SMD task outputs, which is now complete.
- The legacy top-four Figure 3 e-TIN mechanism should not be reconstructed. The exact historical morphotype identities and ablation matrices were not recoverable with adequate provenance, so new labels cannot legitimately reproduce the old panel or its P values.

## Manuscript and response-letter changes still required

The submitted PDF still contains claims and labels that conflict with the completed audit. The next manuscript version should make all of the following changes.

1. Replace claims of a uniquely superior biological TIN graph with the narrower multitask-balance and endpoint-specific robustness conclusion above.
2. Replace statements that specific TIN morphotypes “ensure” accuracy or “confer” robustness with connectome-derived model-prediction language unless direct in vivo validation is added.
3. Remove “context-dependent visuomotor flexibility,” “ambiguous stimulus,” and “neutral stimulus” claims for BMD. Use “stimulus-selective/model-predicted pathway bias” unless internal state and BMD behavior are measured directly.
4. Remove or clearly label global activation of all RGCs as a schematic model stress test. It should not serve as the biological justification for adding the TIN layer.
5. Remove legacy `P < 0.001` labels for analyses with 10 paired simulation seeds. The minimum attainable exact two-sided P at n = 10 is 0.001953. Do not retain inferential labels for the unrecoverable top-four Figure 3 ablations.
6. Regenerate all random-reservoir numbers in the response letter from the committed `connectivity_accuracy_n15_*` and `connectivity_snr_n15_*` tables. Earlier draft response numbers predate the final dynamics-matched reruns and must not be reused.
7. State that TPN-E and TPN-O are fixed anatomical readouts and that no supervised readout training was performed.
8. State the pairing unit, exact Wilcoxon procedure, multiplicity family, SNR definition, and the distinction between SNN seeds and biological replicates in Results, STAR Methods, legends, and source-data notes.
9. Label experimental and simulated panels consistently as “experiment” and “model,” and increase text size in Figures 2F, 2I, 3E, 3L, 4D, S2, S3, and S5.
10. Add brief reader-facing definitions of ER, BA, degree distribution, perturbation decay, and fading memory.
11. Add the requested limitations: linear calcium-to-current conversion, the simplified threshold-only 5-HT model, nonselective bath 5-HT action, missing extra-tectal pathways, and lack of direct TIN/TPN perturbation.

## Experimental and existing-data work still open

These items cannot be replaced by additional SNN runs.

### Highest priority

- Validate the exact looming and SMD stimuli behaviorally in the same rig, or cite a same-lab dataset using the same setup. If neither is available, soften the claim that the stimuli produce exclusive escape and approach outputs.
- Reanalyze available high-speed behavior beyond distance to the screen: peak velocity, tail-bend/C-start-like kinematics, turn angle, heading, and stimulus-relative trajectory where the recordings permit it.
- Complete the free-swimming STAR Methods with arena and screen dimensions, trial and stimulus duration, open-loop versus closed-loop triggering, and the definition of visual angle as fish-to-screen distance changes.
- Provide same-preparation behavior for 10° BMD if “ambiguous” or “intermediate” behavior is retained. Otherwise describe BMD only as a large moving-dot input used for a model pathway-bias test.

### Valuable if existing data are available

- Expand 5-HT functional profiling across SMD, BMD, looming, gratings, flashes, and luminance ramps. If the battery is incomplete, describe the present cells as visually responsive rather than fully target selective.
- Compare critical and morphologically similar noncritical TINs using laminar input/output placement, directed connectivity, synaptic sign, and recurrent context in a source-data table or schematic.
- Document how dendritic and axonal compartments were assigned for non-stratified TINs, including features, validation, and manual curation.

### Future work rather than a current-revision requirement

- Direct morphotype-specific TIN perturbation or TPN-E/TPN-O recording during TIN or 5-HT manipulation, because selective molecular access is currently unavailable.
- Controlled pre/post-ablation embedded behavior with simultaneous TPN imaging.
- Mesoscopic-atlas or iBrAVE validation of hypothalamic/internal-state inputs to the pretectal 5-HT populations.
- Receptor- and compartment-specific serotonergic modeling after the necessary biological measurements exist.

## Files that should drive the revision

- `example_results/connectivity_accuracy_n15_summary.csv` and `connectivity_accuracy_n15_paired_stats.csv`
- `example_results/connectivity_snr_n15_summary.csv` and `connectivity_snr_n15_paired_stats.csv`
- `example_results/threshold_rewiring_n15_summary.csv` and `threshold_rewiring_n15_paired_stats.csv`
- `example_results/matched_ablation_n15_summary.csv` and `matched_ablation_n15_paired_stats.csv`
- `source_inputs/archived_original_snr_n15.csv` for the hash-validated biological SNR baseline provenance

The submitted PDF and older response drafts are historical inputs for this audit. Their numerical and interpretive statements should not override the committed final tables.
