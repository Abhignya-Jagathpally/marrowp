# Multiscale molecular program learning: research contract

## Scope and source

Primary hypothesis: held-out specimen morphology adds information about the original Wnt/adhesion gene-set abundance at 30 µm beyond target-excluded lineage composition and spatial position. Original cohort: 21 Xenium trephines (4 controls, 2 MGUS, 5 SMM, 10 NDMM), GSE299193. DAPI and Xenium-assigned centroids are a paired-assay experiment, not independent microscopy deployment. Do not substitute the 336-gene universe, single-marker atlas or drug-response labels. Fixed panel-restricted targets: Wnt core 8/10, adhesion/survival 7/8, stress/survival 5/6, T-cell immunoregulation 7/8, cytotoxicity 12/17. Their combined Wnt/adhesion union is 15/18. Original registry and panel audit are in `marrow/biology/screen/`; neither gene-set abundance nor inferred maps establish pathway activation, causation or actual treatment resistance.

Historical v3 reported median r=0.478 for a learned Wnt-seeded factor and r=0.338 for fixed Wnt/adhesion. The learned dictionary was fitted on all specimens and its stable backbone had one gene; these are exploratory, not clean benchmarks. See https://github.com/abhignyaj22-crypto/CSCE-6810/blob/d73b5e11cc33a20a03363d1b3caf03b1e9f72cba/docs/DESIGN_V3.md and the saved v3 results. Restore the original fixed registry first. A learned NMF dictionary, if used later, must be fit and labeled inside training folds; reject anchor drift and align components using training data only.

## Mathematical design

Let X_ig be integer counts; U the frozen 5001 genes; A_s(i) the center (s=0), all eligible cells within 30 µm or within 64 µm radius. The wider 64 µm radius is a new exploratory design choice, not the former 128 µm square. Use the same complete neighbor universe across all variants, before sampling centers. Let c_isp = sum_{j in A_s(i),g in G_p} X_jg and d_is = sum_{j in A_s(i),g in U} X_jg. Then p_isp=c_isp/d_is and y_isp=log(1+10000 p_isp); d=0 is missing. Five atomic sets are disjoint. The Wnt/adhesion union is computed from the sum of the two fractions, not a separate unconstrained output. No expression is used to choose an image patch at inference. The screen preserves complementary transcript splits across overlapping neighborhoods. Split-half correlations are technical repeatability, not a prediction ceiling.

**Contrastive alignment.** For each scale, learn normalized image embedding z_i and molecular embedding q_i from paired image features and molecular program vectors using symmetric masked InfoNCE. logit_ij=z_i·q_j/tau; the diagonal is positive and same-patient off-diagonal pairs are excluded from the denominator. This avoids treating overlapping same-patient observations as negatives. This is CLIP-style image–RNA alignment, not a claim to use text or pretrained CLIP weights. Cross-patient negatives may encode stage/batch shortcuts; future human batches must balance patient and disease stage, test same-stage negatives and compare to within-patient nonoverlapping matched negatives. Current smoke batches are full-batch synthetic. At deployment the molecular encoder is not called.

**Conditional distribution.** Let p_0=1−sum_p p_p and h_p=log((p_p+eps)/(p_0+eps)). Fit training-fold means and standard deviations only. Jointly model the 3×5 latent coordinates (15 dimensions) per anchor. Decode with a reference-coordinate softmax, undo additive smoothing and enforce the simplex; derive the Wnt/adhesion union. This constrains within-scale molecular proportions; it does not enforce exact cross-center or nested count consistency. Future work should model a jointly sampled nonoverlapping atomic spatial block, then aggregate counts (including predicted depth or explicit conditional denominator) into overlapping supports. Do not pretend independent per-anchor noise produces coherent whole-slide realizations.

**MeanFlow.** Data z0, standard normal noise z1, z_t=(1−t)z0+t z1, conditional velocity v=z1−z0. Average velocity u(z_t,r,t|c) satisfies u=v−(t−r)(∂_t u+J_z u v) for fixed r and morphology condition c. Optimize MSE between u_theta and stopgrad[v−(t−r) JVP(u_theta;v,0,1)]. Sample z0hat=z1−u_theta(z1,0,1|c). This is a basic MeanFlow adaptation using an MLP and torch.func.jvp, not an implementation of every original image-generation detail or iMF. A diagonal r=t objective gives instantaneous flow matching; a 16-step Euler sampler provides a matched-head baseline. One network call per draw does not mean one call for all uncertainty samples or one-step training. Compare CRPS, energy score, coverage and width, MAE, Pearson and total runtime/memory. Separate epistemic uncertainty (patient resampling/ensembles) from observed conditional variability; neither is automatically calibrated.

## Parallel workstream boundaries

- biology: registry, paired support, split measurement, no target leakage; deliver fixed targets and explicit per-program coverage.
- contrastive: domain-appropriate DAPI features, matched alignment ablation; retain morphology-only and composition/position controls. Cell-DINO is a candidate, not a validated DAPI checkpoint; assess channel compatibility and licensing. H&E models are later transfer candidates, not assumed fluorescence models.
- meanflow: conditional joint target distribution with Gaussian, deterministic, and multi-step flow-matching baselines; no architecture selection on outer patients. Consider improved MeanFlow only after validating the simpler identity.
- evaluation: patient splits, stage-aware analysis, nested training-only model selection, spatially blocked/shuffled controls, within-lineage state tests, patient-level uncertainty and multiplicity; guard against overlapping neighborhood pseudoreplication.

The four branch implementations have synthetic software tests. The integrated smoke experiment uses 6 synthetic groups, 32 centers/group, 3 scales, 3 folds and 12 model variants, 16 draws, 1296 metric rows. It is NOT a human marrow benchmark. No actual human images or pretrained encoders are used by the smoke. The control features are planted fixture variables, not target-excluded human composition. Training-stage patient balancing, raw image feature cache, independent patient identity, registration documentation, true target-excluded controls, biological program reliability screen, spatial block permutation, calibrated held-out uncertainty, external evaluation, and an actual virtual niche application remain gates. No independent agents were invoked; workstreams were implemented in real local Git worktrees with separate commits and concurrent component testing.

## Prior art and novelty boundary (verified 2026-11-30)

- Yip et al. Blood 2025, https://doi.org/10.1182/blood.2025028896 — paired human marrow spatial assay, biological heterogeneity.
- Ohlstrom et al. bioRxiv 2026, https://doi.org/10.64898/2026.03.23.713195 — niche Wnt/adhesion and immune state hypothesis; preprint, partly reuses Yip data.
- Frenquelli et al. Leukemia 2020, https://doi.org/10.1038/s41375-019-0486-9 — ROR2/WNT5A adhesion evidence, not a clinical resistance label.
- Radford et al. ICML 2021, https://proceedings.mlr.press/v139/radford21a.html — contrastive image–text precedent; adapted to paired morphology–RNA.
- Jaume et al. CVPR 2024 TANGLE, https://openaccess.thecvf.com/content/CVPR2024/html/Jaume_Transcriptomics-guided_Slide_Representation_Learning_in_Computational_Pathology_CVPR_2024_paper.html — slide-expression alignment.
- FineST Nature Communications 2026, https://doi.org/10.1038/s41467-026-70528-7 — nuclei-resolved contrastive fusion and ligand–receptor analysis. Contrastive fine-scale alignment is not novel on its own.
- GHIST Nature Methods 2025, https://doi.org/10.1038/s41592-025-02795-z; sCellST Nature Communications 2026, https://doi.org/10.1038/s41467-025-67965-1 — cell-level H&E inference.
- Cell-DINO PLOS Computational Biology 2025, https://doi.org/10.1371/journal.pcbi.1013828 — self-supervised fluorescence representations; not evidence of generalization to our DAPI marrow.
- Huang et al. ICML 2025 STFlow, https://proceedings.mlr.press/v267/huang25t.html — whole-slide flow matching; compare spatial covariance and efficiency.
- PSSD Bioinformatics 2026, https://doi.org/10.1093/bioinformatics/btag598 — conditional flow matching with spatial-semantic decoupling.
- DriftST preprint July 2026, https://arxiv.org/abs/2607.04740 — one-step histology-to-ST generation; first one-step claim is not defensible.
- GeneFlow preprint November 2026, https://arxiv.org/abs/2611.17899 — further generative ST precedent.
- Geng et al. NeurIPS 2025 MeanFlow, https://arxiv.org/abs/2505.13447; Geng et al. CVPR 2026 improved MeanFlow, https://openaccess.thecvf.com/content/CVPR2026/html/Geng_Improved_Mean_Flows_On_the_Challenges_of_Fastforward_Generative_Models_CVPR_2026_paper.html — algorithmic inspiration. No published human marrow results from this adaptation.
- Prot2Text-V2 https://github.com/ColinFX/Prot2Text-V2 — inspected model/dataset/contrastive classes for organizational inspiration; no source code copied.

## Next human-data gate

Run the restored measurement screen before choosing representation/model architecture:

```sh
python main.py program-screen prepare --sources /absolute/path/to/manifest.json --raw-root /absolute/path/to/CSCE-6810/workspace/raw --out restored_manifest.json
python main.py program-screen screen --manifest restored_manifest.json --out runs/restored_program_screen
```

Add `--download-missing-to datasets/proposal_raw` only if necessary. It retrieves expression/coordinates, not images. Inspect per-specimen 30 µm Wnt/adhesion repeatability, positive denominator support, contributions of each gene, and stage heterogeneity. Original 60 transcript/50 gene QC and all-cell sensitivity are reported separately; low-depth specimens must not be silently removed. The full 21-specimen screen has not yet run. Only then implement/cache matched image features, train nested-fold human models and decide whether a full multiscale conditional generator is justified. Do not reopen Synapse, manual nuclear annotation or clinical response discovery for this phase.
