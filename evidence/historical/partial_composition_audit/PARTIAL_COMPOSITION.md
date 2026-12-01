# Partial composition diagnostic (exploratory)

Apply on top of Phase 5, not as a replacement repository. The previous 80% complete-coverage gate failed on 7/10 specimens. Do not characterize this as passing that gate. The new estimand retains all image-eligible regions and all transcript counts, and uses the author labels where available, with an explicit unknown category. Unknown fractions in focal and neighboring tiles are separately modeled, because RNA-QC selection can itself convey information about measurement depth. This is not a full composition adjustment, causal inference, or a deployable image-only model. No external expression data are needed. Do not alter the original labels or patient partitions. Obtain real reviewer approval before running. Use the same registries and configuration as Phase 5.

```bash
python -m pytest -q tests/test_partial_composition.py tests/test_nuclear_patches.py tests/test_matched_views.py tests/test_final.py
# Set REVIEWER to actual reviewer identity; do not invent it.
: "${REVIEWER:?Set actual reviewer identifier}"
python scripts/attach_reviewed_cell_types.py \
  --manifest datasets/human/manifest.json \
  --labels annotations/reviewed.csv \
  --config configs/human_nuclear.yaml \
  --out datasets/human/partial_composition \
  --source 'Yip et al. Zenodo 10.5281/zenodo.23407085 per_sample_cells_spe.rds; RNA-QC selected SingleR labels' \
  --reviewer "$REVIEWER" --min-coverage 0 --partial-diagnostic
MANIFEST=datasets/human/partial_composition/manifest.json \
CONFIG=datasets/human/partial_composition/config.yaml \
REGISTRY=resources/shared336_registry.json \
OUT=runs/human_partial_composition336 \
bash scripts/run_human_nuclear.sh
MANIFEST=datasets/human/partial_composition/manifest.json \
CONFIG=datasets/human/partial_composition/config.yaml \
REGISTRY=resources/development5001_registry.json \
OUT=runs/human_partial_composition5001 \
bash scripts/run_human_nuclear.sh
```

The zero threshold applies only to this explicit partial diagnostic; it is not evidence that any slide has complete labels. A slide with no labels still fails. Every region uses the same count target and geometry. Six additional matched MAE-optimized boosted variants compare geometry + annotation availability (two unknown fractions), geometry + partial composition (local and ring fractions for all labels including unknown), and each with regional or combined nuclear morphology. Annotation-dependent variants are withheld from image-only prediction. Common measured support is checked for every emitted variant. Negative or positive gains are descriptive in this development cohort. A high gain from availability alone is compatible with technical confounding, not proof of it; label-associated gain is not evidence of cell-state recovery. RNA-based labels may use the targets themselves. Obtain independent labels or target-excluded annotation before stronger claims. Do not exclude low-coverage MM-2. No confirmatory statistical test is proposed on these reused development folds. Three external NDMM samples cannot achieve p < .05 in the specified exact sign test.

Return `datasets/human/partial_composition/{coverage.csv,provenance.json}`, each run's `train.log`, `folds.json`, `run.json`, `oof_patient_metrics.csv`, `oof_spatial_patient_metrics.csv`, `oof_recoverability.csv`, `oof_summary.csv`, `oof_spatial_summary.csv`, `prediction.sha256`, and the local verification JSON from the existing `verify_prediction_export.py`. Do not truncate binary files. No new therapeutic data were included in the submitted archives; obtain patient linkage, drug-specific response, expression data, and assay metadata before drug-signature development.

Verification: 14 relevant offline tests passed (8 partial/nuclear/matched + 6 final). Actual human training was not executed here.
