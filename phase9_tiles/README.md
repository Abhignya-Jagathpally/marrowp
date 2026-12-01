# Phase 9C — segmentation-free molecular recoverability

Additive extension for `marrow_niche_final` (base regional predictor and Xenium reader required). It does not modify previous stages. No manual nuclear annotation, StarDist, Synapse or nuclear segmentation. This is development-only; no clinical or confirmatory claims.

## Scientific design

* Fixed nonoverlapping 128 µm squares anchored at the reviewed image origin. Full squares only; slide-level intensity normalization at 1st/99.5th percentile; retain a tile if at least 5% of normalized pixels exceed 0.15. These are provisional image-only signal criteria, not a validated tissue mask. No tuning from RNA outcomes. Excluded tiles are counted. The old RNA/cell eligibility is not used. Verify image registration/identity separately (existing reviewed manifest flags are required, not automatically generated).
* Image extraction only reads image `.npy` and physical calibration. It caches grid, six signal features, six gradient/LoG texture features, 512 frozen ResNet18 embeddings and spatial neighbor mean, plus eligible-neighbor count. Replicate grayscale into three channels, resize full tile to 224x224, ImageNet channel normalization. Official ImageNet weights (published hash prefix checked; full SHA-256 recorded). Natural-image pretraining is a baseline, NOT a validated histology or DAPI foundation model. No training of encoder. Optional `--texture-only` explicitly disables embeddings and cannot answer the learned-image question.
* Molecular join aligns exact Xenium barcodes and pools cell-assigned counts on the same physical grid, using all 336 frozen genes as denominator. Zero target counts with positive denominator are genuine observed zeros; denominator zero is missing. No assay-derived feature is used in the image-only views. Diagnostic assay geometry is count of supplied cell centroids and adjacent-grid geometry; NOT independent nuclear localization. No labels are fabricated. Cell-assigned expression is not the same as pooling raw transcript spots; this is a limitation.
* Endpoint MZB1 primary; IRF4, SLAMF7, TNFRSF17 secondary. Log1p(10000*target/denominator). Eight views: median, image_signal, image_texture, assay_geometry, assay_geometry_texture, image_embedding, image_context, assay_geometry_embedding. Matched Ridge estimator, patient-balanced weights, same training-only GroupKFold alpha grid; constant is weighted median. Whole-slide feature normalization is per-image and uses no RNA. Outer five patient-group folds (existing patient IDs are provisional). No new clinical signature. Image signal/texture are proxies, NOT verified cell counts or a composition adjustment. Context increment is predictive not causal; no spatial null test is implemented yet.
* Current script reports OOF MAE and rank correlation, equal-patient summary and paired gains; no final locked external model or infer-only prediction command is supplied. The old reliability estimate is from different eligibility support; repeat reliability on the new support before locking an independent protocol. No independent segmentation or composition-independent claim is justified. Earlier composition comparisons remain diagnostics; cannot directly subtract their effects from this new support. A same-grid partial-composition analysis is a later sensitivity experiment, not a requirement for image-only extraction. Do not tune to significance or reuse external outcomes for selection.

## Run from repo root

Use your existing compatible torch/torchvision pair (verify with `python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__)'`). If missing, install a matching CPU build from https://pytorch.org/get-started/locally/; avoid changing your working environment unnecessarily.

```
python -m unittest phase9_tiles.test_tiles -v
set -o pipefail
bash phase9_tiles/run.sh 2>&1 | tee phase9c.log
```

`run.sh` obtains official weights if absent, extracts cached features for all manifest slides, then evaluates five grouped folds. Existing output directories are never overwritten; if extraction succeeded but evaluation failed, run just `python -u phase9_tiles/main.py evaluate --manifest datasets/human/manifest.json --cache runs/phase9c_image_features --out runs/phase9c_development_retry`. Set MANIFEST, WEIGHTS, CACHE, OUT to override. CPU only; substantial image I/O and feature computation. The weights are not bundled. For an explicit smoke test without weights, `python -u phase9_tiles/main.py extract --manifest datasets/human/manifest.json --texture-only --out runs/phase9c_texture_features`; use a separate output and do not call it the learned-feature experiment.

## Compact upload

```
sha256sum runs/phase9c_development/oof_predictions.csv.gz > phase9c_predictions.sha256
zip phase9c_results.zip phase9c.log phase9c_predictions.sha256 \
  runs/phase9c_image_features/audit.json \
  runs/phase9c_development/{audit.json,patient_metrics.csv,summary.csv,paired_gains.csv}
```

Keep feature NPZs and intact predictions locally. Verify with `gzip -t`. If transferring full predictions, split into small chunks with checksums rather than truncating.

Tests: six passed locally, including synthetic OOF and tensor-path test with random fixture weights only. Live official weights download and human microscopy execution were not tested. No human performance numbers are generated by the tests.
