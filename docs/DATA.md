# Data contract

## Spatial preparation (human execution outstanding)

Use the original GEO supplementary files and study sample metadata. `cells.csv` must have unique `cell_id`, `x_centroid`, `y_centroid` in micrometers in the same axes as the registered projected DAPI image. Optional `cell_type` is a measured annotation, only for diagnostics. Matrix is 10x HDF5 feature-by-cell CSC (`matrix/data`, `indices`, `indptr`, `shape`, `barcodes`, `features/name` and optional `feature_type`). Gene expression features only, unique symbols, finite integer nonnegative counts. Barcodes are reindexed to cells, not assumed to be in the same order. Coordinate rows without count barcodes fail in measured mode. `image` is a numeric 2D `npy`, `mask` a same-shape nonnegative integer instance-label `npy`. `pixel_um` is positive isotropic spacing and `origin_um` is the coordinate of image pixel (0,0) in x,y order. No rotation, axis flip or anisotropy is estimated by this code; pre-register separately. `scripts/project_dapi.py` supports OME TIFF projection, but decodes the chosen pyramid level into memory. Independently inspect overlays and quantify registration error; do not rely on accepted patches as registration validation.

Masks should be derived independently from DAPI. The extractor uses the label at the centroid, rejects duplicate label assignment and truncated masks, normalizes intensity from sampled slide pixels, and isolates the central nucleus. For concave or non-nuclear Xenium centroids, matching can fail; report exclusions, resolve matching and quantify error. Do not use transcript-informed cell segmentation as if it were pure morphology. `scripts/centroids.py` can create a separate image-only coordinate table from a mask. No fully automated segmenter or affine registration implementation is included. Real segmentation model validation and tissue boundaries are prerequisites.

Manifest JSON is a list, paths relative to its parent. Use harmonized globally unique patient and slide identifiers including across cohorts, verify repeated specimens and exclude overlap by source metadata. ID string overlap checks cannot discover disguised duplicates. No raw protected data in Git. Example file scale is illustrative.

## Panel and targets

`preflight` opens each HDF5 and reports the exact gene intersection and per-slide dimensions. It does not certify image registration. `scripts/registry.py` accepts a reviewed universe JSON list and reviewed programs JSON object. Example program spec:

```json
{"wnt5a_transcripts":{"weights":{"WNT5A":1},"transform":"abundance"}}
```

For abundance scores use nonnegative gene weights, typically 1. For drug signatures use `signed_log` with signed weights. Registry universe includes all target genes and at least one non-target gene; counts of non-target genes in the universe are aggregated into `__other__`. No missing gene is imputed. A fixed denominator universe must be chosen before evaluation and used in both cohorts. `human_registry.json` is not supplied because neither human panel nor candidate signature has been inspected here.

## Functional response input

One row per unique patient for a single drug, columns `patient`, `drug`, `resistance` (continuous numeric, increasing means more resistance), and one column per exact frozen universe gene. Gene columns must already represent `log1p(10000 * proportion)` over the same denominator for both discovery and replication. Validate and document platform comparability, tumor-cell enrichment and sample timing. For bulk RNA-seq, assess whether cell-level score or patient-level pseudobulk projection is biologically meaningful; it is not automatically interchangeable. GSE9782 arrays require separate mapping; do not fake counts. The signature model uses standardized features during fit and exports coefficients back on the input scale with intercept separately; the spatial score is the signed expression component without intercept, not calibrated resistance.

The signature CLI uses nested K-fold CV on independent patient rows and a completely separate replication cohort. It does not implement covariate adjustment, multi-drug fitting, batch harmonization, or clinical endpoint mapping. It outputs a candidate and sign agreement, not an automatic acceptance decision. All example inputs are generated artificial data.
