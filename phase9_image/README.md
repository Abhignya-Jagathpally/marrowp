# Phase 9A: image-only geometry pilot (development only)

Objective: stop therapeutic-signature optimization, establish a reproducible geometry baseline independent of RNA/counts/assay centroids. This is an image segmentation/centroid feasibility pilot, not a molecular prediction model, registration certification, external validation or full-slide segmenter. No Synapse.

## Run from repository root

```bash
unzip -o ~/Downloads/marrow_phase9_image_pilot.zip -d .
python -m unittest discover -s phase9_image/tests -p 'test_*.py'
set -o pipefail
bash phase9_image/run.sh 2>&1 | tee phase9_image_pilot.log
```

Uses the existing `datasets/human/manifest.json`, projected 2D DAPI `.npy` and pixel size/origin fields. Requires numpy, pandas, scipy, scikit-image, matplotlib, PyYAML; install missing packages in your environment. Override `MANIFEST`, `CONFIG`, `OUT` as needed. Output directory must not exist. The default uses fixed watershed settings, not a learned model. The two development slides (MM-1, MM-4) are the earlier image feasibility pilots; no external slides or molecular outcomes are opened. Windows are deterministic, non-overlapping full ~256 µm squares, 3 per slide per image signal quartile (24 total). This intentionally includes low-signal/background windows. Prediction uses a 32 µm context halo and core centroid ownership. Window/centroid coordinates are pixels from top left; y increases downward. No assay-derived coordinates or expression files are accessed. Pixel size/origin are manifest-provided and still need formal registration review.

Outputs: windows.csv, predicted_points.csv, raw/*.png, overlays/*.png, review_template.csv, manual_points_template.csv, audit.json. Raw PNGs are full window dimensions, display-normalized, no overlay. They are not raw intensity bit-depth. The audit hashes the actual source `.npy`, manifest and output tables. For the next submission upload logs, CSV/JSON and raw/overlay PNGs; if too large, transfer files separately with a checksum manifest. No original DAPI files needed.

## Manual reference review (before opening predicted overlays)

A reviewer competent to identify nuclei should mark centers of ALL visible nuclei whose centers are inside each raw window. Use e.g. Fiji point tool; export x/y in unscaled raw PNG pixel coordinates (not µm, not the resized plot). Have a second reviewer adjudicate a subset; record ambiguous or unreadable windows, do not choose them after inspecting molecular outcomes. Save `manual_points.csv` with window_id,point_id,x_px,y_px. Within each window point_id must be unique. Fill `reviewed.csv` from review_template.csv with real reviewer, reviewed=true, disposition=include or unreviewable, reason for unreviewable, and n_manual equal to number of annotated nuclei for included windows, including zero if truly blank. Do not use predicted points as reference. A manually reviewed reference is not ground truth without limitations; assess dense, dim and boundary cases. Then run:

```bash
python phase9_image/main.py review \
  --pilot runs/phase9_image_pilot \
  --review runs/phase9_image_pilot/reviewed.csv \
  --manual runs/phase9_image_pilot/manual_points.csv \
  --out runs/phase9_image_review
```

Matches predicted and reference centers by maximum cardinality one-to-one within a provisional 3 µm radius. Reports counts and precision/recall/F1 per slide; no automatic pass. Review selected windows and count bias by signal stratum; do not use pixel-level or window-level p-values as patient evidence. These are development engineering metrics. Fix acceptance thresholds before reviewing a held-out QC set. If the baseline fails, evaluate a fixed pretrained fluorescence nuclei model rather than tune to molecular scores.

## Optional learned segmentation backend (not runtime-tested here)

StarDist `2D_versatile_fluo` is an available pretrained 2D fluorescence nuclei model; it is not a validated marrow model. Install compatible StarDist/TensorFlow in a separate environment. Obtain official weights from the upstream project https://github.com/stardist/stardist. Use `StarDist2D.from_pretrained('2D_versatile_fluo')` to obtain local model directory; record version and official model file provenance. Copy `configs/pilot.yaml`, set `stardist.model_dir` to the actual local directory containing config.json and weights, and set `model_sha256` to the SHA-256 tree digest printed by `python phase9_image/hash_model.py /actual/model/directory`. Record the versions with `pip freeze`. Run `BACKEND=stardist CONFIG=/path/to/reviewed.yaml OUT=runs/phase9_stardist_pilot bash phase9_image/run.sh`. This branch uses the same windows and fixed thresholds, global slide normalization and no fitted scale adjustment; suitability to the physical DAPI resolution requires review. StarDist is for segmentation, not an expression embedding. No live weights retrieved or tested in this environment.

## Proposed final study protocol (not implemented by this pilot)

1. Freeze MZB1 at 128 µm, log1p(10,000 * MZB1 counts / total counts over the exact shared336 universe), based on development-only reliability. IRF4, SLAMF7, TNFRSF17 secondary. Do not apply the 0.05 abundance margin to rank scores. Prior 0.05 is a research margin only, to be justified before held-out testing.
2. Independently segment full slides using an accepted algorithm, fixed tile/halo ownership and seam audit. Define image-derived grid and tissue eligibility before reading RNA. Pool molecular counts independently by registered assay coordinates onto the same grid. Missing molecular support is not biological zero; report support/coverage and conditional prediction accuracy separately. Identical evaluation rows for all variants. No RNA-based selection at prediction time.
3. Compare constant, image-derived geometry, geometry+frozen image embedding, geometry+embedding+local neighbor context, and RNA-derived availability/composition as nondeployable diagnostics. Match estimator capacity and tuning, nested specimen/patient groups, freeze transformations. Audit RNA-derived annotation target leakage; target-excluded or independent labels for biological interpretation. If using H&E, verify full image availability, registration with held-out landmarks, resolution and image encoder training provenance. No claim of general H&E limitations from DAPI.
4. Replace prior ordered-tile-roll control with a spatial-block-preserving negative control specified in physical units, respecting tissue mask and autocorrelation; report coverage and boundary handling. Never select best controls after external results.
5. Verify true patient identity, independence and registration. Koops public NDMM n=3 only external feasibility; no confirmatory exact sign-test success possible (minimum p=.125). A larger external cohort or explicit precision/equivalence design is necessary; freeze models before outcomes. No repeated test-set tuning. Existing cross-validation estimates descriptive.
6. Consolidate repository after this experiment, preserving all source-code versions, configs, complete prediction outputs and hashes, failed therapeutic results, and assay coverage limitations. No drug resistance or clinical deployment claims; no significance guarantees.
