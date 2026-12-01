# Human data execution (required next step)

## A. Matrix-first, no expensive images yet

Run `catalog` for each series as in README. GEO family SOFT is parsed, including exact supplementary URLs and sample metadata. If download is unavailable, obtain the family SOFT manually and pass `--soft /path/to/GSE..._family.soft.gz`. Catalog requires explicit accession selection; review the study metadata and exclude the small pilot panel from the primary development cohort unless separately prespecified. A GSM is a sample accession, not automatically a patient. Map repeated biopsies to the same patient. Example command for one publicly listed MM sample (smoke only, not a valid study):

```bash
bash scripts/run.sh configs/study.yaml --mode acquire --catalog datasets/geo/development/catalog.json --samples GSM9035029 --out datasets/geo/development/raw
bash scripts/run.sh configs/study.yaml --mode feasibility --manifest datasets/geo/development/raw/acquired.json --out runs/one_matrix
```

Then select all reviewed development and independent external sample accessions, run the acquisition separately. Combine the two acquired JSON arrays for the *panel-only* feasibility run (absolute matrix paths, unique slides). This exposes exact shared genes, per-slide detection fractions and missing programs. The downloader only handles individual H5/cell files exposed in SOFT, not series archives. A missing file is not imputed; inspect catalog or manually extract it. No automatic patient ID mapping is done.

```bash
python -c 'import json; from pathlib import Path; a=json.loads(Path("datasets/geo/development/raw/acquired.json").read_text()); b=json.loads(Path("datasets/geo/external/raw/acquired.json").read_text()); Path("datasets/geo/panel_manifest.json").write_text(json.dumps(a+b,indent=2))'
bash scripts/run.sh configs/study.yaml --mode feasibility --manifest datasets/geo/panel_manifest.json --out runs/human_feasibility
```

Choose complete programs only after reviewing detection and biology. Example (may fail if either gene is missing; never silently drops genes):

```bash
python scripts/freeze_registry.py --panel runs/human_feasibility/panel_report.json --programs wnt5a_ror2_transcripts wnt5a_transcripts ror2_transcripts --reviewed-by YOUR_REVIEWER_ID --output resources/human_registry.json
```

Default denominator is the entire shared gene panel. For functional signature discovery supply a reviewed JSON denominator list via `--universe`, harmonize discovery and replication expression as log1p(10000 * proportion) over precisely that universe, and ensure resistance is higher for less sensitivity. `--mode signature --discovery ... --replication ... --drug bortezomib` creates a candidate, not an approved biomarker. Inspect performance, assay comparability, treatment history, independence and coefficient stability. Explicit `--signature .../candidate_program.json` to `freeze_registry.py` accepts only non-synthetic candidates with matching denominator provenance; this is a reviewed candidate and not clinical validation. Do not use GSE9782 microarray coefficients as a Xenium proportion model without an empirically justified transfer transform.

## B. Image acquisition and preparation

Re-run `acquire` with the exact same selected GSM list and output directory, adding `--images`. Downloads are cached by file presence and printed SHA256 (compare against published checksums if available). The acquisition only selects exact individual morphology.ome.tif files listed in SOFT. Other archive layouts require manual extraction. Scratch space must accommodate the compressed file, decompressed TIFF, decoded selected level and output NPY. Select DAPI channel and physical pyramid level after inspecting image metadata; never guess level, channel, origin or scale. Example syntax with paths replaced by real files:

```bash
python scripts/project_dapi.py /path/to/morphology.ome.tif.gz /path/to/dapi.npy --level 1
python scripts/review_registration.py --cells /path/to/cells.csv.gz --image /path/to/dapi.npy --pixel-um REVIEWED_SCALE --origin-um REVIEWED_X REVIEWED_Y --out /path/to/registration_qc
```

The projector emits `.projection.json`, derives isotropic pixel scale from OME when available, and decodes through disk-backed scratch. It cannot infer acquisition offset or rotation; set reviewed origin or preprocess registration externally. `review_registration` checks in-bounds coordinates and generates an overlay, not proof of alignment; inspect high-resolution crops, axes, orientation and landmarks. If parquet, pyarrow is required. Compressed TIFF codecs may require imagecodecs. `resources/reviewed_manifest.example.json` is an intentionally invalid template: fill actual patient ID, GEO accession, projection JSON, coordinate source and explicit registration review. Then:

```bash
python scripts/assemble_manifest.py --acquired datasets/geo/development/raw/acquired.json --reviewed datasets/geo/development/reviewed.json --out datasets/human/manifest.json
python scripts/assemble_manifest.py --acquired datasets/geo/external/raw/acquired.json --reviewed datasets/geo/external/reviewed.json --out datasets/external_human/manifest.json
bash scripts/run.sh configs/study.yaml --mode preflight --manifest datasets/human/manifest.json --external-manifest datasets/external_human/manifest.json --out runs/human_preflight
```

If the supplied cells are Xenium centroids, explicitly report a paired-assay coordinate surrogate, not a standalone image app. Independently derived DAPI segmentation/centroids require validated matching for measured evaluation. `scripts/centroids.py` supports an externally supplied instance-label mask; no trained segmenter is bundled. Regional models don't require nuclear masks. For legacy V3 cellular mode, provide registered integer nucleus mask and vetted centroids; the cellular mode can require substantial RAM.

## C. Real regional baseline and locked external comparison

```bash
bash scripts/run.sh configs/study.yaml --mode regional --manifest datasets/human/manifest.json --out runs/human_regional 2>&1 | tee human_regional.log
bash scripts/run.sh configs/study.yaml --mode regional-external --manifest datasets/external_human/manifest.json --checkpoint runs/human_regional/regional.joblib --out runs/human_external 2>&1 | tee human_external.log
```

Required outputs: `oof_summary.csv`, `oof_patient_metrics.csv`, `oof_recoverability.csv`, `development_reliability_summary.csv`, `external_summary.csv`, `external_recoverability.csv`, `external_reliability_summary.csv`, `evidence_atlas.csv`. Inspect all views, per-patient counts, registration controls and the independent sign-test adjusted p-values. Do not tune based on external data. The thresholds are exploratory, not clinical. Provide a reviewed cell-type column and vocabulary to activate composition diagnostics; these are privileged and not inference inputs. Spatial shifts are approximate controls. Regional analysis does not claim cell-level source–receiver function. All study variants and scale choices need prospective freeze if results will be confirmatory.

Legacy V3 cell-level model remains `--mode study`, and its external mode only evaluates one saved neural checkpoint; use the regional path for all-view transfer. For an RNA-independent prediction manifest supply image and independently measured DAPI-derived geometry (no matrix required) and use `--mode regional-predict`. No automatic clinical decision, resistance classification or guaranteed error interval is produced.
