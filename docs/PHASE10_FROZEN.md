# Marrow Recoverability — Phase 10 frozen development release

A consolidated retrospective research snapshot, not a clinical application or validated resistance predictor. The active workflow is a measurement audit of the exact image-selected 128 µm regions; no new model fitting, manual annotation, Synapse, or new acquisition is required. Read `evidence/phase9d/FINAL_RESEARCH_DECISION.md` for the cumulative evidence ledger. `evidence/phase9d/provisional_atlas.csv` contains the actual 32 endpoint/model summaries, with matched reliability intentionally blank pending the next experiment.

## Run on the existing Linux server

Extract this release to a **new directory**, preserving the previous `marrow_niche_final` repository and its raw files. Activate the existing environment. Core dependencies for Phase 10 are NumPy, pandas, scipy, h5py, PyYAML, pyarrow (if coordinates are Parquet). Do not install Synapse, TensorFlow or StarDist for this stage.

```bash
cd marrow_recoverability
python main.py verify-evidence
python -m unittest discover -s tests -p test_matched_reliability.py -v
# Use the exact original Phase 9C manifest, whose paths resolve relative to itself.
MANIFEST=/absolute/path/to/marrow_niche_final/datasets/human/manifest.json \
  bash scripts/run_phase10.sh 2>&1 | tee phase10.log
```

If the original manifest uses relative file paths, passing the original manifest in place (rather than copying it) preserves path resolution. If paths changed, edit only paths in a new manifest; the actual file contents must still match their original hashes. Do not change specimen labels, gene universe, geometry or region selection. Use a fresh `OUT` if repeating a run. No original feature cache or DAPI file is needed: the frozen grid was reconstructed from the verified compact predictions, and the original image-feature audit anchors calibration.

The code hashes each raw H5 and coordinate file against Phase 9C. It aligns coordinates to barcodes and exact 336-gene universe, aggregates the pooled integer counts on the original 7,708 grid positions, compares all 30,832 endpoint targets and every denominator to the frozen export (including the 112 missing endpoint observations), and blocks on any mismatch. The split diagnostic only then computes ten complementary binomial transcript splits per specimen. Both halves must have positive denominator; correlation is undefined for fewer than 3 regions or constant vectors. Report valid-repeat and paired support counts; ten repeated splits are Monte Carlo replicates, not independent biological observations. Technical repeatability is not a prediction ceiling, and splitting pooled counts does not model registration, assay systematic effects, or independent tissue measurements. No threshold selection, imputation or retuning.

Expected outputs under `runs/phase10_matched_reliability/`:

- `target_verification.csv` (10 records, expected 7,708 regions / 7,680 measured / 28 missing)
- `split_repeats.csv` (400 records)
- `specimen_reliability.csv` (40 records)
- `endpoint_reliability.csv` (4 records)
- `region_counts.csv.gz` (30,832 records; observed targets and integer numerator/denominator)
- `matched_atlas.csv` (320 existing specimen–endpoint–model records joined to matched repeatability)
- `audit.json` (checksums, seed, configuration, and claim boundaries; written only after success)

Package only these outputs and `phase10.log`; retain all raw inputs locally. Missing/changed raw inputs are blockers, not permission to substitute or simulate human data.

## Repository organization

`main.py` orchestrates the active frozen-evidence and matched-reliability tasks. Historical command lines starting `--mode` / `--config` delegate to `legacy_main.py`. `marrow/`, `scripts/`, `configs/`, and phase-specific directories contain a chronological assembly of the historical code. `archive/source_releases/` preserves the 19 original release ZIPs verbatim, with SHA-256 and overlay record in `archive/source_releases.json`. For exact historical behavior, use the original versioned release and documented patch sequence rather than assume the latest assembled tree reproduces all earlier phases. Historical Synapse, segmentation and resistance-discovery code is preserved but inactive. `evidence/historical/` retains selected quantitative prior audit tables, not every raw archive or trained model. `evidence/phase9d/diagnostic_source/` retains all 40 compact prediction shards plus four diagnostic CSVs and the original verification manifest. The root `.github` historical CI remains as legacy infrastructure. The new root entry point does not yet consolidate every historical experiment behind one YAML schema.

## Verification scope

36 core tests (including six new matched-reliability tests) and 11 Phase 9C/9D tests passed locally. The real frozen grid and all 44 original diagnostic artifacts were verified. The underlying human Xenium matrices/coordinates are not in the package and the Phase 10 raw-data execution is outstanding. No external validation or new significance claim is made. No GitHub push or server changes have occurred. Patient IDs and registration remain provisional. The three public external NDMM specimens cannot support the proposed one-sided exact sign test at 0.05; external evaluation is conditional on a frozen meaningful endpoint and adequate independent patients. Do not claim that the evaluated DAPI representations establish limits of all morphology, or that partial RNA-derived composition is causal or independently validated.

## Frozen final development release (Phase 10 results)

The actual completed Phase 10 outputs and logs are included in `evidence/phase10/`. Reproduce the final atlas, matched summary verification, independent 100-split aggregate-count sensitivity, and three figures with `bash scripts/reproduce_final.sh`. This does not require the original Xenium files, images, pretrained weights, or model fitting. It does not reproduce the original raw aggregation or exact original split RNG draws; see `reports/final/verification.json`. To run the original raw-input Phase 10 procedure use the existing matched-reliability command with the original manifest and a fresh output directory. `reports/final/MANUSCRIPT_BRIEF.md` provides a draft abstract, scientific limitations and targeted literature positioning. No further model development or manual nuclear annotation is required for this development-cohort report. External validation remains outstanding.
