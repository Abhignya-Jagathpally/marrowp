# Phase 6P — public-only therapeutic biology bridge

No Synapse, no credentials, no new morphology training. From the existing repository root, unzip this extension, then:

```bash
python -m unittest discover -s phase6_public -p 'test_*.py'
set -o pipefail
python -u phase6_public/acquire.py --raw datasets/drug/public_geo --out runs/public_resistance_audit 2>&1 | tee public_resistance.log
python -u phase6_public/acquire.py --raw datasets/drug/public_geo --out runs/public_patient_audit --series GSE148715 GSE159426 GSE189460 2>&1 | tee public_patient.log
zip -r public_phase6p_results.zip runs/public_resistance_audit runs/public_patient_audit public_resistance.log public_patient.log
```

Each command continues to the next accession on individual errors, writes inventory.json and returns nonzero if any failed. Retain raw expression files locally. The script checks complete gzip streams, logs locally computed SHA256 and size, exports SOFT sample metadata and previews expression headers. It does not assert publisher checksum agreement. It does not download large single-cell archives, derive patient labels or fit models. Existing cache is not overwritten; move invalid files aside. The live NCBI downloads could not be tested in the assistant environment (DNS error).

## Source roles and review
* GSE160572 (discovery): human myeloma WT vs chronically BTZ-resistant RNA-seq. Exclude ARH77 (B-lymphoblastoid), CFZ conditions, acute drug exposure. Verify actual independent lineages, sample columns, culture conditions and replicates; don't infer labels from column position.
* GSE52369 (mechanistic replication): independent ANBL-6 and KAS-6/1 paired parental/resistant cultures. Illumina GPL6947; map probes to unambiguous HGNC symbols, verify normalization and select a reviewed nonnegative linear expression representation; no silent back-transformation. If the series matrix lacks valid processed expression, inspect published non-normalized background-corrected supplement and document normalization first.
* GSE136725: separate tolerance/reversal and human/mouse specimen contrasts; not pooled with chronic BTZ resistance. Treat as secondary mechanistic evidence only.
* GSE148715: public TPM file and patient metadata; get Supplemental Table 5 from https://doi.org/10.1038/s41408-020-0320-7; verify exact patient/specimen joins, drug concentration, response orientation and whether single-agent BTZ is available. Overall drug-screened count is not paired BTZ/RNA n. If valid, prioritize primary-patient functional association of a locked program. Do not train/test on same patients.
* GSE159426: RNA-seq matrix already acquired; clinical and QC supplements from https://doi.org/10.3389/fonc.2021.652063 required. Exclude repeated relapse profiles from baseline evaluation; confirm 53 eligible baseline patients, published 28/25 response definition. Keep the old frozen Phase 6B score distinct from any new mechanistic score.
* GSE189460: metadata only; use published patient response and malignant plasma cell annotations; baseline per-patient pseudobulk, not cell-level classification. 18 patients, combination treatment.

## Reviewed matrix interface (optional second step, not automatic)
After inspection, create one CSV (or CSV.gz) per mechanistic study with first column `gene` (unique HGNC symbols), other columns exact sample IDs, nonnegative linear expression. Use a separate review CSV per study:

```
sample,study,lineage,condition,approved,source
```

Only include reviewed WT and chronic BTZ_R conditions in these CSVs, with `approved=true`, real source, exact canonical lineage names. Repeated cultures or arrays are collapsed to lineage/condition medians, not counted as independent lines. Confirm independence and aliases manually. The pipeline cannot prove ancestry. Keep raw-to-standardized provenance, assay mapping and normalization documented. No example labels are real data.

Freeze `resources/public_rank_universe.json` (JSON list of unique genes) using only assay compatibility and mapping, not expression outcomes: intersection of shared336 and unambiguous genes measured by both mechanistic assays. All rank genes must be present in every matrix, not merely the selected genes. Preserve full5001 analysis as a separately declared exploratory within-Yip branch, not a rescue test. Require at least two verified lineages per study. If this gate fails, stop and report, don't relax it after results.

```bash
python -u phase6_public/paired_program.py discover \
 --matrix datasets/drug/reviewed/GSE160572.csv.gz \
 --review datasets/drug/reviewed/GSE160572_review.csv \
 --universe resources/public_rank_universe.json --out runs/paired_discovery
python -u phase6_public/paired_program.py validate \
 --matrix datasets/drug/reviewed/GSE52369.csv.gz \
 --review datasets/drug/reviewed/GSE52369_review.csv \
 --universe resources/public_rank_universe.json --program runs/paired_discovery/program.json \
 --out runs/paired_replication
```

The discovery screen selects genes with same directional rank difference >=0.05 (or <=-0.05) in all discovery lineages; equal signed weights are frozen. This is a provisional exploratory biological threshold, not clinically established. Replication reports fixed-program signed rank gains per lineage, not confirmatory p-values. Stop if no program; don't optimize based on replication results. Gene IDs, expression columns and provenance require manual verification; this is a standardized-input analysis, not an automatic probe annotation tool. Results are a chronic resistance-associated candidate, not a clinically validated resistance predictor. Eight offline tests cover acquisition, review, missing genes, overlap and fixed-program contrasts. No real biological fitting in this environment.

## After the biological experiment
If a candidate replicates, evaluate the frozen score in GSE148715 if pairable, and separately in GSE159426 and GSE189460. Require score direction and clinical response definitions fixed before access to outcomes. If it fails, report no supported therapeutic program and finish the molecular recoverability atlas without claiming drug resistance. To transfer to Xenium, implement the exact rank transformation on pooled counts with all frozen ranking genes; do not use the existing log-abundance registry as a substitute. Screen split-half reliability, define the 128 µm primary region scale from earlier reliability results, report other scales as exploratory. Reuse matched geometry/local/context/annotation availability/partial composition models. No target genes in independently inferred cell labels if claiming beyond composition; otherwise use diagnostic labels only. No image-only deployment with assay centroids or RNA-derived inputs. Confirm identities and registration, independently segment nuclei for deployment, freeze endpoint/model/support, run external test and power a new cohort. Three Koops NDMM samples are a pilot, not confirmatory; Visium is a different modality. Existing 0.05 log-abundance MAE margin does not transfer directly to signed rank scores. Calibrate a new meaningful margin based on measurement reliability and scientific use, before validation outcomes.
