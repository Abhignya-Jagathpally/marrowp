# Phase 6B: bortezomib-associated clinical nonresponse, locked APEX validation

Run from your existing marrow_niche_final repository after extracting this ZIP. Python >=3.11; numpy, pandas, scipy, scikit-learn required. Tested with scikit-learn 1.8.0 on artificial fixtures only. No actual clinical expression data are included.

The clinical endpoint is the original `pgx_responder` (NR positive; CR/PR/MR negative, IE excluded). Discovery trials 024/025/040 (98 titles); tune with 025 and 040 in turn, then refit including 024. Trial 039 APEX (71 bortezomib and 70 dexamethasone evaluable titles) remains held out from model fitting/tuning. Dexamethasone is exploratory, not proof of treatment specificity. Check whether the companion cohort is non-crossover and patient linkage is unique; the original paper reports non-crossover counts, but the sample-title mapping still needs investigator approval. The tool rejects repeated patient IDs, missing reviews and conflicts. Do not invent patient IDs or approvals. If true identity linkage is unavailable, stop and report that limitation.

Raw matrix SHA256 must agree with Phase 6A audit.json. If the matrices are in temporary scratch, copy them to durable storage or pass the actual raw directory. `prepare` retrieves GPL96 and GPL97 platform family SOFT files if missing, then restricts to exact single gene symbols in the frozen 336-gene universe and simple numeric `_at` probes (excludes shared and cross-hybridizing probe suffixes). This is a conservative mapping heuristic, not modern sequence reannotation. Inspect `probe_map.csv`; verify official gene names, coverage and platform provenance. If GEO SOFT differs, stop, do not guess. The downloaded annotation format has not been tested on the actual files here.

```
python -m pip install numpy pandas scipy scikit-learn
(cd phase6b && python -m unittest -q test_clinical_signature.py)
RAW=datasets/drug/GSE9782
OUT=runs/drug_signature336
python -u phase6b/clinical_signature.py prepare --raw "$RAW" --out "$OUT"
```

Fill the generated patient_review_template.csv based on a verified linkage source, save as patient_reviewed.csv. `patient_id` must be actual reviewed pseudonymous identity; `identity_source`, `reviewer`, `approved=yes` mandatory. All 264 titles require review, including IE. Do not upload any nonpublic identifiers. If reviewed identities are not unique, contact investigator and revise grouping before fitting.

```
python -u phase6b/clinical_signature.py fit --raw "$RAW" --out "$OUT" --review "$OUT/patient_reviewed.csv"
sha256sum "$OUT/signature.json"  # macOS: shasum -a 256
```

Freeze the code, mapping, review, signature and discovery tuning results before running the following. Do not reselect hyperparameters or genes based on APEX outcomes. The code refuses to overwrite a fitted signature or existing evaluation, but this is not a cryptographically enforced preregistration system.

```
python -u phase6b/clinical_signature.py evaluate --raw "$RAW" --out "$OUT" --review "$OUT/patient_reviewed.csv"
```

Model: median log2(1+MAS5) probe intensity per gene; per-sample average ranks divided by G+1; elastic-net logistic regression. Both platforms combined by sample title. Fit uses numeric expression only from discovery samples. Feature universe chosen by assay metadata, no outcome-based gene filter. Primary test one-sided Mann–Whitney asymptotic test on fixed held-out scores (null identical score distributions, ties handled); AUROC stratified bootstrap interval (2000 draws), average precision and Brier score against fixed discovery prevalence. Provisional development screen: p<0.05 and AUROC >=0.65. This is not a clinically validated utility threshold. No clinical covariate baseline yet. No clinical significance, treatment-interaction, external assay transfer, or morphology prediction is established by the script. A significant APEX result is retrospective trial-held-out evidence, not prospective validation. Prior studies have already published bortezomib response signatures. See Mulligan et al. DOI 10.1182/blood.2006-09-044974 and https://pmc.ncbi.nlm.nih.gov/articles/PMC5520403/.

Return `probe_map.csv`, `development_tuning.csv`, `signature.json`, `heldout_metrics.json`, and `heldout_predictions.csv` (public sample titles only), plus logs. If blocked, return error log and mapping or review summary, not invented data. Do not upload raw matrices unless needed. The full rank universe, including zero-weight genes, must be available to compute the same score. Microarray and Xenium gene ranks are not guaranteed comparable, so validate the rank signature in independent response-linked RNA-seq before spatial scoring. If the screen fails, report it and seek independent functional response data; do not repeatedly test alternative models on APEX.
