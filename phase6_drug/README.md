# Phase 6A: GSE9782 clinical-response preflight

Run from the existing marrow_niche_final repository root. Python 3 standard library only.

```
python phase6_drug/gse9782_audit.py --raw datasets/drug/GSE9782 --out runs/drug_gse9782_audit
```

The two GEO series matrices are cached locally. If direct download fails, download GSE9782-GPL96_series_matrix.txt.gz and GSE9782-GPL97_series_matrix.txt.gz from the GSE9782 GEO record into datasets/drug/GSE9782, then repeat with --local-only. Do not rename arbitrary files to these names.

The script checks GZIP completeness, metadata and expression-table dimensions and sample-column alignment, and records SHA-256 hashes. It does not fit a model or read expression values into a training matrix. It links candidate sample titles across arrays and flags conflicts; a title is NOT a verified patient ID. Response counts exclude flagged titles. Confirm trial and patient mapping with source documents before analysis. Outputs are array_metadata.csv, sample_linkage_review.csv, response_counts.csv and audit.json. No demographics are exported. Share only these reports and logs; raw matrices can stay local.

Source: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE9782 and https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM246748

Tests: cd phase6_drug && python -m unittest -q test_gse9782_audit.py

Fixture tests passed; actual network retrieval and series-matrix parsing have not been verified in this environment. This audit does not establish a drug-response signature or statistical significance.
