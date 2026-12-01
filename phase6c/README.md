# Phase 6C: independent functional response

Do not refit the Phase 6B clinical signature. The APEX screen failed. This module is an exploratory transfer test, not a rescue of that screen or a clinical probability predictor. The exact signature SHA-256 is enforced.

Install `numpy pandas scipy synapseclient` in the existing environment. Configure Synapse authentication locally (e.g. a personal access token through the supported Synapse client configuration); never upload credentials. Obtain any required permissions/accept data-use terms.

```bash
python phase6c/functional_bridge.py inventory --out runs/functional_inventory
```

Review `synapse_inventory.csv`: choose actual Data Key, single-agent ex vivo AUC and unlogged RNA-seq FPKM files. Download only their verified IDs with `python phase6c/functional_bridge.py download --ids ID1 ID2 ID3 --out datasets/drug/functional` (replace IDs; not literal). The live Synapse tree and file layouts have not been verified here. If blocked, use the Synapse web UI and export the file names, sizes, columns, and access error without credentials. Do not select outcome values for tuning.

After reviewing actual schemas, join RNA and ex vivo IDs through the authors' Data Key, verify same biopsy and independent patients, select one sample per patient based on a frozen rule unrelated to outcome (e.g. earliest eligible collection, resolve ties by sample ID), and prepare:

* `expression.csv` (or `.csv.gz`): first column `gene`, other headers exact RNA sample IDs, rows unique human gene symbols, unlogged nonnegative FPKM, all 263 ranking genes must be present including zero-weight genes. No imputation, gene deletion or platform-specific recentering. Resolve ambiguous symbols independently of outcome. Do not use pre-z-normalized data.
* `reviewed.csv`: `sample_id,patient_id,drug,response_auc,source,approved`. Drug must be `bortezomib`, single agent, AUC from the same prespecified assay/time definition, higher AUC means greater resistance. Approved `yes` requires actual investigator review. The evaluator checks uniqueness, not biological identity. Keep data private; upload only de-identified inventory or aggregate outputs as permitted.

The score is applied without refitting, with average within-sample ranks, using the full frozen 263-gene ranking universe. RNA-seq ranks are a transfer hypothesis, not equivalent to microarray ranks. Continuous AUC is analyzed using a fixed directional Spearman association and permutation p-value (unadjusted, assumes independent exchangeable patients), bootstrap uncertainty. No dichotomization or clinical probability conversion.

```bash
python phase6c/functional_bridge.py evaluate --signature runs/drug_signature336/signature.json --expression datasets/drug/functional/expression.csv --review datasets/drug/functional/reviewed.csv --confirm-high-auc-resistant --provenance 'Actual source IDs, version, AUC definition and reviewed linkage' --out runs/functional_transfer
```

If this exploratory transfer fails, stop this signature. A new functional signature needs separate discovery and untouched validation patients and a prespecified endpoint. Do not reuse APEX as confirmatory data. Even a positive transfer does not establish morphology recoverability or drug specificity.

Offline tests: `cd phase6c && python -m unittest -q test_functional_bridge.py`. No live retrieval or human training performed. Sources: https://pmc.ncbi.nlm.nih.gov/articles/PMC11733535/ ; https://doi.org/10.7303/syn53254572 ; https://doi.org/10.7303/syn53270590 .
