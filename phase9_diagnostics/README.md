# Phase 9D: frozen-prediction diagnostics
No new training, image acquisition, nuclear annotations, or drug-response data. Run from repository root in the existing Python environment (numpy, pandas, scipy).

```
python -m unittest phase9_diagnostics.test_diagnostics -v
set -o pipefail
python -u phase9_diagnostics/main.py --run runs/phase9c_development --out runs/phase9d_diagnostics 2>&1 | tee phase9d.log
```

Requires intact original OOF GZIP and audit.json + patient_metrics.csv on the server. Refuses wrong source hash, mismatched supports, duplicate predictions, fold mismatch or inconsistent reported metrics. Exports 40 compact per-slide/endpoint GZIPs (one row per region, eight predictions); verification.json records every hash and verifies the round-trip. Do not modify the original outputs. Each output directory must be new.

```
zip -r phase9d_results.zip runs/phase9d_diagnostics phase9d.log
```

Keep original OOF GZIP and feature caches on the server. If any compact chunk is truncated in transfer, send it separately; the manifest identifies the exact file and hash.

## Interpretation
- Absolute MAE: prediction of actual pooled log abundance.
- Median-centered MAE: center observed and predicted values separately within the evaluated specimen. The oracle median baseline uses test outcomes and is diagnostic only, never deployable. Positive centered_gain means improvement over the centered constant (zero).
- Spearman: within-specimen ranking, undefined for constant fields.
- Displacement control: compare each aligned prediction with predictions at fixed 4/8 tile cardinal displacements (512/1024 micrometers) using identical measured target regions for each pair. Require >=30 pairs for a metric; report available counts. No independence or exchangeability assumption, no p-values, no causal inference. Directional trends and tissue support may still confound association; this is not a test of the incremental context feature itself.
- Metrics aggregate at specimen level. No validation of biological patient identities or registration, no new external evaluation. Do not select a favorable endpoint or offset to claim confirmation. MZB1 remains primary; all three secondary endpoints and all variants retained.
