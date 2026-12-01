# Development freeze and evidence ledger

Decision: close open-ended development. No new therapeutic signature, Synapse access, manual annotations or segmentation optimization. The present study is an exploratory, retrospective DAPI-based molecular recoverability analysis, not a validated drug-resistance predictor or clinical application.

## Evidence ledger

| Branch | Evidence | Boundary |
|---|---|---|
| Original anchored target | Earlier review identified transductive fit before grouped evaluation | Do not use as independent predictive evidence |
| Human molecular feasibility | Ten NDMM specimens; 942,035 cells; 5,001 development-panel genes; 336 shared spatial genes | Specimen labels provisional; gene presence not measurement reliability |
| Measurement | MZB1 shared-panel 128 µm median worst-grid split-half rho 0.7604; 9/10 specimens >=0.5 | Prior assay-based region support; not a new image-grid reliability estimate or a predictive ceiling |
| Matched geometry and nuclear descriptors | Limited incremental image gains | Tested features only; prior region support and estimators differ from Phase 9C |
| Composition | 583,198/942,035 annotated cells; 61.91% coverage; specimen coverage vs transcript-depth rho 1.0; composition over availability positive 20/26 endpoint-scale combinations, median mean MAE gain 0.427799 | RNA-derived annotation and missingness, not causal or independent of molecular target |
| Clinical resistance | GSE9782 APEX AUROC 0.6132, one-sided p 0.05141; missed prespecified criteria | Retrospective; patient identity provisional |
| Experimental resistance | Nine-gene program, 1/2 independent lineage contrasts positive | Mixed replication, not causal |
| Functional transfer | GSE148715 n=36 provisional patients, rho -0.1572, one-sided permutation p 0.8214 | No demonstrated positive association; scores verified from compact 292-gene matrix |
| Spatial candidate reliability | 128 µm median worst-grid rho 0.3055, 0/10 >=0.5 | Retire as resistance predictor; sparse measurements |
| Watershed | 315 objects across 24 windows; merging suspected from large objects and visual audit | No independent accuracy estimate; not required for fixed-grid workflow |
| Phase 9C | 7,708 image-selected regions, 7,680 measured; all 28 mean absolute MAE comparisons worse than constant | Grouped retrospective development only; no external validation |
| Phase 9D | 44/44 hashes; 320 metric and 2,560 displacement records reproduced; all 28 mean centered gains negative; 271/280 specimen-endpoint-model median spatial rank gains positive | Descriptive alignment control, not a formal spatial null or independent test; observed median used only for evaluation |

Earlier branch values are retained from previous session audits, not rerun from raw files in this package. The Phase 9D tables and verification are recomputed from the latest compact predictions.

## Finalization tasks
1. Freeze source revision, environment, raw inputs and manifest; preserve negative results and all logs. Do not overwrite previous runs.
2. Verify actual patient linkage and image-to-molecular coordinate provenance. If independent review cannot be obtained, explicitly keep specimen-level terminology and restrict claims.
3. Calculate measurement reliability on the exact Phase 9C image-selected grid before comparing reliability to prediction accuracy. Prior assay-defined tiles differ. This is a measurement audit, not another training iteration.
4. Assemble manuscript and reproducible evidence atlas. Report absolute errors, centered errors, spatial rank correlations, displacement comparisons, assay support, exclusions, and annotation missingness. Preserve model-specific results and specimen-level uncertainty; no cell/region pseudoreplication.
5. External feasibility only if justified by a new prespecified endpoint and frozen model. Three external NDMM specimens cannot deliver one-sided exact sign-test p<0.05. Do not claim equivalence from nonsignificance or generalize DAPI findings to H&E. Do not download 40 GB just to repeat the current unsuccessful absolute prediction experiment.
6. Consolidate existing source and tested modules into one versioned repository with root main.py, YAML, shell orchestration, manifest and quantitative logs. Retain original raw-source lineage and environment-specific dependencies; run regression tests before labeling the consolidation final. This audit bundle does not perform that consolidation.

## Reproduce current audit
Dependencies: Python, pandas, numpy, scipy. Extract the Phase 9D user archive and retain the earlier Phase 9C ZIP. From this bundle directory:

```bash
python verify.py --phase9d /path/to/logs_results_marrow_p9d --phase9c-zip /path/to/logs_results_marrow_p9c.zip --out rerun
```

The verifier checks manifest hashes, nested archive agreement, original source-hash linkage, grouped folds, region support, metrics and displacements, then writes specimen and endpoint summaries with descriptive 10,000-resample specimen bootstrap intervals (seed 7). The intervals condition on existing out-of-fold predictions and do not include training variation. Constant predictor Spearman is undefined. The code does not retrain or require images, counts, medical annotations, or Synapse. No original byte-for-byte long-table reconstruction is claimed; the source hash is compared to prior manifest and numeric results are reproduced from the compact export.
