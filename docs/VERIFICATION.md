# Executed verification (artificial data only)

CPU environment, seed 7, 9 artificial development patients × 121 nuclei, 3 additional artificial external patients × 121 nuclei, 17 endpoints, 15 variants (including privileged composition diagnostics and independent endpoint regressors), 277,695 unique held-out endpoint records. Nine tests passed. All modes (study, predict, external, preflight, signature) executed. No real human data, segmentation model, external foundation model, or CUDA job was run. See `verification/integrity.json`, `verification/tests.log`, and the actual logs and summary tables. Large raw data, checkpoints, and OOF prediction tables are excluded from the repository; the commands in README regenerate them. Initial exploratory configuration/results are preserved separately in `verification/initial` (pre-revision code not included). Final config and code reproduce the final runs, subject to software/hardware numerical differences.

Primary artificial WNT5A–ROR2 transcript co-localization endpoint, patient-mean MAE:

| model | MAE | median patient Spearman |
|---|---:|---:|
| weighted median | 1.950618 | undefined |
| geometry | 1.958535 | 0.407712 |
| local | 1.668130 | 0.756174 |
| neighbors | 1.664386 | 0.769069 |
| joint mean | 1.647849 | 0.762556 |
| universal attention | 1.663234 | 0.754620 |
| mechanism-conditioned attention | 1.667334 | 0.750372 |
| boosted endpoints | 1.702867 | 0.718509 |
| shuffled morphology | 1.949162 | 0.327834 |
| shuffled counts | 1.991345 | -0.094357 |

Attention improves the weighted median by 0.283284 MAE units, but mean pooling beats attention by 0.019485. Thus the new attention mechanism has NOT earned superiority. Local/context risk decomposition on the additive model family yields +0.153471 and +0.157215 for the primary endpoint, +0.001041 and +0.323216 for the artificial ER stress cell endpoint. The simulation intentionally links particular transcripts to local and neighbor signals; these are implementation checks, not discoveries. External locked attention primary MAE 1.660509, median Spearman 0.752606, three artificial patients. Image-only and measured pathways have identical gene proportions (maximum absolute difference 0). Calibration uses two patients at 60% nominal patient-level coverage, NOT a 90% guarantee.

Synthetic functional response fixture uses a known linear signal plus noise, 50 discovery/25 replication patients. Discovery OOF Spearman 0.933253, replication Spearman 0.846923. Candidate weights are NOT a bortezomib resistance signature. No human functional results.

The initial implementation's count decoder had primary MAE 2.816928 versus median 1.950618. After introducing fit-patient scaling, fit-patient transcript prior, concentration reparameterization and increasing optimization budget, final attention MAE was 1.667334. Changes were selected on synthetic development results only, not real data. No individual component's improvement is isolated by this comparison. No formal significance or novel state-of-the-art claim is supported.
