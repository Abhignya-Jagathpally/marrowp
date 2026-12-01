# Marrow Niche V3

**Mechanism-conditioned morphospatial inference (MCMI)**: a research implementation for determining which drug-resistance-associated transcriptional programs are recoverable from multiple myeloma bone marrow morphology, how spatial context contributes, and where recoverability is limited.

This is research software, not a drug-response predictor, validated diagnostic, or demonstrated novel algorithm. The only executed experiments in this release use artificial data. The synthetic registry is deliberately blocked in human study mode. A candidate drug signature is never automatically approved.

## Quick start

Python 3.11+; install the appropriate PyTorch build for CPU or CUDA. `requirements-tested.txt` records the installed versions in the verification environment; `requirements.txt` gives supported ranges, not a fully resolved lockfile.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python scripts/synthetic.py --out datasets/synthetic
bash scripts/run.sh configs/synthetic.yaml --mode preflight --out runs/preflight
bash scripts/run.sh configs/synthetic.yaml
python scripts/synthetic.py --out datasets/external --patients 3 --seed 91 --prefix EXT
bash scripts/run.sh configs/synthetic.yaml --mode external \
  --manifest datasets/external/manifest.json --checkpoint runs/synthetic/model.pt --out runs/external
bash scripts/run.sh configs/synthetic.yaml --mode predict \
  --manifest datasets/external/manifest.json --checkpoint runs/synthetic/model.pt --out runs/predict
python scripts/synthetic_response.py
bash scripts/run.sh configs/synthetic.yaml --mode signature \
  --discovery datasets/signature/discovery.csv --replication datasets/signature/replication.csv --out runs/signature
```

`main.py` is the orchestration entrypoint; `scripts/run.sh` invokes it unbuffered. The Slurm template is optional, with site-specific resource requests to edit. Change `device` in YAML for CPU/GPU. No data are downloaded automatically, no hidden model downloads occur, and no precomputed synthetic metrics are used to generate predictions.

## Human data: first run the feasibility check

1. Read [data contract](docs/DATA.md), [biological specification](docs/BIOLOGY.md), and [protocol](docs/PROTOCOL.md). Download the individual verified Xenium files from the GEO records in `resources/datasets.json` and curate patient/slide provenance. Obtain DAPI-derived instance segmentation and validate registration. Do not treat image-only segmentation as already validated.
2. Prepare manifests following `resources/manifest.example.json` (example scale is not a default; verify each image). Run:

```bash
bash scripts/run.sh configs/study.yaml --mode preflight \
  --manifest datasets/human/manifest.json \
  --external-manifest datasets/external_human/manifest.json --out runs/human_preflight
```

3. Review the actual shared panel and freeze a denominator universe and program definitions. The registry tool deliberately fails on missing genes; do not replace missing biological genes with zeros. A separate curated drug response table can be processed in `signature` mode; the candidate needs replication and biological approval before inclusion. See `docs/DATA.md` for the exact schema. `resources/human_registry.json` is intentionally **not supplied** because the shared panel and signature have not been verified.

```bash
python scripts/registry.py --panel-report runs/human_preflight/panel_report.json \
  --universe datasets/human/reviewed_universe.json \
  --programs datasets/human/reviewed_programs.json --output resources/human_registry.json
bash scripts/run.sh configs/study.yaml --mode study \
  --manifest datasets/human/manifest.json --out runs/human
```

The human configuration contains proposed hyperparameters, not tuned settings. Freeze them before evaluation or implement inner patient-level tuning. No test fold influences the encoder or its feature scaler. The deployed variant is prespecified, not chosen based on the reported held-out results.

## Architecture

```
main.py
marrow/
  common.py                 # configuration, hashes, seed, quantitative logging
  data/                     # XeniumReader, NuclearPatches, CohortReader, SpatialGraph
  biology/                  # ProgramRegistry, DrugSignatureDiscovery
  models/                   # PatchEncoder, masked CNN, MechanismDecoder, SpatialAttention, EndpointBaseline
  training/                 # GraphBatcher, Trainer, PatientStudy, CompositionDiagnostic
  evaluation/               # patient risks, reliability, recoverability decomposition
configs/                    # synthetic CPU and proposed human GPU settings
resources/                  # frozen synthetic registry, manifest example, dataset registry
scripts/                    # shell entrypoint, data preparation, signature fixture, Slurm
verification/               # actual execution logs and compact results
```

The model predicts mutually exclusive transcript category proportions with a Dirichlet-multinomial observation model. Program scores, equal-cell-weighted neighborhood summaries and WNT5A–ROR2 transcript co-localization derive from that distribution. Counts are not available to the image predictor. RNA-zero cells stay in the image graph; only measured-target loss/evaluation is restricted to nonzero denominator depth. External inference has a separate all-image support; neighborhood intervals from matched RNA support are not exported for image-only use.

`encoder.kind` supports `handcrafted`, `masked_cnn` (small self-supervised reconstruction CNN trained on fit patients), and `torchscript` (locally supplied trusted encoder with SHA-256 and [B,1,H,W] -> [B,D] adapter). The third option has not been executed here. This is not a Cell-DINO or MAE ViT implementation; see references for motivation. To compare encoder variants, use separate config files and identical patient partitions.

## Outputs

- `folds.json`, `frozen_registry.json`, `run.json`: provenance and partitions.
- `oof_predictions.csv.gz`, `oof_patient_metrics.csv`, `oof_summary.csv`, `oof_cell_type_metrics.csv`: unique held-out results.
- `oof_recoverability.csv`: Shapley-style local/context risk decomposition for the four additive views and paired comparator differences (descriptive intervals).
- `reliability.csv`: count-thinning split-half correlations; not a theoretical ceiling.
- `model.pt`, `calibration.json`: prespecified locked checkpoint and calibration patient IDs/widths.
- `predictions.csv.gz`: image-only gene proportions and research spatial scores with coordinates; use only trusted checkpoints.
- `external_*`: locked evaluation and empirical coverage, not a guarantee under domain shift.
- Signature mode: candidate weights, fold sign agreement, discovery OOF predictions, independent replication and source hashes.

See [verification](docs/VERIFICATION.md) for actual results. Attention did not beat simpler pooling in the final artificial experiment; this is retained as a negative result. See [protocol](docs/PROTOCOL.md) for required additional work, including spatial null inference, replication, biological validity, and memory profiling.
