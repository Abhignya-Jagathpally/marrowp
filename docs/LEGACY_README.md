# Marrow Niche Final

Research software for **inferring drug-resistance-associated transcriptional programs from bone marrow morphology in multiple myeloma**, disentangling geometry, local morphology, and spatial context. Not a clinical tool. The default is now a regional, multiresolution benchmark with patient-disjoint tuning, explicit molecular feasibility and independent all-view validation. V3 neural count decoder is preserved under `--mode study` as a cellular research comparator, not a validated superior model.

See [final research protocol](docs/FINAL_RESEARCH.md), [V3 audit](docs/V3_AUDIT.md), [human data workflow](docs/HUMAN_RUN.md), and [verification](docs/FINAL_VERIFICATION.md). All verification data supplied here are artificial; no human model has been fit. `verification/v3_uploaded/` contains selected original uploaded outputs; `verification/final/` contains new computed results. Prior V3 documentation is historical.

## Install and smoke test

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python scripts/synthetic.py --out datasets/synthetic
python scripts/synthetic.py --out datasets/external --patients 3 --seed 91 --prefix EXT
bash scripts/run.sh configs/synthetic.yaml --mode feasibility --out runs/synth_feasibility
bash scripts/run.sh configs/synthetic.yaml --mode regional --out runs/synth_regional
bash scripts/run.sh configs/synthetic.yaml --mode regional-external --manifest datasets/external/manifest.json --checkpoint runs/synth_regional/regional.joblib --out runs/synth_external
bash scripts/run.sh configs/synthetic.yaml --mode regional-predict --manifest datasets/external/manifest.json --checkpoint runs/synth_regional/regional.joblib --out runs/synth_predict
```

Only load locally trusted `joblib` checkpoints: pickle deserialization can execute code. Synthetic regional `--mode regional-predict` skips privileged composition and displaced controls; use a truly image-derived centroid manifest to establish deployment. The synthetic manifest includes matrix paths, but prediction never opens them. The same coordinate source must be used to establish parity.

## Actual human work — do not repeat synthetic experiments as biological research

```bash
bash scripts/run.sh configs/study.yaml --mode catalog --accession GSE299193 --out datasets/geo/development
bash scripts/run.sh configs/study.yaml --mode catalog --accession GSE345302 --out datasets/geo/external
```

Review `catalog.json` and explicitly select GSM accessions and patient mappings. Use `--mode acquire` with `--samples` to download matrices and available cell tables first; add `--images` only after feasibility checks. See [human workflow](docs/HUMAN_RUN.md) for exact subsequent commands and reviewed manifest preparation. No patient IDs, panel intersection or drug signatures are invented. Real network access, data formats and image registration have not been tested end to end in this runtime. GPU is optional for regional models; use `--mode study` explicitly for V3. Regional implementation reads one slide image at a time and retains compact tile arrays; the legacy cellular implementation can be RAM-intensive.

## Root entry point

`main.py` accepts `catalog`, `acquire`, `feasibility`, `preflight`, `signature`, `regional`, `regional-external`, `regional-predict`, and legacy `study`, `external`, `predict`. Each operation logs before/after dimensions, counts, patient partitions, selected model hyperparameters, risk and provenance. Configuration and output paths are recorded in `run.json`. Use a new output directory per experiment; existing paths can be overwritten. The external study does not fit a model, scale selector or calibration parameter.
