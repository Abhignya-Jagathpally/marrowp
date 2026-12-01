# MarrowP

Study resistance-associated molecular programs in multiple myeloma marrow using paired DAPI and Xenium. Primary hypothesis: morphological information beyond cellular composition and position at cell and 30 µm neighborhood scales. Phase 10's four-marker study is supporting evidence, not the primary biological hypothesis.

Historical reproduction: [Phase 10 instructions](docs/PHASE10_FROZEN.md). Original releases and evidence remain in `archive/` and `evidence/`. See [cleanup receipt](docs/CLEANUP.json). `python main.py verify-evidence` and `bash scripts/reproduce_final.sh` remain supported.

## Active research development

Read [multiscale research contract](docs/MULTISCALE_RESEARCH.md) for the original hypothesis, mathematical formulation, verified literature, ablations and current limitations.

```sh
bash scripts/run_research.sh
python main.py program-screen --help
```

The first command runs the preserved evidence check, synthetic component tests and a CPU-only synthetic integration experiment. The second exposes the original 21-biopsy molecular feasibility screen. No real image or molecular prediction model is validated by the smoke experiment.
