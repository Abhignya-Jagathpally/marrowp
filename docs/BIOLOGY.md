# Biological specification and claim boundaries

The primary question is conditional recoverability of **drug-resistance-associated transcriptional programs** from DAPI morphology and spatial organization. It does not equate RNA abundance with resistance, protein activity, gene mutations, receptor occupancy or clinical outcome.

- WNT5A/ROR2: Frenquelli et al. (Leukemia 2020) experimentally link ROR2 to myeloma microenvironment interaction and AKT activation: https://pubmed.ncbi.nlm.nih.gov/31148590/. V3 predicts separate transcripts and a distance-weighted ligand–receptor co-localization proxy. It is not a signaling measurement. Primary biological receiver-specific analysis needs curated malignant plasma cell labels; the simulator's `plasma` label is not malignancy evidence.
- MIF, UPR/proteostasis, proteasome subunits, Wnt antagonists, cytotoxic comparator: V2 investigator-defined candidate sets, retained in the artificial fixture only. See BIOLOGY_V2.md. These sets have no validated universal direction of resistance.
- Independent drug-response-grounded signed signatures: The Functional Transcriptomic Landscape Informs Therapeutic Strategies in Multiple Myeloma (Cancer Research 2025), https://doi.org/10.1158/0008-5472.CAN-24-0886, reports ex vivo drug sensitivity and molecular data. Use drug-specific patient-level matching and predefine resistance direction, sample eligibility, regimen, prior treatment, endpoint and covariates. Synapse link https://doi.org/10.7303/syn53254572. Access not checked here.
- Yip et al. Blood 2025 https://doi.org/10.1182/blood.2025028896: human marrow spatial heterogeneity, no universal supportive niche. GSE299193 human subseries of GSE299207; 5,001-gene panel for principal cohort.
- Koops et al. Blood Cancer Discovery 2026 https://aacrjournals.org/bloodcancerdiscov/article/7/6/999/789643/Spatial-Profiling-Identifies-a-Distinct-and: independently deposited spatial study GSE345302. Custom panel; exact gene intersection must be read from data, not inferred from paper panel counts. Same endpoint transformation and denominator are required.

GSE9782 is a candidate orthogonal clinical association dataset, not an image-paired validation cohort. Its microarray measurements cannot be passed as normalized transcript proportions without separately justified and validated assay mapping. No verified dataset pairing morphology and subsequent drug response was acquired. A direct clinical claim requires such a cohort.

## Representation and methodological precedent

- Cell-DINO, PLOS Computational Biology 2025, https://doi.org/10.1371/journal.pcbi.1013828. Fluorescence SSL motivates testing domain-specific encoders; does not establish DAPI marrow transfer.
- He et al., Masked Autoencoders Are Scalable Vision Learners, CVPR 2022, https://doi.org/10.1109/CVPR52688.2022.01553. Inspiration for masked reconstruction; the implemented lightweight CNN is not the paper's architecture.
- GHIST, Nature Methods 2025, https://doi.org/10.1038/s41592-025-02795-z. Single-cell H&E spatial expression prediction; strong comparison direction, not a directly executed comparator.
- Benchmarking the translational potential of spatial gene expression prediction from histology, Nature Communications 2025, https://doi.org/10.1038/s41467-025-56618-y. Motivates cross-study evaluation.
- MISTy multiview spatial modeling, https://doi.org/10.1186/s13059-022-02663-5. Prior work on separate spatial views; do not claim novelty for multiview decomposition alone.

The proposed original contribution is the integration of drug-response-grounded signatures, mechanism-conditioned count decoding and patient-level conditional molecular recoverability. Novelty and biological value remain hypotheses.
