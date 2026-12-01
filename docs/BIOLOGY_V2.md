# Biology and claim boundaries

Primary question: can morphology and spatial organization recover **resistance-associated transcript abundance**, and does this persist conditional on measured cell identity and neighborhood composition? A positive answer does not prove mechanism, active pathway, resistant cell state or clinical response.

| Candidate | Evidence | Caveat |
|---|---|---|
| WNT5A/ROR2 | Frenquelli et al., Leukemia 2020, https://pubmed.ncbi.nlm.nih.gov/31148590/ | Adhesion/AKT evidence; sum cannot establish ligand–receptor signaling, receptor protein abundance or therapy response. Individual ligand and receptor endpoints are also included. |
| MIF | Zheng et al., JNCI 2016, https://pubmed.ncbi.nlm.nih.gov/27381622/ | Mechanistic chemoresistance association, not a universal predictor. |
| ER stress | Leung-Hagesteijn et al., Cancer Cell 2013, https://pmc.ncbi.nlm.nih.gov/articles/PMC4118579/ | HSPA5, HSP90B1, DNAJB9, DDIT3 are a subset of reported UPR changes, not a validated signature. Reduced XBP1s-dependent maturation can confer PI resistance. Total transcript count is not splice-isoform or pathway activation. |
| Wnt–UPR | Spaan et al., Blood Adv 2023, https://doi.org/10.1182/bloodadvances.2022008442 | Wnt inhibitors enhanced bortezomib-induced death; no universal sign for all UPR genes. |
| Proteasome beta | https://pubmed.ncbi.nlm.nih.gov/32561655/ | PSMB5/6/7 expression and mutations linked to sensitivity in experimental models. Transcripts cannot establish mutations or active proteasome. |
| Wnt antagonists, cytotoxic effectors | Biological comparators | Not assumed to be true nulls in human tissue; composition and local structure may make these recoverable. |

CAM-DR foundation: Damiano et al., Blood 1999, https://pubmed.ncbi.nlm.nih.gov/10029595/. Registry is investigator-defined; no claim that every gene is represented in either Xenium panel. All associations are hypotheses to test before outcome-based endpoint selection.

## Orthogonal outcome evidence

GSE9782 (Mulligan et al., Blood 2007, https://pubmed.ncbi.nlm.nih.gov/17185464/; https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE9782) contains pretreatment tumor expression and treatment response. It is not paired with the spatial images. Use curated patient IDs, pretreatment samples, exact regimen, trial, endpoint definition and gene-probe mapping. Do not treat array probe values as Xenium counts. A curated table must contain `patient,trial,treatment,nonresponse` (0 or 1), and normalized gene columns. Predefine response mapping according to trial criteria; exclude unevaluable or ambiguous responses. The implemented trial-stratified within-trial mean z-score association uses an equally weighted mean AUC for nonresponse, within-trial label permutations and BH adjustment across available programs. Outcome-free gene z-scoring uses the whole trial because this is descriptive association, not predictive held-out validation. No covariate adjustment, treatment-interaction estimation, causal or predictive claim. Real clinical execution and independent replication outstanding. Tumor-enriched bulk may be inappropriate for stromal ligand signals, and this bridge cannot validate a morphology-derived response model. A direct test requires pretreatment registered images, measured molecular targets and subsequent treatment response in the same independent patients, with appropriate adjustment and endpoint design.
