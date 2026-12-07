# Output Layout: Unified Workstream Subtrees

Migration completed on **2026-12-07**. All scripts now write to isolated workstream subtrees without flat `outputs/{tables,figures,predictions}/` collisions:

| Workstream | Directory | Contents |
|---|---|---|
| **DDI Pilot** | `outputs/ddi/` | `tables/` (`Table1..11`, `TableS1..S7`, JSONs), `figures/` (`Fig1..6`, `FigS1/S3`), `predictions/` (`oof_probabilities.csv` & `inclusion_manifest.csv` tracked; intermediates gitignored) |
| **PAD-UFES-20 Main** | `outputs/pad/` | `tables/` (`PAD_Table1..24`, `PAD_Table_Main..`, JSONs), `figures/` (`FigPAD1..2`, `PAD_Fig*`), `predictions/` (gitignored locally due to `patient_id`) |
| **Fairness & Confounding** | `outputs/fairness/` | `tables/` (`Fair_Table1..5.{csv,md}`, JSONs), `predictions/` (gitignored locally due to `patient_id`) |
| **Unified Report Figures** | `outputs/report_figures/` | `fig01_project_roadmap.png` .. `fig15_demographic_and_fusion.png` (300 DPI PNG) |
| **Archived DermaCon** | `outputs/archive/dermacon/` | Terminated dataset audit tables (`DermaCon_Table0..15`, JSONs) |
