# BME1323-Project: Evaluating and Mitigating Demographic Disparities in Skin-Lesion Classification

Independent course research project for **ShanghaiTech BME1323 (Medical Statistics and Data Analysis)**.

**Core Research Question.** Does improving overall diagnostic performance (from simple color statistics to pretrained deep features) automatically improve demographic fairness across skin tones and age groups? If not, how can we mitigate subgroup disparities without adding training samples or relying on demographic shortcuts?

## Key Findings (Frozen)

1. **Higher overall AUC does not guarantee fairness.** Pretrained ResNet50 (`M4a`) and ViT-B/16 (`M4b`) substantially outperform color baselines (`M1–M3b`) in overall ROC-AUC on both **DDI** (0.737 vs 0.599) and **PAD-UFES-20** (0.954 vs 0.859). At 80% target specificity, `M1` and `M3a` show Holm-significant dark-skin sensitivity deficits on DDI (`ΔSens` −0.233 / −0.257, Holm *p* = 0.042), whereas `M4a` shows a Holm-significant elderly specificity drop on PAD (`ΔSpec` −0.155, Holm *p* = 0.006) that persists even within the same benign diagnosis (`SEK` direct standardization −0.189). Non-significance in DDI deep probes (`n_dark_malignant = 48`) does not prove fairness.
2. **Explicit demographic fusion exploits prevalence shortcuts and worsens disparities.** On PAD, age alone (`D1`) predicts malignancy with AUC 0.706 because malignancy prevalence climbs from 36.6% (`<50`) to 77.8% (`≥65`). Appending age (`D2`/`D4`) nudges overall AUC (+0.006) while worsening elderly `ΔSpec` from −0.155 to −0.252 / −0.266 (*p* ≤ 0.003).
3. **Targeted mitigation without demographic inputs at test time.** Fusing 36-d local color-contrast features (`M2`) with ResNet50 (`M2+M4a`) lifts PAD AUC to 0.942 (+0.023, **Holm *p* = 0.002**) and narrows `ΔSpec` to −0.058 (*p* = 0.012). Applying **Group DRO** (`A2`) to PAD `M4b` preserves non-inferior AUC (0.946 vs 0.954, pre-specified margin −0.020), shifts signed `ΔSpec` to +0.006 (`ΔΔSpec` +0.126, *p* = 0.001), and yields an exploratory worst-group specificity rise from 0.730 to 0.798 (raw *p* = 0.026, Holm *p* = 0.156).

---

## Repository Structure

```text
deliverables/
  proposal/             # Dec 14 Written Proposal (EN & ZH MD / HTML / <=4-page PDF + EN figures)
reports/
  BME1323_项目研究报告.md / .html   # Concise human-readable research overview (Humanizer-zh)
  项目进度总览.md                     # Current milestone & deliverable status
  archive/                            # Archived intermediate progress & data-audit reports
docs/
  Final Project 项目要求.md           # Course grading rubric & deadlines
  Fairness_Optimization_Protocol.md  # Pre-specified protocol, non-inferiority margin & Holm families
  REPO_CLEANUP_SUGGESTIONS.md        # Conservative cleanup audit for logs/legacy files
src/
  01..15_*.py, 40..44_*.py           # DDI baseline CV, stats, robustness & P0-P3 preprocessing
  30..39_*.py, pad/                  # PAD data acceptance, GPU feature extraction & clustered inference
  fairness/                          # Spectrum confounding, Group DRO & fusion experiments
  report/                            # Proposal PDF builder, EN proposal figs & Chinese HTML renderer
outputs/
  ddi/                               # DDI tables, figures & tracked OOF/manifest
  pad/                               # PAD data-prep & modeling tables/figures (patient predictions gitignored)
  fairness/                          # Phase-2 confounding, Group DRO & fusion tables/JSONs
  report_figures/                    # Unified Chinese report figures (fig01..fig15)
  archive/dermacon/                  # Terminated DermaCon-IN audit tables
  OUTPUT_LAYOUT.md                   # Output subtree map
```

## Privacy & Reproducibility Rules

- **Local-only files (`.gitignore` enforced):** `ddi_data/`, `cache/`, raw images, model checkpoints, files `> 5 MB`, `outputs/pad/predictions/*.csv`, and `outputs/fairness/predictions/*.csv` (containing `patient_id`) are never committed to GitHub.
- **Python environment:** `E:\anaconda\envs\py39\python.exe` (PyTorch CUDA on NVIDIA RTX 5060 Ti, scikit-learn 1.6.1, scipy 1.13.1, statsmodels 0.14.6).

## Key Build & Verification Commands

```powershell
# Render Chinese HTML report
E:\anaconda\envs\py39\python.exe src\report\render_html_report.py

# Regenerate <=4-page EN & ZH Pilot Proposal PDFs (from existing frozen results)
E:\anaconda\envs\py39\python.exe src\report\plot_proposal_figures_en.py
E:\anaconda\envs\py39\python.exe src\report\build_proposal.py
```
