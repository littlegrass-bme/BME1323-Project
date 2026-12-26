# Conference figures

Use the PDFs for print and the 3840 × 2160 PNGs for slides. All pages are 16:9.
Figure 2 contains six PAD-UFES-20 photographs, resized with attribution under CC BY 4.0. The collection includes no DDI photographs.
Statistical sources are in outputs/. Reviewed tables take precedence over identically named historical tables.

[Open the full proof](BME1323_Conference_Figures_EN.pdf)

| Figure | Title | Files | Evidence |
|---|---|---|---|
| 01 | Do stronger image features narrow demographic gaps? | [PNG](fig01_project_roadmap.png) · [PDF](pdf/fig01_project_roadmap.pdf) | docs/Fairness_Optimization_Protocol.md |
| 02 | Benign and malignant lesions in PAD-UFES-20 | [PNG](fig02_dataset_samples.png) · [PDF](pdf/fig02_dataset_samples.pdf) | [PAD-UFES-20 v1](https://doi.org/10.17632/zr7vgbcyr2.1), Pacheco et al. ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) |
| 03 | Malignancy prevalence differs across groups | [PNG](fig03_cohort_distribution.png) · [PDF](pdf/fig03_cohort_distribution.pdf) | DDI and PAD main statistics, M1 denominators |
| 04 | How the analysis cohorts were defined | [PNG](fig04_cleaning_flowchart.png) · [PDF](pdf/fig04_cleaning_flowchart.pdf) | DDI inclusion manifest and reviewed/pad/cohort_reconciliation.json |
| 05 | Six classifiers use four image representations | [PNG](fig05_model_architecture.png) · [PDF](pdf/fig05_model_architecture.pdf) | src/03_run_cv.py and src/pad/02_pad_run_cv.py |
| 06 | Thresholds and uncertainty are estimated separately | [PNG](fig06_stats_methods_guide.png) · [PDF](pdf/fig06_stats_methods_guide.pdf) | src/thresholds.py, src/fairness/common.py and src/44_preprocess_inference.py |
| 07 | DDI performance by skin tone | [PNG](fig07_ddi_performance_fairness.png) · [PDF](pdf/fig07_ddi_performance_fairness.pdf) | ddi/tables/stats_results.json |
| 08 | DDI discrimination and subgroup gaps | [PNG](fig08_ddi_gap_forest_roc.png) · [PDF](pdf/fig08_ddi_gap_forest_roc.pdf) | DDI out-of-fold scores and reviewed Ext Table 1 |
| 09 | DDI threshold and preprocessing sensitivity | [PNG](fig09_ddi_threshold_preprocess.png) · [PDF](pdf/fig09_ddi_threshold_preprocess.pdf) | Reviewed Ext Table 1 and DDI Table 9 |
| 10 | PAD performance by age | [PNG](fig10_pad_performance_by_age.png) · [PDF](pdf/fig10_pad_performance_by_age.pdf) | pad/tables/pad_stats_results.json |
| 11 | PAD discrimination and subgroup gaps | [PNG](fig11_pad_gap_forest_roc.png) · [PDF](pdf/fig11_pad_gap_forest_roc.pdf) | PAD lesion out-of-fold scores and reviewed Ext Table 2 |
| 12 | PAD threshold sensitivity and processing time | [PNG](fig12_pad_thresholds_runtime.png) · [PDF](pdf/fig12_pad_thresholds_runtime.pdf) | Reviewed Ext Table 2, DDI Table 4 and PAD runtime table |
| 13 | Subgroup gaps under different diagnostic mixes | [PNG](fig13_spectrum_confounding.png) · [PDF](pdf/fig13_spectrum_confounding.pdf) | Ext Tables 3, 3b, 4 and ext_spectrum_ni_holm_results.json |
| 14 | Training strategies and worst-group performance | [PNG](fig14_fairness_training_tradeoff.png) · [PDF](pdf/fig14_fairness_training_tradeoff.pdf) | fair_training_results.json and Ext Table 7 |
| 15 | Demographic inputs and image-feature fusion | [PNG](fig15_demographic_and_fusion.png) · [PDF](pdf/fig15_demographic_and_fusion.pdf) | Reviewed Ext Table 5, reviewed demographic_results.json and fair_fusion_results.json |
| 16 | Balanced accuracy and gaps across six thresholds | [PNG](fig16_multithreshold_dual_error_en.png) · [PDF](pdf/fig16_multithreshold_dual_error_en.pdf) | Reviewed Ext Tables 1 and 2 |
| 17 | AUC margins and changes in group performance | [PNG](fig17_mitigation_ni_sensitivity_en.png) · [PDF](pdf/fig17_mitigation_ni_sensitivity_en.pdf) | Ext Table 7 and unrounded training and fusion comparisons |
| 18 | Which cases did the models miss or flag? | [PNG](fig18_error_case_analysis_en.png) · [PDF](pdf/fig18_error_case_analysis_en.pdf) | Reviewed Ext Tables 8 and 9 and Ext Table 12 |
