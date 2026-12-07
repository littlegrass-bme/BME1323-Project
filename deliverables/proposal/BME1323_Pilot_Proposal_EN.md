# Evaluating and Mitigating Demographic Disparities in Automated Skin-Lesion Classification

**Author:** Student Investigator | **Course:** BME1323 Medical Statistics and Data Analysis | **Date:** December 14, 2026

---

## 1. Introduction

Automated classifiers for skin-lesion malignancy screening often achieve high aggregate accuracy, yet aggregate metrics can mask uneven performance across patient subgroups. Variations in background skin tone alter lesion-to-skin color contrast, while patient age influences both malignancy prevalence and the frequency of benign aging mimickers such as seborrheic keratoses. Prior dermatology benchmarks (Daneshjou et al., 2022) also show that subgroup performance differences frequently co-occur with shifts in clinical image characteristics and disease composition.

**Research Question.** In automated skin-lesion malignancy classification, does improving overall diagnostic discrimination through richer visual representations simultaneously improve fairness across skin-tone and age groups? If subgroup disparities persist, how can we separate dataset confounding from model behavior and design targeted mitigations without collecting additional training data?

**Objectives and Significance.** This project pursues three statistical goals: (1) to compare interpretable color baselines, traditional nonlinear models, and pretrained deep visual probes under a shared, leak-free validation design; (2) to quantify how operating thresholds, disease spectrum, and prevalence gradients affect observed subgroup gaps; and (3) to test whether fairness-aware training or feature fusion reduces subgroup disparities while preserving overall diagnostic utility. Establishing this evaluation pipeline supports safer clinical screening across diverse patient populations.

---

## 2. Pilot Project: Feasibility and Skin-Tone Fairness on DDI

To validate our modeling and statistical inference pipeline before full-scale analysis, we conducted a pilot study on the Stanford Diverse Dermatology Images (DDI) dataset. A third candidate dataset (DermaCon-IN) was excluded after initial auditing left only 23 malignant images, which provided insufficient statistical power.

**Pilot Dataset (DDI).** DDI consists of outpatient clinical camera images with biopsy-confirmed binary malignancy labels (0 = benign, 1 = malignant). After removing 5 duplicate or skin-tone-conflicting records, we locked 651 images (166 malignant, 25.5%) across three Fitzpatrick Skin Type (FST) groups (**Table 1**). Because DDI does not provide patient identifiers, the single image serves as the analysis unit in the pilot study.

| Fitzpatrick Skin Type (FST) | Benign Images | Malignant Images | Total Images | Malignancy Rate |
|---|---:|---:|---:|---:|
| Light (FST I–II) | 159 | 45 | 204 | 22.1% |
| Medium (FST III–IV) | 167 | 73 | 240 | 30.4% |
| Dark (FST V–VI) | 159 | 48 | 207 | 23.2% |
| **DDI Total** | **485** | **166** | **651** | **25.5%** |

**Model Progression and Leak-Free Validation.** On uncropped raw images, we compare six models across three complexity tiers to separate feature representation from classifier nonlinearity: statistical baselines using L2-regularized Logistic Regression (LR) on 24-dimensional RGB and HSV color statistics (Model M1) and 36-dimensional color plus center-surround contrast features (Model M2); nonlinear tabular learners using Random Forest (RF, Model M3a) and Radial Basis Function Support Vector Machine (RBF-SVM, Model M3b) on the 36 features; and frozen ImageNet-pretrained deep embeddings from Residual Network (ResNet50, Model M4a) and Vision Transformer (ViT-B/16, Model M4b) paired with L2 logistic probes. All six models run inside an identical 5-fold outer by 4-fold inner stratified nested cross-validation (stratified by skin tone and malignancy, fixed seed 42). Feature scaling, regularization tuning, and operating thresholds are fitted strictly inside inner folds without class reweighting, preserving natural prevalence in predicted probabilities.

**Evaluation Metrics, Operating Thresholds, and Statistical Design.** Because class imbalance distorts raw accuracy, we define our diagnostic metrics and statistical tests prior to evaluation:
- *Diagnostic Metrics*: **Sensitivity** measures true malignant recall (missed-cancer risk), while **Specificity** measures true benign exclusion (false-alarm risk). **ROC-AUC** (Area Under the Receiver Operating Characteristic Curve) summarizes threshold-free ranking, and the **Brier score** measures mean squared probability error, jointly capturing both discrimination and probability calibration.
- *Operating Threshold Rationale*: In the pilot study, we anchor inner-fold thresholds to target **80% overall specificity** so models are compared under a controlled false-alarm budget that prevents overwhelming dermatology referral clinics. Anchoring solely on specificity controls one error type at a time; in the formal extended study, we will also examine threshold alignment methods that jointly balance false positives and false negatives, such as overall accuracy or Youden's index.
- *Statistical Tests and Multiplicity Control*: **95% Confidence Intervals (CIs)** are estimated via 1,000-replicate stratified bootstrap resampling. Pairwise ROC-AUC comparisons use the **paired DeLong test**, which evaluates correlated AUC differences via U-statistic covariance: Z = (AUC_A − AUC_B) / sqrt(Var_A + Var_B − 2·Cov). Binary error rates are compared via the **exact McNemar test** on discordant prediction pairs (b vs. c). Each **p-value** quantifies the probability of observing a difference at least as extreme as the measured result under the null hypothesis of equal performance. Because testing six models simultaneously inflates Type I error, we apply **Holm-Bonferroni** step-down adjustment across the six-model family to control the family-wise error rate while retaining higher power than standard Bonferroni.
- *Pilot Fairness Criterion*: In the pilot phase, we measured the signed dark-minus-light sensitivity gap (ΔSens = FST V–VI minus FST I–II) at 80% target specificity alongside worst-group sensitivity. Because evaluating sensitivity alone omits false-positive balance across groups, the formal extended study will add subgroup **overall accuracy** ((TP + TN) / N) and **balanced accuracy** to jointly capture both error types.

![DDI Pilot Results: Overall ROC and Dark-vs-Light Sensitivity Gap](figures/prop_fig1_ddi_pilot_en.png)

*Figure 1. Pilot evaluation on DDI (n = 651). (A) Overall ROC curves comparing color baselines (M1–M3b) against frozen deep probes (M4a, M4b). (B) Dark-minus-light sensitivity gap (ΔSens) with 95% bootstrap CIs at 80% target specificity; red denotes Holm-significant deficits (M1, M3a), orange denotes raw significance only (M2), and blue denotes wide intervals crossing zero.*

**Pilot Findings and Feasibility.** Two representative findings (**Figure 1**) validate our design and answer the pilot question:
1. *Stronger features raise overall discrimination without guaranteeing subgroup parity.* Upgrading from color baseline M1 to ResNet50 probe M4a raises overall ROC-AUC from 0.599 to 0.737 (paired DeLong p < 0.001) and doubles sensitivity at matched ~80% specificity (0.259 to 0.554). At this operating point, shallow models M1 (ΔSens = −0.233, Holm p = 0.042) and M3a (−0.257, Holm p = 0.042) show Holm-significant dark-skin sensitivity deficits. Wide CIs crossing zero in M4a (+0.046, p = 0.641) and M4b (−0.054, p = 0.603) reflect limited statistical power in the dark-skin malignant group (48 cases), leaving equivalence unconfirmed.
2. *Threshold sensitivity and preprocessing checks confirm baseline stability.* Shifting to an 80%-sensitivity anchor reverses M3a's gap from −0.257 to +0.050, confirming that fairness conclusions depend on the operating point. Supplementary cropping and brightness normalization checks slightly reduced M4a AUC (0.698–0.711 vs. 0.737) without Holm-significant gap gains, confirming raw uncropped images as our baseline.

---

## 3. Extended Project: Age Fairness, Confounding Control, and Mitigation on PAD-UFES-20

Building on the validated DDI pilot pipeline, the formal extended study investigates age-related disparities, confounding mechanisms, and mitigation strategies on **PAD-UFES-20** (smartphone clinical images). After excluding 730 precancerous actinic keratosis (ACK) lesions and 22 conflicting records, the overall classification cohort holds 1,236 lesions (966 patients), and the consistent-age fairness cohort locks **1,224 lesions across 961 patients** (**Table 2**). Because one patient can contribute multiple lesions, lesion probabilities are averaged per lesion (patient + lesion key), folds are split strictly at the patient level, and **patient-clustered bootstrap** and clustered Wald tests serve as primary inference.

| Age Group | Benign Lesions | Malignant Lesions | Total Lesions | Patients | Malignancy Rate |
|---|---:|---:|---:|---:|---:|
| Younger (<50 yrs) | 180 | 104 | 284 | 243 | 36.6% |
| Middle-Aged (50–64 yrs) | 109 | 313 | 422 | 331 | 74.2% |
| Older (≥65 yrs) | 115 | 403 | 518 | 387 | 77.8% |
| **PAD Age Cohort Total** | **404** | **820** | **1,224** | **961** | **67.0%** |

**Research Hypotheses and Study Design.** The extended study tests three hypotheses:
- *Hypothesis 1 (Disease-Spectrum Confounding)*: Benign diagnosis composition shifts strongly with age in PAD (76.7% melanocytic nevi [NEV] under 50 yrs vs. 94.8% seborrheic keratoses [SEK] at 65+ yrs). Using direct standardization across NEV and SEK proportions and within-SEK stratification, we will test whether age specificity gaps vanish once diagnosis mix is matched or persist within identical benign diagnoses.
- *Hypothesis 2 (Demographic Shortcut Hazard)*: Because malignancy prevalence doubles from 36.6% to 77.8% across age groups, concatenating explicit age features or age-image interaction terms (via Principal Component Analysis [PCA]) may act as a prevalence shortcut (Yang et al., 2024), increasing false alarms on older benign lesions.
- *Hypothesis 3 (Demographic-Free Mitigation)*: Without demographic inputs at test time, Group Distributionally Robust Optimization (Group DRO, Sagawa et al., 2020) or block-normalized fusion of age-stable local contrast features (M2) with deep embeddings can narrow elderly specificity gaps and improve worst-group performance while maintaining overall AUC within a pragmatic 0.020 working tolerance (subject to sensitivity checks across operating points).

![Confounding Standardization and Demographic Shortcut Audit on PAD](figures/prop_fig2_spectrum_confounding_en.png)

*Figure 2. Exploratory PAD confounding and shortcut checks (1,224 lesions, 961 patients). (A) Direct standardization across benign NEV and SEK proportions preserves ResNet50 (M4a)'s elderly specificity drop. (B) Age alone predicts malignancy strongly (AUC 0.706), and explicit age fusion widens elderly false-alarm gaps.*

**Brief Note on Preliminary Exploration.** Initial exploratory runs on PAD have been executed to verify pipeline readiness (**Figure 2**). Early observations suggest that M4a's elderly specificity drop persists after NEV/SEK standardization, explicit age fusion exploits the age-prevalence shortcut to widen elderly false-alarm gaps, and M2-plus-deep fusion alongside Group DRO show promising mitigation patterns. An exploratory automatic skin-tone fusion test on DDI yielded no meaningful benefit and is excluded from further development.

**Risks and Mitigations.** First, signed difference-in-differences (ΔΔ = Gap_new − Gap_base) can reach significance while worst-group gains or three-group maximum absolute gaps (MaxAbsGap) remain exploratory after Holm adjustment; we will report signed ΔΔ, absolute-gap reductions, and worst-group CIs side by side. Second, fold-frozen cuts can cause modest realized specificity drift across methods (roughly 79%–83%, up to 77.0%–83.5%); we will audit dual-error alignment alongside fixed-sensitivity points. Third, only 15.7% of PAD benign lesions are biopsy-verified and DDI lacks patient identifiers; both are treated as contextual study boundaries rather than causal claims.

---

## 4. Substantive Research Plan and Expected Outcomes

Following this proposal, work from **December 15 to January 9** centers on rigorous statistical verification, dual-error evaluation, and error analysis (**Table 3**).

| Window | Substantive Research Tasks | Expected Research Output |
|---|---|---|
| **Dec 7 – Dec 14, 2026** | Finalize research framing, dataset audit tables, and pilot feasibility synthesis | Written Project Proposal completed |
| **Dec 15 – Dec 22, 2026** | **Dual-Error & Robustness Verification**: evaluate sensitivity-anchored, specificity-anchored, and joint accuracy/balanced-accuracy operating points for Group DRO and feature fusion; audit realized specificity drift and pragmatic AUC tolerance | Cross-threshold robustness tables and dual-error fairness comparisons |
| **Dec 23 – Dec 29, 2026** | **Multiplicity Audit & Error Analysis**: finalize Holm-Bonferroni family-wise checks (ΔΔ, MaxAbsGap, worst-group CIs); inspect DDI dark-skin false negatives and PAD elderly SEK false positives to identify visual failure patterns | Error-analysis synthesis and 8-minute English Presentation (Dec 30) |
| **Dec 31, 2026 – Jan 9, 2027** | **Final Synthesis & Reproducibility**: complete 8-section conference-style Final Report and package seed-locked, leak-free analysis scripts | Conference-style Final Paper and reproducible fairness workflow |

**Expected Research Outcomes.** Upon completion, this project will deliver: (1) a reusable, leak-free statistical fairness evaluation framework covering paired tests, patient-clustered resampling, dual-error metrics, and Holm multiplicity control; (2) empirical evidence distinguishing disease-spectrum confounding, demographic shortcut risks, and demographic-free mitigation boundaries; and (3) a fully reproducible analytical pipeline.

---

**References.** Daneshjou et al. (*Sci Adv*, 2022, DOI: 10.1126/sciadv.abq6147); Sagawa et al. (*ICLR*, 2020); Lin et al. (*Nat Commun*, 2023, DOI: 10.1038/s41467-023-41974-4); Yang et al. (*Nat Med*, 2024, DOI: 10.1038/s41591-024-03113-4); Pacheco & Krohling (*Comput Biol Med*, 2020, DOI: 10.1016/j.compbiomed.2019.103545).
