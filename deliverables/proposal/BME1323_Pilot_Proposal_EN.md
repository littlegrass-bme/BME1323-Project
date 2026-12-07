# Evaluating and Mitigating Demographic Disparities in Automated Skin-Lesion Classification

**Author:** Independent Student Investigator | **Course:** BME1323 Medical Statistics and Data Analysis | **Date:** December 14, 2026

---

## 1. Introduction

Automated classifiers for skin-lesion malignancy screening often achieve high aggregate accuracy, yet aggregate scores can mask uneven performance across patient subgroups. Variations in background skin tone alter lesion-to-skin color contrast, while patient age influences both malignancy prevalence and the frequency of benign aging mimickers such as seborrheic keratoses. Prior dermatology benchmarks (Daneshjou et al., 2022) further show that subgroup differences often co-occur with shifts in clinical image appearance and disease composition.

**Research Question.** In automated skin-lesion malignancy classification, does improving overall diagnostic discrimination through richer visual representations simultaneously improve fairness across skin-tone and age groups? When disparities persist, how can dataset confounding be separated from model behavior to guide targeted mitigation without collecting extra training data?

**Objectives and Significance.** This study pursues two core objectives:
- **Diagnostic and Fairness Evaluation:** Compare interpretable color baselines, traditional tabular models, and pretrained deep visual probes under a shared, leak-free validation design while quantifying the roles of operating thresholds, disease spectrum, and prevalence gradients.
- **Demographic-Free Mitigation:** Test whether worst-group optimization or feature fusion reduces subgroup disparities while preserving overall diagnostic utility, establishing a reproducible safety-audit workflow for clinical screening.

---

## 2. Pilot Project: Feasibility and Skin-Tone Fairness on DDI

To validate the modeling pipeline and statistical inference framework before full-scale analysis, a pilot study was completed on the Stanford Diverse Dermatology Images (DDI) dataset. A third candidate dataset (DermaCon-IN) was audited and excluded because cleaning left only 23 malignant images, offering insufficient statistical power.

**Pilot Dataset (DDI).** DDI contains outpatient clinical camera images with biopsy-confirmed binary malignancy labels ($0$ = benign, $1$ = malignant). After removing 5 duplicate or skin-tone-conflicting records, 651 images (166 malignant, 25.5%) were locked across three Fitzpatrick Skin Type (FST) groups (**Table 1**). Because DDI lacks patient identifiers, the single image serves as the analysis unit in the pilot study.

| Fitzpatrick Skin Type (FST) | Benign Images | Malignant Images | Total Images | Malignancy Rate |
|---|---:|---:|---:|---:|
| Light (FST I–II) | 159 | 45 | 204 | 22.1% |
| Medium (FST III–IV) | 167 | 73 | 240 | 30.4% |
| Dark (FST V–VI) | 159 | 48 | 207 | 23.2% |
| **DDI Total** | **485** | **166** | **651** | **25.5%** |

**Comparison Groups and Leak-Free Design.** On uncropped raw images, six models spanning three complexity tiers are compared to isolate visual representation from classifier nonlinearity:
- **Statistical Baselines (M1, M2):** L2-regularized Logistic Regression (LR) on 24-dimensional RGB and HSV color statistics (Model M1), and on 36-dimensional color plus center-surround contrast features (Model M2).
- **Nonlinear Tabular Models (M3a, M3b):** Random Forest (RF, Model M3a) and Radial Basis Function Support Vector Machine (RBF-SVM, Model M3b) trained on the same 36 features.
- **Frozen Deep Visual Probes (M4a, M4b):** ImageNet-pretrained Residual Network (ResNet50, Model M4a) and Vision Transformer (ViT-B/16, Model M4b) embeddings paired with L2 logistic probes.

All six models share an identical 5-fold outer by 4-fold inner stratified nested cross-validation (stratified by skin tone and malignancy, fixed seed 42). Feature scaling, regularization tuning, and operating thresholds are fitted strictly inside inner folds without class reweighting, keeping predicted probabilities aligned with natural prevalence.

**Metrics, Operating Thresholds, and Statistical Tests.** Evaluation quantities and inference methods are specified prior to analysis:
- **Diagnostic Metrics:** Sensitivity measures malignant recall (missed-cancer risk), and Specificity measures benign exclusion (false-alarm risk). Area Under the Receiver Operating Characteristic Curve (ROC-AUC) summarizes threshold-free ranking, while the Brier score ($\frac{1}{N}\sum (p_i - y_i)^2$) jointly captures discrimination and probability calibration.
- **Clinical Rationale for 80% Specificity:** Anchoring inner-fold thresholds to target 80% overall specificity keeps false-positive referrals manageable in primary-care triage so models are compared under a controlled false-alarm budget. Because anchoring a single error rate does not jointly balance false positives and false negatives, the formal extended study will also explore dual-error threshold alignment methods such as overall accuracy or Youden's index.
- **Paired Tests and Holm-Bonferroni Rationale:** Stratified bootstrap resampling (1,000 replicates) estimates 95% Confidence Intervals (CIs). Pairwise ROC-AUC differences use the paired DeLong test via U-statistic covariance:
$$Z = \frac{\mathrm{AUC}_A - \mathrm{AUC}_B}{\sqrt{\mathrm{Var}(\mathrm{AUC}_A) + \mathrm{Var}(\mathrm{AUC}_B) - 2\,\mathrm{Cov}(\mathrm{AUC}_A, \mathrm{AUC}_B)}}$$
Binary error-rate differences use the exact McNemar test on discordant pairs ($b$ vs. $c$). Each p-value quantifies the probability of observing a difference at least as extreme under the null hypothesis of equal performance. Testing six models simultaneously inflates Type I error; therefore, Holm-Bonferroni step-down adjustment is applied across the six-model family to control the family-wise error rate with higher power than standard Bonferroni.
- **Pilot Fairness Criterion:** As an initial pilot criterion, disparity is measured by $\Delta\mathrm{Sens} = \mathrm{Sens}_{\text{FST V--VI}} - \mathrm{Sens}_{\text{FST I--II}}$ and worst-group sensitivity. Because sensitivity alone omits false-positive balance, the extended study will add subgroup overall accuracy ($\mathrm{Acc} = \frac{\mathrm{TP} + \mathrm{TN}}{N}$) and balanced accuracy to evaluate both error types together.

![DDI Pilot Results: Overall ROC and Dark-vs-Light Sensitivity Gap](figures/prop_fig1_ddi_pilot_en.png)

*Figure 1. Pilot evaluation on DDI ($n = 651$). (A) Overall ROC curves comparing color models (M1–M3b) against frozen deep probes (M4a, M4b). (B) Dark-minus-light sensitivity gap ($\Delta\mathrm{Sens}$) with 95% bootstrap CIs at 80% target specificity.*

**Pilot Findings and Feasibility.** Two findings (**Figure 1**) validate pipeline feasibility and address the pilot question:
- **Discrimination Gains vs. Subgroup Parity:** Upgrading from M1 to ResNet50 probe M4a raises overall ROC-AUC from $0.599$ to $0.737$ (paired DeLong $p < 0.001$) and doubles sensitivity at matched ~80% specificity ($0.259$ to $0.554$). At this threshold, shallow models M1 ($\Delta\mathrm{Sens} = -0.233$, Holm $p = 0.042$) and M3a ($-0.257$, Holm $p = 0.042$) show Holm-significant dark-skin deficits. Wide CIs crossing zero in M4a ($+0.046$, $p = 0.641$) and M4b ($-0.054$, $p = 0.603$) reflect limited power ($48$ dark malignant cases), leaving equivalence unconfirmed.
- **Threshold Sensitivity and Baseline Stability:** Switching to an 80%-sensitivity anchor reverses M3a's gap from $-0.257$ to $+0.050$, confirming that fairness conclusions depend on the operating point. Supplementary cropping and brightness checks slightly reduced M4a AUC ($0.698\text{--}0.711$ vs. $0.737$) without Holm-significant gap gains, confirming raw uncropped images as the study baseline.

---

## 3. Extended Project: Age Fairness, Confounding Control, and Mitigation on PAD-UFES-20

Building on the validated pilot pipeline, the formal extended study investigates age disparities, confounding mechanisms, and mitigation strategies on **PAD-UFES-20** (smartphone clinical images). Excluding 730 precancerous actinic keratosis (ACK) lesions and 22 conflicting records yields 1,236 lesions (966 patients) overall, and **1,224 lesions across 961 patients** in the consistent-age fairness cohort (**Table 2**). Because patients can contribute multiple lesions, folds are split strictly by patient, image probabilities are averaged per lesion, and **patient-clustered bootstrap** and clustered Wald tests serve as primary inference.

| Age Group | Benign Lesions | Malignant Lesions | Total Lesions | Patients | Malignancy Rate |
|---|---:|---:|---:|---:|---:|
| Younger (<50 yrs) | 180 | 104 | 284 | 243 | 36.6% |
| Middle-Aged (50–64 yrs) | 109 | 313 | 422 | 331 | 74.2% |
| Older ($\ge 65$ yrs) | 115 | 403 | 518 | 387 | 77.8% |
| **PAD Age Cohort Total** | **404** | **820** | **1,224** | **961** | **67.0%** |

**Hypotheses and Comparison Arms.** The extended study evaluates three hypotheses across structured comparison arms:
- **Hypothesis 1 (Spectrum Confounding vs. Model Bias):** Benign diagnosis mix shifts sharply with age in PAD (76.7% melanocytic nevi [NEV] under 50 yrs vs. 94.8% seborrheic keratoses [SEK] at 65+ yrs). Direct standardization across NEV and SEK proportions and within-SEK stratification will test whether elderly specificity gaps ($\Delta\mathrm{Spec} = \mathrm{Spec}_{\ge 65} - \mathrm{Spec}_{<50}$) reflect diagnosis mix or intrinsic model sensitivity to aging skin.
- **Hypothesis 2 (Demographic Shortcut Hazard):** Because malignancy prevalence climbs from $36.6\%$ to $77.8\%$, comparing image-only baselines against age-only models and explicit age-fusion or Principal Component Analysis (PCA) interaction arms tests whether explicit age features act as a prevalence shortcut (Yang et al., 2024) that increases older benign false alarms.
- **Hypothesis 3 (Demographic-Free Mitigation):** Without age inputs at test time, Group Distributionally Robust Optimization (Group DRO, Sagawa et al., 2020) and block-normalized fusion of age-stable contrast features (M2) with deep embeddings will be tested for reducing elderly specificity gaps within a pragmatic $0.020$ ROC-AUC working tolerance.

![Confounding Standardization and Demographic Shortcut Audit on PAD](figures/prop_fig2_spectrum_confounding_en.png)

*Figure 2. Exploratory PAD confounding and shortcut checks ($1,224$ lesions, $961$ patients). (A) Direct standardization across NEV and SEK proportions preserves ResNet50 (M4a)'s elderly specificity drop. (B) Age alone predicts malignancy strongly (AUC $0.706$), and explicit age fusion widens elderly false-alarm gaps.*

**Preliminary Exploration Status.** Initial exploratory runs on PAD have verified pipeline readiness (**Figure 2**). Early observations indicate that M4a's elderly specificity drop persists after NEV/SEK standardization, explicit age concatenation widens elderly false-alarm gaps, and M2-plus-deep fusion alongside Group DRO show promising mitigation behavior. An exploratory automatic skin-tone fusion test on DDI yielded no meaningful benefit and is excluded from further development.

**Risks and Mitigations.** First, signed difference-in-differences ($\Delta\Delta = \mathrm{Gap}_{\text{new}} - \mathrm{Gap}_{\text{base}}$) can reach significance while worst-group gains or three-group maximum absolute gaps remain exploratory after Holm correction; signed $\Delta\Delta$, absolute-gap reductions, and worst-group CIs will be reported jointly. Second, fold-frozen cuts cause modest realized specificity drift ($79\%\text{--}83\%$, up to $77.0\%\text{--}83.5\%$); dual-error alignment will be audited alongside sensitivity-anchored points. Third, PAD's $15.7\%$ benign biopsy rate and DDI's missing patient identifiers are treated as study boundaries rather than causal claims.

---

## 4. Substantive Research Plan and Expected Outcomes

Following this proposal, work from **December 15 to January 9** focuses on statistical verification, dual-error evaluation, and error analysis (**Table 3**).

| Window | Substantive Research Tasks | Expected Research Output |
|---|---|---|
| **Dec 7 – Dec 14, 2026** | Finalize research framing, cohort tables, and pilot feasibility synthesis | Written Project Proposal completed |
| **Dec 15 – Dec 22, 2026** | **Dual-Error & Robustness Verification:** evaluate sensitivity, specificity, overall accuracy, and balanced-accuracy alignment for Group DRO and feature fusion; audit specificity drift and $0.020$ AUC tolerance | Cross-threshold robustness tables and dual-error fairness comparisons |
| **Dec 23 – Dec 29, 2026** | **Multiplicity Audit & Error Analysis:** verify Holm-Bonferroni families ($\Delta\Delta$, maximum absolute gaps, worst-group CIs); inspect DDI dark-skin false negatives and PAD elderly SEK false positives | Error-analysis synthesis and 8-minute English Presentation (Dec 30) |
| **Dec 31, 2026 – Jan 9, 2027** | **Final Synthesis & Reproducibility:** complete 8-section conference-style Final Report and package seed-locked, leak-free analysis workflow | Conference-style Final Paper and reproducible fairness pipeline |

**Expected Research Outcomes.** Upon completion, the project will deliver:
- **Statistical Evaluation Framework:** A leak-free pipeline integrating paired DeLong/McNemar tests, patient-clustered resampling, dual-error metrics, and Holm multiplicity control.
- **Empirical Evidence & Reproducible Workflow:** Clear evidence distinguishing spectrum confounding, demographic shortcut hazards, and demographic-free mitigation boundaries within a reproducible codebase.

---

**References.** Daneshjou et al. (*Sci Adv*, 2022, DOI: 10.1126/sciadv.abq6147); Sagawa et al. (*ICLR*, 2020); Lin et al. (*Nat Commun*, 2023, DOI: 10.1038/s41467-023-41974-4); Yang et al. (*Nat Med*, 2024, DOI: 10.1038/s41591-024-03113-4); Pacheco & Krohling (*Comput Biol Med*, 2020, DOI: 10.1016/j.compbiomed.2019.103545).
