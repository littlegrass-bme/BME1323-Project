# Evaluating and Mitigating Demographic Disparities in Automated Skin-Lesion Classification

**Author:** Independent Student Investigator | **Course:** BME1323 Medical Statistics and Data Analysis | **Date:** December 14, 2026

---

## 1. Introduction

Automated skin-lesion classifiers often achieve high aggregate accuracy, yet aggregate scores can mask uneven performance across patient subgroups. Variations in skin tone alter lesion-to-skin color contrast, while patient age influences both malignancy prevalence and the frequency of benign aging mimickers such as seborrheic keratoses. Prior dermatology benchmarks (Daneshjou et al., 2022) also show that subgroup differences often co-occur with shifts in clinical image appearance and disease composition.

**Research Question.** In automated skin-lesion malignancy classification, does improving overall diagnostic discrimination through richer visual representations simultaneously improve fairness across skin-tone and age groups? When disparities persist, how can dataset confounding be separated from model behavior to guide targeted mitigation without collecting extra training data?

**Objectives and Significance.** This study pursues two core objectives:
- **Diagnostic and Fairness Evaluation:** Compare interpretable color baselines, traditional tabular models, and pretrained deep visual probes under a shared, leak-free validation design while quantifying how operating thresholds, disease spectrum, and prevalence gradients affect subgroup gaps.
- **Demographic-Free Mitigation:** Test whether worst-group risk optimization or combining local contrast and deep features reduces subgroup disparities while preserving overall diagnostic utility, establishing a reproducible safety-audit workflow.

---

## 2. Pilot Project: Feasibility and Skin-Tone Fairness on DDI

To validate the modeling pipeline and statistical inference framework prior to the formal study, a pilot study was conducted on the Stanford Diverse Dermatology Images (DDI) dataset (Daneshjou et al., 2022). A third candidate dataset (DermaCon-IN) was excluded after auditing left only 23 malignant images, providing insufficient statistical power.

**Pilot Dataset (DDI).** DDI consists of outpatient clinical camera images with biopsy-confirmed binary labels ($0$ = benign, $1$ = malignant). After removing 5 duplicate or skin-tone-conflicting records, 651 images (166 malignant, 25.5%) were locked across three Fitzpatrick Skin Type (FST) groups (**Table 1**). Because DDI lacks patient identifiers, the single image serves as the analysis unit in the pilot study.

**Table 1. DDI Pilot Dataset Breakdown by Fitzpatrick Skin Type (n = 651)**

| Fitzpatrick Skin Type (FST) | Benign Images | Malignant Images | Total Images | Malignancy Rate |
|---|---:|---:|---:|---:|
| Light (FST I–II) | 159 | 45 | 204 | 22.1% |
| Medium (FST III–IV) | 167 | 73 | 240 | 30.4% |
| Dark (FST V–VI) | 159 | 48 | 207 | 23.2% |
| **DDI Total** | **485** | **166** | **651** | **25.5%** |

**Comparison Groups and Leak-Free Design.** Six models spanning three complexity tiers are compared on uncropped raw images to isolate visual representation from classifier nonlinearity:
- **Statistical Baselines (M1, M2):** L2-regularized Logistic Regression (LR) on 24-dimensional RGB and HSV color statistics (M1), and on 36-dimensional color plus center-surround contrast features (M2).
- **Nonlinear Tabular Models (M3a, M3b):** Random Forest (RF, M3a) and Radial Basis Function Support Vector Machine (RBF-SVM, M3b) trained on the same 36 features.
- **Frozen Deep Visual Probes (M4a, M4b):** ImageNet-pretrained Residual Network (ResNet50, M4a) and Vision Transformer (ViT-B/16, M4b) embeddings paired with L2 logistic probes.

All six models share an identical 5-fold outer by 4-fold inner stratified nested cross-validation (stratified by skin tone and malignancy, fixed seed 42). Feature scaling, regularization tuning, and thresholds are fitted strictly inside inner folds without class reweighting, preserving natural prevalence in predicted probabilities.

**Metrics, Threshold Alignment, and Inference Design.** Let TP, TN, FP, and FN denote true positives, true negatives, false positives, and false negatives, respectively:
- **Diagnostic Metrics & Subgroup Gaps:** Sensitivity ($\mathrm{Sens} = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}$) measures malignant recall; Specificity ($\mathrm{Spec} = \frac{\mathrm{TN}}{\mathrm{TN}+\mathrm{FP}}$) measures benign exclusion; Overall Accuracy ($\mathrm{Acc} = \frac{\mathrm{TP}+\mathrm{TN}}{N}$) and Balanced Accuracy ($\mathrm{BAcc} = \frac{\mathrm{Sens}+\mathrm{Spec}}{2}$) jointly summarize both error types. Area Under the Receiver Operating Characteristic Curve (ROC-AUC) evaluates threshold-free ranking, and the Brier score measures mean squared probability error. Corresponding subgroup gaps are defined as $\Delta\mathrm{M} = \mathrm{M}_{\text{V--VI}} - \mathrm{M}_{\text{I--II}}$ for $\mathrm{M} \in \{\mathrm{Sens}, \mathrm{Spec}, \mathrm{Acc}, \mathrm{BAcc}\}$.
- **Metric Alignment vs. Metric Maximization:** In the pilot study, inner-fold thresholds were aligned to **80% overall specificity** as a uniform comparison operating point, fixing the overall false-positive rate at 20% across all six models. Cross-model metric alignment fixes one error rate so models compare fairly on the other, whereas metric maximization selects thresholds maximizing a composite index such as overall accuracy, balanced accuracy, or Youden's index ($J = \mathrm{Sens}+\mathrm{Spec}-1$). As an initial pilot criterion, disparity was evaluated via $\Delta\mathrm{Sens}$ and worst-group sensitivity; the formal extended study adds dual-error threshold evaluations ($\mathrm{Acc}$, $\mathrm{BAcc}$, and $J$).
- **Paired Bootstrap & Multiplicity Control:** **Paired Bootstrap** resamples the exact same image indices (DDI) or patient clusters (PAD) 1,000 times across models, preserving within-sample correlation to compute 95% Confidence Intervals (CIs) and p-values for gaps and differences without normality assumptions. Pairwise ROC-AUC and binary error comparisons use the paired DeLong test and exact McNemar test. Testing six models simultaneously inflates Type I error; therefore, Holm-Bonferroni adjustment controls the family-wise error rate with higher power than standard Bonferroni.

![DDI Pilot Results: Overall ROC and Dark-vs-Light Sensitivity Gap](figures/prop_fig1_ddi_pilot_en.png)

*Figure 1. Pilot evaluation on DDI ($n = 651$). (A) Overall ROC curves comparing color models (M1–M3b) against frozen deep probes (M4a, M4b). (B) Dark-minus-light sensitivity gap ($\Delta\mathrm{Sens}$) with 95% paired bootstrap CIs at the 80% specificity operating point.*

**Pilot Results and Transition to Formal Study.** As shown in **Figure 1**, pretrained deep probes substantially raise overall discrimination: ResNet50 (M4a) lifts ROC-AUC from $0.599$ (M1) to $0.737$ (paired DeLong $p < 0.001$) and doubles sensitivity at matched ~80% specificity ($0.259$ to $0.554$). Shallow models M1 ($\Delta\mathrm{Sens} = -0.233$, Holm $p = 0.042$) and M3a ($-0.257$, Holm $p = 0.042$) exhibit Holm-significant dark-skin deficits, whereas deep probes M4a ($+0.046$, $p = 0.641$) and M4b ($-0.054$, $p = 0.603$) show smaller point-estimate gaps with wide CIs crossing zero due to limited dark malignant cases ($48$). Threshold scans further show M3a reverses to $+0.050$ at 80% sensitivity. These pilot findings motivate direct paired model-gap comparisons ($\Delta\Delta$) and expansion to age-dimension analysis in the formal extended study.

---

## 3. Extended Project: Age Fairness, Confounding Control, and Mitigation on PAD-UFES-20

The formal extended study examines age disparities, confounding mechanisms, and mitigation strategies on **PAD-UFES-20** (smartphone clinical images; Pacheco et al., 2020). Excluding 730 precancerous actinic keratosis (ACK) lesions and 22 duplicate/conflicting records leaves 1,236 lesions (966 patients) overall, and **1,224 lesions across 961 patients** in the consistent-age cohort (**Table 2**). Splits are stratified strictly at the patient level, image probabilities are averaged per lesion, and **patient-clustered bootstrap** and clustered Wald tests provide primary inference.

**Table 2. PAD-UFES-20 Consistent-Age Cohort by Age Group (1,224 Lesions, 961 Patients)**

| Age Group | Benign Lesions | Malignant Lesions | Total Lesions | Patients | Malignancy Rate |
|---|---:|---:|---:|---:|---:|
| Younger (<50 yrs) | 180 | 104 | 284 | 243 | 36.6% |
| Middle-Aged (50–64 yrs) | 109 | 313 | 422 | 331 | 74.2% |
| Older ($\ge 65$ yrs) | 115 | 403 | 518 | 387 | 77.8% |
| **PAD Age Cohort Total** | **404** | **820** | **1,224** | **961** | **67.0%** |

**Hypotheses and Core Methods.** The extended study evaluates three hypotheses using targeted statistical methods:
- **Hypothesis 1 & Direct Spectrum Standardization:** Benign mix shifts sharply with age in PAD (76.7% melanocytic nevi [NEV] under 50 yrs vs. 94.8% seborrheic keratoses [SEK] at 65+ yrs). **Direct standardization** reweights diagnosis-specific specificities to a common NEV/SEK reference distribution ($w_{\text{NEV}}, w_{\text{SEK}}$), separating diagnosis-mix confounding from intrinsic model age bias in $\Delta\mathrm{Spec} = \mathrm{Spec}_{\ge 65} - \mathrm{Spec}_{<50}$.
- **Hypothesis 2 & Demographic Shortcut Audit:** Because malignancy prevalence rises from $36.6\%$ to $77.8\%$, comparing image-only baselines against age-only models, explicit age concatenation, and Principal Component Analysis (PCA) age-interaction arms tests whether explicit age features act as a prevalence shortcut (Yang et al., 2024) that increases elderly benign false alarms.
- **Hypothesis 3, Group DRO & Non-Inferiority Rule:** Without age inputs at test time, **Group Distributionally Robust Optimization (Group DRO)** (Sagawa et al., 2020) dynamically upweights the subgroup with the highest current training loss via exponentiated gradient updates to raise worst-group performance; combining age-stable color-contrast features (M2) with deep embeddings provides a complementary path. Gap changes are tested via difference-in-differences ($\Delta\Delta = \mathrm{Gap}_{\text{new}} - \mathrm{Gap}_{\text{base}}$). Overall AUC non-inferiority is supported when the lower bound of the 95% CI for $\Delta\mathrm{AUC} = \mathrm{AUC}_{\text{new}} - \mathrm{AUC}_{\text{base}}$ exceeds $-\delta$ ($\mathrm{CI}_{\text{low}} > -\delta$), where $\delta = 0.02$ serves as an exploratory tolerance to be compared against $\delta \in \{0.01, 0.02, 0.03\}$.

![Confounding Standardization and Demographic Shortcut Audit on PAD](figures/prop_fig2_spectrum_confounding_en.png)

*Figure 2. Preliminary PAD confounding and shortcut exploration ($1,224$ lesions, $961$ patients). (A) Direct standardization across NEV and SEK proportions preserves ResNet50 (M4a)'s elderly specificity drop. (B) Age alone predicts malignancy strongly (AUC $0.706$), and explicit age fusion widens elderly false-alarm gaps.*

**Preliminary Exploration and Study Boundaries.** Exploratory PAD runs (**Figure 2**) verified pipeline readiness, suggesting that M4a's elderly specificity drop persists after NEV/SEK standardization, explicit age fusion widens elderly false-alarm gaps, and Group DRO alongside M2-plus-deep fusion show promising mitigation behavior. Key study boundaries include: (1) signed $\Delta\Delta$ improvements crossing zero may not yield Holm-significant worst-group or three-group maximum absolute gap gains, requiring joint reporting; (2) fold-frozen thresholds cause slight realized specificity drift across methods ($77.0\%\text{--}83.5\%$); and (3) PAD's $15.7\%$ benign biopsy rate and DDI's missing patient identifiers remain contextual boundaries.

---

## 4. Substantive Research Plan and Expected Outcomes

Following this proposal, work from **December 15 to January 9** centers on statistical verification, dual-error evaluation, and error analysis (**Table 3**).

**Table 3. Extended Research Schedule and Expected Outputs**

| Window | Substantive Research Tasks | Expected Research Output |
|---|---|---|
| **Dec 7 – Dec 14, 2026** | Finalize research framing, cohort tables, and pilot feasibility synthesis | Written Project Proposal completed |
| **Dec 15 – Dec 22, 2026** | **Dual-Error & Non-Inferiority Checks:** evaluate accuracy, balanced accuracy, and Youden's index alignment alongside Group DRO and feature fusion; compare non-inferiority across $\delta \in \{0.01, 0.02, 0.03\}$ | Cross-threshold robustness tables and dual-error fairness comparisons |
| **Dec 23 – Dec 29, 2026** | **Multiplicity Audit & Error Analysis:** verify Holm-Bonferroni families ($\Delta\Delta$, $\Delta\mathrm{Acc}$, $\Delta\mathrm{BAcc}$, worst-group CIs); inspect DDI dark-skin false negatives and PAD elderly SEK false positives | Error-analysis synthesis and 8-minute English Presentation (Dec 30) |
| **Dec 31, 2026 – Jan 9, 2027** | **Final Synthesis & Reproducibility:** complete 8-section conference-style Final Report and package seed-locked, leak-free analysis workflow | Conference-style Final Paper and reproducible fairness pipeline |

**Expected Outcomes.** Upon completion, the project will deliver a leak-free fairness evaluation framework (paired bootstrap, patient-clustered inference, dual-error metrics, and Holm control), empirical evidence separating spectrum confounding from demographic shortcuts and demographic-free mitigation boundaries, and a reproducible analytical pipeline.

---

**References.** Daneshjou et al. (*Sci Adv*, 2022, DOI: 10.1126/sciadv.abq6147); Pacheco et al. (*Data in Brief*, 2020, DOI: 10.1016/j.dib.2020.106221); Sagawa et al. (*ICLR*, 2020); Yang et al. (*Nat Med*, 2024, DOI: 10.1038/s41591-024-03113-4); Lin et al. (*Nat Commun*, 2023, DOI: 10.1038/s41467-023-41974-4).
