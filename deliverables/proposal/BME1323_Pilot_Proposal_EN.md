# BME1323 Written Project Proposal: Evaluating and Mitigating Demographic Disparities in Skin-Lesion Classification

**Author:** Student Investigator (BME1323 Independent Project) | **Target Submission:** December 14, 2026 | **Repository:** `BME1323-Project` (Private)

---

## 1. Introduction

Automated classifiers for skin-lesion malignancy screening often achieve high aggregate accuracy, yet aggregate scores can mask uneven performance across patient subgroups. Variations in background skin tone alter lesion-to-skin color contrast, while age affects both malignancy prevalence and the prevalence of benign aging mimickers such as seborrheic keratoses. Prior benchmarks (Daneshjou et al., 2022) further note that apparent subgroup disparities in dermatology datasets may reflect underlying differences in clinical presentation and disease composition alongside model behavior.

**Research Question.** In automated skin-lesion malignancy classification, does improving overall diagnostic discrimination through richer visual representations simultaneously improve fairness across skin-tone and age groups? If subgroup disparities persist, how can we distinguish dataset confounding from model-induced bias and reduce disparities without collecting additional training data?

**Objectives and Significance.** This project has three statistical and methodological aims: (1) to establish a leak-free comparison across interpretable color baselines, traditional tabular learners, and frozen deep visual probes; (2) to quantify how decision thresholds, disease spectrum, and prevalence gradients influence observed group gaps; and (3) to test whether fairness-aware training or feature fusion can mitigate disparities without relying on demographic shortcuts. The study provides a disciplined statistical framework for evaluating subgroup safety before clinical deployment.

---

## 2. Pilot Project: Feasibility and Skin-Tone Fairness on DDI

**Study Cohorts.** Our full project pairs two independent clinical datasets rather than treating one as an external validation set (Table 1). A third candidate dataset (`DermaCon-IN`) was audited and excluded because cleaning left only 23 malignant images, providing insufficient statistical power.

| Dataset & Source | Locked Sample & Analysis Unit | Outcome Label | Demographic Subgroups | Role in Study |
|---|---|---|---|---|
| **DDI** (Stanford clinical camera images) | **651 images** (166 malignant, 25.5%) after removing 5 conflicting/duplicate records; unit = **single image** (`patient_id` unavailable) | Biopsy-confirmed malignancy (`0/1`) | Fitzpatrick Skin Type (FST): Light (`I–II`), Medium (`III–IV`), Dark (`V–VI`, 48 malignant) | **Pilot Project**: baseline tier comparison, threshold sensitivity & skin-tone fairness |
| **PAD-UFES-20** (Smartphone clinical images) | **1,236 lesions** / 966 patients (`1,224` lesions / 961 patients with consistent age) after excluding 730 `ACK` and 22 duplicates; unit = **lesion** (`patient_id + lesion_id`) | Malignancy (`0/1`; 100% malignant & 15.7% benign biopsied) | Age groups: `<50` (36.6% mal.), `50–64` (74.2% mal.), `≥65` yrs (77.8% mal.) | **Extended Project**: age fairness, spectrum confounding, shortcut audit & mitigation |

**Model Progression and Anti-Leakage Rationale.** On uncropped raw DDI images (`P0`), we compare six models across three complexity tiers to isolate the effect of feature representation from classifier nonlinearity: statistical baselines using L2 logistic regression on 24-dimensional RGB/HSV color statistics (`M1`) and 36-dimensional color plus center-surround contrast (`M2`); nonlinear tabular models using Random Forest (`M3a`) and RBF-SVM (`M3b`) on the same 36 features; and frozen ImageNet embeddings from ResNet50 (`M4a`, 2,048-dim) and ViT-B/16 (`M4b`, 768-dim) with L2 logistic probes. All models share an identical `5 × 4` stratified nested cross-validation (`random_state=42`). Feature standardization, hyperparameters, and decision thresholds are fitted strictly inside inner folds without class reweighting, keeping predicted probabilities aligned with natural prevalence.

**Evaluation Metrics and Custom Fairness Definitions.** Because class imbalance distorts accuracy, we define our statistical quantities prior to analysis:
- *Diagnostic Metrics*: **Sensitivity** measures malignant recall (missed-cancer risk), while **Specificity** measures benign exclusion (false-alarm risk). To compare models under equal false-alarm control, primary evaluation anchors thresholds inside inner folds to target **80% overall specificity** (`specificity_floor_cut`). **ROC-AUC** evaluates threshold-free ranking, and **Brier score** measures mean squared probability error, jointly reflecting both discrimination and calibration rather than calibration alone.
- *Inference Conventions*: **95% confidence intervals (CIs)** use 1,000-replicate stratified bootstrap resampling. Pairwise AUC and error-rate differences use paired DeLong and McNemar tests. A **p-value** represents the probability of observing differences at least as extreme if the null hypothesis of equal performance held, not the probability that the null hypothesis is true. Across the six-model family, we apply **Holm-Bonferroni** adjustment and separate raw (`p < 0.05`) from multiplicity-adjusted significance.
- *Fairness Quantities*: Signed extreme gaps compare vulnerable versus reference groups (`ΔSens = FST V–VI minus I–II` on DDI; `ΔSpec = ≥65 minus <50` on PAD). We also track **Worst-Group** performance (minimum subgroup sensitivity or specificity) and **MaxAbsGap** (largest absolute difference across all three groups) so fairness is never achieved by degrading the advantaged group. Model-to-model or method-to-baseline gap changes are tested via difference-in-differences (`ΔΔ`), using a pre-specified **−0.020 AUC non-inferiority margin** when testing fairness interventions.

![DDI Pilot Results: Overall ROC and Dark-vs-Light Sensitivity Gap](figures/prop_fig1_ddi_pilot_en.png)

*Figure 1. DDI pilot evaluation (n = 651). (A) Overall ROC curves showing stronger ranking performance from pretrained deep probes (`M4a`, `M4b`) over color models (`M1–M3b`). (B) Dark-minus-light sensitivity gap (`ΔSens`) with 95% bootstrap CIs at 80% target specificity; red indicates Holm-significant deficits (`M1`, `M3a`), orange indicates raw significance only (`M2`), and blue indicates intervals crossing zero under limited dark malignant sample size (`n = 48`).*

**Pilot Results and Answer to Feasibility.** Two findings directly address the pilot feasibility question (**Figure 1**):
1. *Richer features boost overall discrimination, but do not settle fairness alone.* Moving from color baseline `M1` to `M4a` (ResNet50) increases ROC-AUC from `0.599` to `0.737` (paired DeLong `p < 0.001`) and doubles sensitivity at matched ~80% specificity (`0.259` to `0.554`). At this operating point, `M1` (`ΔSens = −0.233`, Holm `p = 0.042`) and `M3a` (`−0.257`, Holm `p = 0.042`) miss substantially more cancers in dark skin. Although `M4a` (`+0.046`, `p = 0.641`) and `M4b` (`−0.054`, `p = 0.603`) cross zero, only 48 dark malignant cases exist; underpowered non-significance does not prove fairness.
2. *Fairness is sensitive to the operating point and not fixed by naive cropping.* Shifting from 80% specificity to an 80%-sensitivity anchor reverses `M3a`'s gap from `−0.257` to `+0.050`. Supplementary cropping and brightness normalization (`P1–P3`) lowered `M4a` AUC (`0.698–0.711` vs `0.737`) without Holm-significant gap reductions, validating our nested CV pipeline and uncropped `P0` baseline.

---

## 3. Extended Project: Age Fairness, Confounding Control, and Mitigation on PAD-UFES-20

Building on DDI feasibility, the extended study tests why deep representations can still exhibit subgroup gaps and how to mitigate them on **PAD-UFES-20**. To preserve independence across multi-lesion patients, PAD splits are stratified at the patient level, image probabilities are averaged per lesion (`patient_id + lesion_id`), and **patient-clustered bootstrap** and clustered Wald tests serve as primary inference.

**Research Hypotheses.** We organize the extended study around three pre-specified hypotheses:
- *H1 (Spectrum Confounding vs. Model Bias)*: Benign lesion composition shifts sharply with age in PAD (`<50` is 76.7% nevi `NEV`; `≥65` is 94.8% seborrheic keratoses `SEK`). Direct disease-spectrum standardization and within-diagnosis stratification will determine whether elderly false-alarm gaps vanish once diagnosis mix is matched or reflect intrinsic model sensitivity to aging skin.
- *H2 (Demographic Shortcut Risk)*: Because malignancy prevalence climbs from `36.6%` (`<50`) to `77.8%` (`≥65`), an explicit demographic input or interaction term may learn age as a prevalence shortcut (Yang et al., 2024), improving aggregate AUC slightly while increasing false positives among older benign lesions.
- *H3 (Demographic-Free Mitigation)*: Without using age at test time, Group Distributionally Robust Optimization (`Group DRO`, Sagawa et al., 2020) or block-normalized fusion of age-stable color-contrast features (`M2`) with deep embeddings can narrow elderly specificity gaps while keeping overall AUC within the `−0.020` non-inferiority margin.

![Confounding Standardization and Demographic Shortcut Audit on PAD](figures/prop_fig2_spectrum_confounding_en.png)

*Figure 2. Exploratory PAD confounding and shortcut checks (1,224 lesions, 961 patients). (A) Direct standardization across `NEV` and `SEK` benign lesions fails to remove ResNet50 (`M4a`)'s elderly specificity drop. (B) Age alone (`D1`) carries strong prevalence signal (AUC `0.706`), and concatenating age (`D2`, `D4`) worsens elderly specificity gaps (`p ≤ 0.003`).*

**Preliminary Exploration Status.** Initial exploratory runs on PAD have been executed to verify pipeline readiness (**Figure 2**). Preliminary observations indicate that: (1) `M4b` reaches high overall discrimination (AUC `0.954`), yet `M4a` exhibits a Holm-significant elderly specificity drop (`−0.155`) that persists after `NEV/SEK` direct standardization (`−0.189`); (2) concatenating explicit age features (`D2`, `D4`) exploits the `0.706`-AUC age shortcut and worsens `ΔSpec` (`p ≤ 0.003`), while exploratory automatic skin-tone fusion on DDI showed no meaningful benefit and is excluded from further development; and (3) `M2+M4a` fusion and `Group DRO` on `M4b` show promising non-inferior mitigation patterns that require full statistical and robustness auditing in the next phase.

**Risks and Mitigations.**
- *Multiplicity & Signed vs. Absolute Gaps*: A signed `ΔΔ` improvement crossing zero does not guarantee that worst-group performance or three-group `MaxAbsGap` passes Holm correction. *Mitigation*: Report signed `ΔΔ`, `Δ|Gap|`, and `Worst-Group` CIs jointly, separating Holm-confirmed effects from exploratory trends.
- *Operating-Point Calibration Drift*: Fold-frozen cuts yield test specificities around `79%–83%` (and `77.0%–83.5%` under modified losses). *Mitigation*: Audit realized specificity beside fixed-sensitivity operating points.
- *Verification & Sample Limits*: Only `15.7%` of PAD benign lesions were biopsied, and DDI lacks `patient_id`. *Mitigation*: Frame biopsy and spectrum patterns as contextual interpretations rather than causal claims.

---

## 4. Timeline and Expected Outcomes

With core experiments executed, work between **December 15 and January 9** focuses on rigorous statistical validation, error analysis, and reproducible synthesis:

| Window | Substantive Research Tasks & Deliverables | Concrete Milestone |
|---|---|---|
| **Dec 7 – Dec 14, 2026** | Finalize study framing, cohort lock, and **Written Proposal** (10% weight) | ≤4-page English Proposal PDF submitted |
| **Dec 15 – Dec 22, 2026** | **Robustness & Calibration Audit**: verify `Group DRO` and `M2+M4a` stability across matched sensitivity/specificity cuts and quantify realized specificity drift | Cross-threshold robustness tables & calibration checks |
| **Dec 23 – Dec 29, 2026** | **Multiplicity & Error Analysis**: finalize Holm-adjusted vs. exploratory inference audit (`ΔΔ`, `ΔAbsGap`, `Worst-Group`); analyze DDI dark-skin false negatives and PAD `SEK` elderly false positives; rehearse 8-min English slides | Error-analysis log + Final Presentation deck (`Dec 30`, 50%) |
| **Dec 31, 2026 – Jan 9, 2027** | **Synthesis & Reproducibility**: complete 8-section **Conference-Style Final Report** (40% weight) and finalize clean, seed-locked code archive | Final Paper PDF + reproducible repository tag |

**Expected Research Outcomes.** Beyond course deliverables, the completed project will yield: (1) a unified, leak-free statistical evaluation framework combining paired inference, patient-clustered resampling, and Holm multiplicity control; (2) empirical evidence separating spectrum confounding, demographic shortcut hazards, and demographic-free mitigation boundaries; and (3) a fully reproducible code and audit workflow.

---

**References.** Daneshjou et al. (*Sci Adv*, 2022, DOI `10.1126/sciadv.abq6147`); Sagawa et al. (*ICLR*, 2020); Lin et al. (*Nat Commun*, 2023, DOI `10.1038/s41467-023-41974-4`); Yang et al. (*Nat Med*, 2024, DOI `10.1038/s41591-024-03113-4`); Pacheco & Krohling (*Comput Biol Med*, 2020, DOI `10.1016/j.compbiomed.2019.103545`).
