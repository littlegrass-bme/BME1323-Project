# BME1323 Written Project Proposal: Evaluating and Mitigating Demographic Disparities in Skin-Lesion Classification

**Author:** Student Investigator (BME1323 Independent Project) | **Target Submission:** December 14, 2026 | **Code:** `BME1323-Project` (Private Repository)

---

## 1. Introduction

Artificial intelligence (AI) models for skin-cancer screening often achieve high overall accuracy, yet overall scores can hide systematic underdiagnosis or overdiagnosis in underrepresented groups. Darker skin reduces lesion-to-skin color contrast, while older skin carries benign aging lesions such as seborrheic keratoses (SEK) alongside steeper malignancy prevalence. Prior dermatology benchmarks (Daneshjou et al., 2022) showed that model errors vary across skin tones and often entangle clinical image appearance with disease-spectrum differences.

**Primary Research Question.** Does improving overall diagnostic discrimination (from simple color statistics to pretrained deep features) automatically ensure demographic fairness across skin tones and age groups? If disparities remain or worsen, can targeted training objectives or feature fusion reduce subgroup gaps without collecting extra training data or exploiting demographic shortcuts?

**Aims and Significance.** Rather than building a black-box classifier for maximum accuracy alone, this statistical study compares six interpretable-to-deep baselines under strict leak-free validation, dissects confounding by lesion spectrum and age prevalence, and evaluates fairness-aware mitigation under a pre-specified non-inferiority margin. Its significance lies in separating genuine algorithmic bias from dataset confounding and showing why naive demographic fusion can harm older patients.

---

## 2. Pilot Project: Skin-Tone Fairness on DDI

**Data and Analysis Unit.** The pilot study uses the Diverse Dermatology Images (DDI) dataset. After removing 5 duplicate or conflicting records, we locked **651 clinical images** (166 malignant, 25.5%) across three Fitzpatrick Skin Type (FST) groups: light (`I–II`), medium (`III–IV`), and dark (`V–VI`, 48 malignant). Because DDI lacks patient identifiers, the analysis unit is the **single image**, which we record explicitly as a methodological limitation.

**Models and Anti-Leakage Design.** We compare six models spanning three tiers on uncropped raw images (`P0`): (1) statistical baselines using L2-regularized logistic regression on 24-dimensional RGB/HSV color statistics (`M1`) and 36-dimensional color plus center-surround contrast (`M2`); (2) nonlinear tabular models using Random Forest (`M3a`) and RBF-SVM (`M3b`) on the 36-dimensional features; and (3) frozen ImageNet deep embeddings from ResNet50 (`M4a`, 2,048-dim) and ViT-B/16 (`M4b`, 768-dim) paired with L2 logistic probes. All models run inside an identical `5 × 4` stratified nested cross-validation (`random_state=42`, stratified by skin tone and malignancy). Feature scaling, regularization hyperparameters, and the operating threshold targeting **80% overall specificity** (`specificity_floor_cut`) are calibrated strictly inside inner folds and frozen before test evaluation.

**Statistical Inference and Robustness.** Because class imbalance makes raw accuracy misleading, we evaluate sensitivity (true positive rate, missing-cancer risk), specificity (true negative rate, false-alarm risk), F1 score, ROC-AUC (threshold-free ranking ability), and Brier score (a joint measure of discrimination and probability calibration). Uncertainty is quantified via 1,000-replicate stratified bootstrap 95% confidence intervals (CIs). Model improvements are tested via paired DeLong (AUC) and McNemar tests; subgroup differences (`Delta_Sens = FST V–VI minus I–II`) are tested via paired bootstrap, with **Holm-Bonferroni** adjustment across the 6-model family. Note that a *p*-value is the probability of observing differences at least as extreme if the null hypothesis of equal performance held, not the probability that the null is true. Threshold robustness checks compare `τ = 0.50`, Youden's `J`, and an 80%-sensitivity anchor; supplementary checks test cropping and brightness preprocessing (`P1–P3`).

| Model (Tier) | Overall Sens (95% CI) | Overall Spec (95% CI) | ROC-AUC (95% CI) | Brier | Dark−Light ΔSens (95% CI) | Raw *p* / Holm *p* |
|---|---|---|---|---|---|---|
| `M1` Color LR (Baseline) | 0.259 (0.199–0.325) | 0.823 (0.788–0.854) | 0.599 (0.550–0.647) | 0.186 | −0.233 (−0.408 to −0.057) | 0.008 / **0.042** |
| `M2` Color+Contrast LR | 0.259 (0.193–0.325) | 0.839 (0.808–0.870) | 0.585 (0.538–0.634) | 0.186 | −0.210 (−0.383 to −0.043) | 0.014 / 0.056 |
| `M3a` Random Forest | 0.313 (0.247–0.380) | 0.796 (0.761–0.829) | 0.605 (0.559–0.652) | 0.185 | −0.257 (−0.449 to −0.082) | 0.007 / **0.042** |
| `M3b` RBF-SVM | 0.313 (0.247–0.386) | 0.771 (0.734–0.810) | 0.585 (0.533–0.634) | 0.188 | +0.003 (−0.174 to +0.175) | 0.950 / 1.000 |
| `M4a` ResNet50 Probe | **0.554** (0.482–0.633) | 0.800 (0.763–0.837) | **0.737** (0.690–0.783) | **0.163** | +0.046 (−0.150 to +0.245) | 0.641 / 1.000 |
| `M4b` ViT-B/16 Probe | 0.500 (0.422–0.578) | 0.812 (0.777–0.847) | 0.708 (0.660–0.758) | 0.171 | −0.054 (−0.272 to +0.137) | 0.603 / 1.000 |

![DDI Pilot Results: Overall ROC and Dark-vs-Light Sensitivity Gap](figures/prop_fig1_ddi_pilot_en.png)

*Figure 1. Pilot results on DDI (n = 651). (A) Deep probes (`M4a`, `M4b`) substantially outperform color models in AUC (paired DeLong vs `M1` p < 0.001). (B) At 80% target specificity, `M1` and `M3a` show Holm-significant sensitivity deficits on dark skin, `M2` is raw-significant only, and deep probes show wide CIs crossing zero due to limited dark malignant cases (n = 48); non-significance does not prove fairness.*

**Pilot Feasibility and Robustness Findings.** Overall, `M4a` lifts AUC from 0.599 to 0.737 and doubles sensitivity from 0.259 to 0.554. Fairness is threshold-dependent: at 80% sensitivity, `M3a` reverses from −0.257 to +0.050 and `M3b` reaches +0.229. In supplementary preprocessing checks, cropping and brightness adjustments (`P1–P3`) lowered `M4a` AUC (0.698–0.711 vs 0.737) without Holm-significant gap reductions, validating raw `P0` as baseline.

---

## 3. Extended Project: Age Fairness on PAD-UFES-20, Confounding, and Mitigation

We extend the pipeline to smartphone images from **PAD-UFES-20** (excluding 730 precancerous `ACK` lesions and 22 conflicting records; `DermaCon-IN` was dropped after cleaning left only 23 malignant images). To prevent patient-level leakage, lesions are keyed by `patient_id + lesion_id` (`1,236` lesions / `966` patients overall; `1,224` lesions / `961` patients in age groups `<50`, `50–64`, `≥65`). Image probabilities are averaged per lesion, and **patient-clustered bootstrap** and Wald tests serve as primary inference, with lesion-level tests as auxiliary checks.

**Preliminary Evidence Already Completed.** Initial runs on PAD-UFES-20 and targeted fairness interventions have been completed and provide direct evidence for our final report:
1. **Age Specificity Drop Persists Beyond Disease Spectrum.** On PAD, `M4b` reaches AUC 0.954 (sensitivity 0.947), yet both `M4a` (ΔSpec = −0.155, Holm *p* = 0.006) and `M4b` (−0.120, raw *p* = 0.017, Holm *p* = 0.085) lose specificity in patients `≥65` years. Direct paired difference-in-differences (`ΔΔSpec`) confirms `M4a` has a significantly worse age gap than `M2` (−0.161, *p* = 0.002) despite nearly identical AUC (0.919 vs 0.912). Direct standardization across the two main benign diagnoses (nevus `NEV` and `SEK`) leaves `M4a`'s elderly deficit intact (−0.189; within `SEK`, `<50` = 0.889 vs `≥65` = 0.743, **Figure 2A**).
2. **Demographic Fusion Exploits a Prevalence Shortcut.** Because PAD malignancy prevalence rises sharply with age (36.6% to 77.8%), age alone (`D1`) achieves AUC 0.706 (vs 0.547 for skin tone on DDI). Concatenating age (`D2`) or age-image interactions (`D4`) nudges `M4a` AUC by +0.006 but worsens elderly specificity gaps from −0.155 to −0.252 and −0.266 (*p* ≤ 0.003; `M4b` −0.120 to −0.218 / −0.240, *p* = 0.001, **Figure 2B**). Cross-fitted automatic FST prediction on DDI (`D3`, 64.4% accuracy) yielded no significant benefit and will not be pursued further.
3. **Targeted Fairness Training and Feature Fusion.** Without demographic inputs at test time, Group Distributionally Robust Optimization (`A2`, Sagawa et al., 2020) on `PAD M4b` preserves non-inferior AUC (0.946 vs 0.954; ΔAUC −0.008, 95% CI −0.012 to −0.004, above the pre-specified −0.020 margin), reduces signed `ΔSpec` from −0.120 to +0.006 (`ΔΔSpec = +0.126`, *p* = 0.001), and raises worst-group specificity from 0.730 to 0.798 (raw *p* = 0.026, 6-test Holm *p* = 0.156, exploratory; **Figure 3A**). Meanwhile, fusing normalized `M2` color-contrast features with `ResNet50` (`M2+M4a`) delivers a confirmatory overall AUC gain on PAD (0.919 to 0.942, +0.023, Holm *p* = 0.002) while narrowing `ΔSpec` to −0.058 (`p` = 0.012, **Figure 3B**).

![Confounding Standardization and Demographic Shortcut Audit on PAD](figures/prop_fig2_spectrum_confounding_en.png)

*Figure 2. Confounding and shortcut analysis on PAD (1,224 lesions, 961 patients). (A) Benign `NEV/SEK` direct standardization does not remove `M4a`'s elderly specificity deficit (−0.189). (B) Explicit age fusion (`D2`, `D4`) exploits the age-prevalence shortcut (`D1` AUC 0.706) and severely worsens `ΔSpec`.*

![Fairness Training and Color-Contrast Fusion Trade-offs](figures/prop_fig3_mitigation_tradeoff_en.png)

*Figure 3. Mitigation results without demographic inputs at test time. (A) On PAD, `M4b + Group DRO (A2)` maintains non-inferior AUC (0.946) while improving worst-group specificity (raw *p* = 0.026, Holm *p* = 0.156) and eliminating signed `ΔSpec` (`p` = 0.001). (B) Block-normalized `M2+M4a` fusion lifts PAD ResNet50 AUC (0.942, Holm *p* = 0.002) and narrows `ΔSpec` to −0.058 (*p* = 0.012).*

**Potential Risks and Mitigations.**
- *Multiplicity & Signed vs Absolute Gaps*: A signed `ΔΔSpec` improvement (`p` = 0.001) can cross zero while three-group `MaxAbsGap` and `Worst_Spec` improvements miss Holm significance (`p` = 0.156–0.246). *Mitigation*: Report signed `ΔΔ`, absolute-gap reduction `Δ|Gap|`, and worst-group change side by side, clearly separating Holm-confirmed gains from exploratory signals.
- *Operating-Point Calibration Drift*: Fold-frozen 80%-specificity cuts yield test specificities mostly around 79%–83% (up to 77.0%–83.5%). *Mitigation*: Always report realized overall specificity and cross-check sensitivity-anchored points.
- *Verification Bias & Limited Power*: Only 15.7% of PAD benign lesions were biopsied, DDI lacks patient IDs, and dark malignant cases are scarce (`n = 48`). *Mitigation*: Freeze incremental experiments now, treat disease-spectrum/biopsy differences as contextual explanations rather than causal claims, and state statistical power limits explicitly.

---

## 4. Timeline

Because baseline DDI, PAD, and preliminary fairness-optimization experiments are already complete and frozen, remaining work focuses on rigorous synthesis, clear visual communication, and reproducible code packaging:

| Milestone Window | Deliverable / Activity | Key Output |
|---|---|---|
| **Dec 7 – Dec 14, 2026** | Finalize narrative convergence, repository layout, and **Written Project Proposal Report** (10% weight) | ≤4-page English PDF (`BME1323_Pilot_Proposal_EN.pdf`) |
| **Dec 15 – Dec 29, 2026** | Consolidate statistical tables (`ΔΔ`, Holm families, calibration notes) and design 8-minute **English Slide Deck** | Presentation slides rehearsed for 8-min timing |
| **Dec 30, 2026 (14:59)** | Deliver **Final Project Presentation** (50% weight) | Classroom presentation + Q&A defense |
| **Dec 31, 2026 – Jan 9, 2027** | Write 8-section **Conference-Style Final Report** (40% weight) and finalize reproducible code archive | Final English paper PDF + clean Git tag |

---

**Selected References.** Daneshjou et al. (*Sci Adv*, 2022, DOI `10.1126/sciadv.abq6147`); Sagawa et al. (*ICLR*, 2020); Lin et al. (*Nat Commun*, 2023, DOI `10.1038/s41467-023-41974-4`); Yang et al. (*Nat Med*, 2024, DOI `10.1038/s41591-024-03113-4`); Pacheco & Krohling (*Comput Biol Med*, 2020, DOI `10.1016/j.compbiomed.2019.103545`).
