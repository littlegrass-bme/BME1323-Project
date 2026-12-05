# BME1323-Project

Pilot experiment, statistical testing and visualisation for the BME1323 course project.

**Topic.** Performance, calibration and skin-tone fairness of classical image statistics,
traditional machine learning, and deep features in malignant skin lesion classification on
the Stanford Diverse Dermatology Images (DDI) dataset.

## What is here

```
docs/
  BME1323_Research_Plan_v4.md   研究方案（分组口径、模型阶梯、统计方法）
  AI_EXECUTION_PLAN.md          详细执行规范与验收标准
  Final Project 项目要求.md       课程要求原文
  统计学分析.md                  统计方法说明
  数据库使用.md                  数据集筛选与纳入排除清单
  worklogs/                     过程记录
src/
  01_audit_data.py        metadata and image-readability audit, resolution profile
  02_extract_features.py  M1 (24-d), M2 (36-d) hand-crafted; frozen ResNet50 (2048-d)
                          and ViT-B/16 (768-d); per-image runtime instrumentation
  03_run_cv.py            outer 5-fold x inner 4-fold nested CV, leak-free tau_k
  04_stats_analysis.py    group tests, DeLong, bootstrap CIs, McNemar, runtime tests
  05_robustness.py        threshold robustness (80% specificity vs 0.5 vs Youden's J)
  06_plot_figures.py      Fig1-Fig4 (300 DPI PNG + vector PDF) and Markdown tables
  07_check_figures.py     renderer-bbox layout audit for clipping and overlap
  08_final_selfcheck.py   delivery gate: OOF integrity, inventory, report cross-check
scripts/
  precommit_size_check.ps1  blocks any commit with a file > 5 MB or a data/weight path
outputs/
  predictions/  per-image OOF probabilities and runtime (light CSV only)
  tables/       Table1-Table5, TableS1-S2, each as .csv and .md, plus stats_results.json
  figures/      Fig1-Fig4 as PNG and PDF
reports/
  pilot_summary.md   all key numbers, CIs, p-values, deviations and caveats
```

`ddi_data/`, `DermaCon_data/`, `cache/` and the archive folder are git-ignored and never
committed: raw images, extracted feature caches and any model weight stay local.

## Environment

Windows, Python 3.9, PyTorch with CUDA. Verified stack:

```
torch 2.8.0+cu128        torchvision 0.23.0+cu128
scikit-learn 1.6.1       scipy 1.13.1
statsmodels 0.14.6       pandas 2.3.3
numpy 2.0.2              matplotlib 3.9.2
seaborn 0.13.2           tabulate
```

GPU used: NVIDIA RTX 5060 Ti (sm_120), CUDA 12.8.

## Reproduce

Run from the project root, in order. Each script is idempotent.

```powershell
python src/01_audit_data.py
python src/02_extract_features.py     # ~2 min, caches to cache/
python src/03_run_cv.py               # ~65 s
python src/04_stats_analysis.py       # ~70 s
python src/05_robustness.py           # ~5 s
python src/06_plot_figures.py
python src/07_check_figures.py        # layout audit, exits non-zero on defects
python src/08_final_selfcheck.py      # delivery gate
```

## Protocol summary

- Stratification key `skin_tone x malignant` (6 strata), `seed = 42` everywhere.
- Outer `StratifiedKFold(5)`, inner `StratifiedKFold(4)` inside each outer training fold.
  The inner splits are generated explicitly from the 6-level joint key and reused for both
  the hyper-parameter search and the threshold calibration, so the two passes see identical
  folds; passing the splitter object would make sklearn re-derive them from malignancy alone.
- Hyper-parameters chosen by minimum inner CV log loss; standardisation fitted per fold.
- Decision threshold `tau_k` = empirical ROC operating point on the inner out-of-fold benign
  scores: the observed score value whose realised specificity sits closest to the 80% target
  without falling below it, with ties at the cut counted as positive. Only realisable cut
  points are eligible, so no interpolated quantile is used. Frozen before the outer test fold
  is predicted; no test-fold label ever touches the threshold.
- No `class_weight='balanced'` and no resampling, so probabilities stay on the natural
  26.1% prevalence scale and Brier/calibration remain interpretable.
- Holm-Bonferroni correction is applied to two pre-specified test families (the six models'
  dSens bootstrap p-values, and the six models' 3-group sensitivity and specificity
  chi-square p-values). Raw p-values are always reported next to the adjusted ones.
- `outputs/tables/stats_results.json` is the single source of truth for metric values and
  CIs; 05 and 06 read it rather than recomputing.

## Notes

- `n_jobs=1` throughout: the workspace and TEMP paths contain non-ASCII characters which
  crash joblib's memmapping resource tracker. With n = 656 the serial run is fast enough.
- Per-image latency is dominated by native image resolution (Spearman rho = 0.995 for the
  hand-crafted pipeline). Skin-tone groups differ systematically in resolution, so the
  raw group-wise latency test is confounded; `Table4` reports a within-megapixel-quartile
  test alongside it. See `reports/pilot_summary.md` section 6.
