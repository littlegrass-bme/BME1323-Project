| Check                                                      | Result   | Detail                                                                   |
|:-----------------------------------------------------------|:---------|:-------------------------------------------------------------------------|
| Global SEED=42 across all stochastic/CV scripts            | PASS     | 12/12 stochastic scripts pinned to 42; 1 deterministic exact-test script |
| DDI locked cohort & OOF completeness                       | PASS     | 6 models x 651 images (166 mal), NaN=False                               |
| PAD locked cohort & zero patient overlap across folds      | PASS     | overall=1236 lesions/966 pts; age=1224 lesions/961 pts; multi-fold pts=0 |
| PAD lesion-level benign biopsy rate                        | INFO     | overall=15.0% (62/413); age cohort=15.1% (61/404)                        |
| Cross-JSON & cross-table numerical consistency             | PASS     | max_diff=0.00e+00 (<1e-6)                                                |
| Extended tables (15) & HD figures (3) + Fusion OOF present | PASS     | missing_tables=0, missing_figs=0, fusion_oof=True                        |