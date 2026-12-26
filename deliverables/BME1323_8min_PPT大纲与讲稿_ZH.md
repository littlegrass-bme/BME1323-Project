# BME1323 8 分钟英文 PPT 大纲与中文讲稿

本文件为 12 月 30 日课堂汇报的定稿大纲，包含 11 页主讲页与 3 页隐藏答疑备用页。正式生成 `.pptx` 时，每页备注栏将扩展为“先中后英”双语口播稿。

---

## 一、锁定视觉与排版规范

- **配色与版式**：`/makeslides` **`P2`（藏蓝绯红 `navy-crimson`）**——主色 `#1B365D`（深度模型与特征融合）、强调色 `#B22222`（公平性优化、风险提示与回顾性阶段）、底色 `#F5F5F5`（浅灰底配白卡，无绿青色系）。
- **封面与结尾**：**`C1`（居中色带封面）** + **`E1`（四行停屏结尾）**。
- **字体与字号**：中文 `Microsoft YaHei`，英文 `Arial`；正文与表格字号不低于 `15–16 pt`。
- **时长预算**：总口播预算 **7 分 35 秒**（11 页主讲口播合计 **420 秒 / 7 分 00 秒**，预留 35 秒翻页停顿与 25 秒收尾缓冲，总计 8 分 00 秒）。
- **中文讲稿规模**：11 页主讲中文讲稿总字数控制在 **950–1,180 汉字**。

---

## 二、建议补充的 4 张轻量辅助图规划（`Supp-A` 至 `Supp-D`）

| 编号 | 所在页 | 素材来源 | 画面内容与作用 |
|---|---|---|---|
| `Supp-A` | Slide 2 | `ddi_data/` 与 `PAD-UFES-20/` 公开原图 | 2×2 真实病例对比（FST I–II 与 FST V–VI 恶性；`<50 岁` 色素痣与 `≥65 岁` 脂溢性角化病），让观众直观理解视觉差异 |
| `Supp-B` | Slide 5 | `outputs/ieee/course_aligned/` 汇总计数 | DDI 深肤色 FST V–VI 恶性漏诊简图（48 例中含 26 例蕈样肉芽肿 MF：`M1` 漏诊 `40/48` → `M4a` 漏诊 `17/48`），右下角标注 80% 功效需差 `28.6 pp` |
| `Supp-C` | Slide 7 | `outputs/ieee/course_aligned/` 配对表 | PAD `≥65 岁` 良性（`n = 115`）配对 McNemar 平衡卡（`M1 → M4a`：纠错 `+16`、新增误报 `−16`，`p = 1.000`，误报总数均为 `32`） |
| `Supp-D` | Slide 8 | `deliverables/BME1323_FINAL/` 年龄输入对照 | 显式年龄输入捷径对比小条图（`M4a` 仅图像差距 `−15.0 pp` → `M4a + Age` 差距 `−25.2 pp`，`pH < 0.002`；仅用年龄 `D1` 的 AUC `0.706`） |

---

## 三、11 页主讲大纲

### Slide 1 · 封面（`C1` 居中色带）
- **建议时长**：20s
- **全英文投影文案**：
  - Title: `Skin Type, Age, and Fixed-Threshold Errors in Skin Lesion Classification`
  - Subtitle: `BME1323 Medical Statistics and Data Analysis · Final Project`
  - Presenter: `Mengyao Dai · ShanghaiTech University · December 30, 2026`
- **选用图表**：无（纯 `C1` 居中色带排版）
- **中文口播讲稿**：
  大家好，我是戴梦瑶。今天汇报皮肤病变分类的肤色与年龄公平性，重点看整体排序变好后，固定阈值下各组漏诊和误报是否也跟着变公平。

---

### Slide 2 · 临床风险与双主线设计
- **建议时长**：40s
- **全英文投影文案**：
  - Action Title: `Higher AUC hides subgroup errors under a fixed clinical threshold`
  - Track A (DDI, image-level): Malignant sensitivity across skin tones (n = 651; 166 malignant)
  - Track B (PAD-UFES-20, patient-level): Benign specificity across age groups (n = 1,236 lesions; 404 benign)
  - Decoupled design: separate cohorts, risk metrics, and units of independence
- **选用图表**：`outputs/paper_figures/Fig01_cohorts.png` + `Supp-A`
- **中文口播讲稿**：
  筛查两类错误代价不同：漏诊延误治疗，误报增加活检。我们将两套队列分开评估。DDI 无患者编号，按图像看肤色敏感度；PAD 有患者编号，按患者整人看年龄特异度。右侧示意图直观展示了典型病变的外观差异。

---

### Slide 3 · 防泄漏验证与统计工具
- **建议时长**：40s
- **全英文投影文案**：
  - Action Title: `Nested 5×4 CV and inner cutoffs prevent leakage across both cohorts`
  - Unit alignment: image-level splits on DDI; patient-grouped splits on PAD-UFES-20
  - Fixed operating point: lowest observed benign score reaching specificity ≥ 80% on inner validation
  - Course toolkit: 50k bootstrap CIs, exact McNemar, Fisher, Holm-Bonferroni, two-proportion power
- **选用图表**：`outputs/paper_figures/Fig02_nested_cv.png`
- **中文口播讲稿**：
  所有主线模型统一跑五乘四嵌套验证，PAD 按患者整人分折和重抽。阈值在内层验证集的良性分数中取满足总体特异度不低于八成的最低观测切点，再去测试折评估一次。统计全程采用课内方法：五万次 Bootstrap、精确 McNemar、Fisher、Holm 校正和功效分析。

---

### Slide 4 · 模型演进与配置对照
- **建议时长**：35s
- **全英文投影文案**：
  - Action Title: `Frozen backbones isolate feature effects on small clinical cohorts`
  - Baselines: M1 color LR (24-d), M2 local contrast (36-d), M3a random forest
  - Frozen deep heads: M4a ResNet-50 (2048-d) and M4b ViT-B/16 (768-d) with L2 LR
  - Interventions: M2+M4a feature fusion and M4b+Group DRO (6 age × label subgroups)
- **选用图表**：`outputs/paper_figures/Fig03_mainline_configurations.png`
- **中文口播讲稿**：
  两套队列规模都在千例上下，直接微调大网络易过拟合。我们冻结预训练 ResNet-50 和 ViT-B/16，只训正则化逻辑回归，与二十四维颜色基线对照。此外，DDI 补充了扩展流水线，PAD 测试了局部对比度融合和六子群 Group DRO。

---

### Slide 5 · 主线 A（DDI）：漏诊锐减与样本量功效限制
- **建议时长**：45s
- **全英文投影文案**：
  - Action Title: `Deep models cut DDI missed cancers, yet small samples limit parity claims`
  - AUC jumps from 0.599 (M1) to 0.737 (M4a) and 0.708 (M4b)
  - Paired McNemar on 166 cancers: +49 caught by M4a (p = 8.4e-9), +40 by M4b (p = 2.4e-6)
  - Power check (45 vs 48 cancers): 80% power requires a 28.6 pp gap; pH = 1.000 leaves room for smaller gaps
- **选用图表**：`outputs/paper_figures/Fig05_ddi_skin_sensitivity.png` + `Supp-B`
- **中文口播讲稿**：
  DDI 换上冻结深度表征后，AUC 从 0.599 升到 0.737 和 0.708。一百六十六张恶性图上，M4a 净多检出四十九例，深肤色漏诊从四十例降到十七例。组间检验 pH 为 1，但两端仅四十五和四十八例恶性，八成功效需差二十八点六个百分点，因此尚不能排除残余肤色差异。

---

### Slide 6 · DDI 扩展：SkinGuard 严格评估与回顾性阶段
- **建议时长**：45s
- **全英文投影文案**：
  - Action Title: `Strict fusion improves sensitivity; retrospective review raises accuracy but lowers pooled AUC`
  - Strict 5-fold (no API): VisFusion+FC reaches AUC 0.740, sensitivity 49.4%, gap range 9.0 pp
  - Retrospective* P2+FC: accuracy reaches 80.3% (+3.84 pp vs P0), sensitivity 57.2%
  - Tradeoff: pooled AUC drops 0.765 → 0.753 due to cross-stage ranking shifts (-1,878 pairs)
- **选用图表**：`outputs/paper_figures/Fig04_skinguard_pipeline.png` + `outputs/paper_figures/Fig06_ddi_skinguard_tradeoff.png`
- **中文口播讲稿**：
  DDI 上单主干直接加 FairCal 会损失敏感度，我们用无 API 双主干融合作为严格五折基准，比 ResNet-50 校准版净多判对二十例。后两阶段灰区复核涉及跨折选权，诚实标为回顾性内部验证。P2 将准确率推到八十点三%，三组敏感度同步上升，但跨阶段混排使合并 AUC 降了 0.012。

---

### Slide 7 · 主线 B（PAD）：年龄差距与配对 McNemar 结果
- **建议时长**：45s
- **全英文投影文案**：
  - Action Title: `Older patients stay at higher false-positive rates while younger patients gain more`
  - Benign specificity gap (≥65 vs <50): M4a -15.0 pp (pH = 0.0139), M4b -13.4 pp (pH = 0.0474)
  - Paired McNemar on 115 older benign lesions: M4a vs M1 is +16 / -16 (p = 1.000; 32 false positives each)
  - Gap widens because <50 group drops 8 false positives (+20 / -12)
- **选用图表**：`outputs/paper_figures/Fig07_pad_age_specificity.png` + `Supp-C`
- **中文口播讲稿**：
  PAD 深度模型把 AUC 拉到 0.919 和 0.954，高龄组特异度仍比年轻组低十五和十三个百分点，按患者重抽依然显著。看右图，在一百一十五个高龄良性病灶上，M4a 相对 M1 纠错十六例、新增误报十六例，总数仍是三十二例。差距变大源于年轻组少报了八例，高龄组误报总数没有增加。

---

### Slide 8 · PAD 机制：病种构成错位与年龄输入捷径
- **建议时长**：45s
- **全英文投影文案**：
  - Action Title: `Disease mix and explicit age shortcuts drive the apparent age disparity`
  - Benign spectrum mismatch: <50 is 90% nevi (162/180); ≥65 is 95% seborrheic keratoses (109/115)
  - Within SEK, ≥65 specificity stays at 72.5% across M1/M4a/M4b (vs <50: p = 0.400 / 0.778)
  - Adding age directly widens the gap to -25.2 / -24.9 pp (pH < 0.002) with only +0.007 AUC
- **选用图表**：`outputs/paper_figures/Fig08_pad_benign_spectrum.png` + `Supp-D`
- **中文口播讲稿**：
  看疾病谱构成：年轻组良性九成是色素痣，高龄组九成五是脂溢性角化病，色素痣只剩六例。在脂溢性角化病内部，高龄特异度在三个模型中都在七十二点五%，与年轻同类无显著差异。高龄组恶性占比近七成八，仅用年龄 AUC 就达 0.706；直接输入年龄后，AUC 只涨 0.007，差距却扩大到负二十五点二个百分点。

---

### Slide 9 · PAD 干预与 10 套重分折稳定性
- **建议时长**：45s
- **全英文投影文案**：
  - Action Title: `Two interventions show distinct stability tradeoffs across 10 random splits`
  - M2+M4a fusion: raises AUC in 10/10 splits (+0.0231 main); narrows range in 9/10 splits (pH = 0.264)
  - M4b+Group DRO: cuts range by 3.6–10.4 pp in 10/10 splits (3.0 pp main; -11 older SEK FPs, p = 0.0034)
  - Cost of DRO: AUC drops ~0.008 in 10/10 splits; young group adds 5 false positives
- **选用图表**：`outputs/paper_figures/Fig09_pad_10split_stability.png`
- **中文口播讲稿**：
  用十套随机患者重分折比较两项干预相对各自基座的变化。局部对比度融合十次全涨 AUC，主分折涨 0.023，九次缩小极差，且推理不用年龄标签。Group DRO 十次都将极差压平三点六到十点四个百分点，老年角化病净少十一例误报，代价是十次 AUC 都小幅下降约 0.008。

---

### Slide 10 · 跨队列综合与三项研究局限
- **建议时长**：35s
- **全英文投影文案**：
  - Action Title: `Summary across cohorts and three honest evidence limits`
  - 精简 4 行英文对照表：

| Aspect | DDI Skin Tone | PAD-UFES-20 Age | SkinGuard Extension |
|---|---|---|---|
| Main signal | +49 / +40 cancers caught | -15.0 / -13.4 pp spec gap | Acc 80.3%, Se 57.2% |
| Core mechanism | Deep features beat color | SEK vs NEV mix; age shortcut | Cross-stage ranking shift |
| Recommended option | M4a / VisFusion+FC | M2+M4a (first); DRO (option) | External check needed |
| Key limit | No patient ID; 45 vs 48 cancers | Only 6 older nevi; biopsy gap | Retrospective tuning* |

- **选用图表**：无（原生 P2 排版 4 行对照表，字号 ≥ 15 pt）
- **中文口播讲稿**：
  这张表汇总两条主线和扩展的结果与局限。有三条边界必须讲清：DDI 缺患者编号且恶性少，不能排除中等肤色差异；PAD 高龄色素痣仅六例且活检率不均，难以完全剥离年龄效应；SkinGuard 后两阶段属回顾性内部验证，上线前需外部复核。

---

### Slide 11 · 核心结论与致谢（`E1` 四行停屏结尾）
- **建议时长**：25s
- **全英文投影文案**：
  - Title: `Takeaways`
  - `1. Higher AUC does not guarantee fair errors at a fixed clinical threshold.`
  - `2. Check paired McNemar counts before blaming a model for hurting one group.`
  - `3. Disease mix and biopsy rates confound age gaps; adding age worsens false positives.`
  - `4. Prioritize M2+M4a (PAD) and VisFusion+FC (DDI) for external validation.`
  - Footer: `Thank you · Questions & Discussion`
- **选用图表**：无（`E1` 四行停屏结尾）
- **中文口播讲稿**：
  最后停在这四句结论：整体 AUC 提高不代表固定阈值公平；判断有无恶化要看配对计数；病种与活检差异混入年龄差距，直接输入年龄放大误报；外部验证优先采用局部对比度融合和无 API 双主干融合。谢谢大家，欢迎提问。

---

## 四、3 页隐藏答疑备用页（`B1`–`B3`）

### B1 · 6 种阈值规则稳健性（Hidden Backup）
- **全英文投影文案**：
  - Action Title: `Age disparity persists across six threshold rules on PAD-UFES-20`
  - Rules compared: Spec ≥ 80% (primary), Sens ≥ 80%, Acc target, τ = 0.50, Max Youden, Aligned Youden
  - Core finding: directional gap (older benign specificity lower) remains stable across operating points
  - Note: primary rule selects the lowest observed inner benign score achieving specificity ≥ 80%
- **选用图表**：`outputs/report_figures/` 中多阈值扫描参考图（若正式生成 `.pptx`，按 P2 风格重绘单页精简图）
- **中文口播提示**：老师追问“换个阈值结论会不会翻盘”时翻到本页。说明主规则固定在内层特异度不低于百分之八十，换成其他五种规则后差距方向保持一致。

### B2 · Group DRO 动态调权对照与校准（Hidden Backup）
- **全英文投影文案**：
  - Action Title: `Fixed equal subgroup weighting explains part of the Group DRO gain`
  - `M4b+Group DRO vs M4b`: signed gap shift +12.34 pp (pH = 0.0014)
  - `M4b+Group DRO vs fixed equal-weight control (q_c = 1/6)`: incremental shift +4.03 pp (pH = 0.113)
  - Hyperparameter selection: inner 4-fold mean of overall and worst-subgroup log-loss; Brier 0.077 → 0.084
- **选用图表**：精简两行对照表 + 校准说明卡
- **中文口播提示**：老师追问“Group DRO 缩小差距是否全靠动态调权”时使用。强调相对相同优化器的固定六子群等权对照增量仅 `+4.03 pp`（`pH = 0.113`），说明固定等权本身已经贡献了部分改善。

### B3 · SkinGuard P2 AUC 分解（Hidden Backup）
- **全英文投影文案**：
  - Action Title: `Cross-stage probability mixing explains why P2 AUC drops while accuracy rises`
  - Total positive-negative pairs on DDI (166 × 485): 80,510 pairs
  - Both reviewed: +928 pairs correctly ordered; neither reviewed: 0 change
  - One reviewed, one exited early (38,370 pairs): -1,878 pairs (drives AUC 0.765 → 0.753)
- **选用图表**：3 行配对分解表（并附注：直接结案的 411 例中仍有 38 例恶性漏诊）
- **中文口播提示**：老师追问“为什么 P2 准确率涨了三个多点 AUC 反而降了”时翻到本页，直接给 `0 / +928 / −1,878` 三组实测计数。
