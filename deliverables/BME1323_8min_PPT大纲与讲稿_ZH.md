# BME1323 8 分钟英文 PPT 大纲与双语演讲稿

本文件对应 12 月 30 日课堂汇报（共 11 页主讲 + 3 页隐藏备用页），视觉风格锁定 `/makeslides` 的 **`P2`（藏蓝绯红 `navy-crimson`：`#1B365D` / `#B22222` / `#F5F5F5` 白卡）+ `C1`（居中色带封面）+ `E1`（四行停屏结尾）**，字体为 `Microsoft YaHei` + `Arial`（正文与表格 `≥ 15–16 pt`）。

备注顺序按你的汇报习惯排列：**中文讲稿在前 → 英文讲稿在中 → 极简提词卡在最下**。语速按你平时汇报节奏（中文约 3.3 字/秒，11 页合计约 **7 分 30 秒**，留 30 秒缓冲）。

> **待补的 1 张辅助图与 3 张极简 KPI 卡（正式做 PPT 时补齐，保持每页一图）**：
> - `Supp-A`（P2）：2×2 真实病例对比图（取自 `ddi_data/` 与 `PAD-UFES-20/`：浅/深肤色恶性；`<50 岁` 色素痣与 `≥65 岁` 脂溢性角化病）。
> - P5 / P7 / P8 右侧改为 **1 块高对比大字 KPI 卡**（不另画第二张图，减轻听众解码负担）：P5 放深肤色漏诊 `40/48 → 17/48` 与 `80% power MDE = 28.6 pp`；P7 放 `≥65 Benign (n = 115): +16 / −16, p = 1.000`；P8 放 `Age-only AUC = 0.706; +Age gap → −25.2 pp`。

---

## 一、Ghost Deck 结构检查

| 页码 | 统一标题（Action Title） | 核心内容 | 预计时长 |
| :--- | :--- | :--- | :---: |
| P1 | Skin Type, Age, and Fixed-Threshold Errors | `C1` 居中色带封面，直入主题 | 15 s |
| P2 | Higher AUC hides subgroup errors under a fixed threshold | 临床两类错误代价 + 双主线解耦设计（`Fig01` + `Supp-A`） | 40 s |
| P3 | Nested 5×4 CV and inner cutoffs prevent leakage | 患者/图像分折、80% 特异度切点、课内统计工具（`Fig02`） | 40 s |
| P4 | Frozen backbones isolate feature effects on small cohorts | `M1`–`M4b` 与两条主线各自选配（`Fig03`） | 35 s |
| P5 | Deep models cut DDI misses, yet small samples limit parity claims | DDI 主线敏感度 + 功效限制（`Fig05` + `Supp-B`） | 45 s |
| P6 | Strict fusion improves sensitivity; staged review trades AUC for accuracy | SkinGuard 严格五折与回顾性两阶段（`Fig04` + `Fig06`） | 45 s |
| P7 | Older patients stay at more false positives while younger ones gain | PAD 年龄差距 + 配对 McNemar 真相（`Fig07` + `Supp-C`） | 45 s |
| P8 | Disease mix and age shortcuts drive the apparent age gap | NEV/SEK 构成错位 + 显式输入年龄风险（`Fig08` + `Supp-D`） | 45 s |
| P9 | Two interventions show clear stability differences across 10 splits | `M2+M4a` vs `M4b+Group DRO` 10 套重分折（`Fig09`） | 45 s |
| P10 | Summary across cohorts and three evidence limits | 精简 4 行英文对照表 + 三条边界 | 35 s |
| P11 | Key Takeaways | `E1` 四行停屏结尾 + 欢迎提问 | 25 s |

---

## 二、逐页英文投影文案与双语口播讲稿

### P1 · 封面（`C1` 居中色带，约 15 秒）

**英文投影文案**
- Title: `Skin Type, Age, and Fixed-Threshold Errors in Skin Lesion Classification`
- Subtitle: `BME1323 Medical Statistics and Data Analysis · Final Project`
- Presenter: `Mengyao Dai · ShanghaiTech University · Dec 30, 2026`

**中文讲稿**

大家好，我是戴梦瑶。今天汇报皮肤病变分类的肤色与年龄公平性。平时大家习惯看整体 AUC，我想问一步：一旦卡死一个固定临床阈值，各组的漏诊和误报是不是真的跟着变公平了？

**英文讲稿**

Hello everyone, I'm Mengyao Dai. Today I'm sharing my project on skin-tone and age fairness in skin lesion classification. Overall AUC is common, yet once we lock one clinical threshold, do errors drop evenly across groups?

**提词卡**：Mengyao Dai | Overall AUC vs. fixed clinical threshold | Missed cancers & false alarms across groups

---

### P2 · 临床风险与双主线设计（约 40 秒）

**英文投影文案**
- Action Title: `Higher AUC hides subgroup errors under a fixed clinical threshold`
- Track A — DDI (image-level): Malignant sensitivity across skin tones (`n = 651`; `166` malignant)
- Track B — PAD-UFES-20 (patient-level): Benign specificity across age groups (`1,236` lesions; `404` benign)
- Decoupled cohorts, metrics, and units of independence

**选用图表**：`Fig01_cohorts.png` + `Supp-A`（2×2 真实病例对比图）

![Fig01 两套队列筛选与有效分母](../outputs/paper_figures/Fig01_cohorts.png)

**中文讲稿**

筛查有两类错误代价不同：漏诊延误治疗，误报增加活检。我们把它们拆成两条独立的线来看。

先看左侧 DDI：没有患者编号，去重后留 651 张图，按图像看肤色敏感度，防深肤色漏诊。再看右侧 PAD：有患者编号，踢掉光化性角化病和重复图后，用 404 个良性病灶按患者看年龄特异度，防高龄误报。

**英文讲稿**

Missing a cancer delays treatment, while false alarms lead to needless biopsies, so I split this study into two tracks.

Left is DDI: 651 deduplicated images without patient IDs, evaluated at the image level for skin-tone sensitivity. Right is PAD: 404 benign lesions evaluated at the patient level for age-group specificity.

**提词卡**：Two error costs: miss vs. false alarm | Left DDI: image-level, sensitivity (651 imgs, 166 mal.) | Right PAD: patient-level, specificity (404 ben.)

---

### P3 · 防泄漏验证与统计工具（约 40 秒）

**英文投影文案**
- Action Title: `Nested 5×4 CV and inner cutoffs prevent leakage across both cohorts`
- Unit alignment: image splits on DDI; patient-grouped splits on PAD-UFES-20
- Locked cutoff: lowest observed benign score reaching specificity ≥ 80% on inner validation
- Course methods: 50k bootstrap CIs, exact McNemar, Fisher, Holm-Bonferroni, power check

**选用图表**：`Fig02_nested_cv.png`

![Fig02 5×4 嵌套交叉验证与防泄漏流程](../outputs/paper_figures/Fig02_nested_cv.png)

**中文讲稿**

主线模型共用一套 5×4 嵌套交叉验证。看左边的外层 5 折，PAD 全程按患者整人打包，同一人所有照片一定在同一折里。每轮留红框作测试，只在 4 块蓝色训练数据里做右边内层 4 折。

调参和定阈值都在内层完成：取良性分数里满足特异度 ≥ 80% 的最低观测切点，锁死后再测一次。统计全程用课内方法：50,000 次 Bootstrap、精确 McNemar、Fisher、Holm 校正和功效分析。

**英文讲稿**

All main models share this 5×4 nested cross-validation. On PAD, every photo from the same patient stays inside one outer fold. Each round holds out the red block and tunes inside the four blue blocks.

Inside the inner loop we lock the lowest benign score reaching 80% specificity, then test once on the held-out fold. All inference uses course methods: 50,000 bootstrap draws, exact McNemar, Fisher's exact test, Holm-Bonferroni, and power analysis.

**提词卡**：5×4 nested CV | PAD grouped by patient | Cutoff locked at inner benign spec ≥ 80% | Course stats: 50k boot, McNemar, Fisher, Holm, power

---

### P4 · 模型演进与配置对照（约 35 秒）

**英文投影文案**
- Action Title: `Frozen backbones isolate feature effects on small clinical cohorts`
- Baselines: `M1` color LR (24-d), `M2` local contrast (36-d), `M3a` random forest
- Frozen deep heads: `M4a` ResNet-50 (2048-d) and `M4b` ViT-B/16 (768-d) with L2 LR
- Interventions: `M2+M4a` fusion and `M4b+Group DRO` (6 age × label cells)

**选用图表**：`Fig03_mainline_configurations.png`

![Fig03 主线基础模块与双主线配置对照图](../outputs/paper_figures/Fig03_mainline_configurations.png)

**中文讲稿**

这两套数据都在千例左右，直接微调大网络易过拟合。所以我们冻结 ResNet-50 和 ViT-B/16，顶层和基线一样只接逻辑回归，干净地比较换特征的效果。

看左栏 5 个基础块：颜色 `M1`、局部对比度 `M2`、随机森林 `M3a` 到两个深度主干 `M4a`、`M4b`。中栏 DDI 跑 4 个主线外加 SkinGuard 扩展；右栏 PAD 额外测试 `M2+M4a` 特征融合和 `M4b+Group DRO`。

**英文讲稿**

With around a thousand cases per cohort, fine-tuning full deep networks risks overfitting. So I froze ResNet-50 and ViT-B/16 and fit the same L2 logistic head to isolate feature effects.

Column 1 shows five base blocks, M1 through M4b. Column 2 lists DDI plus the SkinGuard extension. Column 3 shows PAD, adding M2+M4a fusion and six-cell Group DRO.

**提词卡**：Freeze backbones to avoid overfitting | Col 1: M1–M4b | Col 2: DDI (+ Fig 4 ext.) | Col 3: PAD (+ M2+M4a & DRO)

---

### P5 · 主线 A（DDI）：漏诊锐减与样本量限制（约 45 秒）

**英文投影文案**
- Action Title: `Deep models cut DDI missed cancers, yet small samples limit parity claims`
- Overall AUC: `0.599` (`M1`) → `0.737` (`M4a`) / `0.708` (`M4b`)
- Paired McNemar (166 cancers): `M4a` catches `+49` more (`p = 8.4×10⁻⁹`); `M4b` `+40` (`p = 2.4×10⁻⁶`)
- Power check (`45` vs `48` cancers): 80% power needs a `28.6 pp` gap (`pH = 1.000` ≠ zero bias)

**选用图表**：`Fig05_ddi_skin_sensitivity.png` + 右侧 KPI 卡（`FST V–VI misses: 40/48 → 17/48; 80% power MDE = 28.6 pp`）

![Fig05 DDI 肤色组恶性敏感度对比](../outputs/paper_figures/Fig05_ddi_skin_sensitivity.png)

**中文讲稿**

先看第一条主线 DDI。蓝圆浅肤色，红方深肤色，越靠右漏诊越少。颜色基线和随机森林的红方明显拖在左边；换成冻结深度主干后，AUC 从 0.599 升到 0.737 和 0.708，`M4a` 在 166 张恶性图上净多检出 49 例，深肤色漏诊从 40 例降到 17 例。

不过注意横线很长。两端只有 45 和 48 张恶性图，80% 功效需差 28.6 个百分点。所以 `pH = 1.000` 反映样本量小，还不能宣称没有肤色差异。

**英文讲稿**

First is Track A on DDI. Blue circles are light skin, red squares are dark skin, and right means fewer missed cancers. Handcrafted baselines lag on the left. Frozen backbones lift AUC from 0.599 to 0.737 and 0.708; M4a catches 49 more cancers and cuts dark-skin misses from 40 to 17 out of 48.

Still, those intervals are wide. With 45 and 48 malignant cases, 80% power requires a 28.6-point gap, so pH = 1.000 reflects small samples rather than zero disparity.

**提词卡**：Right = fewer misses | M1→M4a: AUC 0.599→0.737, +49 cancers | Wide CIs: 45 vs 48 cancers → 28.6 pp needed for 80% power

---

### P6 · DDI 扩展：SkinGuard 严格评估与回顾性复核（约 45 秒）

**英文投影文案**
- Protocol tag: `Exploratory Extension (5-fold FairCal; *retrospective weights/gray-zone)`
- Action Title: `Strict fusion lifts sensitivity; staged review raises accuracy but lowers pooled AUC`
- Strict 5-fold (no API): `VisFusion+FC` reaches AUC `0.740`, sensitivity `49.4%`, range `9.0 pp`
- Retrospective* `P2+FC`: accuracy `80.3%` (`+3.84 pp` vs `P0`), sensitivity `57.2%`
- Cross-stage tradeoff: pooled AUC drops `0.765 → 0.753` (`−1,878` mixed pairs)

**选用图表**：`Fig04_skinguard_pipeline.png` + `Fig06_ddi_skinguard_tradeoff.png`

![Fig04 SkinGuard 扩展三阶段横向流水线图](../outputs/paper_figures/Fig04_skinguard_pipeline.png)

![Fig06 SkinGuard 极简二维演进图](../outputs/paper_figures/Fig06_ddi_skinguard_tradeoff.png)

**中文讲稿**

DDI 上单主干直接加 FairCal 会掉敏感度。所以左图第一阶段做无 API 双主干融合 `VisFusion+FC`，严格五折里把敏感度拉到 49.4%，比 `ResNet-50` 校准版多判对 20 例。

后两个红框是灰区复核：融合近邻和知识卡图文分，把 240 例送去两轮复核，最终仅 18 例转交医生。因用到跨折选权和折外灰区，这里标为回顾性验证。看右图越往左上越理想，`P2+FC` 准确率升到 80.3%，但跨阶段混排让合并 AUC 降了 0.012。

**英文讲稿**

Single backbones lose sensitivity under FairCal, so Stage 1 uses strict five-fold dual fusion with no API: VisFusion+FC reaches 49.4% sensitivity and gets 20 more cases right than calibrated ResNet-50.

Stages 2 and 3 add kNN, knowledge cards, and two review rounds for 240 gray-zone cases, sending 18 to clinicians. Because weights used cross-fold data, they are retrospective. On the right, top-left is better: P2+FC hits 80.3% accuracy, yet mixed-stage probabilities drop pooled AUC by 0.012.

**提词卡**：Stage 1 strict (no API): VisFusion+FC (+20 cases) | Stages 2–3 retrospective*: 240 reviewed, 18 handoff | P2: Acc 80.3%, Se 57.2%, pooled AUC −0.012

---

### P7 · 主线 B（PAD）：年龄差距与配对 McNemar 结果（约 45 秒）

**英文投影文案**
- Action Title: `Older patients stay at more false positives while younger patients gain`
- Benign specificity gap (`≥65` vs `<50`): `M4a −15.0 pp` (`pH = 0.0139`), `M4b −13.4 pp` (`pH = 0.0474`)
- Paired McNemar (`115` older benign): `M4a` vs `M1` is `+16 / −16` (`p = 1.000`; `32` FPs each)
- Gap widens because `<50` group drops `8` false positives (`+20 / −12`)

**选用图表**：`Fig07_pad_age_specificity.png` + 右侧 KPI 卡（`≥65 Benign, n = 115: +16 / −16, p = 1.000; 32 FPs flat`）

![Fig07 PAD 年龄组良性特异度对比](../outputs/paper_figures/Fig07_pad_age_specificity.png)

**中文讲稿**

切到主线 B PAD，看年龄组的良性误报，同样越靠右越少。`ResNet-50` 和 `ViT` 把 AUC 拉到 0.919 和 0.954，但红方 `≥65 岁` 仍比蓝圆 `<50 岁` 低 15.0 和 13.4 个百分点，患者重抽依然显著。

看右边配对统计：差距从 −10.6 拉到 −15.0，但同样的 115 个高龄良性上，`M4a` 相对 `M1` 纠错 16 例、又新增 16 例，误报一直是 32 例。差距扩大是因为年轻组净少了 8 个误报。

**英文讲稿**

Now Track B on PAD, tracking benign specificity where right means fewer false alarms. ResNet-50 and ViT reach AUC 0.919 and 0.954, yet older adults still trail younger ones by 15.0 and 13.4 points, both significant under patient bootstrap.

Crucially, across the same 115 older benign lesions, M4a fixes 16 errors and adds 16 new ones versus M1, leaving false positives flat at 32. The gap widened because younger patients dropped 8 false positives.

**提词卡**：Right = fewer false alarms | M4a −15.0 pp, M4b −13.4 pp (significant) | Older 115: +16 / −16 (32 FPs flat) | Young <50 dropped 8 FPs

---

### P8 · PAD 机制：病种错位与显式年龄捷径（约 45 秒）

**英文投影文案**
- Action Title: `Disease mix and explicit age shortcuts drive the apparent age gap`
- Benign spectrum: `<50` is `90%` nevi (`162/180`); `≥65` is `95%` SEK (`109/115`; only `6` nevi)
- Within SEK, `≥65` specificity stays at `72.5%` across `M1/M4a/M4b` (`p = 0.400 / 0.778` vs `<50`)
- Adding age directly widens the gap to `−25.2 / −24.9 pp` (`pH < 0.002`) for only `+0.007` AUC

**选用图表**：`Fig08_pad_benign_spectrum.png` + 右侧 KPI 卡（`Age-only D1 AUC = 0.706; +Age gap → −25.2 pp`）

![Fig08 PAD 年龄组良性病种构成](../outputs/paper_figures/Fig08_pad_benign_spectrum.png)

**中文讲稿**

原因看这张构成图就很清楚。`<50 岁` 良性 90% 是色素痣（蓝），`≥65 岁` 95% 是脂溢性角化病 SEK（红），痣只剩 6 个。在 SEK 内部，高龄特异度在三个模型里全停在 72.5%，跟年轻组同类没有显著差别。

另外高龄组恶性占比近 78%，单用年龄 AUC 就有 0.706。直接把年龄喂给模型，AUC 只涨 0.007，差距却恶化到 −25.2 和 −24.9 个百分点。

**英文讲稿**

Diagnosis mix explains most of this pattern. Ninety percent of younger benign cases are nevi (blue), while 95% of older ones are SEK (red), leaving only 6 older nevi. Within SEK, older specificity stays at 72.5% across M1, M4a, and M4b, with no significant difference versus young SEK.

Also, 78% of older PAD lesions are malignant, so age alone hits 0.706 AUC. Feeding age into the models adds just 0.007 AUC while blowing the gap out to −25.2 and −24.9 points.

**提词卡**：<50: 90% nevus | ≥65: 95% SEK (only 6 nevi) | Within SEK: 72.5% flat | Age-only AUC 0.706 → +Age blows gap to −25.2 pp

---

### P9 · PAD 干预与 10 套重分折稳定性（约 45 秒）

**英文投影文案**
- Action Title: `Two interventions show distinct stability profiles across 10 splits`
- `M2+M4a` fusion (vs `M4a`): AUC up in `10/10` splits (`+0.0231` main); range narrower in `9/10` (`pH = 0.264`)
- `M4b+Group DRO` (vs `M4b`): range cut by `3.6–10.4 pp` in `10/10` splits (`3.0 pp` main; `−11` older SEK FPs, `p = 0.0034`)
- DRO cost: AUC drops in `10/10` splits (`−0.0077` main); `<50` adds `5` false positives
- Control check: `vs. fixed equal-weight (1/6): +4.0 pp (pH = 0.113)`

**选用图表**：`Fig09_pad_10split_stability.png`

![Fig09 10 套重分折下两项干预的稳定性对比](../outputs/paper_figures/Fig09_pad_10split_stability.png)

**中文讲稿**

我把 PAD 患者重分了 10 次折，画各自相对未改动基座的变化，0 以上就是更好。

看左图 `ΔAUC`：蓝圆 `M2+M4a` 融合不需要年龄标签，10 次全涨，主分折 +0.0231；红方 `Group DRO` 10 次全微降。再看右图极差缩减：红方 10 次都压平 3.6 到 10.4 个百分点，老年 SEK 少 11 例误报（代价年轻组多 5 例）；融合也在 9 次里缩小极差，但主分折未达显著。

**英文讲稿**

Across 10 random patient splits, both lines plot paired changes against each method's own backbone, so above zero means better.

On the left, M2+M4a lifts AUC in all 10 splits (+0.0231 main) with no age input, while Group DRO dips in all 10. On the right, Group DRO shrinks the range by 3.6 to 10.4 points in all 10 splits and removes 11 older SEK false positives, adding 5 in young patients. Fusion narrows the range in 9 of 10 splits, though not yet significantly on the main split.

**提词卡**：10 splits, paired vs. own backbone (> 0 = better) | Left ΔAUC: fusion 10/10 up, DRO 10/10 down | Right range: DRO 10/10 (−3.6 to −10.4 pp), fusion 9/10

---

### P10 · 跨队列综合与三项研究局限（约 35 秒）

**英文投影文案**
- Action Title: `Summary across cohorts and three evidence limits`

| Aspect | DDI Skin Tone | PAD-UFES-20 Age | SkinGuard Extension |
| :--- | :--- | :--- | :--- |
| Main signal | `+49 / +40` cancers caught | `−15.0 / −13.4 pp` spec gap | Acc `80.3%`, Se `57.2%` |
| Core mechanism | Deep features beat color | SEK vs NEV mix; age shortcut | Cross-stage ranking shift |
| Next candidate | `M4a` / `VisFusion+FC` | `M2+M4a` (first); `DRO` (option) | External validation |
| Key limit | No patient ID; `45 vs 48` cancers | Only `6` older nevi; biopsy gap | Retrospective tuning* |

**中文讲稿**

这张表汇总了三条结果和局限。重点记三条边界：DDI 缺患者编号且恶性少，排除不了中等差异；PAD 只有 6 个高龄色素痣且活检率不均；SkinGuard 后两阶段是回顾性验证，上线前需要外部多中心复核。

**英文讲稿**

This table summarizes all three tracks and their limits. DDI lacks patient IDs and has small malignant counts; PAD has only 6 older nevi with uneven biopsy rates; and SkinGuard stages 2 and 3 require external validation.

**提词卡**：3 clear limits: DDI (no ID, 45 vs 48) | PAD (6 older nevi, biopsy gap) | SkinGuard (retrospective*)

---

### P11 · 核心结论与致谢（`E1` 四行停屏结尾，约 25 秒）

**英文投影文案**
- Title: `Takeaways`
- `1. Higher AUC does not guarantee fair errors at a fixed clinical threshold.`
- `2. Check paired McNemar counts before attributing gaps to one group worsening.`
- `3. Disease mix and biopsy rates confound age gaps; adding age widens false positives.`
- `4. Test M2+M4a (PAD) and VisFusion+FC (DDI) first on external cohorts.`
- Footer: `Thank you · Questions & Discussion`

**中文讲稿**

最后四句话：第一，高 AUC 不保证固定阈值公平；第二，先看配对计数再判断谁变差；第三，病种和活检混入年龄差距，直接喂年龄反而放大误报；第四，外部验证优先试 `M2+M4a` 和 `VisFusion+FC`。谢谢大家，欢迎提问。

**英文讲稿**

Four takeaways: higher AUC does not guarantee equal fixed-threshold errors; check paired counts first; diagnosis mix confounds age gaps while adding age widens false positives; and M2+M4a and VisFusion+FC are the best candidates for external testing. Thank you—happy to take questions.

**提词卡**：4 takeaways | Thank you → Q&A

---

## 三、3 页隐藏答疑备用页（`B1`–`B3`）

### B1 · 6 种阈值规则稳健性（Hidden Backup）
- **英文投影文案**：
  - Action Title: `Age disparity persists across six threshold rules on PAD-UFES-20`
  - Rules: `Spec ≥ 80%` (primary), `Sens ≥ 80%`, `Acc target`, `τ = 0.50`, `Max Youden`, `Aligned Youden`
  - Primary rule uses the lowest observed inner benign score reaching specificity ≥ 80%
- **中文短答**：如果老师问“换个阈值结论会不会翻盘”，直接翻到这里：主规则卡在内层特异度 80%，换成另外五种规则以后，高龄组良性特异度偏低的方向依然一致。
- **英文短答**：If we switch from our locked 80% specificity cutoff to five other rules—including sensitivity floor, accuracy target, 0.50, and Youden variants—the lower specificity in older adults persists in the same direction.

### B2 · Group DRO 固定等权对照与校准（Hidden Backup）
- **英文投影文案**：
  - Action Title: `Fixed equal subgroup weighting explains part of the Group DRO gain`
  - `M4b+Group DRO` vs standard `M4b`: signed gap shift `+12.34 pp` (`pH = 0.0014`)
  - `M4b+Group DRO` vs matched fixed equal-weight (`q_c = 1/6`): incremental `+4.03 pp` (`pH = 0.113`)
  - Inner selection: mean of overall and worst-subgroup log-loss; Brier `0.077 → 0.084`
- **中文短答**：有人追问“缩差是不是全靠动态调权”，这里给出同优化器的对照：相对标准 `M4b` 移了 `+12.34 pp`，但相对固定六子群等权对照增量只有 `+4.03 pp`（`pH = 0.113`）。这说明固定等权本身已经贡献了相当一部分改善。
- **英文短答**：Compared against standard M4b, Group DRO shifts the signed gap by +12.34 points (pH = 0.0014). Against a matched optimizer with fixed equal weights across the six cells, the extra shift is +4.03 points (pH = 0.113), so equal cell weighting explains part of the gain.

### B3 · SkinGuard P2 AUC 分解（Hidden Backup）
- **英文投影文案**：
  - Action Title: `Cross-stage probability mixing explains why P2 AUC drops while accuracy rises`
  - Total positive–negative pairs (`166 × 485`): `80,510` pairs
  - Neither reviewed (`30,240`): `0` change | Both reviewed (`11,900`): `+928` correctly ordered
  - One reviewed, one exited (`38,370`): **`−1,878`** pairs (drives AUC `0.765 → 0.753`; `38/411` direct-exit misses)
- **中文短答**：追问“为什么准确率涨了 3.84 个点 AUC 反而降了 0.012”，直接展示这 80,510 个正负对的拆解：两边都不复核没变化，两边都复核净多排对 928 对，真正拖累总榜的是只有一边进入复核的 38,370 对，净少了 1,878 对。
- **英文短答**：Breaking down all 80,510 positive–negative pairs shows where the −0.012 AUC drop comes from: pairs where neither image is reviewed do not change, pairs where both are reviewed gain 928 correct orderings, and mixed pairs with one reviewed case lose 1,878 orderings.
