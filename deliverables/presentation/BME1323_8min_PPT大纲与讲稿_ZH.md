# BME1323 7 分钟英文 PPT 大纲与双语演讲稿（精简终版 · 11 页）

对应 12 月 30 日课堂汇报（**封面 1 页 + 正文 10 页，共 11 页主讲 + 3 页隐藏备用页**），配色为 `P2` 藏蓝绯红 + `C1` 居中色带封面。

- **时长控制**：中文口播全篇约 **1,500 字**，正常语速约 **6 分 40 秒～7 分钟**，精准贴合 7 分钟口播要求并留足翻页停顿余量。
- **口播规范**：单人独立项目，中文全程第一人称单数“我”，禁用“我们”；全篇尽量使用陈述句；P11 结尾做极简回顾并附 **3 个简短中文高频答辩 Q&A**（不重复正文与 B1–B3）。

---

## 一、Ghost Deck 结构检查

| 页码 | 统一标题（Action Title） | 右侧标签 | 核心内容 |
| :--- | :--- | :---: | :--- |
| P1（封面） | Auditing Skin-Tone and Age Errors at Fixed Clinical Thresholds | — | 标题页：固定阈值下查错判与公平性 |
| P2 | Background — Clinical Motivation and Prior Work | `Background` | 生存率落差、老年斑误报、DDI 掉点与年龄研究缺口 |
| P3 | Datasets and Clinical Goals | `Datasets` | 两套公开数据集、指标与关注理由 |
| P4 | Methods — Validation and Statistical Tests | `Methods` | 分析单位、5×4 嵌套 CV 与阈值锁定、统计检验 |
| P5 | Methods — Models and Feature Setup | `Methods` | 冻结主干接 L2 逻辑回归输出头 |
| P6 | DDI Results — Mainline Models | `DDI Results` | 深度模型收窄深浅差距，样本量限检出能力 |
| P7 | DDI Results — SkinGuard Workflow | `DDI Results` | 先讲 3 步流程各加了什么，再看表图 |
| P8 | PAD Results — Age Specificity Gap | `PAD Results` | 高 AUC 下高龄特异度仍明显偏低 |
| P9 | PAD Results — Diagnosis Mix and Age Shortcut | `PAD Results` | 90% 痣 vs 95% 老年斑 SEK，直接输入年龄走捷径 |
| P10 | PAD Results — Two Mitigation Methods | `PAD Results` | 特征融合稳涨 AUC；Group DRO 强压极差 |
| P11 | Summary and Limitations | `Summary` | 极简三句回顾 + Future work + 3 个高频 Q&A（备注栏） |

---

## 二、逐页英文投影文案与精简双语讲稿

### P1 · 封面（标题页）

**英文投影文案**
- Title: `Auditing Skin-Tone and Age Errors at Fixed Clinical Thresholds`
- Subtitle: `A Paired Statistical Study on DDI and PAD-UFES-20`
- Presenter: `Mengyao Dai · ShanghaiTech University · December 30, 2026`

**中文讲稿**

大家好，我是戴梦瑶。今天我汇报的课题是固定临床阈值下的皮肤病变 AI 肤色与年龄错误审计。

**英文讲稿**

Hello everyone, I'm Mengyao Dai. Today I present an audit of skin-tone and age errors in skin lesion screening AI at fixed clinical thresholds.

**提词卡**：Mengyao Dai | Skin-tone & age fairness | Fixed clinical threshold

---

### P2 · 正文第 1 页：临床背景与前人研究（`Background`）

**英文投影文案**
- Title: `Background — Clinical Motivation and Prior Work`
- Left: `Fig00_clinical_background.png` (`SEER survival cliff` + `DDI fixed-cutoff drop`)
- Right cards: `Asymmetric Clinical Stakes` · `Prior Work & Study Gap`

**中文讲稿**

先看临床背景。左图显示黑色素瘤局限期 5 年生存率超过 99%，一旦远处转移就跌到 36%，漏诊代价极大；反过来，老年常见的脂溢性角化病常模仿恶性，误报会推高不必要活检。再看右图，前人研究在 DDI 固定阈值下已经发现深肤色敏感度明显偏低，而在 ISIC、HAM10000 和 PAD 上同样存在年龄差距。现有工作多聚焦整体 AUC，所以我把肤色和年龄拆开，专门在固定阈值下区分模型偏差、病种混杂和小样本限制。

**英文讲稿**

First, clinical motivation. Early melanoma has over 99% five-year survival versus 36% once metastatic, while benign keratoses mimicking malignancy drive unnecessary biopsies. On the right, prior DDI audits reveal sharp fixed-threshold sensitivity drops in darker skin, alongside age gaps reported on ISIC, HAM10000, and PAD. My project audits fixed-threshold errors across both skin tone and age while separating algorithmic bias from diagnosis mix and sample-size limits.

**提词卡**：SEER >99%→36% | SEK biopsies | DDI 41→12%, 69→23% | Age gap under-audited

---

### P3 · 正文第 2 页：数据集与临床目标（`Datasets`）

**英文投影文案**
- Title: `Datasets and Clinical Goals`
- Left: `DDI Dataset (Skin Tone)` — `651 clinical photos · 3 skin tones` · `Goal: sensitivity ↑ (catch cancers)` · `Why: missed cancer delays care`
- Right: `PAD-UFES-20 Dataset (Age)` — `1,224 lesions · 3 age groups` · `Goal: specificity ↑ (fewer FPs)` · `Why: keratoses trigger extra biopsy`

**中文讲稿**

我选了两套公开临床数据集。左边是 DDI，共 651 张照片、三种肤色，我重点看敏感度，因为恶性漏诊会延误治疗。右边是 PAD-UFES-20，排除 12 个跨访视年龄冲突病灶后剩 1,224 个病灶、分三个年龄组，我重点看特异度，因为老年人常见的老年斑容易误报成癌症，带来不必要活检。

**英文讲稿**

I use two public clinical photo datasets. Left is DDI, with 651 photos across three skin tones; I track sensitivity (higher is better) because missed cancers delay treatment. Right is PAD-UFES-20, with 1,224 lesions after excluding 12 age-conflict cases across three age groups; I track specificity (higher is better) because keratoses in older adults trigger unnecessary biopsies.

**提词卡**：DDI (651 photos, sensitivity ↑) | PAD (1,224 lesions, specificity ↑)

---

### P4 · 正文第 3 页：验证流程与统计方法（`Methods`）

**英文投影文案**
- Title: `Methods — Validation and Statistical Tests`
- 3 boxes: `1. Unit Alignment` · `2. Locked Operating Point` · `3. Course Statistical Toolkit`

**中文讲稿**

方法上我有三步。第一是分析单位：DDI 缺乏患者编号，按图像划分；PAD 有患者编号，所以按患者划分，确保同一个人都在同一折里防止泄漏。第二是 5×4 嵌套交叉验证：外层留作测试，内层调参，并把阈值卡在刚好判对 80% 良性的位置作为横向比较的统计锚点。第三是假设检验，用来检验不同肤色或年龄组的达标率有没有显著差异，具体用的四个课内检验方法列在右框里。

**英文讲稿**

Three steps ensure valid evaluation: image-level splits on DDI and patient-grouped splits on PAD; 5×4 nested CV locking the lowest inner benign score reaching 80% specificity; and 50,000 bootstrap CIs, exact McNemar and Fisher tests, Holm adjustment, and power analysis.

**提词卡**：1. Units | 2. 5×4 CV & 80% Sp cutoff | 3. Boot, McNemar/Fisher, Holm, power

---

### P5 · 正文第 4 页：模型与特征设置（`Methods`）

**英文投影文案**
- Title: `Methods — Models and Feature Setup`
- Bottom bar: `Freezing pretrained ResNet-50 and ViT-B/16 controls capacity and avoids overfitting on ~1,000-case cohorts.`

**中文讲稿**

模型对比从传统手工特征起步，核心是看 M4a 和 M4b：它们分别冻结了 ResNet-50 和 ViT-B/16 主干，只在顶层加了一个 L2 逻辑回归输出头来防止小样本过拟合。DDI 上我另外加了 SkinGuard 工作流；PAD 上额外对比了特征融合和 Group DRO。

**英文讲稿**

Left shows five base blocks: M1 color logistic regression, M2 adding local contrast, M3a random forest, and frozen ResNet-50 (M4a) and ViT-B/16 (M4b) with an L2 logistic head to avoid overfitting (frozen backbone plus linear head). Center lists DDI plus SkinGuard; right lists PAD plus M2+M4a fusion and M4b+Group DRO.

**提词卡**：Frozen backbones + L2 LR (not fine-tuned, not zero-shot) | DDI + SkinGuard | PAD + fusion & DRO

---

### P6 · 正文第 5 页：DDI 主线结果（`DDI Results`）

**英文投影文案**
- Title: `DDI Results — Mainline Models`
- Right KPI: `M4a: 60 / 47 / 65%` · `M4b: 53 / 49 / 48%` · `28.6 pp MDE`

**中文讲稿**

这是 DDI 结果，越往右漏诊越少。传统方法在深肤色上明显偏低；换成深度模型后两边都往右移。M4a 的 AUC 到了 0.737，但三组极差还有 18 个百分点，掉下去的是中间肤色 47%。另外两端恶性只有 45 和 48 例，80% 效能下需要差 28.6 个百分点才能检出，所以现有样本量仅支持检验大差距，中等差距仍有待更大样本验证。

**英文讲稿**

On DDI, right means fewer missed cancers (blue light skin, red dark skin). Frozen deep models lift both groups and shrink the gap: M4a hits 0.737 AUC (18.0 pp range) and M4b has a smaller 5.4 pp range at 50% sensitivity. With only 45 and 48 endpoint cancers, 80% power requires a 28.6 pp gap, so moderate disparities stay undetectable and overall sensitivity remains low.

**提词卡**：Deep models close gap | M4a R=18.0, M4b R=5.4 | 28.6 pp MDE, Se ~50–55%

---

### P7 · 正文第 6 页：DDI SkinGuard 流程（`DDI Results`）

**英文投影文案**
- Title: `DDI Results — SkinGuard Workflow`
- Top 3 boxes: `VisFusion + FairCal` → `SkinGuard P0 + FairCal*` → `SkinGuard P2 + FairCal*`
- Right table: `Method | AUC ↑ | Se ↑ | I–II / III–IV / V–VI Se ↑ | Range ↓`

**中文讲稿**

接着是我设计的 SkinGuard 扩展流程，在单层五折上搭配无标签校准 FairCal，把各估计肤色组良性分数的第 80 百分位对齐到同一条线上。

第一步 VisFusion+FC，把两个深度主干按估计肤色加权融合再做校准。第二步 P0，加上了相似病例检索和带皮肤科知识卡的多模态模型。第三步 P2，对落在中间灰区的 240 例做两轮复核：先用 BiomedCLIP，再用裁剪图去对照 PAD 参考库。

看下图，越靠左上越好。P2 表现最好，准确率到 80.3%，极差压到 10.1 个百分点；但因为复核样本和未复核样本混排，合并 AUC 略微降了一点，细节我放在备用页 B3 里。

**英文讲稿**

Here I use a single five-fold split with FairCal (FC), a label-free method aligning benign scores across estimated skin tones.

First, the three top boxes: VisFusion + FC blends frozen ResNet-50 and ViT without APIs; SkinGuard P0 adds retrieval and a knowledge-card VLM, flagging 240 gray-zone cases; SkinGuard P2 reviews those 240 cases via BiomedCLIP and cropped PAD references, auto-exiting 633 cases and handing 18 to clinicians.

Below, top-left is better: P2 + FC lifts all three skin tones, reaches 80.3% accuracy, and narrows the range from 14.2 to 10.1 pp, with a slight pooled AUC drop from mixing re-scored gray-zone and direct-exit probability scales (details in backup B3), and retrospective cross-fold weights needing external testing.

**提词卡**：1st: 3 boxes (P2 = BiomedCLIP + PAD ref) → 2nd: table & plot (P2* top-left, slight AUC dip)

---

### P8 · 正文第 7 页：PAD 年龄特异度差距（`PAD Results`）

**英文投影文案**
- Title: `PAD Results — Age Specificity Gap`
- Right KPI: `AUC 0.919 / 0.954` · `−15.0 / −13.4 pp` · `Two Fixes → P9`

**中文讲稿**

再看 PAD 年龄线，越往右误报越少。虽然两个深度模型 AUC 都到了零点九几，但 65 岁以上高龄组的特异度还是只有 72.2%，比年轻组低十几个百分点，差距显著。

**英文讲稿**

On PAD, right means fewer false alarms. Top three rows are base models; bottom two are final fixes. Even with AUC up to 0.954, older adults stay at 72.2% specificity—13 to 15 points below younger adults (pH < 0.05).

**提词卡**：High AUC (0.954), yet −13 to −15 pp gap (pH < 0.05)

---

### P9 · 正文第 8 页：PAD 病种构成与年龄捷径（`PAD Results`）

**英文投影文案**
- Title: `PAD Results — Diagnosis Mix and Age Shortcut`
- Right KPI: `10 → 61 → 95% SEK` · `50–64: NEV vs SEK` (`No sig. diff in M4a & M4b, p > 0.35`) · `AUC = 0.706` · `−25.2 pp Gap`

**中文讲稿**

随着年龄升高，老年斑 SEK 占比一路上涨，特异度同步下降。但我在病种最均衡的 50 到 64 岁组内比了色素痣和老年斑，两者差异在统计上接近，说明除病种外，高龄外观和活检率差异也在共同起作用。直接把年龄输给模型会让模型借高龄高患病率走捷径，把差距拉大到约负 25 个百分点。

**英文讲稿**

Across the three age bands, SEK share rises steadily as specificity drops. Yet inside the balanced 50–64 group, comparing nevi and SEK shows no significant difference under either deep model (p > 0.35), showing other age-related factors also contribute. Adding age directly creates a shortcut because malignancy prevalence is high in older patients, widening the gap to about −25 pp.

**提词卡**：10→61→95% SEK | 50–64 NEV vs SEK non-sig. | +Age → −25.2 pp shortcut

---

### P10 · 正文第 9 页：PAD 两种改进方法（`PAD Results`）

**英文投影文案**
- Title: `PAD Results — Two Mitigation Methods`
- Left: `M2 + M4a · Recommended (AUC ↑)`
- Right: `M4b + Group DRO · Recommended (Fairness ↑)`

**中文讲稿**

最后看 10 次患者重分折下的两种改进，我把左右两张图的纵轴都统一成了相对原模型的净收益：左边是 AUC 提升，右边是极差缩减量，高于 0 就是更好。M2+M4a 仅用图像特征，10 次里全部稳涨 AUC；M4b+Group DRO 在 10 次里全部压缩极差，主分折压到了 3.0 个百分点，代价是 AUC 略微下降。

**英文讲稿**

Across 10 patient splits, dots above zero beat each method's own base. M2+M4a fusion (no age input) raises older specificity to 76.5% and improves AUC in all 10 splits. M4b+Group DRO raises older specificity to 81.7% (younger 82.8%) and narrows the range in all 10 splits with a slight AUC dip.

**提词卡**：M2+M4a (AUC ↑, 76.5%) vs Group DRO (Fairness ↑, 81.7%, slight AUC dip)

---

### P11 · 正文第 10 页：总结、局限与答辩 3 问（`Summary`）

**英文投影文案**
- Title: `Summary and Limitations`
- 3 cards (`DDI · Skin Tone`, `SkinGuard Extension*`, `PAD-UFES-20 · Age`) + `*` note + `Questions & Discussion`

**中文讲稿**

最后简单回顾：DDI 上深度模型大幅减少漏诊，但受小样本限制；SkinGuard P2 准确率到 80.3%，属回顾性扩展；PAD 年龄差距由病种变化、高龄外观和活检差异共同驱动，M2+M4a 和 Group DRO 各有侧重。未来工作需要在含患者 ID 和 ACK 病灶的多中心队列里做前瞻验证。谢谢大家，欢迎提问。

【答辩高频 3 问（简短中文）】
1. **为什么不直接端到端微调深度网络？** 两套数据都只有几百到一千多例，微调千万参数极易过拟合且难复现。冻结主干只训 L2 逻辑回归，既控容量又能公平对比不同特征。
2. **为什么主线锁 80% 特异度？** DDI 恶性少且基线判别力弱，硬卡 90% 敏感度会让特异度崩到接近 0%，失去模型区分度；换其他阈值方向一致（见备用页 B1）。
3. **PAD 活检率不均怎么影响结论？** 高龄良性仅 10.4% 做了病理活检（年轻组 18.3%），肉眼可能漏标少量早期恶性，会人为压低表观特异度，所以不能直接归为算法歧视。

**英文讲稿**

In brief: DDI deep features narrow the skin-tone gap but stay limited by small sample size; SkinGuard P2 reaches 80.3% accuracy pending external testing; and PAD's age gap reflects diagnosis shift, age-related appearance and biopsy differences, plus age shortcuts, with M2+M4a and Group DRO offering two practical tradeoffs. Thank you—happy to take questions.

**提词卡**：Brief recap → Q&A (notes have 3 quick ZH backup answers)

---

## 三、3 页隐藏答疑备用页（`B1`–`B3`）

### B1 · 6 种阈值规则稳健性（Hidden Backup）
- **中文短答**：主规则锁定内层特异度 80%，换成另外五种规则后，高龄组良性特异度偏低的方向依然一致。
- **英文短答**：Switching from the locked 80% specificity cutoff to five other threshold rules yields the same directional lower specificity in older adults.

### B2 · Group DRO 固定等权对照与校准（Hidden Backup）
- **中文短答**：相对标准 M4b 移了 `+12.34 pp`，相对固定六组等权对照增量是 `+4.03 pp`（`pH = 0.113`），说明固定等权本身贡献了一部分改善。
- **英文短答**：Versus standard M4b, Group DRO shifts the gap by +12.34 pp (pH = 0.0014). Versus matched fixed 1/6 equal weighting, the extra shift is +4.03 pp (pH = 0.113).

### B3 · SkinGuard P2 AUC 分解（Hidden Backup）
- **中文短答**：80,510 个正负对中，两边都不复核不变，两边都复核净多排对 928 对，只有一边复核的 38,370 对净少 1,878 对，导致合并 AUC 略降。
- **英文短答**：Across 80,510 pairs, neither-reviewed pairs are unchanged, both-reviewed gain 928 orderings, and mixed pairs lose 1,878 orderings, driving the −0.012 AUC drop.
