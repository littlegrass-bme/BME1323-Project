# BME1323 8 分钟英文 PPT 大纲与双语演讲稿（精简终版 · 10 页）

对应 12 月 30 日课堂汇报（**封面 1 页 + 正文 9 页，共 10 页主讲 + 3 页隐藏备用页**），配色为 `P2` 藏蓝绯红 + `C1` 居中色带封面。

- **时长控制**：中文口播全篇约 **1,150 字**，正常语速约 **6 分钟～6 分 30 秒**，留足翻页和停顿余量。
- **口播规范**：单人独立项目，中文全程第一人称单数“我”，禁用“我们”；不逐个念次要小数点；P10 结尾只做极简回顾，并附 **3 个简短中文高频答辩 Q&A**（不重复正文与 B1–B3）。

---

## 一、Ghost Deck 结构检查

| 页码 | 统一标题（Action Title） | 右侧标签 | 核心内容 |
| :--- | :--- | :---: | :--- |
| P1（封面） | Auditing Skin-Tone and Age Errors at Fixed Clinical Thresholds | — | 标题页：固定阈值下查错判与公平性 |
| P2 | Datasets and Clinical Goals | `Datasets` | 两套公开数据集、指标与关注理由 |
| P3 | Methods — Validation and Statistical Tests | `Methods` | 分析单位、5×4 嵌套 CV 与阈值锁定、统计检验 |
| P4 | Methods — Models and Feature Setup | `Methods` | 冻结主干接 L2 逻辑回归（非微调、非零样本） |
| P5 | DDI Results — Mainline Models | `DDI Results` | 深度模型收窄深浅差距，但样本小且总敏感度偏低 |
| P6 | DDI Results — SkinGuard Workflow | `DDI Results` | 先讲 3 步迭代（含 BiomedCLIP + PAD 外部复核），再看表图 |
| P7 | PAD Results — Age Specificity Gap | `PAD Results` | 高 AUC 下高龄特异度仍明显偏低 |
| P8 | PAD Results — Diagnosis Mix and Age Shortcut | `PAD Results` | 90% 痣 vs 95% 老年斑 SEK，直接输入年龄走捷径 |
| P9 | PAD Results — Two Mitigation Methods | `PAD Results` | 特征融合稳涨 AUC；Group DRO 强压极差 |
| P10 | Summary and Limitations | `Summary` | 极简三句回顾 + 3 个中文高频 Q&A（备注栏） |

---

## 二、逐页英文投影文案与精简双语讲稿

### P1 · 封面（标题页）

**英文投影文案**
- Title: `Auditing Skin-Tone and Age Errors at Fixed Clinical Thresholds`
- Subtitle: `A Paired Statistical Study on DDI and PAD-UFES-20`
- Presenter: `Mengyao Dai · ShanghaiTech University · December 30, 2026`

**中文讲稿**

大家好，我是戴梦瑶。我做的课题是皮肤癌筛查 AI 在肤色和年龄上的公平性分析。平时评价模型一般看准确率或者 AUC，但是实际应用的时候必须要划一条固定的阈值来决定良性和恶性。所以我想看看，阈值固定下来以后，不同肤色和年龄人群的错判情况怎么样，又该怎么去评价公平性。

**英文讲稿**

Hello everyone, I'm Mengyao Dai. My project audits skin-tone and age fairness in skin cancer screening AI. Beyond accuracy or AUC, doctors need one fixed threshold to classify benign versus malignant, so I test how errors behave across skin tones and age groups at that threshold.

**提词卡**：Mengyao Dai | Fixed threshold vs AUC | Skin tone & age fairness

---

### P2 · 正文第 1 页：数据集与临床目标（`Datasets`）

**英文投影文案**
- Title: `Datasets and Clinical Goals`
- Left: `DDI Dataset (Skin Tone)` — `651 clinical photos · 3 skin tones` · `Goal: sensitivity ↑ (catch cancers)` · `Why: missed cancer delays care`
- Right: `PAD-UFES-20 Dataset (Age)` — `1,224 lesions · 3 age groups` · `Goal: specificity ↑ (fewer FPs)` · `Why: keratoses trigger extra biopsy`

**中文讲稿**

这次我选择了两套公开临床照片数据集。左边是 DDI 肤色数据集，一共有 651 张照片，分为浅、中、深这三种肤色。这里我主要看敏感度，也就是真正的恶性病变能查出多少，越高越好，不然漏诊会耽误治疗。右边是 PAD 年龄数据集，排除 12 个跨访视年龄冲突病灶后一共是 1,224 个病灶，我按 50 岁和 65 岁分成三个年龄组。这里我主要看特异度，也就是真正的良性能识别出多少，同样越高越好，因为老年人常见的老年斑形状不太规则，容易被误报成癌症，让病人白白去做侵入性活检。

**英文讲稿**

I use two public clinical photo datasets. Left is DDI, with 651 photos across three skin tones; I track sensitivity (higher is better) because missed cancers delay treatment. Right is PAD-UFES-20, with 1,224 lesions after excluding 12 age-conflict cases across three age groups; I track specificity (higher is better) because keratoses in older adults trigger unnecessary biopsies.

**提词卡**：DDI (651 photos, sensitivity ↑) | PAD (1,224 lesions, specificity ↑)

---

### P3 · 正文第 2 页：验证流程与统计方法（`Methods`）

**英文投影文案**
- Title: `Methods — Validation and Statistical Tests`
- 3 boxes: `1. Unit Alignment` · `2. Locked Operating Point` · `3. Course Statistical Toolkit`

**中文讲稿**

这里是我的数据分析方法。第一就是分析单位：由于 DDI 没有患者编号，所以我是按图像分析的；而 PAD 有患者编号，所以按患者来划分，内层和外层都确保同一个患者的照片在同一折里，防止数据泄露。第二，我用的是 5×4 嵌套交叉验证，外层的 5 折留着做测试，内层的 4 折调参，在内层验证集上，把阈值卡在刚好能把 80% 良性判对的位置，然后锁死阈值再测外层测试折。第三是统计检验：我用 5 万次 Bootstrap 算 95% 置信区间，配对比较用 McNemar 检验，组间比较用 Fisher 精确检验，多模型比较再做 Holm 校正。

**英文讲稿**

Three steps ensure valid evaluation: image-level splits on DDI and patient-grouped splits on PAD; 5×4 nested CV locking the lowest inner benign score reaching 80% specificity; and 50,000 bootstrap CIs, exact McNemar and Fisher tests, Holm adjustment, and power analysis.

**提词卡**：1. Units | 2. 5×4 CV & 80% Sp cutoff | 3. Boot, McNemar/Fisher, Holm, power

---

### P4 · 正文第 3 页：模型与特征设置（`Methods`）

**英文投影文案**
- Title: `Methods — Models and Feature Setup`
- Bottom bar: `Freezing pretrained ResNet-50 and ViT-B/16 controls capacity and avoids overfitting on ~1,000-case cohorts.`

**中文讲稿**

左边是我用到的五个基础模块。M1 是普通的 24 维全局颜色逻辑回归，M2 在它的基础上增加了 12 种局部对比度特征，M3a 把这 36 个特征喂给随机森林，M4a 和 M4b 分别用冻结主干的 ResNet-50 和 ViT-B/16 提取特征，再在顶层训练 L2 逻辑回归头。中间是 DDI 上的 4 个主线配置，再加上我自己设计的 SkinGuard 工作流。最右边是在 PAD 上分析年龄，额外加了把手工特征和深度特征拼接的方法，以及给最差亚组增加权重的 Group DRO。

**英文讲稿**

Left shows five base blocks: M1 color logistic regression, M2 adding local contrast, M3a random forest, and frozen ResNet-50 (M4a) and ViT-B/16 (M4b) with an L2 logistic head to avoid overfitting (neither fine-tuned nor zero-shot). Center lists DDI plus SkinGuard; right lists PAD plus M2+M4a fusion and M4b+Group DRO.

**提词卡**：Frozen backbones + L2 LR (not fine-tuned, not zero-shot) | DDI + SkinGuard | PAD + fusion & DRO

---

### P5 · 正文第 4 页：DDI 主线结果（`DDI Results`）

**英文投影文案**
- Title: `DDI Results — Mainline Models`
- Right KPI: `M4a: 60 / 47 / 65%` · `M4b: 53 / 49 / 48%` · `28.6 pp MDE`

**中文讲稿**

这是 DDI 的结果，横轴敏感度越往右越好，蓝色是浅肤色，红色是深肤色。上面这两个传统方法，深肤色敏感度都是偏低的；换成了深度模型以后，深浅这两组都往右边移，并且比较接近。M4a 的 AUC 到了 0.737，但三组肤色的极差还有 18 个百分点，掉下去的是中间肤色 47%；M4b 的极差更小，不过整体敏感度偏低。而且两端的恶性病例只有 45 和 48 例，按 80% 的检验效能算，差距要达到 28.6 个百分点才能稳定检出，所以这个样本量还不足以判断差异是不是真的消失了，整体敏感度也偏低。

**英文讲稿**

On DDI, right means fewer missed cancers (blue light skin, red dark skin). Frozen deep models lift both groups and shrink the gap: M4a hits 0.737 AUC (18.0 pp range) and M4b has a smaller 5.4 pp range at 50% sensitivity. With only 45 and 48 endpoint cancers, 80% power requires a 28.6 pp gap, so moderate disparities stay undetectable and overall sensitivity remains low.

**提词卡**：Deep models close gap | M4a R=18.0, M4b R=5.4 | 28.6 pp MDE, Se ~50–55%

---

### P6 · 正文第 5 页：DDI SkinGuard 流程（`DDI Results`）

**英文投影文案**
- Title: `DDI Results — SkinGuard Workflow`
- Top 3 boxes: `VisFusion + FairCal` → `SkinGuard P0 + FairCal*` → `SkinGuard P2 + FairCal*`
- Right table: `Method | AUC ↑ | Se ↑ | I–II / III–IV / V–VI Se ↑ | Range ↓`

**中文讲稿**

然后是我设计的 SkinGuard 工作流，用单层五折加上开源校准方法 FairCal，推理时不看真实肤色标签，先从图像里估计肤色分组，再把各组良性分数的第 80 百分位对齐到同一条线上。

第一步 VisFusion 加 FairCal，把刚才两个深度模型按估计肤色加权融合再校准。第二步 SkinGuard P0，在前面基础上加入了相似病例检索和带皮肤科知识卡的多模态模型。第三步 SkinGuard P2，相比 P0 对落在中间阈值附近的 240 个病例做两轮复核：先用 BiomedCLIP 复审，再用裁剪图对照外部 PAD 数据库做相似病例比对，最后 651 例里有 633 例自动结案、18 例转交人工核对。

下面图表越偏向左上角代表敏感度越高、极差越小。SkinGuard P2 加 FairCal 表现最好，三组敏感度都最高，总准确率到了 80.3%，极差也压回到 10.1 个百分点，不过合并 AUC 略微下降了一点，因为灰区复核改变了局部概率尺度，和没复核的样本混排拉低了整体排序，细节我放在备用页 B3 里。

**英文讲稿**

Here I use a single five-fold split with FairCal (FC), a label-free method aligning benign scores across estimated skin tones.

First, the three top boxes: VisFusion + FC blends frozen ResNet-50 and ViT without APIs; SkinGuard P0 adds retrieval and a knowledge-card VLM, flagging 240 gray-zone cases; SkinGuard P2 reviews those 240 cases via BiomedCLIP and cropped PAD references, auto-exiting 633 cases and handing 18 to clinicians.

Below, top-left is better: P2 + FC lifts all three skin tones, reaches 80.3% accuracy, and narrows the range from 14.2 to 10.1 pp, with a slight pooled AUC drop from mixing re-scored gray-zone and direct-exit probability scales (details in backup B3), and retrospective cross-fold weights needing external testing.

**提词卡**：1st: 3 boxes (P2 = BiomedCLIP + PAD ref) → 2nd: table & plot (P2* top-left, slight AUC dip)

---

### P7 · 正文第 6 页：PAD 年龄特异度差距（`PAD Results`）

**英文投影文案**
- Title: `PAD Results — Age Specificity Gap`
- Right KPI: `AUC 0.919 / 0.954` · `−15.0 / −13.4 pp` · `Two Fixes → P9`

**中文讲稿**

下面是对 PAD 年龄的分析，横轴特异度越往右越好，代表把良性认成恶性的越少。前三行是基础模型，最下面两行是我后来选用的改进方法。虽然两个深度模型的 AUC 都很高，到了零点九几，但 65 岁以上高龄组的特异度还是只有 72.2%，比 50 岁以下低了十几个百分点，差距比较显著。

**英文讲稿**

On PAD, right means fewer false alarms. Top three rows are base models; bottom two are final fixes. Even with AUC up to 0.954, older adults stay at 72.2% specificity—13 to 15 points below younger adults (pH < 0.05).

**提词卡**：High AUC (0.954), yet −13 to −15 pp gap (pH < 0.05)

---

### P8 · 正文第 7 页：PAD 病种构成与年龄捷径（`PAD Results`）

**英文投影文案**
- Title: `PAD Results — Diagnosis Mix and Age Shortcut`
- Right KPI: `10 → 61 → 95% SEK` · `50–64: NEV vs SEK` (`No sig. diff in M4a & M4b, p > 0.35`) · `AUC = 0.706` · `−25.2 pp Gap`

**中文讲稿**

看良性病种图，从年轻到高龄，老年斑（学名 SEK，脂溢性角化病）的占比一路升高，深度模型的特异度也跟着同步下降。不过，我在病种最均衡的 50 到 64 岁组内部直接比较了色素痣和老年斑，两个深度模型下都没有显著差异，说明除了病种本身，还混有和年龄相关的皮肤外观或活检差异。另外我试过把年龄直接输给模型，但因为高龄组恶性占比很高，模型反而借着年龄走捷径，把特异度差距拉大到了负 25 个百分点左右。

**英文讲稿**

Across the three age bands, SEK share rises steadily as specificity drops. Yet inside the balanced 50–64 group, comparing nevi and SEK shows no significant difference under either deep model (p > 0.35), showing other age-related factors also contribute. Adding age directly creates a shortcut because malignancy prevalence is high in older patients, widening the gap to about −25 pp.

**提词卡**：10→61→95% SEK | 50–64 NEV vs SEK non-sig. | +Age → −25.2 pp shortcut

---

### P9 · 正文第 8 页：PAD 两种改进方法（`PAD Results`）

**英文投影文案**
- Title: `PAD Results — Two Mitigation Methods`
- Left: `M2 + M4a · Recommended (AUC ↑)`
- Right: `M4b + Group DRO · Recommended (Fairness ↑)`

**中文讲稿**

这里对比了我在 PAD 上最终选用的两种改进方法。在 10 次患者重分折下，我把左右两张图的纵轴都统一成了相对原模型的净收益：左边是 AUC 提升，右边是极差缩减量，所以只要点落在 0 线以上，就说明比原模型更好。左下角是在 M4a 的深度特征上拼接手工特征，不需要年龄标签，高龄特异度从 72.2% 升到 76.5%，年轻组几乎不变，AUC 持续提高。右下角是在 M4b 上加了 Group DRO 动态加权，高龄特异度提高到 81.7%，年轻组稍微下降到 82.8%，极差在 10 次里全部降低，代价是 AUC 略微下降。

**英文讲稿**

Across 10 patient splits, dots above zero beat each method's own base. M2+M4a fusion (no age input) raises older specificity to 76.5% and improves AUC in all 10 splits. M4b+Group DRO raises older specificity to 81.7% (younger 82.8%) and narrows the range in all 10 splits with a slight AUC dip.

**提词卡**：M2+M4a (AUC ↑, 76.5%) vs Group DRO (Fairness ↑, 81.7%, slight AUC dip)

---

### P10 · 正文第 9 页：总结、局限与答辩 3 问（`Summary`）

**英文投影文案**
- Title: `Summary and Limitations`
- 3 cards (`DDI · Skin Tone`, `SkinGuard Extension*`, `PAD-UFES-20 · Age`) + `*` note + `Questions & Discussion`

**中文讲稿**

最后简单回顾一下：在 DDI 上，深度模型缩小了深浅肤色的差距；我设计的 SkinGuard 工作流把准确率提高到了 80.3%；在 PAD 上，年龄差距由病种分布变化、高龄外观和活检差异共同驱动，直接输入年龄反而会走捷径放大差距，而我推荐的两种改进方法在整体性能和公平性上各有侧重。谢谢大家，欢迎提问。

【答辩高频 3 问（简短中文）】
1. **为什么不直接端到端微调深度网络？** 两套数据都只有几百到一千多例，微调千万参数极易过拟合且难复现。冻结主干只训 L2 逻辑回归，既控容量又能公平对比不同特征。
2. **为什么主线锁 80% 特异度而不是 90% 敏感度？** DDI 恶性少且基线判别力弱，硬卡 90% 敏感度会让特异度崩到接近 0%，失去模型区分度；换其他阈值方向一致（见备用页 B1）。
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
