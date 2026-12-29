# BME1323 7 分钟英文 PPT 大纲与双语演讲稿（精简终版 · 11 页）

对应 12 月 30 日课堂汇报（**封面 1 页 + 正文 10 页，共 11 页主讲 + 3 页隐藏备用页**），配色为 `P2` 藏蓝绯红 + `C1` 居中色带封面。

- **时长控制**：中文口播全篇约 **1,500 字**，正常语速约 **6 分 40 秒～7 分钟**，精准贴合 7 分钟口播要求并留足翻页停顿余量。
- **口播规范**：单人独立项目，中文全程第一人称单数“我”，禁用“我们”；全篇尽量使用陈述句；P11 结尾做极简回顾并附 **3 个简短中文高频答辩 Q&A**（不重复正文与 B1–B3）。

---

## 一、Ghost Deck 结构检查

| 页码 | 统一标题（Action Title） | 右侧标签 | 核心内容 |
| :--- | :--- | :---: | :--- |
| P1（封面） | Evaluating and Improving Skin Tone and Age Fairness at Fixed Clinical Thresholds | — | 标题页：固定阈值下评估与改进公平性 |
| P2 | Background — Clinical Motivation and Prior Work | `Background` | 生存率落差、老年斑误报、DDI 掉点与年龄研究缺口 |
| P3 | Datasets and Clinical Goals | `Datasets` | 两套公开数据集、指标与关注理由 |
| P4 | Methods — Validation and Statistical Tests | `Methods` | 分析单位、5×4 嵌套 CV 与阈值锁定、统计检验 |
| P5 | Methods — Models and Feature Setup | `Methods` | 冻结主干接 L2 逻辑回归输出头 |
| P6 | Skin-Tone Fairness — Mainline Models | `Skin Tone` | 深度模型收窄深浅差距，样本量限检出能力 |
| P7 | Skin-Tone Fairness — SkinGuard Workflow | `Skin Tone` | 先讲 3 步流程各加了什么，再看表图（含 Acc） |
| P8 | Age Fairness — Specificity Gap | `Age` | 高 AUC 下高龄特异度仍明显偏低 |
| P9 | Age Fairness — Diagnosis Mix and Age Shortcut | `Age` | 90% 痣 vs 95% 老年斑 SEK，直接输入年龄走捷径 |
| P10 | Age Fairness — Two Mitigation Methods | `Age` | 特征融合稳涨 AUC；Group DRO 强压极差 |
| P11 | Summary and Limitations | `Summary` | 肤色 + 年龄 + 局限与后续（无数字堆砌）+ 3 个高频 Q&A |

---

## 二、逐页英文投影文案与精简双语讲稿

### P1 · 封面（标题页）

**英文投影文案**
- Title: `Evaluating and Improving Skin Tone and Age Fairness at Fixed Clinical Thresholds`
- Subtitle: `A Paired Statistical Study on DDI and PAD-UFES-20`
- Presenter: `Mengyao Dai · ShanghaiTech University · December 30, 2026`

**中文讲稿**

大家好，我是戴梦瑶。我做的课题是皮肤癌筛查 AI 在肤色和年龄上的公平性分析与改善。

**英文讲稿**

Hello everyone, I'm Mengyao Dai. My project analyzes skin-tone and age fairness in skin cancer screening AI at fixed clinical thresholds.

**提词卡**：Mengyao Dai | Skin-tone & age fairness | Fixed clinical threshold

---

### P2 · 正文第 1 页：临床背景与前人研究（`Background`）

**英文投影文案**
- Title: `Background — Clinical Motivation and Prior Work`
- Left: `Fig00_clinical_background.png` (`SEER survival cliff` + `DDI fixed-cutoff drop`)
- Right cards: `Asymmetric Clinical Stakes` · `Prior Work & Study Gap`

**中文讲稿**

左图显示，黑色素瘤虽然只占全部皮肤癌的约 1%，却造成了超过 80% 的皮肤癌死亡，所以漏诊代价非常高；反过来，全球活检肿瘤里黑色素瘤检出率只有约 4%，老年人常见的老年斑很容易被误报，引发不必要活检。再看右图，2022 年的商业模型在固定阈值下，深肤色的敏感度明显低于浅肤色；多项公开皮肤病变研究也报告了跨年龄的性能差距。现有工作大多盯着整体 AUC，所以我把肤色和年龄分开来分析，在固定阈值下研究造成模型偏差的原因。

**英文讲稿**

First, background. On the left, melanoma accounts for ~1% of skin cancers yet causes >80% of skin cancer deaths, making missed cancers costly; meanwhile, only ~4% of biopsied lesions are melanoma, and benign keratoses in older adults trigger unnecessary biopsies. On the right, prior DDI studies report sharp sensitivity drops in dark skin at fixed cutoffs, alongside age gaps on ISIC, HAM10000, and PAD. My project separates algorithmic bias from diagnosis mix and small-sample limits at fixed thresholds.

**提词卡**：SEER >99%→36% | SEK biopsies | DDI 41→12%, 69→23% | Age gap under-audited

---

### P3 · 正文第 2 页：数据集与临床目标（`Datasets`）

**英文投影文案**
- Title: `Datasets and Clinical Goals`
- Left: `DDI Dataset (Skin Tone)` — `651 clinical photos · 3 skin tones` · `Goal: sensitivity ↑ (catch cancers)` · `Why: missed cancer delays care`
- Right: `PAD-UFES-20 Dataset (Age)` — `1,224 lesions · 3 age groups` · `Goal: specificity ↑ (fewer FPs)` · `Why: keratoses trigger extra biopsy`

**中文讲稿**

我选了两套公开临床数据集。左边是 DDI，共 651 张照片、分三种肤色，因为缺乏患者编号，我按图像划分，重点看恶性敏感度。右边是 PAD 数据集，含有 1,224 个病灶、分三个年龄组，这里有患者编号，我把同一患者捆在同一折里防止泄漏，重点看良性特异度。

**英文讲稿**

I use two public clinical photo datasets. Left is DDI, with 651 photos across three skin tones; I track sensitivity (higher is better) because missed cancers delay treatment. Right is PAD-UFES-20, with 1,224 lesions after excluding 12 age-conflict cases across three age groups; I track specificity (higher is better) because keratoses in older adults trigger unnecessary biopsies.

**提词卡**：DDI (651 photos, sensitivity ↑) | PAD (1,224 lesions, specificity ↑)

---

### P4 · 正文第 3 页：验证流程与统计方法（`Methods`）

**英文投影文案**
- Title: `Methods — Validation and Statistical Tests`
- 3 boxes: `1. Unit Alignment` · `2. Locked Operating Point` · `3. Course Statistical Toolkit`

**中文讲稿**

验证流程上，我用 5×4 嵌套交叉验证：外层 5 折留作测试，内层 4 折调参。两套数据的良恶性比例刚好相反，直接用默认 0.5 分数线很难横向对比；而且 DDI 传统基线偏弱，硬卡 90% 敏感度会让特异度掉到接近零。所以我统一在内层验证集上选取特异度 80% 的位置作为阈值，锁死后测外层折，把所有模型放在同一把尺子上比较。右下角是统计检验方法，用来判断不同肤色或年龄组的达标率是否存在显著差异，对于两两比较的显著性分析用了 Holm 校正。

**英文讲稿**

Three steps ensure valid evaluation: image-level splits on DDI and patient-grouped splits on PAD; 5×4 nested CV locking the lowest inner benign score reaching 80% specificity; and 50,000 bootstrap CIs, exact McNemar and Fisher tests, Holm adjustment, and power analysis.

**提词卡**：1. Units | 2. 5×4 CV & 80% Sp cutoff | 3. Boot, McNemar/Fisher, Holm, power

---

### P5 · 正文第 4 页：模型与特征设置（`Methods`）

**英文投影文案**
- Title: `Methods — Models and Feature Setup`
- Bottom bar: `Freezing pretrained ResNet-50 and ViT-B/16 controls capacity and avoids overfitting on ~1,000-case cohorts.`

**中文讲稿**

模型对比从传统手工特征起步，使用了逻辑回归和随机森林。深度模型 M4a 和 M4b 冻结了 ResNet-50 和 ViT 主干，在顶层加了一个 L2 逻辑回归输出头。为了提高肤色公平性，我另外设计了含有多模态辅助决策的 SkinGuard 工作流；在年龄公平性分析中，我给两种深度模型分别增加了手工特征融合和 Group DRO 进行对比。

**英文讲稿**

Left shows five base blocks: M1 color logistic regression, M2 adding local contrast, M3a random forest, and frozen ResNet-50 (M4a) and ViT-B/16 (M4b) with an L2 logistic head to avoid overfitting (frozen backbone plus linear head). Center lists DDI plus SkinGuard; right lists PAD plus M2+M4a fusion and M4b+Group DRO.

**提词卡**：Frozen backbones + L2 LR (not fine-tuned, not zero-shot) | DDI + SkinGuard | PAD + fusion & DRO

---

### P6 · 正文第 5 页：肤色公平性主线结果（`Skin Tone`）

**英文投影文案**
- Title: `Skin-Tone Fairness — Mainline Models`
- Right KPI: `M4a: 60 / 47 / 65%` · `M4b: 53 / 49 / 48%` · `28.6 pp MDE`

**中文讲稿**

这是肤色公平性分析的结果，越往右漏诊越少。传统方法在深肤色上的敏感度明显偏低，换成深度模型以后，深浅肤色的敏感度都提高了。其中 M4a 的 AUC 到了 0.737，但三组肤色的极差还有 18 个百分点，中间肤色表现最差。另外最深和最浅的肤色恶性只有 45 和 48 例，需要差到 28.6 个百分点以上，才能有 80% 的把握测出显著差异，所以这一部分的差距还需要在更大的样本中验证。

**英文讲稿**

On DDI, right means fewer missed cancers (blue light skin, red dark skin). Frozen deep models lift both groups and shrink the gap: M4a hits 0.737 AUC (18.0 pp range) and M4b has a smaller 5.4 pp range at 50% sensitivity. With only 45 and 48 endpoint cancers, 80% power requires a 28.6 pp gap, so moderate disparities stay undetectable and overall sensitivity remains low.

**提词卡**：Deep models close gap | M4a R=18.0, M4b R=5.4 | 28.6 pp MDE, Se ~50–55%

---

### P7 · 正文第 6 页：肤色公平性 SkinGuard 流程（`Skin Tone`）

**英文投影文案**
- Title: `Skin-Tone Fairness — SkinGuard Workflow`
- Top 3 boxes: `VisFusion` → `SkinGuard P0*` → `SkinGuard P2*`
- Right table: `Method | AUC ↑ | Acc ↑ | Se ↑ | 3-Group Se ↑ | Range ↓`

**中文讲稿**

接着是我设计的 SkinGuard 扩展流程，在单层五折上搭配无标签校准方法 FairCal 做了消融，也就是右边表格里的 FC。

第一步 VisFusion，把两个深度主干按估计肤色加权融合。第二步 P0，加上了相似病例检索和带皮肤科知识卡的多模态模型。第三步 P2，对落在阈值附近的案例做两轮复核：先用 BiomedCLIP，再用预处理过的图片去对照 PAD 参考库。

看下图，越靠左上代表敏感度越高、公平性越好。最后 P2 加 FairCal 的表现最好，准确率达到 80.3%，极差也比较低；因为复核样本和未复核样本混合做了排序，所以合并 AUC 有所下降。

**英文讲稿**

Here I use a single five-fold split with FairCal (FC), a label-free method aligning benign scores across estimated skin tones.

First, the three top boxes: VisFusion + FC blends frozen ResNet-50 and ViT without APIs; SkinGuard P0 adds retrieval and a knowledge-card VLM, flagging 240 gray-zone cases; SkinGuard P2 reviews those 240 cases via BiomedCLIP and cropped PAD references, auto-exiting 633 cases and handing 18 to clinicians.

Below, top-left is better: P2 + FC lifts all three skin tones, reaches 80.3% accuracy, and narrows the range from 14.2 to 10.1 pp, with a slight pooled AUC drop from mixing re-scored gray-zone and direct-exit probability scales (details in backup B3), and retrospective cross-fold weights needing external testing.

**提词卡**：1st: 3 boxes (P2 = BiomedCLIP + PAD ref) → 2nd: table & plot (P2* top-left, slight AUC dip)

---

### P8 · 正文第 7 页：年龄公平性特异度差距（`Age`）

**英文投影文案**
- Title: `Age Fairness — Specificity Gap`
- Right KPI: `AUC 0.919 / 0.954` · `−15.0 / −13.4 pp` · `Two Fixes → P10`

**中文讲稿**

再看年龄公平性分析，左边这张图越靠右代表特异度越高、误报越少。虽然两个深度模型的 AUC 都到了 0.9 以上，但 65 岁以上高龄组的特异度还是只有 72.2%，比年轻组低了十几个百分点，差异比较显著。

**英文讲稿**

On PAD, right means fewer false alarms. Top three rows are base models; bottom two are final fixes. Even with AUC up to 0.954, older adults stay at 72.2% specificity—13 to 15 points below younger adults (pH < 0.05).

**提词卡**：High AUC (0.954), yet −13 to −15 pp gap (pH < 0.05)

---

### P9 · 正文第 8 页：年龄公平性病种构成与年龄捷径（`Age`）

**英文投影文案**
- Title: `Age Fairness — Diagnosis Mix and Age Shortcut`
- Right KPI: `10 → 61 → 95% SEK` · `50–64: NEV vs SEK` (`No sig. diff in M4a & M4b, p > 0.35`) · `AUC = 0.706` · `−25.2 pp Gap`

**中文讲稿**

分析数据的时候发现，随着年龄升高，老年斑 SEK 占比逐步增大，特异度同步下降。所以我在病种最均衡的 50 到 64 岁组内对比了色素痣与老年斑，结果是两者差异在统计学上接近。这说明除了病种之外，高龄组的外观等其他因素也在共同起作用。由于高龄人群恶性占比更高，直接把年龄输给模型会让模型走捷径，把差距拉大到约负 25 个百分点。

**英文讲稿**

Across the three age bands, SEK share rises steadily as specificity drops. Yet inside the balanced 50–64 group, comparing nevi and SEK shows no significant difference under either deep model (p > 0.35), showing other age-related factors also contribute. Adding age directly creates a shortcut because malignancy prevalence is high in older patients, widening the gap to about −25 pp.

**提词卡**：10→61→95% SEK | 50–64 NEV vs SEK non-sig. | +Age → −25.2 pp shortcut

---

### P10 · 正文第 9 页：年龄公平性两种改进方法（`Age`）

**英文投影文案**
- Title: `Age Fairness — Two Mitigation Methods`
- Left: `M2 + M4a · Recommended (AUC ↑)`
- Right: `M4b + Group DRO · Recommended (Fairness ↑)`

**中文讲稿**

我给 M4a 模型的深度特征拼接了前面的手工特征，给 M4b 模型额外添加了 Group DRO，也就是亚组性能越差、训练权重就越高。在 10 次患者重分折下，纵轴是加入修改以后相对原模型的净收益：左边是 AUC 提升，右边是极差缩减量，高于 0 就是更好。将手工特征和深度特征融合以后，AUC 都有提高；加上动态权重以后，对极差的改善程度更好，不同年龄组的特异度只差了 3 个百分点，代价是 AUC 略微下降。

**英文讲稿**

Across 10 patient splits, dots above zero beat each method's own base. M2+M4a fusion (no age input) raises older specificity to 76.5% and improves AUC in all 10 splits. M4b+Group DRO raises older specificity to 81.7% (younger 82.8%) and narrows the range in all 10 splits with a slight AUC dip.

**提词卡**：M2+M4a (AUC ↑, 76.5%) vs Group DRO (Fairness ↑, 81.7%, slight AUC dip)

---

### P11 · 正文第 10 页：总结、局限与答辩 3 问（`Summary`）

**英文投影文案**
- Title: `Summary and Limitations`
- 3 cards with icons + KPI pills (`Skin Tone Fairness`, `Age Fairness`, `Limitations & Next Steps`) + `*` note + `Questions & Discussion`

**中文讲稿**

简单总结一下。肤色方面，冻结深度模型减少了深肤色漏诊，SkinGuard P2 加 FairCal 把准确率做到 80.3%、三组极差 10.1 个百分点；不过由于样本量小，需要差到 28.6 个百分点以上才有把握检出显著差距。年龄方面，高龄组特异度偏低由老年斑占比上升、外观差异和活检率不均共同驱动，直接输入年龄会走捷径；特征融合稳涨 AUC，Group DRO 把高龄特异度从 72.2% 提到 81.7%，三组极差压到 3.0 个百分点。局限在于 DDI 缺乏患者编号、PAD 活检率不均且剔除了癌前病变 ACK，SkinGuard 的 P0 和 P2 也在五折合并结果上调了参数，需要独立外部测试。后续工作是在带患者编号并保留 ACK 的多中心数据里做前瞻验证。谢谢大家，欢迎提问。

【答辩高频 3 问（简短中文）】
1. 为什么不直接端到端微调深度网络？两套数据都只有几百到一千多例，微调上千万参数容易过拟合，复现性也差。冻结主干只训 L2 逻辑回归，能控制模型容量，也能公平比较不同特征。
2. 为什么主线锁 80% 特异度？两套数据良恶性比例相反，DDI 传统基线也弱，硬卡 90% 敏感度会让特异度掉到接近 0%。锁 80% 特异度只是横向比较的统计锚点，换成其他阈值规则方向一致（见备用页 B1）。
3. PAD 活检率不均怎么影响结论？高龄良性只有 10.4% 做了病理活检，年轻组是 18.3%，肉眼判断可能漏掉少量早期恶性，会人为压低表面特异度，因此需要把活检差异纳入解读。

**英文讲稿**

In brief: DDI deep features narrow the skin-tone gap but stay limited by small sample size; SkinGuard P2 reaches 80.3% accuracy pending external testing; and PAD's age gap reflects diagnosis shift, age-related appearance and biopsy differences, plus age shortcuts, with M2+M4a and Group DRO offering two practical tradeoffs. Thank you—happy to take questions.

**提词卡**：Brief recap → Q&A (notes have 3 quick ZH backup answers)

---

## 三、3 页隐藏答疑备用页（`B1`–`B3`）

### B1 · 6 种阈值规则稳健性（Hidden Backup）
- **中文短答**：这页是为了说明结论不依赖单一阈值。主线选的是内层良性特异度 80% 这条线；后面四行依次换成敏感度 80%、目标准确率、默认 0.5 阈值，以及最大 Youden 和 J 对齐阈值。总共六种规则测下来，高龄组的良性特异度都比年轻组低，方向完全一致。
- **英文短答**：Switching from the locked 80% specificity cutoff to five other threshold rules yields the same directional lower specificity in older adults.

### B2 · Group DRO 固定等权对照与校准（Hidden Backup）
- **中文短答**：这里的 Holm pH 是做了多重比较校正之后的 p 值，用来防止同时比很多模型时碰巧撞出假显著，一般小于 0.05 才算统计显著。相对标准 M4b，Group DRO 把高低龄差距缩小了 12.34 个百分点（Holm pH 等于 0.0014，显著）；再和同优化器的固定六组等权对照相比，多出来的增量是 4.03 个百分点（Holm pH 等于 0.113，未达显著），说明固定等权本身已经贡献了一部分改善。
- **英文短答**：Versus standard M4b, Group DRO shifts the gap by +12.34 pp (pH = 0.0014). Versus matched fixed 1/6 equal weighting, the extra shift is +4.03 pp (pH = 0.113).

### B3 · SkinGuard P2 AUC 分解（Hidden Backup）
- **中文短答**：80,510 个恶性配良性样本对里，两边都不复核的结果完全不变，两边都复核的净多排对 928 对；但一边复核、一边直接放行的 38,370 对净少排对了 1,878 对，因为两套分数尺度混在一起排序，导致合并 AUC 略降了 0.012。
- **英文短答**：Across 80,510 pairs, neither-reviewed pairs are unchanged, both-reviewed gain 928 orderings, and mixed pairs lose 1,878 orderings, driving the −0.012 AUC drop.
