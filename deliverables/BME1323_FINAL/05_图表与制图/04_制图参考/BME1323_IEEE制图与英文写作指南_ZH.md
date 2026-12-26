# 医学统计论文的图、表与英文表达

## 1　先在最终版面里量一遍

一张组间差图放满屏幕时很清楚，缩进论文单栏却可能连负号都看不清。这个项目把病灶数、方向和区间放在同一张图里。决定版式的第一步，是在论文里量出能放图的宽度。

### 四份指南各解决什么问题

| 依据 | 适用范围 | 在这份报告里怎样用 |
|---|---|---|
| [IEEE 会议作者中心](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/improve-your-graphics/) | 文件、字体与图形准备 | 提交可嵌字的矢量图，缩印和灰度各检查一次 |
| [IEEE 期刊图形尺寸](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/resolution-and-size/) | 常见栏宽和非矢量图分辨率 | 单栏约 3.5 in，双栏约 7.16 in。具体以排版模板为准 |
| [Proceedings of the IEEE 图表建议](https://proceedingsoftheieee.ieee.org/resources/guidelines-for-figures-and-tables/) | 该刊的读图建议 | 以印出时约 9–10 pt 为图内文字目标。会议各自的要求优先 |
| [IEEE 编辑手册，第 14 页](https://journals.ieeeauthorcenter.ieee.org/wp-content/uploads/sites/7/IEEE-Editorial-Style-Manual-for-Authors.pdf#page=14) | 图表在正文中的编号与引用 | 依正文首次出现顺序编号。图注在下，表题在上 |

### 这份论文的实际尺寸

在与正文相同的 IEEEtran 会议模板中输出 `\columnwidth`、`\textwidth` 和 `\columnsep`，得到 252、516 和 12 个 TeX 点。两个单栏加一道栏间距，正好是 516。TeX 每英寸为 72.27 点，PDF 每英寸为 72 点，两者略有差异。

| 位置 | 版芯宽 | PDF 画布约宽 | 720 dpi 位图约宽 |
|---|---:|---:|---:|
| 单栏 | 88.6 mm | 251.1 pt | 2,511 px |
| 跨双栏 | 181.4 mm | 514.1 pt | 5,141 px |

**用字号反推画布。** 将一张 10 英寸宽、标签 11 pt 的图缩到 3.49 英寸，标签只剩 3.84 pt。把 300 dpi 改成 1,200 dpi，字的物理高度仍然不变。先按栏宽绘图，再决定导出分辨率。

论文优先嵌入 PDF。PNG 另存 720 dpi，可供缺少矢量支持的软件使用。幻灯片按投影大小另排，300 dpi 的插图保留较大的图例和数字。英文用 Times New Roman，数学符号用数学字体。中文帮助读者理解流程，英文版可独立放入正文。

---

## 2　从论文实物看横纵比

下表测的是图形主体的外接框。每项宽高均以 PDF 点计，比例为宽除以高。页码从下载的 PDF 第 1 页起算。作者稿与出版社最终版可能重新排版，复测时请用下列链接。

| 论文与图号 | 图形任务 | 宽 × 高 | 宽高比 |
|---|---|---:|---:|
| [Yu 等，TMI，2017，第 5 页](https://www.cse.cuhk.edu.hk/~qdou/papers/2017/%5B2017%5D%5BTMI%5DAutomated%20melanoma%20recognition%20in%20dermoscopy%20images%20via%20very%20deep%20residual%20networks.pdf#page=5)，Fig. 3 | 病灶相对大小的分布 | 202.29 × 139.05 | 1.45 |
| [同文，第 7 页](https://www.cse.cuhk.edu.hk/~qdou/papers/2017/%5B2017%5D%5BTMI%5DAutomated%20melanoma%20recognition%20in%20dermoscopy%20images%20via%20very%20deep%20residual%20networks.pdf#page=7)，Fig. 4 | 三个分割示例横向并列 | 247.53 × 58.58 | 4.23 |
| [同文，第 10 页](https://www.cse.cuhk.edu.hk/~qdou/papers/2017/%5B2017%5D%5BTMI%5DAutomated%20melanoma%20recognition%20in%20dermoscopy%20images%20via%20very%20deep%20residual%20networks.pdf#page=10)，Fig. 6 | 失败案例组成两行 | 231.50 × 173.90 | 1.33 |
| [Groh 等，CVPRW，2021，第 6 页](https://openaccess.thecvf.com/content/CVPR2021W/ISIC/papers/Groh_Evaluating_Deep_Neural_Networks_Trained_on_Clinical_Images_in_Dermatology_CVPRW_2021_paper.pdf#page=6)，Fig. 1 | 按分型展示 ITA 分布 | 445.49 × 278.43 | 1.60 |
| [同文，第 7 页](https://openaccess.thecvf.com/content/CVPR2021W/ISIC/papers/Groh_Evaluating_Deep_Neural_Networks_Trained_on_Clinical_Images_in_Dermatology_CVPRW_2021_paper.pdf#page=7)，Fig. 2 | 多面板比较 | 480.19 × 283.35 | 1.69 |
| 同页，Fig. 3 | 第二组多面板比较 | 485.12 × 276.70 | 1.75 |
| [Seth 等，WACVW，2024，第 1 页](https://openaccess.thecvf.com/content/WACV2024W/Pretrain/papers/Seth_Does_the_Fairness_of_Your_Pre-Training_Hold_Up_Examining_the_WACVW_2024_paper.pdf#page=1)，Fig. 1 | 两幅结果图纵向叠排 | 195.59 × 246.45 | 0.79 |
| [同文，第 2 页](https://openaccess.thecvf.com/content/WACV2024W/Pretrain/papers/Seth_Does_the_Fairness_of_Your_Pre-Training_Hold_Up_Examining_the_WACVW_2024_paper.pdf#page=2)，Fig. 2 | 预训练与下游实验流程 | 467.72 × 233.92 | 2.00 |
| [Ahammed 等，CVPRW，2025，第 7 页](https://openaccess.thecvf.com/content/CVPR2025W/MULA2025/papers/Ahammed_Skin_Lesion_Classification_Using_Dermoscopic_Images_and_Clinical_Metadata_Insights_CVPRW_2025_paper.pdf#page=7)，Fig. 1 | 六个嵌入视图的图像行 | 496.89 × 81.03 | 6.13 |
| [Liu 等，TMI，2020，第 4 页](https://arxiv.org/pdf/2005.07377#page=4)，Fig. 2 | 半监督医学图像分类流程 | 514.09 × 236.53 | 2.17 |
| [同文，第 5 页](https://arxiv.org/pdf/2005.07377#page=5)，Fig. 3 | 样本关系矩阵 | 246.73 × 142.03 | 1.74 |
| [Yan 等，CVPR，2023，第 3 页](https://openaccess.thecvf.com/content/CVPR2023/papers/Yan_Towards_Trustable_Skin_Cancer_Diagnosis_via_Rewriting_Models_Decision_CVPR_2023_paper.pdf#page=3)，Fig. 3 | 引入人工反馈的流程 | 460.36 × 244.40 | 1.88 |

**怎样读这十二个数。** Yu 等在一篇文章中就用了三种差异很大的比例。三张示例横排时，每张仍接近方形。把六幅小图拼成的一行当成一个坐标系，便会得到一个很难排标签的超宽统计图。本项目只在多组能沿同一方向阅读时并排。

### 复测方法与误差来源

用 PyMuPDF 读取页面坐标。位图用 `get_image_info()` 提取边框，矢量对象用 `cluster_drawings()` 找相邻线条，再按图号和图注位置确定属于该图的区域。组合图以最外侧四个坐标的并集计算宽高。图注、轴外文字、独立的面板编号不计入图形框。测量保留两位小数只为便于复核。

两篇来自 IEEE TMI，另有一篇 IEEE/CVF 主会论文和三篇研讨会论文。它们展示了作者怎样在有限版面内组织材料。图注样式、段落格式和字体设置不宜相互套用。选取这些论文是因为它们都涉及皮肤图像，样本不代表全部 IEEE 文献。

---

## 3　把读者的问题变成合适的图

### 先看读者要做哪种比较

| 读者想知道什么 | 对应图形 | 读图顺序 |
|---|---|---|
| 从多少张图像走到多少个病灶 | 两队列并列的纳入流程 | 每列从上到下，先看排除原因，再核对各自单位 |
| 预测谁、怎样评价 | 内外层验证流程 | 先沿训练路径看如何选参数和阈值，再看测试数据在哪里进入 |
| 两端组差多少 | 水平点区间图 | 定位零线，读点的位置、两端区间和分母 |
| 换模型后是否改变差距 | 同尺度的配对变化图 | 将候选与同一基线相减，查看差值自己的区间 |
| 最低组是否提高 | 三组各自的变化 | 按固定组序逐行看，再查哪组成为最低组 |
| 改阈值后结论怎样 | 按规则分列的小多图或数值矩阵 | 先读主规则，再横向检查方向和大小 |
| 重分折会怎样 | 十次划分的配对散点 | 标出主划分，对照其余九次的跨度和符号 |
| 分类不变时概率是否更准 | 可靠性图和 Brier 分数表 | 看分箱样本数、对角线偏离和配对分数变化 |

### 并排的前提

DDI 与 PAD 可以共用一条以百分点计的横轴，但端点必须各写一次。前者问恶性图像中检出多少，后者问良性病灶中正确排除多少。读者不能把两端的肤色分组同年龄组拼成一个总体效应。

模型顺序从 M1、M2、M3a、M3b 到 M4a、M4b。图中不按哪个结果显著临时重排。三组列表保持原有顺序，否则两个面板里看起来相邻的点可能来自不同人群。

### 柱形、折线与散点怎么取舍

**零线有实际含义。** 比例长条的长度表示占比，所以从零开始。组间差用点表示位置，轴两侧保留足够空白容纳区间。不同阈值规则没有自然间距，连接起来容易让人以为规则之间存在连续变化。十次划分也没有时间趋势，点的位置只代表这十个估计。

**表格保留精度。** 横轴负责读方向与大小，表格负责核实分母、区间和校正后的 p。若用肉眼比较两根独立误差棒的重叠程度，读者看不到同一病例在两个模型下的关联。直接画配对差及其区间更清楚。


---

## 4　字体、线条和方向

### 在同一列里找到同一个意思

[IEEE 会议作者中心](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/improve-your-graphics/)要求注意字体可移植性和色觉差异。以下是这套图采用的排版选择。其他会议若有专门的模板或无障碍要求，应按目标会议调整。

| 元素 | 制图选择 | 导出后看什么 |
|---|---|---|
| 坐标与刻度 | Times New Roman，约 9 pt | 负号能否和数字连在一起，区间是否保留首尾 |
| 面板标题 | 约 10 pt 粗体，左侧对齐 | 名词明确到队列与指标，正文可按 (a)、(b) 指认 |
| 置信区间 | 约 1 pt 横线，点和端帽分层 | 缩小后仍能看出区间端点，点不会盖掉整段区间 |
| 零线 | 深灰细线，与网格拉开明度 | 先看参考位置，再比较模型 |
| 样本量 | 写明 images、lesions 或 patients | 读者能直接判断分母是图像、病灶还是患者 |
| 流程箭头 | 实线从输入指向输出 | 箭头只连实际传递的数据。测试分支不返回调参节点 |
| 图例 | 颜色辅以形状、线型或文字 | 灰度打印后仍能找到基线和两个深度特征模型 |

**颜色的含义固定。** M1 用灰，M2 用浅蓝，M3a 用橙，M3b 用紫红，M4a 用蓝，M4b 用绿。浅色点要有深色描边。模型的绿点仅标识 ViT-B/16。读者不需要从颜色猜测哪个模型更公平。

### 坐标方向先写成算式

- DDI 用 `Sensitivity in FST V–VI minus sensitivity in FST I–II`。正值表示前者敏感度较高。
- PAD 用 `Specificity at ≥65 years minus specificity at <50 years`。负值表示高龄患者的良性病灶更常触发误报。
- `Change in the signed gap` 指候选模型的有符号差减基线的有符号差。正数可能来自负差向零靠近，也可能来自正差进一步增大。
- `Reduction in the three-group range` 用基线极差减候选极差。这个量为正才表示三组的最大值和最小值靠近。

箭头用于说明方向，避免在有符号变化的右侧写“更公平”。AUC 与误差率也分开标单位。AUC 从 0.70 到 0.75，写作增加 0.05。特异度从 70% 到 75%，写作增加 5 个百分点。

**重画时怎样比对。** 使用同一套绘图环境，两次导出的 88 个文件字节相同。换到另一套安装后，44 个 PDF 和 SVG 仍相同。44 个 PNG 的尺寸和分辨率一致，部分像素发生变化。两套 Matplotlib 使用的 FreeType 版本也不同。核对图形内容时可先比矢量文件，再看位图文字与标记。

---

## 5　结果段先交代分母

### 让读者能够复算一句话

以 PAD 的 ResNet-50 特征模型为例，在主要阈值下分年龄段列出正确判为良性的病灶。分母中只有良性病灶。患有多个病灶的人可以贡献多个判断，但重抽时同一患者的病灶一起进入样本。

| 年龄 | 正确阴性 / 良性病灶 | 特异度 | 假阳性 |
|---|---:|---:|---:|
| <50 岁 | 157 / 180 | 87.22% | 23 |
| 50–64 岁 | 84 / 109 | 77.06% | 25 |
| ≥65 岁 | 83 / 115 | 72.17% | 32 |

**适合论文的英文。** In PAD-UFES-20, the ResNet-50 classifier correctly classified 83 of 115 benign lesions in patients aged 65 years or older and 157 of 180 in patients younger than 50. Specificity was 15.0 percentage points lower in the older group (95% CI, 5.4 to 25.0 points lower).

**适合有符号坐标的英文。** The older-minus-younger difference in specificity was −15.05 percentage points (95% CI, −25.04 to −5.40). 一句话中用负号规定方向后，保留有符号区间。上一例若改成“低了多少”，必须同时反转端点顺序。

**适合口头汇报的英文。** The baseline and ResNet-50 both classified 83 of 115 benign lesions correctly in the oldest group. In the youngest group, the count rose from 149 to 157 out of 180.

### 为什么下一句话要换比较对象

M1 的两端差为 −10.60 个百分点，M4a 为 −15.05。用未舍入值做配对相减，变化为 −4.44 个百分点。两者高龄组答对的总数相等，差距变化在算术上来自年轻组。总数相同仍允许两个模型错在不同的病灶上。

The gap changed by −4.44 percentage points relative to the color baseline (95% CI, −15.83 to 6.92). The data were compatible with either a larger or a smaller gap.

本节开头的例句说单个模型的年龄差。这里报告的是两个模型之间的变化。若只依据两个模型各自的 p 值是否小于 0.05 来判断它们有无差别，就跳过了配对比较。

---

## 6　把中文思路改写成论文英文

### 同一项实验，用不同的动词

| 要说清的事 | 容易误解的表达 | 可直接采用的英文 |
|---|---|---|
| 分析单位 | 1,236 samples | We evaluated 1,236 lesions from 966 patients. |
| 同一病灶多张图 | The images were merged. | We averaged image probabilities within each lesion before classification. |
| 训练与评估独立 | We avoided leakage. | In PAD, we kept each patient’s records together in the inner and outer folds. |
| 选阈值的位置 | Specificity was fixed at 80%. | We selected the threshold on inner validation predictions to attain at least 80% specificity. |
| 冻结网络 | We trained a ResNet. | We fitted a logistic regression model to fixed ResNet-50 features. |
| 不确定性 | There was no difference. | The interval included zero and allowed changes in either direction. |
| 统计关联 | Age caused false positives. | False positives were more frequent among benign lesions in the older group. |
| 临床范围 | The model is safe. | These estimates describe internal validation on the two study datasets. |

### 一段方法英文怎样组织

We evaluated two separate classification tasks. In DDI, we stratified image folds by Fitzpatrick skin type and malignancy. In PAD-UFES-20, we kept all lesions from a patient in the same fold. Within each outer training set, we used four inner folds to select the model settings and threshold. We then applied the fitted model and threshold to the held-out fold.

首句给研究范围，第二、三句分别指定分折单位。最后两句按时间顺序交代训练侧和测试侧。若模型训练用图像，结果用病灶，还要接上表中那句概率平均的说明。

### 哪些词需要定义一次

- `Fitzpatrick skin type (FST)` 是数据集分型，不能替换成种族。`Patients aged 65 years or older` 比 `the elderly` 更准确。
- `Sensitivity` 对应真阳性率。`Specificity` 对应真阴性率。`False-positive rate` 的分母是所有良性病灶，`false discovery rate` 的分母则是所有判阳性的病灶。
- `Calibration` 讨论预测概率与观察频率是否一致。`Discrimination` 讨论排序，`classification` 需要工作阈值。温度缩放后即使所有分类结果不变，概率误差仍可能改变。

---

## 7　图注、表题与结果句各做一件事

### 图注让人能从图上读出数字

[IEEE 编辑手册](https://journals.ieeeauthorcenter.ieee.org/wp-content/uploads/sites/7/IEEE-Editorial-Style-Manual-for-Authors.pdf#page=14)推荐正文用 `Fig.` 和阿拉伯数字引用图形。组合图的面板字母放在对应描述之前。在 IEEEtran 中交给 `\caption` 和 `\label` 编号，标题栏中无需手写图号。

> Fig. 2. Group differences at the inner-validation specificity target of 0.80. (a) Sensitivity in FST V–VI minus FST I–II in DDI. (b) Specificity in patients aged ≥65 years minus those aged <50 years in PAD-UFES-20. Points show differences in percentage points. Lines show pointwise 95% bootstrap intervals for fixed out-of-fold predictions.

最后一句补充单个区间的覆盖范围。正文方法段再写抽样单位、次数和分层方式。若图中另加三组同时区间，需要说明同时覆盖哪三项，以及它与六模型 Holm 族的区别。

### 表题指出读者在查什么

> TABLE II　Overall performance on held-out cases

IEEE 的表题置于表上方，表号用罗马数字，题末通常不加句号。本文的 `Table II` 便于查模型的总体表现。相对颜色基线的成对变化留给 `Fig. 3`，图注分别交代比较方向和每族项数。

### 结果句解释证据强弱

A change of +27.92 percentage points in the DDI sensitivity gap favored FST V–VI relative to the baseline. The pointwise 95% interval was 4.17 to 51.25 points. The Holm-adjusted p value was 0.100 across five comparisons with the baseline.

同一条变化的逐项区间未跨零，校正后的 p 值仍大于 0.05。前者是单项百分位区间，后者涉及五项比较，统计对象不同。若把图例写成 `significant whenever the bar excludes zero`，图中就会传递相反的结论。

### 非劣界值要有单位

The lower confidence limit for the paired AUC change exceeded −0.02. 写完这一句，还要说明采用合并折外排序还是只比较同折正负对。跨过某个界值只回答这一对模型、这一种排序和这个界值的问题。三个界值和多项策略一起看时，称为探索性比较。

---

## 8　六张正文图怎样适配双栏论文与课堂投影

下表按英文论文首次引用顺序排列。第二列是汇编中的文件编号。两套编号用途不同，排版引用只用论文编号。宽高在成品 PDF 中测量，单位为 PDF 点。

| 论文 | 图集 | 宽 × 高 | 宽高比 | 投影时优先保留什么 |
|---|---|---:|---:|---|
| Fig. 1 | 02 | 514.07 × 188 | 2.73 | 第 3 页的训练、评估、重抽单位及阈值规则 |
| Fig. 2 | 05 | 514.07 × 262 | 1.96 | 第 5、6 页分别读 DDI 检出数和 PAD 误报数 |
| Fig. 3 | 06 | 514.07 × 231 | 2.23 | 先说明相对颜色基线，再讲差值移动的方向 |
| Fig. 4 | 10 | 251.06 × 146 | 1.72 | 第 7 页直接标出年长组只有 6 个痣 |
| Fig. 5 | 13 | 514.07 × 153 | 3.36 | 第 10 页保留三组柱高，同时标出误报得失 |
| Fig. 6 | 16 | 514.07 × 200 | 2.57 | 用十次里有几次方向相同来概括，再说明重复用了患者 |

**为什么 Fig. 4 用单栏？** 它只要求比较两个病种在三个年龄组中的比例。三根等长的横条就能容纳数字。Fig. 2 则需要三列计数、六个模型、一条差值轴和校正检验。若也压成单栏，9 pt 的文字会缩到约 4.4 pt。

### 怎样复测自己的图

1. 用 PDF 阅读器将页面设为实际大小，先看坐标单位与区间负号。在文档属性中查看字体是否嵌入。图中文字若已转成轮廓，放大后检查字形。
2. 用 `最终栏宽 ÷ 图形原宽 × 原字号` 估算缩印字号。若小于预定下限，考虑分面、减列或改跨栏。先调整结构，再处理分辨率。
3. 按 [IEEE 图形分辨率说明](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/resolution-and-size/)，彩色和灰度位图应高于 300 dpi，黑白线图高于 600 dpi。这里优先用矢量 PDF，论文位图另存 720 dpi。文件名带 `_300` 的版本供投影使用。

同目录的 `IEEE_参考图实测.csv` 记录六篇文献十二张图的页码、坐标框、宽高、图号和原文链接。可读出的图注起始文字约为 7.97 或 8.97 pt。图注由模板排版，图内标签的字号仍要在绘图时设定。未自动识别的图注字号留空。

---

## 9　同一个结果怎样写成论文、图注和讲稿

下面以 PAD 的年龄输入实验为例。第一次比较从原始 ResNet 出发，回答给现有系统加上年龄后发生了什么。第二次给参考模型使用同样的图像特征缩放，更接近年龄输入本身的贡献。两次都报告相对各自参照的配对变化。

| 变化量 | 原始 ResNet 作参照 | 同一缩放的图像模型作参照 |
|---|---:|---:|
| 合并 AUC 增量 | +0.00688 | +0.00359 |
| 年龄特异度差的变化（百分点） | −10.14 | −9.59 |
| 对应的 Holm p 值 | 0.00076 | 0.00116 |

### 结果段给可检验的陈述

Adding age to the ResNet-50 classifier increased pooled AUC by 0.0069. The specificity difference between the oldest and youngest groups shifted by −10.14 percentage points (95% CI, −15.83 to −4.89). The shift was −9.59 points relative to an image-only classifier with the same feature scaling (95% CI, −15.15 to −4.44).

同一句如果只写 *age improved the model*，容易漏掉误报率的变化。用 *increased pooled AUC* 限定提升的对象，再用 *relative to* 交代参照。若同一段有多种比较，优先把参照写进主句。

### 图注交代每个标记是什么意思

Each point compares an age-augmented classifier with its image-only reference. Negative values indicate a shift toward lower specificity in the oldest group relative to the youngest. Intervals use paired patient resampling.

只有图上真正画的是配对变化时，才适用这段图注。若画的是每个模型自己的组间差，应去掉模型间比较，直接说明组序和正确率分母。

### 口头汇报说出值得记住的取舍

*Age alone yielded an AUC of 0.706. When we added age to ResNet-50, AUC rose slightly, but the specificity gap widened by about ten percentage points.*

这里用 *in this sample* 可以提醒听众样本构成会影响预测关系。若被追问“年龄是不是原因”，回到证据本身。年龄组中病种、恶性比例和诊断依据同时不同，本实验无法隔离年龄的因果作用。
