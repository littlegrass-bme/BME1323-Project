# BME1323 · Skin Type, Age, and Errors in Skin Lesion Classification

上海科技大学《医学统计与数据分析》课程项目 · Mengyao Dai · SEED = 42

在同一批病例上，模型更善于把恶性病变排在前面，各组实际承担的错误也会一起减少吗？这里分别考察 DDI 不同皮肤分型的漏诊，以及 PAD-UFES-20 不同年龄组的误报。

## 先打开哪一份

| 用途 | 文件 |
|---|---|
| 终版中文论文底稿（带图） | [中文论文底稿（带图版）](deliverables/BME1323_论文中文底稿_带图版.md) |
| 12 月 30 日 8 分钟汇报 | [英文 PPT 大纲与中文讲稿](deliverables/BME1323_8min_PPT大纲与讲稿_ZH.md) · [答辩与统计问答手册](deliverables/BME1323_答辩与统计问答手册_ZH.md) |
| 项目说明与统计补足 | [项目说明与统计补足](deliverables/BME1323_项目说明与统计补足_ZH.md) |
| 论文定稿配图（P2 藏蓝绯红） | [paper_figures 目录](outputs/paper_figures/) |
| 冻结终稿包 | [BME1323_FINAL 说明](deliverables/BME1323_FINAL/README.md) |
| 历史首版归档对照 | [本科生项目读本 PDF](deliverables/BME1323_本科生项目读本_ZH.pdf) · [英文论文 PDF](deliverables/paper/BME1323_Final_Report_EN.pdf) · [英文 PPT](deliverables/presentation/BME1323_Fairness_EN.pptx) |
| 核实版本和风险 | [全库审计与收尾建议](deliverables/BME1323_全库审计与收尾建议_ZH.pdf) · [结果选用表](outputs/reviewed/README.md) · [输出目录](outputs/OUTPUT_LAYOUT.md) · [代码清单](outputs/audit/source_inventory.csv) |

[课程要求](docs/Final%20Project%20项目要求.md)规定英文投影、8 分钟讲解和八节英文论文。主讲分配 455 秒，另留 25 秒。四页上限适用于[开题报告](docs/BME1323_Fall2026_Rubric_for_Project_Proposal_Report.pdf)。期末报告选用 A4 双栏版式。

## 读结果时先确认分母

- DDI 按 651 张图像分折。没有可链接患者的编号。用 48 张 FST V–VI 和 45 张 I–II 恶性图像比较敏感度。ResNet-50（M4a）的差值为 +4.6 个百分点，95% 区间为 −15.0 至 +24.0。
- PAD 用 966 人的 1,236 个病灶评价总体 AUC。年龄队列为 961 人、1,224 个病灶。年龄特异度比较只涉及其中的 404 个良性病灶。每名患者的所有记录在内外层均一起划分，再按患者配对重抽样。
- 在内层训练特异度目标 0.80 下，PAD 两个深层模型对 ≥65 岁组良性病灶的误报都多于 <50 岁组。M4a 的特异度差为 −15.0 个百分点（Holm 校正 p = 0.0139），ViT-B/16（M4b）为 −13.4 个百分点（pH = 0.0474）。
- 融合 M2+M4a 后，PAD AUC 从 0.919 增至 0.942，两端组特异度差移至 −9.6 个百分点（最弱组 72.2% → 76.1%，三组极差 10.0 个百分点）。年龄输入、病谱限制和直接标化分别回答不同问题。

## 复现

上表是首版阅读材料。原始提交包在解压目录中按包内的英文说明复现。工作区的统计代码已进入独立复审，PAD 内折规则有更新，请勿混用两版的中间文件。新入口需要指定已获授权的数据位置，并创建新的运行目录。

```powershell
python -X utf8 -B src/reproduce.py check --data-root .
python -X utf8 -B src/reproduce.py run --data-root . --run-dir cache/verification
```

PAD 图像直接从三个原始压缩包读取，不另外解压。每轮内部交叉验证、效应量和日志属于各自的运行目录。补充分析见[复审分析约定](docs/IEEE_复审分析约定_ZH.md)。

## 哪些材料留在本地

冻结的 `outputs/ddi/`、`outputs/pad/`、`outputs/fairness/` 和 `deliverables/proposal/` 保留原样。同名扩展表依照[复核结果索引](outputs/reviewed/README.md)选用。数字脚本中的若干早期入口会直接写入历史目录，完整重建请使用上面的隔离入口。`归档/` 中有审计前快照。

原始照片、逐例预测和含病例标识的历史文件只留在工作区。`.gitignore` 不会移除已跟踪的文件。提交时使用单独生成的论文与代码包。请按 [DDI 数据协议](https://ddi-dataset.github.io/)及 [PAD-UFES-20 v1 许可](https://doi.org/10.17632/zr7vgbcyr2.1)使用数据。英文图集和课堂幻灯片中的示例照片均取自已署名的 PAD 数据。

首版复核记录保留在 [submission_checks.json](outputs/audit/submission_checks.json)。首版整包仅供历史对照，请勿使用工作区旧版打包器生成复审版。
