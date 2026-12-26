# 只用汇总数据重画图表

这个目录可以单独复制到另一台电脑。它包含终稿的汇总数据、11 张结果表、绘图程序和两本图册的排版源文件。没有逐例记录，也不需要载入图像或模型权重。

## 最短操作

在本目录打开终端。参考环境是 Python 3.9.25，使用已安装的 Times New Roman 和 Microsoft YaHei 常规与粗体字体。

```sh
python -m pip install -r requirements-figures.txt
python redraw.py
```

程序会新建 `rebuilt`。其中 `figures` 有 19 张英文图和 3 张中文流程图，每张包括 PDF、SVG、720 dpi PNG 和 300 dpi PNG，另有 `figure_index.json`。`tables` 有 11 张 CSV。每次选择一个新目录，如 `python redraw.py --out revised`。不会覆盖已生成的版本。

生成两本 PDF 图册还需要 Tectonic 和对应宏包。首次使用可能要联网取得 TeX 依赖。安装后运行

```sh
python redraw.py --books --out rebuilt_books
```

`figure_atlas.pdf` 含英文图 01 至 19，`paired_workflows.pdf` 将前三张图的中英文版本逐页对照。没有 Tectonic 时，仍可直接导出所有单图和统计表。

## 要改哪里

| 目的 | 文件 | 用法 |
|---|---|---|
| 核对数值 | `results/results.json` | 唯一绘图输入。包括未舍入估计、分母、置信区间、校正族、十次划分结果和标化分析 |
| 在表格软件里查看 | `results/tables/*.csv` | 从同一份汇总导出。改 CSV 不会改变图上的数字 |
| 改图题、图例、位置 | `src/ieee/figures.py` | 末尾的 `PLOTS` 逐项对应英文图号，前三个函数也生成中文版 |
| 改纸面尺寸、字号和线条 | `src/ieee/sheet.py` | 位置用印刷点表示，输出前检查文字是否越界或互相覆盖 |
| 改颜色 | `src/fairness/palette.py` | 所有图使用这一份配色。保留点形、组名和方向标记 |
| 改表格 | `src/ieee/tables.py` | 只导出汇总，不进行训练 |
| 调整图册顺序和说明 | `results/figure_atlas.tex` 与 `results/paired_workflows.tex` | 改完后另选新目录，重跑带 `--books` 的命令 |

可用 `--font-dir` 指定授权字体目录，或用 `--font` 和 `--zh-font` 选择已安装字体。更换字体后检查文字边界、箭头和单栏可读性。字号、线宽与论文中的实际尺寸见制图指南。

## 图号和数据对应

| 图集编号 | 主要数据 | 阅读时先看什么 |
|---|---|---|
| 01–03 | `counts`、`cohort`、`screen` 和研究设计 | 分折依据、计数单位、测试时能用哪些变量 |
| 04–06 | `models.csv`、`endpoint_counts.csv`、`paired.csv` | 合并 AUC 与同折 AUC；组间差与相对基线的有符号变化 |
| 07–09 | `endpoint_counts.csv`、`thresholds.csv`、`refits.csv` | 改判、不同工作点、不同划分 |
| 10–11 | `spectrum`、`counts` | 各组的病种构成、共同权重和有效重抽次数 |
| 12–16 | `models.csv`、`paired.csv`、`refits.csv` | 比较的参照、训练对照、非劣界值和十次重新拟合 |
| 17 | `calibration` 与 `calibration.csv` | 图中为显示合并的小箱，ECE 仍按原始等宽分箱计算 |
| 18–19 | `preprocessing.csv` 与 `paired.csv` | P0–P3 对照、绝对差距和三组极差的方向 |

DDI 和 PAD 分别按图像与病灶计数。真实正例率、真实负例率和差值在原表中以比例表示，换成百分点须乘 100。AUC 的变化保持原尺度。`threshold_secondary.csv`、`empirical_check.csv`、`group_calibration.csv`、`planning.csv` 补充其他指标、模拟精度、分组校准和功效规划。

参考软件构建在本机两次独立重画时，88 个图文件和索引的 SHA-256 均相同。另一套 Python 安装得到相同的 PDF 与 SVG，PNG 的尺寸和分辨率相同，像素有差异。比较研究结果时先核对汇总摘要、分组计数和矢量图。完整训练的源代码、输入版本和运行说明见作业提交包。
