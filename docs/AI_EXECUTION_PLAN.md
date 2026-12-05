# BME1323 Pilot & Extended Execution Specification (v4-Aligned)

## 1. 工作目录与核心约束
- **工作根目录**：`D:\大三上\医学统计与数据分析\project`
- **研究方案依据**：`D:\大三上\医学统计与数据分析\project\docs\BME1323_Research_Plan_v4.md`
- **当前数据集目录**：`D:\大三上\医学统计与数据分析\project\ddi_data`（先检查目录内 `ddi_metadata.csv` 与图像实际路径；已核实全量 656 张图像，无缺失值，不含 `patient_id`，FST I–II 208/恶性 49，FST III–IV 241/恶性 74，FST V–VI 207/恶性 48）
- **数据合规**：所有图像处理、特征提取与训练完全在本地执行，禁止向外部 API 上传任何原始图像或元数据。
- **阶段边界**：
  - **阶段一（当前核心任务，目标 12 月 14 日前）**：完整跑通 Pilot 实验、全部统计检验、核心表格与英文发表级图表，并产出供撰写 `Written Project Proposal Report` 的结构化结果汇总。
  - **阶段二（12 月 15 日后，暂只预留脚本接口，不塞进 Pilot 报告）**：选择性预测（Selective Prediction）以及后续教师可能补充的含年龄字段小数据集分析。

## 2. 12 月 14 日 Written Project Proposal Report 交付标准
本地 AI 必须明确当前所有实验与可视化都服务于这份交付物：
- **截止时间与权重**：2026 年 12 月 14 日 23:59，占项目总成绩 10%，**仅提交书面报告，无口头汇报**。
- **语言与篇幅**：**全英文撰写**，严格 **不超过 4 页**（因此所有图表坐标轴、图例、标题及结果表头均须使用规范英文）。
- **必须包含的四部分结构**：
  1. **Introduction**：研究问题、目标与临床意义（肤色公平性、漏诊与误诊权衡、颜色对比度背景）。
  2. **Pilot Project**：展示已完成的小规模核心实验流程与初步量化结果（主性能公平性表、关键统计检验结果、核心可视化图），证明方案可行。
  3. **Extended Project**：12 月 15 日至 1 月 9 日的后续实验路线（稳健性检验、补充数据集年龄分组检验、可选的选择性预测）、潜在风险与应对方案。
  4. **Timeline**：阶段里程碑与时间节点表。

## 3. 推荐目录结构与 Git 防大文件红线
在根目录初始化如下结构：
```text
project/
├── docs/                       # 研究方案、执行规范、课程要求与统计说明
│   ├── BME1323_Research_Plan_v4.md
│   ├── AI_EXECUTION_PLAN.md
│   ├── Final Project 项目要求.md
│   ├── 统计学分析.md
│   ├── 数据库使用.md
│   └── worklogs/               # 过程记录
├── .gitignore
├── requirements.txt
├── README.md
├── ddi_data/                   # [严禁提交] 原始图像与数据
├── cache/                      # [严禁提交] 提取的 ResNet50/ViT 特征 .npy 及模型权重
├── src/
│   ├── 01_audit_data.py        # 元数据与图像可读性核查
│   ├── 02_extract_features.py  # M1/M2 手工特征 + M4a/M4b 深度特征提取与单张耗时记录
│   ├── 03_run_cv.py            # 外层 5 折 × 内层 4 折训练、无泄漏阈值标定、OOF 预测保存
│   ├── 04_stats_analysis.py    # 组间差异检验、耗时检验、M4 vs M1 配对检验、Bootstrap CI
│   ├── 05_robustness.py        # 替代阈值 (0.5 / Youden's J) 稳健性检验
│   ├── 06_plot_figures.py      # 生成英文高分辨率图表
│   ├── 07_check_figures.py     # 图表版面自检（越界、重叠、图例压数据）
│   └── 08_final_selfcheck.py   # 交付前总自检（OOF 完整性、清单、报告数字核对）
├── outputs/
│   ├── predictions/            # 仅保存轻量 CSV（656 行 OOF 概率与预测标签，<200KB）
│   ├── tables/                 # 自动生成 .csv 与 .md 表格
│   └── figures/                # 仅保存最终英文图表（300 DPI PNG 与 PDF）
└── reports/
    └── pilot_summary.md        # 自动汇总所有关键数字、p 值、95% CI 与异常排查记录
```
### Git 与 GitHub 同步铁律（`BME1323-Project` 私有仓库）

1. **必须先创建 `.gitignore` 再执行任何 `git add`**，明确忽略：
    
    - `ddi_data/`、`data/`、`cache/`、`weights/`、`checkpoints/`、`models/`
    - `*.npy`、`*.npz`、`*.pth`、`*.pt`、`*.bin`、`*.ckpt`、`*.safetensors`、`*.onnx`、`*.pkl`、`*.joblib`、`*.h5`
    - `*.zip`、`*.tar`、`*.gz`、`*.7z`、`__pycache__/`、`.venv/`、`.ipynb_checkpoints/`
    - 注意：**不要**全局忽略 `*.png`，因为 `outputs/figures/*.png` 需要提交；通过忽略 `ddi_data/` 即可隔离所有原始图像。
2. **提交前体积门禁**：每次 `git commit` 前必须检查暂存区文件大小，**严禁提交任何单个超过 5 MB 的文件**；禁止把 `torchvision` 下载的预训练权重缓存放进项目目录。
3. **同步策略**：每完成一个脚本模块并验证无报错后，提交清晰中文/英文 commit message 并 `git push origin main`。

## 4. 实验与建模技术细则（严格防泄漏）

### 4.1 固定 4 档共 6 个模型

所有模型均输出 `[0, 1]` 连续恶性概率。**重要校准要求**：全流程**不得使用** `class_weight='balanced'` 或过采样，以免人为扭曲预测概率基准率、破坏 Brier Score 与校准曲线。

1. **M1（基础颜色统计 + L2 Logistic Regression）**：
    
    - 将图像像素归一化到 `[0, 1]`，转换并提取 RGB (3 通道) 与 HSV (3 通道) 各自的 `mean, std, Q25, Q75`，共 **24 维**。
        
    - 预处理：训练折内 `StandardScaler`；分类器：`LogisticRegression(penalty='l2', max_iter=2000, random_state=42)`，超参 `C` 在内层 CV 调优。
        
2. **M2（中心-外周对比度 + L2 Logistic Regression）**：
    
    - 在 M1 的 24 维基础上，固定几何划定图像中心区域（中心 `50% × 50%` 矩形框，即高宽各自取 `[25%, 75%]`）与外周区域（其余全部像素）。
        
    - 在 RGB 与 HSV 共 6 个通道上，分别计算：
        
        - 均值差：$\mu_{\text{center}} - \mu_{\text{outer}}$（6 维）
            
        - 相对对比度：$(\mu_{\text{center}} - \mu_{\text{outer}}) / (|\mu_{\text{outer}}| + \varepsilon)$，其中 $\varepsilon = 10^{-4}$（6 维）
            
    - 合计 **36 维**，接入与 M1 相同的折内 `StandardScaler` + L2 逻辑回归（内层调优 `C`）。
        
3. **M3a（Random Forest）**：
    
    - 输入 M2 的 36 维特征（无需强依赖标准化，但可保持统一管线）。
        
    - `RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)`，内层 CV 调优 `max_depth`（搜索网格 `[3, 5, 8, 12]`）与 `min_samples_leaf`（`[2, 5]`），防止 656 样本过拟合。
        
4. **M3b（RBF-SVM + Platt Scaling）**：
    
    - 输入 M2 的 36 维特征，训练折内 `StandardScaler` + `SVC(kernel='rbf', probability=True, random_state=42)`，内层 CV 调优 `C`（`[0.1, 1.0, 10.0, 50.0]`，`gamma='scale'`）。
        
5. **M4a（冻结 ResNet50 线性探针）**：
    
    - 使用 `torchvision.models.resnet50(weights=ResNet50_Weights.DEFAULT)`，冻结全部权重并置为 `eval()` 模式，自动检测 CUDA（无 GPU 则回退 CPU）。
        
    - 采用官方标准推理预处理（Resize/CenterCrop 至 `224×224` + ImageNet 均值方差归一化），提取倒数第二层 **2048 维**特征缓存至 `cache/resnet50_features.npy`。
        
    - 训练折内 `StandardScaler` + L2 逻辑回归（内层调优 `C`）。
        
6. **M4b（冻结 ViT-B/16 线性探针）**：
    
    - 使用 `torchvision.models.vit_b_16(weights=ViT_B_16_Weights.DEFAULT)`，冻结全部权重并置为 `eval()` 模式，提取倒数第二层 **768 维**特征缓存至 `cache/vit_b16_features.npy`。
        
    - 训练折内 `StandardScaler` + L2 逻辑回归（内层调优 `C`）。
        

### 4.2 交叉验证、内层调参与无泄漏阈值标定

- **分层键**：`strat_key = skin_tone + "_" + malignant`（共 6 个联合类别）。
    
- **外层划分**：`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
    
- **内层流程（在每个外层训练折的 4/5 数据内部独立执行）**：
    
    1. 采用内层 `StratifiedKFold(n_splits=4, shuffle=True, random_state=42)`，在候选网格（逻辑回归 `C ∈ [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]`）中按最小化交叉熵损失（neg_log_loss）选定最优超参，兼顾判别力与概率校准。
        
    2. 使用最优超参在当前外层训练折内生成**内层 4 折折外预测概率** `p_inner`。
        
    3. 仅利用 `p_inner` 与训练集良性标签（`y_inner == 0`），计算使总体特异度达到 80% 的阈值 $\tau_k = \text{quantile}(p_{\text{inner}}[y_{\text{inner}}==0], 0.80)$。
        
    4. 用最优超参在完整 4/5 外层训练折上重新拟合模型，对留出的 1/5 外层测试折预测概率 $p_{\text{test}}$，并以冻结的 $\tau_k$ 生成无泄漏二分类标签 $\hat{y}_{\text{test}} = \mathbb{I}(p_{\text{test}} \ge \tau_k)$。
        
- 汇总 5 折得到全部 656 张图的 OOF 概率、无泄漏二分类预测，以及记录每折选中的最优超参与 $\tau_1 \dots \tau_5$（输出均值 ± 标准差）。
    

### 4.3 运行耗时精准埋点（用于肤色组间耗时检验）

- 单独运行一次单张计时基准（batch_size=1，提前 warmup 10 次，使用 `time.perf_counter()`，GPU 计时前调用 `torch.cuda.synchronize()`）：
    
    - 记录每张图像（656 行）在不同模型下的**单张预处理 + 特征提取耗时（ms）**与**单张分类器推理耗时（ms）**，保存至 `outputs/predictions/per_image_runtime.csv`（含 `DDI_ID`、`skin_tone`、原图分辨率 `width × height` 及各模型耗时）。
        
    - 同时记录各模型的**单折平均训练时间（s）**。
        

## 5. 统计学检验矩阵（全部落表）

所有 Bootstrap 固定 `n_boot=1000`、`random_state=42`，按 6 个 `skin_tone × malignant` 层级分层有放回抽样，取 `[2.5%, 97.5%]` 百分位数作为 95% CI。

1. **核心重点：同一模型在肤色组间的差异检验（原假设 $H_0: \text{组间差值} = 0$）**：
    
    - **三组整体敏感度 & 特异度**：$3 \times 2$ 卡方检验（若任一单元格期望频数 $<5$ 自动切换为精确检验 / Monte Carlo 近似精确 $p$ 值）。
        
    - **深浅两组（FST V–VI vs. FST I–II）及三组两两敏感度 & 特异度**：双侧 Fisher 精确检验（Fisher's Exact Test）。
        
    - **组间 $\Delta\text{Sens}$、$\Delta\text{F1}$、$\Delta\text{AUC}$、$\Delta\text{Brier}$**：分层 Bootstrap 95% CI + 双侧 Bootstrap/置换检验 $p$ 值；深浅两组独立 ROC-AUC 同步报告独立样本 DeLong 检验 $p$ 值。
        
2. **不同肤色组间单张运行耗时差异检验**：
    
    - 先做 Shapiro-Wilk 正态性检验与 Levene 方差齐性检验。
        
    - 若任一组违背正态性（$p < 0.05$），使用 **Kruskal-Wallis $H$ 检验**（三组整体）+ **Mann-Whitney $U$ 检验**（深浅两组与两两对比）；若均正态，使用 One-way ANOVA + Welch $t$ 检验。报告中位数 [IQR] 与均值 ± SD。
        
3. **跨模型配对比较（严格控制多重比较）**：
    
    - 仅对主对照 **M4a vs. M1** 与 **M4b vs. M1** 执行正式配对假设检验：
        
        - **配对 DeLong 检验**：比较整体及分肤色组 ROC-AUC。
            
        - **精确二项式 McNemar 检验**：在 171 例恶性样本上比较检出率差异。
            
        - **配对 Bootstrap 95% CI**：比较 $\Delta\text{AUC}$、$\Delta\text{Brier}$、$\Delta\text{F1}$ 及双重差分 $\Delta\Delta\text{Sens}$。
            
    - 其余模型（M2、M3a、M3b）仅报告点估计与 95% Bootstrap CI，不刷两两 $p$ 值。
        
4. **稳健性检验（`05_robustness.py`）**：
    
    - 将主分析阈值替换为：（1）默认概率阈值 `0.5`；（2）由内层 OOF 确定的最大化 Youden's J（$\text{Sens} + \text{Spec} - 1$）阈值。检查 6 个模型 $\Delta\text{Sens}$ 与 $\Delta\text{F1}$ 的正负方向及排序是否一致。
        

## 6. 必须产出的表格清单（同时保存 `.csv` 与 `.md`）

所有表头使用英文：

- **`Table1_Main_Performance_Fairness`（Proposal 核心主表）**：6 个模型 × 整体与三组肤色（Overall, FST I–II, FST III–IV, FST V–VI）的 Sensitivity、Realized Specificity、F1-score、ROC-AUC、Brier Score，以及核心差值 $\Delta\text{Sens}$、$\Delta\text{F1}$ 及其 95% Bootstrap CI。
    
- **`Table2_SkinTone_Group_Tests`（Proposal 核心统计表）**：每个模型在肤色组间的假设检验汇总（三组整体 $\chi^2$/Exact $p$、FST V–VI vs. I–II Fisher $p$、独立 DeLong $p$、Bootstrap $\Delta\text{F1}$ $p$ 值与 95% CI）。
    
- **`Table3_Model_Paired_Tests`（主次配对检验表）**：M4a vs. M1 与 M4b vs. M1 的配对 DeLong $p$、精确 McNemar $p$，以及 $\Delta\text{AUC}$、$\Delta\text{F1}$、$\Delta\text{Brier}$、$\Delta\Delta\text{Sens}$ 的配对 Bootstrap 95% CI。
    
- **`Table4_Runtime_Complexity_Tests`（效率与组间耗时表）**：6 个模型的特征维度、理论时间复杂度、单折训练时间、各肤色组单张推理/提特征耗时（Median [IQR]）及 Kruskal-Wallis / Mann-Whitney 检验 $p$ 值。
    
- **`Table5_Robustness_Thresholds`（稳健性检验表，供 Extended 阶段与核验用）**：固定特异度 80% vs. 阈值 0.5 vs. Youden's J 下的 $\Delta\text{Sens}$、$\Delta\text{F1}$ 与 Realized Specificity 对比。
    

## 7. 必须产出的英文图表清单（`outputs/figures/`，300 DPI PNG + 矢量 PDF）

统一采用简洁学术配色（色盲友好调色板，如 Okabe-Ito），无标题遮挡，字号清晰，适配双栏会议论文排版：

- **`Fig1_Fairness_Metrics_by_SkinTone`（Proposal 必放主图）**：多面板分组柱状图/森林误差棒图（带 95% Bootstrap CI），横向对比 6 个模型在 FST I–II、III–IV、V–VI 三组上的 **Sensitivity、Realized Specificity 与 F1-score**，直观展示漏诊与误诊权衡及肤色落差。
    
- **`Fig2_ROC_and_Calibration_Curves`（Proposal 必放主图）**：左右双联图——左图展示代表模型（M1, M2, M3a, M3b, M4a, M4b）的整体 ROC 曲线（图例标明 AUC 与 95% CI）；右图展示整体及分肤色组校准曲线（Reliability Diagram，采用 5 等频分箱避免小样本锯齿，图例标明 Brier Score）。
    
- **`Fig3_Fairness_Gap_ForestPlot`（效应量与不确定性图）**：横向森林图，展示 6 个模型的 $\Delta\text{Sens}$ 与 $\Delta\text{F1}$ 点估计及 95% Bootstrap CI，标出 $x=0$ 虚线参考线，一眼看出哪些置信区间跨过 0。
    
- **`Fig4_Runtime_and_Tradeoff`（效率与组间耗时图）**：左右双联图——左图展示各模型“整体 ROC-AUC / F1 vs. 单张总耗时（对数轴）”权衡散点图；右图展示代表模型在不同肤色组间单张运行耗时的箱线图/小提琴图（标明 Kruskal-Wallis $p$ 值）。
    

## 8. 交付前自检清单

1. 核实 `outputs/predictions/` 中全部 OOF 文件行数严格等于 656，无 NaN，且概率严格在 `[0, 1]` 之间。
    
2. 核实 5 折外层测试折的总体实际特异度集中在 80% 附近（如 75%–85%），若严重偏离则排查阈值标定或过拟合问题。
    
3. 直接读取生成的全部 4 张 PNG 图，确认无文字重叠、截断或乱码。
    
4. 检查 `git status` 与暂存文件大小，确认未纳入 `ddi_data/`、`cache/` 或任何大于 5 MB 的文件，推送至私有仓库 `BME1323-Project`。