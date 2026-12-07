# BME1323 公平性优化与方法改进事前实验协议

**锁定日期**：2026-12-07
**适用范围**：仅针对新增公平性改进实验（`src/fairness/` 与 `outputs/fairness/`），不修改既有冻结的 DDI（`outputs/tables/`）与 PAD-UFES-20（`outputs/pad/tables/`）结果。

---

## 一、候选方向优先级与文献依据

结合现有数据特征与关键文献，确定如下技术路线优先级：

1. **优先级 0（统计补齐与病谱混杂解析，必做）**
   - 依据：Daneshjou et al. (*Sci Adv*, 2022) 指出 DDI 深浅肤色间不仅存在皮肤背景差异，还伴随病种分布差异；PAD 年龄组间同样存在良性病种（`<50` 岁 76.7% 为 NEV，`≥65` 岁 94.8% 为 SEK）和恶性比例的陡峭梯度。
   - 动作：（1）补齐 PAD 既有六模型间 `ΔΔSpec` 直接配对检验，避免“一个显著、一个不显著”的间接比较谬误；（2）开展 DDI 共有恶性病种（8 种）分层与 PAD 良性病种（NEV/SEK）直接标化分析。

2. **优先级 1（公平性感知训练：A1 联合加权 / A2 Group DRO / A3 可微公平性惩罚，核心实验）**
   - 依据：Lin et al. (*Nat Commun*, 2023) 通过边际成对等机会约束降低医学影像亚组偏差并保持总体 AUC；Sagawa et al. (ICLR, 2020) 提出 Group DRO 直接优化最差子组风险。
   - 动作：保持冻结特征与线性分类头不变，仅改变训练目标函数，比较 `A0`（ERM 对照）、`A1`（群体×标签联合再加权，保持类内平衡而不扭曲整体患病率先验）、`A2`（在线指数梯度 Group DRO）与 `A3`（可微软率差惩罚：DDI 惩罚恶性预测均值的深浅组差，PAD 惩罚良性预测均值的三年龄组方差）。

3. **优先级 2（人口学感知分类与捷径审计：D1 / D2 / D3 / D4，对照实验）**
   - 依据：Pacheco & Krohling (*Comput Biol Med*, 2020) 与 MMF-Net (*Front Surg*, 2022)、PRISM (*Sci Rep*, 2026) 证明临床元数据融合可提高病变诊断准确率；但 Yang et al. (*Nat Med*, 2024) 警告医学影像模型可能利用人口学特征作为“捷径（shortcut）”，显式融合或放大偏差；同时 *Skin Res Technol* (2026) 指出非受控光照下 ITA 肤色估计在深肤色组不稳定。
   - 动作：设计四组递进对照：`D1` 仅人口学特征（量化捷径基线）、`D2` 图像特征+真实人工标注人口学拼接、`D3`（仅 DDI）基于冻结 ResNet50 特征在嵌套内层交叉拟合的三分类自动肤色概率融合（严禁用测试标签，评价始终按真实标注肤色）、`D4` 折内 PCA(32) 与人口学交互项。

4. **优先级 3（传统颜色对比度 M2 + 深度特征融合，消融实验）**
   - 动作：对 `M2`（36 维）与冻结 `M4a`/`M4b`（2048/768 维）在折内各自标准化后做块 L2 缩放拼接，内层 CV 选块权重比 `α` 与正则 `C`，检验手工颜色对比度是否提供深度特征之外的增量信息。

5. **暂不优先（方向 4：病灶分割与反事实肤色转换）**
   - 理由：两数据集均无像素级病灶分割金标准，此前基于对比度代理的裁剪预处理（P1–P3）已证实未超越 P0；反事实肤色生成可能篡改具有诊断意义的色素沉着特征，不符合本研究无外部数据增强原则。

---

## 二、事前锁定的超参数、工作点与统计推断规则

1. **交叉验证与防泄漏**：
   - DDI：沿用 `StratifiedKFold(5, shuffle=True, random_state=42)`（外层）× `StratifiedKFold(4, shuffle=True, random_state=42)`（内层），按 `skin_tone_malignant` 分层。
   - PAD：沿用 `final_locked_analysis.csv` 锁定的患者级 `outer_fold` 与 `inner_fold`，图像级训练后按 `lesion_key` 取算术平均。
   - 主工作点：统一调用 `src/thresholds.py::specificity_floor_cut(p_inner_benign, 0.80)` 标定冻结阈值；补充 `accuracy` 与 `sensitivity=0.80` 对齐结果。

2. **公平性与整体性能配对检验指标**：
   - DDI 主要关注恶性敏感度差值 `ΔSens (FST V–VI − I–II)`、三组最大绝对敏感度差 `|Gap_sens|` 与最差组敏感度 `Worst_sens`；PAD 主要关注良性特异度差值 `ΔSpec (≥65 − <50)`、三组最大绝对特异度差 `|Gap_spec|` 与最差组特异度 `Worst_spec`；两组同时保留完整 `Sens / Spec / Acc / F1 / AUC / Brier`。
   - 直接配对改进检验：对每项改进方案 `M_new` 相对基线 `M_base`，用同批重抽样索引（DDI 为 1,000 次图像级分层配对 Bootstrap，须注明缺 `patient_id` 局限；PAD 为 1,000 次患者级聚类分层配对 Bootstrap）计算：
     - 双重差分 `ΔΔ = Gap_new - Gap_base`
     - 绝对差距缩小量 `Δ|Gap| = |Gap_base| - |Gap_new|`（正值代表差距缩小）
     - 最差组性能提升 `ΔWorst = Worst_new - Worst_base`（正值代表最差组改善）
   - 整体 AUC 非劣效性界值（事前设定）：`δ = -0.020`（参考医学影像辅助分诊中常用 2 个百分点 AUC 容忍边界；若 `ΔAUC` 的 95% CI 下限 `> -0.020`，则支持整体判别力非劣效）。

3. **Holm-Bonferroni 检验族（事前定义）**：
   - `F_pad_existing_ddspec`：PAD 既有 5 个模型相对 M1 的 `ΔΔSpec`（m=5）。
   - `F_ddi_train_worst` / `F_ddi_train_absgap`：DDI 公平性训练（M2 与 M4a 各 3 种方法 A1–A3 相对 A0，m=6）。
   - `F_pad_train_worst` / `F_pad_train_absgap`：PAD 公平性训练（M4a 与 M4b 各 3 种方法 A1–A3 相对 A0，m=6）。
   - `F_demo_fusion_dd`：人口学融合（D2–D4 相对 D0，按数据集分族，DDI m=3，PAD m=4）。
   - `F_feat_fusion_auc` / `F_feat_fusion_gap`：传统+深度融合（M2+M4a、M2+M4b 相对各自纯深度基线，各 m=2）。
