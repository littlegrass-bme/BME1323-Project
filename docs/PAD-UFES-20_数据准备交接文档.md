# PAD-UFES-20 数据准备交接文档

**用途**：新对话直接读取本文件即可获取数据位置、规则与文件清单，无需重读全部核查过程。
**状态**：数据清洗与准备已完成并锁定，未做特征提取、模型训练与性能检验。
**锁定日期**：2026-12-06
**对应脚本**：`src/30_padufes_audit.py` 至 `src/39_padufes_acceptance.py`

---

## 一、本地数据路径

| 内容 | 路径 | 是否入库 |
|---|---|---|
| 原始图像（2298 张 PNG） | `cache/padufes/images/` | 否 |
| 官方元数据 | `cache/padufes/metadata.csv` | 否 |
| 图像逐图核查清单 | `cache/padufes/image_manifest.csv` | 否 |
| 近重复候选对 | `cache/padufes/duplicate_pairs.csv` | 否 |
| 含排除原因的完整表 | `cache/padufes/analysis_set_with_exclusions.csv` | 否 |
| **锁定分析集（逐图）** | `cache/padufes/final_locked_analysis.csv` | 否 |
| **锁定分析集（逐病变）** | `cache/padufes/final_locked_lesions.csv` | 否 |
| 64×64 缩略图矩阵 | `cache/padufes/thumb64.npy` | 否 |
| 下载归档 | `C:\Users\小草\Downloads\PAD-UFES-20.zip` | 否 |
| 解压副本 | `C:\Users\小草\Downloads\PAD-UFES-20\` | 否 |

`cache/` 已在 `.gitignore` 中，原始图像与患者级明细不会进入代码仓库。归档与解压副本可随时删除，`cache/padufes/images/` 已完整。

**数据来源**：Mendeley Data，DOI [10.17632/zr7vgbcyr2.1](https://doi.org/10.17632/zr7vgbcyr2.1)，CC BY 4.0，2020-07-07 发布。元数据 SHA-256 为 `14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527`。

---

## 二、Python 环境

实际运行解释器为 `E:\anaconda\python.exe`，Python 3.13.9。

| 包 | 版本 |
|---|---|
| pandas | 2.3.3 |
| numpy | 2.3.5 |
| Pillow | 12.2.0 |
| scikit-learn | 1.7.2 |
| scipy | 1.16.3 |
| matplotlib | 3.10.6 |
| torch | 2.12.0+cpu |

项目自带 conda 环境 `dmy39`（Python 3.9）缺少 pandas 与 scikit-learn，数据准备阶段未使用它。如需 GPU 训练，另行确认环境。

---

## 三、纳入排除规则

按顺序执行，每步计数见 `outputs/tables/PAD_Table4_Inclusion_Flow.csv` 与 `PAD_Table17_Duplicate_Adjudication.csv`。

| 步骤 | 规则 | 图像变化 |
|---|---|---:|
| P0 | 官方原始发布 | 2298 |
| P1 | 排除 ACK（癌前病变），留作敏感性分析 | −730 |
| P2 | 保留 BCC、SCC、MEL 为恶性，NEV、SEK 为良性 | 1568 |
| P3 | 剔除解码失败、空白帧（实际 0 张） | 1568 |
| P4 | 剔除字节重复与标签冲突 | −22 |
| P5 | 跨组年龄冲突患者移出年龄子组分析，保留在整体分类 | 1546（图像不变） |
| P6 | 生成嵌套交叉验证折号 | 1546 |

**P4 的细节**：全部 29 张重复排除中有 7 张属于 ACK，已在 P1 离场，所以肿瘤类只看到 22 张的净减少。这两套计数都对，前者按全部类别统计，后者按肿瘤类别统计。

**重复裁决规则**：

- 字节完全相同（MD5 一致）：保留一张；若同组诊断不一致，整组剔除。15 组中有 12 组是同图两诊断，例如 PAT_759 的病变 1433 标 NEV（良性）、病变 1538 标 BCC（恶性）。同一张照片不可能既是良性痣又是基底细胞癌，至少一行标注错误且无法判断错在哪行，故整组剔除。
- 近似重复：同一病变内的多角度拍摄保留（数据集的设计特征）；跨病变但同患者且诊断冲突的剔除；跨患者的无一例。

---

## 四、标签映射

| 原始诊断 | 二分类标签 | 说明 |
|---|---|---|
| BCC | 1（恶性） | 100% 活检证实 |
| SCC | 1（恶性） | 100% 活检证实，Bowen 病已并入此类 |
| MEL | 1（恶性） | 100% 活检证实 |
| NEV | 0（良性） | 24.6% 活检 |
| SEK | 0（良性） | 6.4% 活检 |
| ACK | 不纳入 | 癌前病变，留作敏感性分析 |

**参考标准的非对称性**：恶性 1089 张全部经活检，良性 479 张仅 75 张经活检（15.7%）。特异度偏低的原因中有一部分是良性参考标签本身的噪声，不能全部归因于模型误判。这一局限无法通过增加样本量解决，写讨论时必须注明。

---

## 五、年龄分组

**已锁定为 `<50`、`50-64`、`≥65`，不根据模型性能调整。**

**年龄冲突处理**：患者年龄以该患者肿瘤类记录的最大值为准（对应最近一次就诊）。跨组界且无法核实的患者移出年龄子组分析，保留在整体分类队列。

在肿瘤队列中，45 名患者有多条年龄记录，其中 **5 人跨越组界**：

| 患者 | 年龄范围 |
|---|---:|
| PAT_1304 | 55 至 77 |
| PAT_1648 | 31 至 61 |
| PAT_265 | 44 至 67 |
| PAT_439 | 36 至 66 |
| PAT_482 | 63 至 69 |

这 5 人移出后，年龄队列为 966 − 5 = 961 名患者。

早期版本曾误判为 13 人，原因是用全表（含已排除的 ACK 行）计算年龄跨度。这 8 名患者的第二个年龄只出现在 ACK 病变上，在肿瘤队列内年龄唯一，现已恢复。

---

## 六、最终样本量

| 队列 | 单位 | 合计 | 恶性 | 良性 |
|---|---|---:|---:|---:|
| 原始发布 | 图像 | 2298 | 1089 | 479 |
| 原始发布 | 病变 | 1891 | 833 | 414 |
| 原始发布 | 患者 | 1373 | — | — |
| **锁定分析集** | **图像** | **1546** | 1069 | 477 |
| **锁定分析集** | **病变** | **1236** | 823 | 413 |
| **锁定分析集** | **患者** | **966** | — | — |
| **年龄公平性队列** | **图像** | **1532** | 1065 | 467 |
| **年龄公平性队列** | **病变** | **1224** | 820 | 404 |
| **年龄公平性队列** | **患者** | **961** | — | — |

注意图像数与病变数不是同一单位。一个病变可含多张图像，所以良性 467 张图像对应 404 个病变。

各年龄组明细（见 `outputs/tables/PAD_Table24_Age_Groups_Locked.csv`）：

| 年龄组 | 图像 | 病变 | 患者 | 恶性病变 | 良性病变 | 恶性患者 | 敏感度 CI | 特异度 CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| <50 | 339 | 284 | 243 | 104 | 180 | 92 | 13.2 | 10.9 |
| 50-64 | 534 | 422 | 331 | 313 | 109 | 245 | 7.8 | 13.8 |
| ≥65 | 659 | 518 | 387 | 403 | 115 | 300 | 6.9 | 13.3 |

置信区间宽度为 Wilson 95%，按观测敏感度与特异度 0.80 计算。

---

## 七、划分文件与使用方式

### 文件

| 文件 | 内容 |
|---|---|
| `cache/padufes/final_locked_analysis.csv` | 逐图，含 `outer_fold`、`inner_fold`、`age_group`、`label` |
| `cache/padufes/final_locked_lesions.csv` | 逐病变，共 1236 行，含折号与标签 |

### 关键列

| 列 | 含义 |
|---|---|
| `patient_id` | 患者标识，**分组与聚类单位** |
| `lesion_id` | 病变编号，**仅在患者内唯一，不能单独用作键** |
| `lesion_key` | `patient_id + "\|" + lesion_id` 复合键，**病变唯一标识** |
| `img_id` | 图像文件名 |
| `label` | 1 恶性、0 良性 |
| `age` | 该图像记录时的年龄 |
| `patient_age` | 患者级年龄，取肿瘤记录最大值，**分组用这个** |
| `age_group` | `<50`、`50-64`、`>=65`、`excluded` |
| `in_age_analysis` | True 表示进入年龄子组分析 |
| `outer_fold` | 外层 5 折编号，`fold0` 至 `fold4` |
| `inner_fold` | 内层 4 折编号，`fold0` 至 `fold3` |
| `exclude_reason` | 在 `analysis_set_with_exclusions.csv` 中，`kept` 表示保留 |

### 使用时的强制约束

1. **`lesion_id` 不是全局唯一**。1641 个取值对应 1891 个患者-病变组合，86 个取值跨患者。任何分组、去重、合并必须用 `lesion_key`，不能用 `lesion_id`。
2. **患者是分组与聚类单位**。同一患者的所有图像与病变必须在同一折。划分已按患者生成，直接使用 `outer_fold` 与 `inner_fold` 即可。
3. **病变是评价单位，患者是统计聚类单位**。计算指标时先按 `lesion_key` 聚合，置信区间用患者级聚类 Bootstrap。
4. **年龄子组分析只用 `in_age_analysis == True` 的行**。整体分类实验用全部行。
5. **阈值标定**：以 80% 特异度为目标，在外层训练部分的内层折外预测上标定，原样套用到外层测试集和每个年龄组。不得在年龄组内部单独调阈值。
6. **多图聚合**：同一 `lesion_key` 内多张图像的概率取算术平均，标定与评价使用同一规则。

以上第 5、6 条在训练前固定，不得在看到结果后修改。

---

## 八、注意事项

**参考标准**：恶性类全部活检证实，良性类只有 15.7% 活检。特异度估计混杂参考标准噪声，讨论时必须注明。

**年龄梯度是混杂源**：三组恶性占比分别为 36.6%、74.2%、77.8%。老年组样本多且恶性比例高，模型在老年组表现更好可能只是因为见到了更多恶性肿瘤，不能全部归因为模型对不同年龄组的处理差异。

**肤色不能做三组分析**：Fitzpatrick 仅覆盖 57.8% 患者，且 FST 5 只有 10 张、FST 6 只有 1 张，FST V-VI 合计不足 10 个病变。可做 FST I-II 与 III-IV 两组次要对比，但须声明仅覆盖 57.8% 患者且存在选择偏倚，不得表述为 DDI 肤色结论的验证。

**已知标注错误**：12 组同图两诊断的病例已剔除，说明该数据集存在标注质量问题。剩余数据未做进一步人工复核。

**ACK 敏感性分析**：ACK 已从主分析排除，若要检验其对结论的影响，需另外构造包含 ACK 的版本。

---

## 九、结果表索引

| 表 | 内容 |
|---|---|
| `PAD_Table1_Provenance.csv` | 来源与 SHA-256 核验 |
| `PAD_Table2_Diagnostic_Biopsy.csv` | 各诊断的图像、病变、患者与活检数 |
| `PAD_Table3_Age_Distribution.csv` | 年龄段分布 |
| `PAD_Table4_Inclusion_Flow.csv` | 纳入排除流程 |
| `PAD_Table5_Age_Schemes.csv` | 五种候选年龄方案 |
| `PAD_Table6_CI_Projection.csv` | 各方案置信区间宽度 |
| `PAD_Table7_AgeConflict_Sensitivity.csv` | 年龄冲突三种规则敏感性 |
| `PAD_Table8_Split_Verification.csv` | 首版划分泄漏核查 |
| `PAD_Table9_TestSet_Projection.csv` | 首版测试集构成 |
| `PAD_Table10_Scheme_Ranking.csv` | 方案排序 |
| `PAD_Table11_AgeConflict_Locked.csv` | 四种年龄规则分组计数 |
| `PAD_Table12_Analysis_Cohorts.csv` | 队列定义 |
| `PAD_Table13_Nested_CV.csv` | 首版折构成（已废弃） |
| `PAD_Table14_Image_Manifest.csv` | 三层级样本量 |
| `PAD_Table15_Duplicate_Audit.csv` | 重复分类与处理 |
| `PAD_Table16_Image_Properties.csv` | 分辨率、像素统计、黑边 |
| `PAD_Table17_Duplicate_Adjudication.csv` | 逐组重复裁决明细 |
| `PAD_Table18_Final_Sample.csv` | 去重前后样本量 |
| `PAD_Table19_Final_Cohorts.csv` | 队列（953 人版本，已被 Table23 取代） |
| `PAD_Table20_Fold_Composition.csv` | 首版最终折构成 |
| `PAD_Table21_Final_Age_Groups.csv` | 年龄组（953 人版本，已被 Table24 取代） |
| **`PAD_Table22_Reconciliation.csv`** | **三处计数矛盾的核对** |
| **`PAD_Table23_Final_Locked_Counts.csv`** | **最终锁定样本量，按单位分行** |
| **`PAD_Table24_Age_Groups_Locked.csv`** | **最终锁定的年龄组明细** |

加粗的三张表是本阶段最终口径。Table19 与 Table21 为修正前版本，保留用于追溯，不作为实验依据。

图表：`outputs/figures/FigPAD1_Inclusion_Flow.png`（纳入排除流程）、`FigPAD2_Age_Distribution.png`（年龄分布与切点）。

---

## 十、验证方式

重新运行并核对断言：

```
E:\anaconda\python.exe src\39_padufes_acceptance.py
```

脚本输出 17 项断言，全部为 `True` 才算通过。断言覆盖：29 张排除数与肿瘤类净减 22 张的对账、跨组冲突恰为 5 人、年龄队列患者数等于总数减 5、年龄组各行合计与队列总数一致、患者不跨折、每折两类齐全、病变标签唯一、患者年龄唯一、无 ACK 残留、标签仅为 0 和 1。

任何一项失败，脚本以非零退出码结束并列出失败项。
