# `deliverables/` 资产瘦身 Step 2 执行报告（2026-12-28）

已按用户两次明确确认完成清理：
1. 第一轮清理未受 Git 跟踪的旧版本与缓存 **B1 + B2 + B3**（`49` 个文件，`15.91 MB`，及 `5` 个空目录）。
2. 第二轮按用户追加指令移除 `2026-12-16` 冻结归档目录 `deliverables/BME1323_FINAL/`（`154` 个文件，`31.25 MB`；其中 `153` 个在 Git 历史 `7cf636a` 中仍可随时回溯）。

`deliverables/` 当前仅保留 **`35` 个核心文件**：
- `deliverables/proposal/`（`17` 个，硬性保护未动）
- `deliverables/ieee/paper/` 及 `deliverables/ieee/paper.zip`（`13` 个）
- `deliverables/presentation/BME1323_Fairness_P2_C1_E1_EN.pptx` 与 `BME1323_8min_PPT大纲与讲稿_ZH.md`（`2` 个）
- `deliverables/BME1323_论文中文底稿_带图版.md`、`BME1323_答辩与统计问答手册_ZH.md`、`BME1323_项目说明与统计补足_ZH.md`（`3` 个）

## 一、汇总统计

- **累计删除文件数**：`203` 个（`49 + 154`）
- **累计逻辑释放空间**：`47.16 MB`（`15.91 MB + 31.25 MB`）
- **磁盘剩余空间变化**：第一轮 `+16.02 MB`，第二轮 `+31.57 MB`

## 二、五重自动化复核结果（全部 PASS）

详见同目录 [double_check_result.json](file:///d:/大三上/医学统计与数据分析/project/docs/cleanup_20261228/double_check_result.json)：

| 核验项 | 状态 | 实测结果 |
|---|---|---|
| Check 1 目标完成率 | PASS | B1+B2+B3 删除 `49 / 49`；`BME1323_FINAL/` 删除 `154 / 154`，残留 `0` |
| Check 2 白名单零误伤 | PASS | 最终保留 `35 / 35` 完好，缺失 `0`，字节变动 `0` |
| Check 3 核心入口可用性 | PASS | `node --check src/report/build_p2_slides.js` 返回 `0` |
| Check 4 零死链校验 | PASS | `main.tex` `9/9` 图片存在；中文底稿 `9/9` 图片存在 |
| Check 5 真实空间统计 | PASS | 逻辑释放 `47.16 MB`（`15.91 + 31.25 MB`） |
