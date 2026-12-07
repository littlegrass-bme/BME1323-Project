# 仓库清理建议清单（保守保留，未执行永久删除）

为确保可复现性与审计追溯，以下历史过程文件或本地临时产物**暂未永久删除**，按风险等级给出处理建议供后续确认：

| 路径 | 类别与来源 | 当前状态 | 建议操作 | 原因说明 |
|---|---|---|---|---|
| `outputs/_run*.log`（13 个） | 早期脚本运行日志 | 未跟踪（`.gitignore` 已忽略） | **可安全删除**（本地清理） | 仅记录早期 14–39 号脚本终端输出，结果均已固化为 JSON/CSV |
| `outputs/figure_layout_check.txt` / `outputs/final_selfcheck.txt` | DDI 阶段自检文本 | 历史状态文件 | **保留或移入 `outputs/archive/`** | 体积极小（<10 KB），记录 DDI 冻结自检轨迹 |
| `src/20_dermacon_*.py` – `src/29_label_harmonisation_note.py` | 已终止 DermaCon 数据集脚本 | 已跟踪历史代码 | **建议保留（或后续移入 `src/archive_dermacon/`）** | 证明 DermaCon 因恶性仅 23 例而中止的科学依据，占空间极小 |
| `outputs/archive/dermacon/` | DermaCon 审计表（27 个） | 已归档，未删 | **建议保留** | 与上述脚本对应，作为淘汰候选数据集的可查证据 |
| `reports/archive/`（5 个旧报告） | 阶段性中文/英文过程报告 | 已从 `reports/` 归档移入 | **建议保留** | 保留各冻结节点原始记录；主报告已收敛至 `reports/BME1323_项目研究报告.md` |
| `docs/worklogs/` | 过程工作日志 | 历史文档 | **建议保留至期末提交后** | 便于撰写 1 月 9 日英文会议论文时回顾决策细节 |
| `cache/`、`ddi_data/`、`outputs/pad/predictions/*.csv`、`outputs/fairness/predictions/*.csv` | 原始数据、特征缓存与含患者编号的预测表 | 全部由 `.gitignore` 本地隔离 | **严禁上传，课程结束后可按需清理 `cache/`** | 保护图像版权与患者隐私，同时支持本地一键重跑统计检验 |
