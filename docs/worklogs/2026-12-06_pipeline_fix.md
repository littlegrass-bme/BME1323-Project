# 2026-12-06 交叉验证与统计脚本修复记录

## 背景

Pilot 流程已经跑通，但三处方法学缺陷需要修：内层交叉验证的分层键被 sklearn 忽略、阈值标定用了线性插值分位数、统计表置信区间与多重比较不完整。同时把统计结果 JSON 升级为下游唯一数据源。

## 改动文件

### src/03_run_cv.py

1. 内层分层。原来把 StratifiedKFold 对象直接传给 cross_val_score / cross_val_predict，sklearn 内部用 y 重新划分，6 级联合分层键 strat_tr 不起作用。改为每个外折先 `inner_splits = list(inner.split(X_tr, strat_tr))`，把同一份索引列表同时传给两次调用。
   - 逐折断言：每个内层训练折与验证折都必须含全部 6 个分层。
   - 新增 RecordingSplits 与 assert_same_splits：记录 sklearn 实际消费的 split 对，与基准列表做 SHA1 摘要比对，不一致就抛错。负测试已验证：故意传仅按恶性分层的列表，守卫会触发。
   - 每个外折的 split 摘要写入 fold_params.json（inner_splits_digest），实测同一折在六个模型间一致。
   - inner_oof_probs.csv 增加 inner_fold 列。

2. 阈值标定。原做法 `np.quantile(p_benign, 0.80, method="linear")`，插值可能给出不存在的切点。改为在实测良性分数上枚举候选：降序取唯一值，逐点算实测特异度 `mean(p_benign < tau)`，在满足不低于 0.80 的候选中取最紧的一个（即实测特异度最接近 0.80 且不低于它）；若因重尾并列跳过了目标，则取最接近的可达值。并列记为阳性（p >= tau）已显式计入。
   - 返回值从 float 改为 dict：tau、实测特异度、切点并列良性数、目标的上下最近可达值、是否精确命中。
   - 主流程断言 `mean(p_benign < tau)` 与函数自报的实测特异度完全一致。
   - 逐折打印 tau_k、实测内部特异度、与目标的差、并列数、split 摘要。
   - TableS2 增列：实测内部特异度均值与范围、与 0.80 的最大绝对偏差、精确命中折数、并列总数、内层分层数。

### src/04_stats_analysis.py

1. 自助法补齐中间组。bootstrap_gap 原来只收集 Overall 与两个极端组，FST III-IV 落在 n/a。改为同时收集 5 项指标在 lo/mid/hi 三组与 Overall 的分布，Table1 四个 scope 全部有 95% CI。

2. Holm-Bonferroni。新增 holm_bonferroni，实现标准 step-down：升序排序、第 i 小乘以 (m-i+1)、running max 保证单调、上限 1.0。三个族：
   - family1_dsens_vvi_vs_iii：6 个模型 dSens 自助法 p（主族）
   - family2a_sens_3group：6 个模型三组敏感度卡方 p
   - family2b_spec_3group：6 个模型三组特异度卡方 p
   raw 与 Holm 双列并存，Table2 与 Table1 的 gap 行都标注所属族。

3. 单一数据源。stats_results.json 升级到 schema_version 2.0.0，新增 blocks：
   - provenance：n_boot、seed、样本与分层计数、自助法配置与可用重复数、阈值规则、多重比较族定义、指标定义
   - metrics[model][scope][metric]：point / ci95 / ci_method / n_boot / seed
   - gap[model]：dsens/df1/dauc/dbrier 的估计、ci95、raw p、以及 dSens 的 Holm p 与族名
   - group_tests：每个 p 同时带 p 与 p_holm、p_family
   - holm：三个族的成员表（含秩次与乘数）
   - 保留 point / gap / runtime 旧布局，06 与 08 不用改即可读取
   - validate_sidecar：写盘后逐项校验（每模型每 scope 5 项指标的有限点估计与有序 CI、点估计落在自身 CI 内、各族 m=6、Holm >= raw、Holm <= 1），失败即抛错

4. AUC 交叉校验。新增断言：rank-AUC 与 DeLong AUC 都必须与 sklearn roc_auc_score 在 5e-7 内一致（实测 1.11e-16）。DeLong 四个函数与 HEAD 逐字节相同（SHA1 比对通过）。

### src/05_robustness.py

1. 改为读取 stats_results.json。新增 load_stats 做 schema 前缀检查；tau80 规则的点估计与 CI 一律取自 sidecar，Table5 增列 AUC/Brier 及其 CI、dSens 的 CI 与 raw/Holm p、Metric source 标注。
2. 一致性断言：重算的 tau80 指标必须与 sidecar 完全相等，否则报错退出。
3. metrics 补齐 auc 与 brier（原来只有 sens/spec/f1，导致 KeyError）。

### README.md

更新协议描述（内层显式分层、经验 ROC 阈值、Holm 族、单一数据源），补上各步实测耗时。

## 实测验收（最终一次干净重跑）

- 03 耗时 67.5 s，04 与 05 依次 EXIT=0
- oof_probabilities.csv 3936 行，无 NaN，概率范围 0.000417-0.893070，每张图每模型恰好一次
- 实测总体特异度：M1 0.8000、M2 0.8289、M3a 0.8041、M3b 0.8103、M4a 0.8000、M4b 0.8206，全部在 0.75-0.85
- tau 变异系数：M1 0.0098、M2 0.0391、M3a 0.0497、M3b 0.0259、M4a 0.0311、M4b 0.0220，全部 < 0.10
- 逐折实测内部特异度全部为 0.8015（388 例良性，311/388），与 0.80 的偏差 +0.0015，是可达的最近值；每折并列良性数 1
- 内层 120 个（模型×外折×内折）验证折全部含 6 个分层，最小分层验证样本数 9
- Table1 无 n/a，四个 scope 五类指标 CI 全为数值
- dSens 与 Holm：M1 -0.322 [-0.506,-0.136] p 0.001/0.006；M2 -0.343 [-0.527,-0.178] p 0.001/0.006；M3a -0.260 [-0.448,-0.094] p 0.004/0.016；M3b -0.180 [-0.344,+0.005] p 0.043/0.129；M4a -0.008 [-0.195,+0.200] p 0.926/0.926；M4b -0.093 [-0.279,+0.112] p 0.364/0.728

## 结论变化

M3a 的 dSens 由 -0.177 [-0.383,+0.008] p=0.072 变为 -0.260 [-0.448,-0.094] p=0.004，CI 不再跨 0，Holm 后仍显著（0.016）。M3b 由 p=0.090 变为 0.043，但 Holm 后 0.129 不再显著。M1、M2 仍显著，M4a、M4b 仍不显著。

## 未解决项

- src/08_final_selfcheck.py 第 164 行硬编码「恰好 2 个模型三组敏感度 p<0.05」，修复后实际是 3 个（M1 0.0009、M2 0.0009、M3a 0.0105）。该文件本次不在改动范围内，需要主 agent 决定是否更新这条断言。
- outputs/tables/*.md 是 06 生成的镜像，本次未运行 06，仍然反映旧数值。06 由另一个 agent 负责，重跑后会自动刷新。
- cache/_baseline_20261206/ 未改动，可继续用于对比。
