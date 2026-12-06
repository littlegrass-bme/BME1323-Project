# 仓库合规与交付自检（2026-12-06）

## 一、本次改了什么

| 文件 | 改动 | 规模变化 |
|---|---|---|
| `src/08_final_selfcheck.py` | 重写检查项：统计真源校验、Holm 完整性、阈值可达性、图幅裁切、中文报告对表、git 忽略策略 | 226 → 580 行，`check()` 调用点 34 → 75，实际执行 949 项断言 |
| `.gitignore` | 新增四个可再生预测中间件、DermaCon 审计产物、`cache/dermacon/` 的显式忽略规则 | 68 → 98 行 |
| `scripts/precommit_size_check.ps1` | 新增可再生预测文件名拦截与最大暂存 blob 打印，保留原有 5MB / 禁止路径 / 禁止扩展名逻辑 | 53 → 106 行 |
| `scripts/git-hooks/pre-commit` | 新建 POSIX shell 钩子，调用 PowerShell 闸门并透传退出码 | 新建，35 行 |
| `docs/worklogs/2026-12-06_repo_compliance.md` | 本文件 | 新建 |

未改动他人负责的文件（`src/03`、`src/04`、`src/05`、`src/06`、`reports/pilot_summary.md`、`outputs/figures/*`、`outputs/tables/Table*.csv`）。

## 二、自检脚本的四处实质修正

**1. 显著模型数不再硬编码。** 旧脚本断言“恰好 2 个模型通过三组敏感度卡方检验”，统计重跑后实际是 3 个。现在直接从 `stats_results.json` 读取每个模型的 p 值并逐条打印，再分两层断言：数量落在 1 到 6 之间，且显著集合等于 `{M1, M2, M3a}`。

实测值：

| 模型 | 三组敏感度卡方 p |
|---|---|
| M1 | 0.000926 |
| M2 | 0.000871 |
| M3a | 0.010511 |
| M3b | 0.063308 |
| M4a | 0.462761 |
| M4b | 0.604281 |

显著集合 `{M1, M2, M3a}`，与预期一致。

**2. 报告交叉核对改按中文。** 报告已由英文改为中文（当前实测 5273 个汉字，占全文 41.5%）。新增 `dedash()`，把 U+2212 减号与 U+2013 / U+2014 破折号统一归一为 ASCII `-` 再做子串匹配。该归一必须保留：脚本首次运行时报告里还有 U+2212 45 处、U+2013 64 处，不归一必然漏配；之后报告作者改用 ASCII 连字符，归一函数对现状无副作用，但对未来回退仍是保险。关键词改为「兆像素 / 分辨率」「相关系数 / Spearman」「变异系数」。旧脚本“不得出现英文小节标题”的断言已删除，替换为“中文占比达标”的正面断言。

**3. 新增五类检查。** 统计真源（`schema_version` 2.0.0、6 模型 × 4 层 × 5 指标共 120 个单元格的 `point` 有限且 `ci95` 有序并包住点估计、`point[]` 与 `metrics[].point` 一致）；Holm 三个家族 18 个检验的单调性与封顶，并用独立重算的 step-down 结果逐项比对；阈值可达性；四图 300 DPI 且最外 2 像素边框零暗像素；`.gitignore` 策略。

**4. 结构保留。** 仍是 `check(cond, msg)` 列表、打印 PASS/FAIL 正文、写 `outputs/final_selfcheck.txt`、任一失败即退出码 1。

## 三、`.gitignore` 的关键约束

`outputs/predictions/` 目录本身**不做**目录级忽略。一旦写了目录级规则，`!` 例外规则会失效，核心交付件 `oof_probabilities.csv` 就再也救不回来。因此四条规则全部写成显式单文件路径，并补一条 `!/outputs/predictions/oof_probabilities.csv` 作为语义声明。

实测（`git check-ignore -v --no-index`）：

| 路径 | 期望 | 实际命中规则 |
|---|---|---|
| `outputs/predictions/inner_oof_probs.csv` | 忽略 | `/outputs/predictions/inner_oof_probs.csv` |
| `outputs/predictions/oof_by_threshold.csv` | 忽略 | `/outputs/predictions/oof_by_threshold.csv` |
| `outputs/predictions/per_image_runtime.csv` | 忽略 | `/outputs/predictions/per_image_runtime.csv` |
| `outputs/predictions/fold_params.json` | 忽略 | `/outputs/predictions/fold_params.json` |
| `outputs/predictions/oof_probabilities.csv` | 不忽略 | `!/outputs/predictions/oof_probabilities.csv` |
| `ddi_data/`、`DermaCon_data/`、`cache/` | 忽略 | 对应目录规则 |
| `*.npy` | 忽略 | `*.npy` |
| `outputs/figures/*.png` | 不忽略 | 无匹配（保持可提交） |

有一个坑必须写下来：`git check-ignore` 对**已跟踪**文件默认返回“未忽略”，因为它直接跳过。四个文件当前都还在索引里，用普通模式查会全部误报为“未忽略”。必须加 `--no-index`，答案才只取决于忽略规则本身。自检脚本里用的就是 `--no-index`。

另有一个坑：`-v` 模式下命中 `!` 例外规则时退出码同样是 0，光看退出码会把“被例外”误判成“被忽略”。脚本因此解析规则文本，以是否以 `!` 开头作为最终判据。

## 四、提交前闸门的实测行为

`scripts/precommit_size_check.ps1` 在临时沙盒仓库中四种场景实测：

| 场景 | 结果 |
|---|---|
| 暂存集为空 | `staged set is empty`，退出 0 |
| 暂存 `outputs/predictions/fold_params.json` | 报 `regenerable prediction intermediate must not be committed`，退出 1 |
| 暂存 `cache/feat.npy` | 同时报禁止路径与禁止扩展名，退出 1 |
| 只暂存 `oof_probabilities.csv` 与 `README.md` | PASS，退出 0 |

每次均打印 `largest staged blob` 一行。PowerShell 5.1 兼容（无三元运算符、无 `??`、`5MB` 不写空格）。

`scripts/git-hooks/pre-commit` 用 `E:\Git\bin\sh.exe` 实测三次：空暂存集退出 0；在 `src/` 子目录调用仍能定位仓库根退出 0；闸门拦截时透传退出码 1 并打印 `commit blocked`。钩子不依赖文件可执行位，因为它由 Git 通过 `sh` 解释执行，且内部只调用显式的 `powershell -NoProfile -ExecutionPolicy Bypass -File`。

**尚未安装到 `.git/hooks`。** 当前 `.git/hooks` 只有 `.sample`，`core.hooksPath` 未设置，所以 5 MB 规则目前仍靠手动执行。安装命令（由主 agent 决定）：

```
cp scripts/git-hooks/pre-commit .git/hooks/pre-commit
```

## 五、阈值可达性与 Holm 的实测数字

**阈值可达性。** 30 个外层折全部通过。每个折的内部良性样本恒为 388 个（485 例良性 × 4/5）。

关键机制说明：`fold_params.json` 里的 `tau_k` 是 `round(tau, 6)` 存下来的，而实际特异度是用未取整的 `tau` 算的，所以拿 CSV 里的分数和 `tau_k` 做精确相等比较必然全部失败（实测 30/30 不相等，最近距离最大 4.9e-7）。正确判据是“某个观测到的良性分数四舍五入到 6 位小数后等于 `tau_k`”。按此判据 30/30 全部命中，且每折**恰好命中一个**分数，无并列歧义。

用命中的精确分数重算特异度：

- 与 0.80 的最大偏差 0.0015，远在 0.01 容差内（388 个样本一个计数就是 0.00258，所以这已经是分位数构造能达到的最好精度）
- 与 `fold_params.json` 记录值 `inner_specificity_at_tau` 的最大偏差 4.6e-05，来自记录值只保留 4 位小数

**Holm 单调性。** 三个家族各 6 个检验，共 18 项，全部满足 `p_holm >= p_raw` 且 `p_holm <= 1.0`。用独立实现的 step-down 重算，与记录值最大偏差为 0。

`family1`（ΔSens 落差）与 `family2a`（三组敏感度）在 Holm 校正后仍是 `{M1, M2, M3a}` 显著；`family2b`（三组特异度）校正后无一显著（最小 `p_holm` 为 M1 的 0.0665）。

**关于 337。** 全仓检索后确认：**337 不是任何有统计含义的计数**，它只作为文件哈希子串、`DDI_ID=337`、以及个别图像的宽/高像素值出现。真正的关键计数是 388（每折内部良性样本数，等于 M1 的 TN 计数）与 656 / 171 / 485。若后续文档想引用“337”，需要先确认来源，本工作区没有这个量。

## 六、自检实际结果

```
RESULT: FAIL (1 problems)
  - TableS5_Duplicate_Adjudication.md exists and is non-trivial
```

949 项断言中 948 项通过，1 项失败。失败项**不来自我负责的范围**：`src/12_duplicate_adjudication.py` 只产出 `TableS5_Duplicate_Adjudication.csv`，`.md` 由 `src/06_plot_figures.py` 的 `tables_to_markdown()` 统一生成，而该文件的标题映射表（第 334 至 342 行）目前只登记到 `TableS4_Disease_Label_Audit`，没有 `TableS5`。`src/06_plot_figures.py` 由其他 agent 负责，我未改动。

修复方式（需主 agent 转交 `06` 的负责人）：在 `src/06_plot_figures.py` 的标题映射中补一行 `"TableS5_Duplicate_Adjudication": "Table S5. Duplicate adjudication"`，然后重跑 `06`。同理，`TableS6_Duplicate_Negative_Control.csv` 与 `TableS7_Inclusion_Manifest_Summary.csv` 目前也只有 csv 无 md，但自检未对 S6/S7 断言，故未计入失败。

其余全部通过，包括中文报告对表（6 个模型 AUC、6 个 ΔSens 及其置信区间全部命中）、四图 300 DPI 与零暗像素边框、四张图的 PNG 与 PDF 齐全、三个审计 JSON 均可解析。

## 七、需要主 agent 执行的取消跟踪命令

四个文件当前仍在 Git 索引中。必须在 `.gitignore` 生效前先解除跟踪，否则已跟踪文件的改动仍会被 `git add -A` 收进提交。

以下四条命令**逐条执行**，`--cached` 保证只从索引移除、不删除工作区文件：

```
git rm --cached outputs/predictions/inner_oof_probs.csv
git rm --cached outputs/predictions/oof_by_threshold.csv
git rm --cached outputs/predictions/per_image_runtime.csv
git rm --cached outputs/predictions/fold_params.json
```

合计从索引移除 1,440,013 字节（643,682 + 647,560 + 117,923 + 30,848）。核心交付件 `oof_probabilities.csv`（239,567 字节，3,936 行）保持跟踪，不要对它执行上述命令。

执行后可用下面这条验证：应当没有任何输出。

```
git ls-files outputs/predictions/
```

预期只剩 `outputs/predictions/oof_probabilities.csv` 一行（外加其他 agent 新增的 `inclusion_manifest.csv`，若其决定跟踪）。

## 八、残留风险

1. **五个中间件在取消跟踪前仍会被提交。** `.gitignore` 只对未跟踪文件生效，索引里已有的四个文件不受影响。在跑完第七节命令之前，任何人执行 `git add -A` 都会把这四个文件重新暂存。这是当前最高优先级的风险。
2. **钩子未安装，5 MB 规则仍是手动纪律。** 需要主 agent 决定是否 `cp` 到 `.git/hooks`。即使安装，`--no-verify` 仍可绕过，且钩子只对本地提交生效，无法约束他人。
3. **`TableS5` 的 md 缺失**，依赖 `src/06_plot_figures.py` 补齐标题映射，不在我的写权限内。
4. **DermaCon 审计产物仍在增长。** 本次只为已知的 `dermacon_audit.json`、`DermaCon_Table0_Provenance.csv`、`outputs/_dermacon_disease_list.txt`、`cache/dermacon/` 写了显式规则。但 `outputs/tables/` 下这类文件在本次工作期间持续增加，收尾时已达到 11 个 `DermaCon_*.csv` 与 8 个 `dermacon_*.json`，其中只有 `DermaCon_Table0_Provenance.csv` 被忽略，其余**全部处于未忽略状态**。若决定一律不进远端，建议改为 `outputs/tables/dermacon_*.json` 与 `outputs/tables/DermaCon_*.csv` 通配，但这会连带影响 `DermaCon_Table1` 等可能想保留的文件，需主 agent 裁决。本次未擅自扩大范围。
5. **`.gitignore` 发生过并发覆盖，已修复。** 收尾阶段另一个 agent（DermaCon 相关工作）重写了 `.gitignore` 的补充数据集段落，把我加的两条规则（`dermacon_audit.json`、`DermaCon_Table0_Provenance.csv`）删掉了，自检立刻从 1 项失败变成 3 项失败。我按“保留对方新增内容、补回被删规则”的方式合并，现已恢复为 948 通过 / 1 失败。此事说明 `.gitignore` 是多方共享写的文件，**任何后续改动都应在提交前重跑 `08`**，否则忽略策略被悄悄削弱的可能很高。对方新增的 `cache/dermacon/`、`/outputs/_run2*.log`、`/outputs/_dermacon_disease_list.txt` 规则已保留。
6. **`fold_params.json` 被忽略后，自检脚本 [A] 与 [F] 依赖它。** 该文件在本地始终存在（只取消跟踪、不删文件），重跑流程也会重建，所以自检不受影响。但任何只克隆远端仓库的人拿不到该文件，自检会在 [A]/[F] 报缺失。这是“母版交付物 vs 可复现中间件”的取舍，与本次策略一致。
7. **自检的阈值可达性判据依赖 6 位小数的十进制表示。** 若将来 `03_run_cv.py` 改变 `tau_k` 的舍入位数，判据需同步调整，否则会误报不可达。判据已写在代码注释里。
