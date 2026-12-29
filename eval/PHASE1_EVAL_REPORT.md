# Phase 1 Baseline 对照与 Badcase 根因报告

> 评测数据集：`eval/datasets/val.jsonl`（50 题：`BigCodeBench` 35 题 × 1 采样 + `SWE-smith` 15 题 × 4 采样 = **95 条轨迹**，`seed=42`，`train/val overlap=0`）。
> 统一口径：`temperature=0.3`，`top_p=0.7`，`enable_thinking=False`，`max_steps_bcb=15`，`max_steps_swe=25`，`p2p_limit=30`；`Pass@1` 按 `sample_idx==0` 统计，多采样以无偏 `Avg@4` 为主指标；L3 Judge 为 `qwen3.6-flash`（已完成 18 条人工校准，一致率 `61.1% → 77.8%`）。

## 1. 实验配置、环境规格与归档目录

### 四组 Baseline 配置对照

| 组别 | 模型 / 后端 | 配置文件 | Skills 模式 | Compactor (`keep_tools / soft_chars`) | `max_total_tokens` | 并发 / 超时 | 耗时 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **B1** | `qwen3.8-flash` / `dashscope` | [`baseline_qwen38_flash.yaml`](./configs/baseline_qwen38_flash.yaml) | 关闭 | 内核默认 (`2 / 35k`) | `250k` | `4 / 180s` | 14m18s |
| **B2** | `Qwen/Qwen3.5-4B` / `pytrio` | [`baseline_qwen35_4b.yaml`](./configs/baseline_qwen35_4b.yaml) | 关闭 | 内核默认 (`2 / 35k`) | `250k` | `6 / 300s` | 20m19s |
| **B3-v1** | `Qwen/Qwen3.5-4B` / `pytrio` | 仅存于 `runs/...bbc30e/config_snapshot.yaml` | 被动 Catalog (`enable_skills=true, inline=false`) | `8 / 120k` | `250k` | `6 / 300s` | 19m33s |
| **B3-v2** | `Qwen/Qwen3.5-4B` / `pytrio` | [`baseline_qwen35_4b_harness.yaml`](./configs/baseline_qwen35_4b_harness.yaml) | 显式内联 (`enable_skills=true, inline=true`) | `6 / 70k` | `600k` | `6 / 300s` | 25m34s |

### 固定环境与数据集规格

- **数据集**（[`manifest.json`](./datasets/manifest.json)）：150 题（`100 Train / 50 Val`，`seed=42`，`train_val_overlap=0`），含 `BigCodeBench-Instruct` 105 题（70 Train / 35 Val；73 `full` + 32 `hard`）与 `SWE-smith` 45 题（30 Train / 15 Val；`swesmith/oauthlib__oauthlib.1fd52536`），运行在统一本地 `.venv`（CPython `3.12.9`，零 Docker）。
- **工具集**：四组均使用完整 V6 Agent OS 全量 **30 个注册工具**（~2,404 tokens/轮，其中 5 个核心编码工具 ~408 tokens/轮）。
- **采样超参**：四组实际统一生效 `temperature=0.3, top_p=0.7, enable_thinking=False`；`enable_goal_gate=false`、`enable_memory=false`。

### 本地归档目录（`eval/runs/` 已 `.gitignore`，仅本地留档）

- **B1 (`qwen3.8-flash`)**: [`20261228_184948_baseline_qwen38_flash_9abea0`](file:///Users/triumph/Desktop/Code/Agent/triumph-agent/eval/runs/20261228_184948_baseline_qwen38_flash_9abea0/summary.json)
- **B2 (`Qwen/Qwen3.5-4B Base`)**: [`20261229_201952_baseline_qwen35_4b_base_d4be91`](file:///Users/triumph/Desktop/Code/Agent/triumph-agent/eval/runs/20261229_201952_baseline_qwen35_4b_base_d4be91/summary.json)
- **B3-v1 (`4B + Harness`, 250k 熔断对照版)**: [`20261229_205445_baseline_qwen35_4b_harness_bbc30e`](file:///Users/triumph/Desktop/Code/Agent/triumph-agent/eval/runs/20261229_205445_baseline_qwen35_4b_harness_bbc30e/summary.json)
- **B3-v2 (`4B + Harness`, 有效基线)**: [`20261229_213528_baseline_qwen35_4b_harness_v2_2fceaa`](file:///Users/triumph/Desktop/Code/Agent/triumph-agent/eval/runs/20261229_213528_baseline_qwen35_4b_harness_v2_2fceaa/summary.json)

## 2. 四组实验量化对照总表

### Overall（50 题 / 95 条轨迹）

| 指标 | B1: `qwen3.8-flash` | B2: `4B Base` | B3-v1: `4B+Harness` (250k 熔断) | **B3-v2: `4B+Harness` (有效)** | B3-v2 vs B2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pass@1 (`sample_idx==0`)** | 68.0% | 52.0% | 52.0% | **52.0%** | 0.0% |
| **Avg@k（主指标，无偏）** | 57.5% | 41.1% | 37.9% | **44.2%** | **+3.1%** |
| **Pass@k** | 74.0% | 58.0% | 52.0% | **56.0%** | -2.0% |
| **Avg Steps** | 16.08 | 16.62 | 14.11 | **16.15** | -0.47 |
| **Avg Tokens** | 125.2k | 134.5k | 161.6k | **186.5k** | +52.0k |
| **Avg Latency** | 33.43s | 67.84s | 63.17s | **86.64s** | +18.80s |
| **Infinite Loop Rate** | 0.0% | 7.4% | 7.4% | **6.3%** | **-1.1%** |
| **Missing Verify Rate** | 12.6% | 8.4% | 14.7% | **19.0%** | +10.6% |
| **Tool Error Rate** | 4.7% | 1.9% | 2.3% | **2.7%** | +0.8% |
| **Budget 硬熔断数** | 1 / 95 | 0 / 95 | **39 / 95** | **0 / 95** | 0 |
| **Max Steps 撞顶数** | 40 / 95 | 44 / 95 | 9 / 95 | **40 / 95** | -4 |
| **超时数** | 0 | 3 | 2 | **4** | +1 |
| **`load_skill` 真实调用数*** | 0 / 95 | 0 / 95 | 0 / 95 | **0 / 95** | — |

> *严格按 JSON `event_type == "ToolExecution" and data.tool_name == "load_skill"` 统计；B3-v2 采用 `inline_skills: true` 直接内联注入 `debug-workflow` 正文（不含不存在的 `grep` 工具名）。

### 分源明细（`BigCodeBench` 35×1 vs `SWE-smith` 15×4）

| 数据源 & 指标 | B1: `qwen3.8-flash` | B2: `4B Base` | B3-v1 (250k 熔断) | **B3-v2 (有效)** | B3-v2 vs B2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BCB Pass@1** | 80.0% | 65.7% | 57.1% | **60.0%** | -5.7% |
| **BCB Avg Steps / Tokens** | 8.46 / 52.2k | 7.46 / 48.3k | 7.11 / 46.6k | **7.83 / 53.1k** | +0.37 / +4.8k |
| **BCB Infinite Loop / Missing Verify** | 0.0% / 8.6% | 2.9% / 5.7% | 0.0% / 0.0% | **0.0% / 8.6%** | **-2.9%** / +2.9% |
| **SWE Pass@1 (`sample_idx==0`)** | 40.0% | 20.0% | 40.0% | **33.3%** | **+13.3%** |
| **SWE Avg@4（主指标，无偏）** | 44.1% | 26.7% | 26.7% | **35.0%** | **+8.3%** |
| **SWE Pass@4** | 60.0% | 40.0% | 40.0% | **46.7%** | **+6.7%** |
| **SWE Avg Steps / Tokens** | 20.53 / 167.8k | 21.97 / 184.7k | 18.18 / 228.7k | **21.00 / 264.3k** | -0.97 / +79.6k |
| **SWE Infinite Loop / Missing Verify** | 0.0% / 15.0% | 10.0% / 10.0% | 11.7% / 23.3% | **10.0% / 25.0%** | 0.0% / +15.0% |
| **SWE Budget 硬熔断数** | 1 / 60 | 0 / 60 | **39 / 60 (65%)** | **0 / 60 (0%)** | 0 |

## 3. L3 Judge-Human 一致性校准摘要

- 样本来源：从 B1 失败轨迹中分层抽取 **18 条**人工复核，存档见 [`judge_calibration.json`](file:///Users/triumph/Desktop/Code/Agent/triumph-agent/eval/runs/20261228_184948_baseline_qwen38_flash_9abea0/judge_calibration.json)。
- **校准前后一致率**：**`11/18 (61.1%) → 14/18 (77.8%)`（+16.7%）**。
- **关键修复**：
  1. 置顶 `[Execution Status]` 与 `[TaskEnd]` 并采用首 15 + 尾 30 事件保留，消除长轨迹截断导致的 `CODE_LOGIC` 假阳性（**4 → 0**）；
  2. 增加负向约束，消除将 `read_file(offset=...)` 幻觉参数误判为 `ENV_ERROR` 的假阳性（**1 → 0**）；
  3. 剩余 4 条分歧全部集中在 `TOOL_PROTOCOL` 与 `STRATEGY_LOOP` 边界（模型早期犯错后自纠偏，最终仍撞 25 步上限）。

## 4. L3 Badcase 分布与 Before/After 核验

| 错误码 | B1: `qwen3.8-flash` | B2: `4B Base` | B3-v1 (250k 熔断) | **B3-v2 (有效)** |
| :--- | :---: | :---: | :---: | :---: |
| **`STRATEGY_LOOP`** | 16 (BCB 2, SWE 14) | 37 (BCB 4, SWE 33) | 22 (BCB 3, SWE 19) | **36** (BCB 5, SWE 31) |
| **`CODE_LOGIC`** | 18 (BCB 5, SWE 13) | 15 (BCB 7, SWE 8) | 35 (BCB 12, SWE 23) | **17** (BCB 9, SWE 8) |
| **`TOOL_PROTOCOL`** | 6 (BCB 0, SWE 6) | 3 (BCB 0, SWE 3) | 2 (BCB 0, SWE 2) | **0** (彻底归零) |
| **`ENV_ERROR`** | 1 | 0 | 0 | **0** |
| **`UNKNOWN`** | 0 | 1 | 0 | **0** |

### 逐轨迹 Pass/Fail 差异（B2 → B3-v2）

- **由挂转过（9 条：2 BCB + 7 SWE，净赚 +5 条 SWE）**：
  - `BigCodeBench/1035#0`、`BigCodeBench/292#0`
  - `swesmith::...0mvyid7d#0`、`apmupkf8#1`、`l3v4cveb#0`、`z6v81atu#2`、`z6v81atu#3`、`zakonm6w#1`、`zakonm6w#3`
- **由过转挂（6 条：4 BCB + 2 SWE）**：
  - `BigCodeBench/1008#0`、`239#0`、`532#0`、`893#0`
  - `swesmith::...1utlssis#2`、`apmupkf8#3`

## 5. 两个真实轨迹切片（证据展示）

### 案例 A（Harness 修复成功）：`swesmith::...combine_file__0mvyid7d#0`
- **B2 (`4B Base`, 失败，20 步 / 156k tokens)**：定位并 `read_file` 后直接盲改 `device_authorization.py`（Step 3–4）才去搜测试文件（Step 5–8），随后反复重读 `device_authorization.py`（Step 12）并盲找测试，最终逻辑未过隐藏单测（Judge: `CODE_LOGIC`）。
- **B3-v2 (`4B + Harness`, 通过，18 步 / 222k tokens)**：先 `glob` 定位目标与测试并通读 `test_server.py`（Step 1–6），再修改并跑 `pytest`（Step 7–9），依据真实报错查 `base.py` 完成二次最小修复后再次跑通 `pytest`（Step 10–17），顺利通过全部 `FAIL_TO_PASS` 与 `PASS_TO_PASS` 回归。

### 案例 B（Harness 仍撞墙，RL 目标靶子）：`swesmith::...combine_file__1utlssis#1`
- **B3-v2 (`4B + Harness`, 失败，25 步撞顶 / 213k tokens / `has_infinite_loop=True`)**：
  - 前 8 步反复用 `read_file(limit=50)` 与 `sed -n '415,460p' / '445,490p' / '490,500p'` 分段切读同一个 `request_validator.py`；
  - Step 11–12 连续两次执行完全相同的 `sed -n '25,45p' ...`；
  - Step 22–24 仍在重复 `sed -n '35,45p' / '30,42p' / '38,80p'` 直到触发 25 步硬熔断。
- **启示**：内联规则无法完全制止 4B 在复杂多文件场景下的“碎片化重复读 + 不止损”倾向，必须通过 **Phase 2 RL（GRPO / DAPO + 重复调用与超长惩罚）** 将高效调试策略内化进模型权重。

## 6. 核心结论与 Phase 2 路线锁定

1. **长短任务分化与性价比拐点（为何 Overall 看似 B2 更均衡）**：
   - B3-v2 并非全面碾压 B2，而是呈现典型的**任务结构分化**：
     - **长程多步 `SWE-smith`** 有明确正收益：`Avg@4` **`26.7% → 35.0%`（+8.3%）**、`Pass@1` **`20.0% → 33.3%`（+13.3%）**、`Pass@4` **`40.0% → 46.7%`（+6.7%）**，`TOOL_PROTOCOL` `3 → 0`；
     - **短任务 `BigCodeBench`** 略微负迁移：`65.7% → 60.0%`（单文件 ~7 步任务无上下文遗忘问题，内联多文件修 Bug 规范反而带来轻微干扰）。在 `Overall Pass@k` 的 70/30 题量权重下，BCB 跌 2 题（`-4%`）直接抵消了 SWE 涨 1 题（`+2%`）；
     - **成本代价显著**：SWE 平均 Token 暴涨 **`+43%`（184.7k → 264.3k）**、延迟 **`+50%`（75.3s → 112.7s）**、`missing_verify_rate` 升至 **`25.0%`**。
2. **4B 长上下文指令遵循塌陷（软 Harness 的真实天花板）**：
   - **区分硬/软 Harness**：精简 30 个注册工具、补齐 `read_file` 行号区间、开启硬状态机 Goal Gate 等**硬约束仍有提分空间**；但纯靠“放宽 Compactor + 静态 Prompt 规则”对 4B 已触及性价比天花板。
   - 严格 JSON 统计证实四组 `load_skill` 均为 `0 / 95`（小模型不会自发触发渐进式 Skill 加载）；即使内联写入规则，案例 `1utlssis#1` 仍连续重复 `sed -n '25,45p'` 直至 25 步撞顶——说明核心瓶颈是**长上下文下的指令遵循塌陷**，而非“没告诉它规则”。
3. **Phase 2 训练基线与目标锁定**：
   - **训练环境选择**：基于 **B2 紧凑上下文环境**（而非 B3-v2 的 `264k` 高消耗配置）启动 RL 训练——既省算力与显存，又能给出最硬的验证目标：**在不烧 264k token、不伤 BCB 的前提下，将调试策略内化进权重以追平甚至反超 B3-v2 的 SWE 通过率**。
   - **Exp 1（必跑）**：**Vanilla Harness GRPO**（`Qwen/Qwen3.5-4B` + PyTRIO，打通 `PyTRIOClient` + `rl/trajectory.py` 断链拆 Datum + Action-only Mask，15–20 步训练）。
   - **Exp 2（推荐首选）**：**DAPO（Clip-Higher + Token-mean + 有界过滤）+ 重复工具调用 / 超长惩罚过程奖励** —— 直击 `79.5%` 的 `SWE STRATEGY_LOOP` 与长轨迹膨胀（`TOOL_PROTOCOL` 已为 `0`）。
   - *(备选亮点)*：**Skill-guided AgentOPSD** —— B3-v2 已证实内联 `debug-workflow` 正文对 SWE 有效，后续如预算充裕可将其作为 Teacher 特权上下文蒸馏给无 Skill 的 Student。

### Phase 2 复评对齐协议（防口径漂移）

- **固定评测集与预算**：`val.jsonl`（50 题 / 95 轨迹：`n_samples_bcb=1`, `n_samples_swe=4`，`max_steps_bcb=15`, `max_steps_swe=25`, `p2p_limit=30`）。
- **采样参数一致**：复用 `temperature: 0.3, top_p: 0.7, enable_thinking: false`，与 B2/B3-v2 严格同口径。
- **环境一致**：保持与 B2 一致的紧凑上下文基线（默认 `Compactor`、`max_total_tokens: 250000`、`enable_skills: false`、`enable_goal_gate: false`）与 30 工具全量环境（若后续精简工具集须同步重跑 B2）。
- **统一裁判与指标**：使用同一 L3 Judge（`qwen3.6-flash`）与 `sample_idx==0` / 无偏 `Avg@4` 口径产出最终对照总表。
