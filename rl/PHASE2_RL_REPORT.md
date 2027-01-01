# Phase 2 轻量 Harness RL 实验报告（六组终极对照）

> 评测数据集：`eval/datasets/val.jsonl`（50 题：`BigCodeBench` 35 题 × 1 采样 + `SWE-smith` 15 题 × 4 采样 = **95 条轨迹**，`seed=42`，`train/val overlap=0`）。
> 统一复评口径：`temperature=0.3`，`top_p=0.7`，`enable_thinking=False`，`max_steps_bcb=15`，`max_steps_swe=25`，`p2p_limit=30`；全量 30 工具；B2 紧凑上下文基线（`B3` 与 `Exp 2 + Harness` 启用 `inline_skills=True, max_total_tokens=600k, compactor=6/70k`）；`Pass@1` 严格按 `sample_idx==0` 统计，多采样以无偏 `Avg@4` 为主指标；L3 Judge 为 `qwen3.6-flash`。

## 1. 训练实验与 SwanLab 归档

| 实验 | 算法预设 | 核心参数 | 有效更新步 / 有效组 | Sampler Checkpoint | SwanLab |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Exp 1** | Vanilla Harness GRPO（纯 `0/1` `pytest` Reward） | `lr=1e-4`, `steps=16`, `4×4`, 耗时 `1h41m`, ~¥20 | `14/16` 步 / `24/64` 组 (`37.5%`) | `trio://run_u1au8rxjzfy8/sampler_weights/exp1_grpo_b2-step-016` | [habupgqo](https://swanlab.cn/@Triumph992501001/triumph-agent-v7-rl/runs/habupgqo) |
| **Exp 2** | **DAPO + 软超长/循环过程惩罚** | `lr=3e-5`, `steps=16`, `4×4`, `max_cand=8`, `clip=0.8/1.28`, `soft_step=0.6`, 耗时 `2h23m` | `15/16` 步 / `35` 组 (`+46%`) | `trio://run_tv180ksspm61/sampler_weights/exp2_dapo_b2-step-016` | [r7bzf61a](https://swanlab.cn/@Triumph992501001/triumph-agent-v7-rl/runs/r7bzf61a) |

- **Exp 1 本地复评归档**：`eval/runs/20270101_152703_eval_exp1_grpo_step16_06d5b7/`
- **Exp 2 本地复评归档**：`eval/runs/20270101_181659_eval_exp2_dapo_step16_2e3ada/`
- **Exp 2 + Harness（纯复评，无额外训练）归档**：`eval/runs/20270101_193804_eval_exp2_dapo_step16_harness_63cf62/`（耗时 `30m22s`，复用 `Exp 2 step-016` Checkpoint + `B3` Harness 配置）

## 2. 六组实验量化对照总表（固定 `val.jsonl` 同口径）

### Overall（50 题 / 95 条轨迹）

| 指标 | B1: `qwen3.8-flash` | B2: `4B Base` | B3: `4B+Harness` | Exp 1: `GRPO s16` | Exp 2: `DAPO s16` | **Exp 2 + Harness** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pass@1 (`sample_idx==0`)** | 68.0% | 52.0% | 52.0% | 48.0% | 54.0% | **64.0%** (+12.0% vs B2) |
| **Avg@k（主指标，无偏）** | 57.5% | 41.0% | 44.2% | 34.7% | 39.0% | **50.5%** (+9.5% vs B2 / +6.3% vs B3) |
| **Pass@k** | 74.0% | 58.0% | 56.0% | 52.0% | 56.0% | **68.0%** (+10.0% vs B2) |
| **Max Steps 撞顶数** | 40 / 95 | 44 / 95 | 40 / 95 | **80 / 95 (84.2%)** | 39 / 95 | **30 / 95 (全场最低)** |
| **Avg Steps** | 16.08 | 16.62 | 16.15 | 20.68 | 16.34 | **15.74 (全场最低)** |
| **Avg Tokens** | 125.2k | 134.5k | 186.5k | 156.2k | 134.5k | **178.0k** (-4.6% vs B3) |
| **Infinite Loop Rate** | 0.0% | 7.4% | 6.3% | 1.1% | 7.4% | **6.3%** |
| **Missing Verify Rate** | 12.6% | 8.4% | 18.9% | 17.9% | 10.5% | **7.4% (全场最低)** |

### 分源明细（`BigCodeBench` 35×1 vs `SWE-smith` 15×4）

| 数据源 & 指标 | B1 | B2: `4B Base` | B3: `4B+Harness` | Exp 1: `GRPO s16` | Exp 2: `DAPO s16` | **Exp 2 + Harness** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BCB Pass@1** | 80.0% | 65.7% | 60.0% | 62.9% | 65.7% | **77.1%** (+11.4% vs B2 / +17.1% vs B3) |
| **BCB Avg Steps / Tokens** | 8.46 / 52.2k | 7.46 / 48.3k | 7.83 / 53.1k | 14.74 / 81.4k | **6.49 / 39.2k** | **6.94 / 42.6k** (-11.8% vs B2) |
| **BCB 撞顶数** | 5 / 35 | 5 / 35 | 6 / 35 | **32 / 35 (91.4%)** | 3 / 35 | **2 / 35 (全场最低)** |
| **BCB Missing Verify Rate** | 8.6% | 5.7% | 8.6% | 8.6% | 8.6% | **0.0%** |
| **SWE Pass@1 (`sample_idx==0`)** | 40.0% | 20.0% | 33.3% | 13.3% | 26.7% | **33.3%** (+13.3% vs B2) |
| **SWE Avg@4（主指标，无偏）** | 44.1% | 26.7% | 35.0% | 18.3% | 23.3% | **35.0%** (+8.3% vs B2, 追平 B3) |
| **SWE Pass@4** | 60.0% | 40.0% | 46.7% | 26.7% | 33.3% | **46.7%** (+6.7% vs B2, 追平 B3) |
| **SWE Avg Steps / Tokens** | 20.53 / 167.8k | 21.97 / 184.7k | 21.00 / 264.3k | 24.15 / 199.8k | 22.08 / 190.1k | **20.87 / 256.9k** (-2.8% vs B3) |
| **SWE 撞顶数** | 35 / 60 | 39 / 60 | 34 / 60 | 48 / 60 | 36 / 60 | **28 / 60 (全场最低)** |
| **SWE Infinite Loop Rate** | 0.0% | 10.0% | 10.0% | 1.7% | **5.0%** | **8.3%** |
| **SWE Missing Verify Rate** | 15.0% | 10.0% | 25.0% | 23.3% | 11.7% | **11.7%** (-53% vs B3) |

### L3 Badcase 与工具分布核验（治标更治本）

| 指标 | B1 | B2: `4B Base` | B3 | Exp 1: `GRPO s16` | Exp 2: `DAPO s16` | **Exp 2 + Harness** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`STRATEGY_LOOP`** | 16 | 37 | 36 | **58** | 37 | **32 (4B 最低)** |
| **`CODE_LOGIC`** | 18 | 15 | 17 | 4 | 19 | **13** |
| **`TOOL_PROTOCOL` / `ENV_ERROR`** | 6 / 1 | 3 / 0 | 0 / 0 | 0 / 0 | 2 / 0 | **1 / 0** |
| **`UNKNOWN`** | 0 | 1 | 0 | 0 | 0 | **1**（单条 API 400 中断） |
| **`create_task` 调用数** | 0 | 30 | 15 | **93 (3.1×)** | 3 | **0 (彻底归零)** |
| **`claim_task` 调用数** | 0 | 13 | 13 | **82 (6.3×)** | **0** | **0 (彻底归零)** |
| **`edit_file` / `glob` 调用数** | 136 / 86 | 212 / 103 | 258 / 129 | 123 / 7 | 221 / 100 | **233 / 137** |

> 注：`Exp 2 + Harness` 存在 `5/95` 条任务触发 `task_timeout_sec=300`（与 B2 `3/95`、B3 `4/95`、Exp 2 `4/95` 同属长程 SWE 跨组常态）、`0/95` 条触发 `BudgetHook`；另有 `2` 条 SWE 轨迹（`z6v81atu#1/#2`）因 `read_file` 读取 0 字节空 `__init__.py` 返回 `""` 触发网关 API 400（其中 `#1` 记为 `UNKNOWN`、`#2` 记为 `STRATEGY_LOOP`），均严格按不可篡改原则保留在分母中记为失败未重跑（根因已同步修复至主干 `tools/builtin.py`）。

## 3. 两个真实 Before / After Trajectory Diff

1. **`BigCodeBench/429#0`（根治拖延撞顶，省 80.5% Token）**：
   - **B2 Base**：失败，15 步撞顶 / `134,141` tokens；
   - **Exp 1 (`GRPO`)**：失败，15 步撞顶 / `86,168` tokens；
   - **Exp 2 (`DAPO`)**：**通过，仅 5 步 / `26,234` tokens**（较 B2 省 `-80.5%` token，较 Exp 1 省 `-69.6%` token）。
2. **`swesmith::oauthlib__oauthlib.1fd52536.combine_file__0mvyid7d#3`（SWE 长程任务提效提分）**：
   - **Exp 1 (`GRPO`)**：失败，25 步撞顶 / `199,191` tokens；
   - **Exp 2 (`DAPO`)**：**通过，17 步 / `147,172` tokens**（省 8 步 / `-52.0k` tokens）。

## 4. 核心工程结论（面试硬叙事）

1. **真实捕获并根治了多工具 Agent OS 上的 RL Reward Hacking**：
   - 在未裁剪的 30 工具 Agent OS 中，纯 `0/1` 结果 GRPO（Exp 1, `lr=1e-4`）导致模型疯狂调用无关的 `DAGTaskTool`（`create_task` `30→93`、`claim_task` `13→82`）拖满步数（撞顶率 `46.3%→84.2%`），`edit_file` 腰斩、`SWE Avg@4` 反而下跌 `-8.4%`；
   - **完全不硬编码禁工具名**，仅通过 **DAPO（Clip-Higher + Token-mean + 有界动态采样）+ 软超长/循环过程惩罚 + `lr=3e-5`**，Exp 2 自动把 `create_task` 压到 **`3`**、`claim_task` 压到 **`0`**（对齐强模型 `qwen3.8-flash`），`max_hits` 降至 `39/95`，`BCB` 用 **-18.7% Token** 保住 `65.7%` 最高分，`SWE infinite_loop_rate` 腰斩至 **`5.0%`**。
2. **RL 权重纪律 × Harness 工程协同实现 `1 + 1 > 2`（第 6 组关键验证）**：
   - 单独使用 `B3` Harness 会出现显著的 **Task-Horizon Tradeoff**：虽然 `SWE Avg@4` 涨到 `35.0%`，但 `BCB` 反而下跌 `-5.7%`（`65.7%→60.0%`），整体 `Missing Verify Rate` 飙升至 `18.9%`、`SWE` 平均 Token 暴增至 `264.3k`；
   - 将 **Exp 2 的干净行为权重** 与 **B3 Harness（`inline_skills` + 600k/compactor 6/70k）** 组合后（零额外训练成本），全面突破双方上限：
     - **`Overall Pass@1 = 64.0%`**（较 B2/B3 **`+12.0%`**，距 `qwen3.8-flash` 的 `68.0%` 仅差 `4.0%`）；
     - **`Overall Avg@k = 50.5%`**（较 B2 **`+9.5%`**、较 B3 **`+6.3%`**、较纯 Exp 2 **`+11.5%`**）；
     - **`BCB Pass@1 = 77.1%`**（反超 B3 **`+17.1%`**，距 `qwen3.8-flash` 仅差 1 题，且 **`Missing Verify Rate = 0.0%`**）；
     - **`SWE Avg@4 = 35.0% / Pass@4 = 46.7%`**（追平 B3 最高分，同时 **`Missing Verify Rate` 从 `25.0%` 腰斩至 `11.7%`**，`create_task`/`claim_task` **双双归零**，总撞顶数降至全场最低 **`30/95`**）。
   - *诚实边界*：`SWE` 仍受限于 16 步轻量训练对 30 道仓库题的曝光不足，单凭 16 步权重本身并未拉高 `SWE Avg@4`（纯 Exp 2 为 `23.3%`）；但**先用轻量 RL 把小模型的工具纪律与验证意识修干净，再用 Harness 释放长程上下文能力**，是小预算（几十元、零 Docker）下极具工程价值的协同范式。
