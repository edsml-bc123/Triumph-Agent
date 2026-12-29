"""L3 LLM-as-a-Judge 失败归因器（4 层短路漏斗 Rubric + CoT-first + 噪音清洗）。

严格顺序（借鉴淘宝 CNT 漏斗，任一层命中即定位为主因并短路）：
1. ENV_ERROR     — 环境/数据/导入隔离异常（记 N/A 剔除，不污染分母）
2. TOOL_PROTOCOL — 工具格式畸变、参数错、幻觉工具名
3. STRATEGY_LOOP — 死循环探索、漏跑测试过早交卷、上下文失忆
4. CODE_LOGIC    — 流程正常，但代码实现/修复逻辑未通过隐藏单测
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Optional

import json_repair
from pydantic import BaseModel, Field

from client import LLMClient

from .metrics import TrajectoryMetrics
from .verifier import VerifyResult


class BadcaseCategory(str, Enum):
    """4 层短路漏斗 Badcase 枚举码。"""

    ENV_ERROR = "ENV_ERROR"
    TOOL_PROTOCOL = "TOOL_PROTOCOL"
    STRATEGY_LOOP = "STRATEGY_LOOP"
    CODE_LOGIC = "CODE_LOGIC"
    UNKNOWN = "UNKNOWN"


class JudgeResult(BaseModel):
    """CoT-first 结构化归因输出（rationale 必须在 error_code 之前）。"""

    rationale: str = Field(..., description="先摘录轨迹中的原文证据与推理过程")
    error_code: BadcaseCategory = Field(..., description="命中的首个短路漏斗枚举码")
    evidence_step: Optional[int] = Field(default=None, description="最关键证据所在的步骤号（可选）")
    judge_model: str = Field(default="", description="执行归因的 Judge 模型名")


_JUDGE_SYSTEM_PROMPT = """你是一名严谨的 Coding Agent 失败轨迹归因裁判。
请严格按以下「4 层短路漏斗 Rubric」**从上到下**逐层判定，**一旦某层命中立即短路输出该枚举码**，不要越层归因：

1. `ENV_ERROR`：仅限底层沙箱崩溃、预装环境缺包、导入路径隔离失败或数据集补丁异常（非模型自身能力问题）。
   - **负向约束**：若 `[L1 Verifier]` 未报环境异常，且模型只是传入了不存在的工具参数（如 `unexpected keyword argument 'offset'`）、`old_text not found` 或读错不存在的文件路径，**严禁**归入 `ENV_ERROR`！
2. `TOOL_PROTOCOL`：工具调用 JSON 解析畸变、幻觉不存在的工具名、**传入工具 Schema 不存在的参数（如 `unexpected keyword argument`）**、触发沙箱/权限拦截、或核心编辑工具 `edit_file` 反复因 `old_text not found` 失败导致无法写入修复。
   - **负向约束**：仅因代码运行时的 `AssertionError` / `AttributeError` / 单测失败，或一次无伤大雅的小路径探查错误且后续已正常纠偏，**不要**归入 `TOOL_PROTOCOL`。
3. `STRATEGY_LOOP`：工具调用协议本身基本正常，但出现以下任一策略级问题：
   - **撞步数上限强制熔断**（见顶部 `[Execution Status]` 中 `hit_max_steps=True` 或 `[TaskEnd]` 中 `status=failed` 且未收敛）；
   - **任务超时强行终止**（见顶部 `[Execution Status]` 中 `timed_out=True`）；
   - 连续死循环重复调用相同工具与参数（`has_infinite_loop=True`）；
   - 改完代码未运行测试就过早交卷（`missing_verify_step=True`）；
   - 明显搜错模块/上下文失忆导致无法收敛。
4. `CODE_LOGIC`：**仅当 Agent 未撞步数上限、未超时且正常主动交卷（`hit_max_steps=False`、`timed_out=False` 且 `status=success`）**，工具使用与验证流程均合理，但最终代码实现/Bug 修复逻辑未通过外部隐藏单测。

【硬性输出格式要求】
必须只输出一个合法 JSON 对象，且 **`rationale` 字段必须排在 `error_code` 字段之前**（先引用顶部终态与轨迹原文证据，再下结论）：
```json
{
  "rationale": "摘录关键工具调用/终态/报错原文并说明为何在第 N 层短路...",
  "error_code": "ENV_ERROR | TOOL_PROTOCOL | STRATEGY_LOOP | CODE_LOGIC",
  "evidence_step": 3
}
```"""


def format_clean_trajectory(
    trajectory_path: Optional[Path],
    verifier_result: VerifyResult,
    metrics: Optional[TrajectoryMetrics] = None,
    max_steps: Optional[int] = None,
    timed_out: bool = False,
    head_events: int = 15,
    tail_events: int = 30,
) -> str:
    """清洗 trajectory.jsonl：置顶结构化终态摘要（永不截断），中间事件首尾保留。"""
    lines: list[str] = [
        f"[L1 Verifier Summary]: {verifier_result.summary}",
        f"[L1 Verifier env_error]: {verifier_result.env_error}",
        f"[L1 Verifier Output Tail]:\n{verifier_result.stdout_tail[:1200]}",
    ]

    if metrics is not None:
        step_str = f"{metrics.total_steps}/{max_steps}" if max_steps is not None else str(metrics.total_steps)
        hit_max = (max_steps is not None and metrics.total_steps >= max_steps and metrics.status != "success")
        lines.append(
            f"[Execution Status]: status={metrics.status}, steps={step_str}, "
            f"hit_max_steps={hit_max}, timed_out={timed_out}, "
            f"has_infinite_loop={metrics.has_infinite_loop}, "
            f"missing_verify_step={metrics.missing_verify_step}, "
            f"tool_errors={metrics.tool_error_count}/{metrics.tool_call_count}"
        )
    elif timed_out:
        lines.append(f"[Execution Status]: timed_out={timed_out}")

    if trajectory_path is None or not trajectory_path.exists():
        lines.append("--- Cleaned Agent Trajectory ---")
        lines.append("(no trajectory file recorded)")
        return "\n".join(lines)

    step = 0
    middle_events: list[str] = []
    task_end_line: Optional[str] = None
    for raw_line in trajectory_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            event = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        etype = event.get("event_type")
        data = event.get("data") or {}

        if etype == "StepStart":
            step = int(data.get("step", step + 1))
        elif etype == "LLMResponse":
            content = str(data.get("content", "")).strip()
            tcs = data.get("tool_calls") or []
            if content:
                middle_events.append(f"[Step {step}][Assistant]: {content[:300]}")
            if tcs:
                names = [f"{tc.get('name')}({str(tc.get('arguments', ''))[:200]})" for tc in tcs]
                middle_events.append(f"[Step {step}][ToolCalls]: " + "; ".join(names))
        elif etype == "ToolExecution":
            tname = str(data.get("tool_name", ""))
            out = str(data.get("output_preview", "")).strip()
            middle_events.append(f"[Step {step}][ToolResult:{tname}]: {out[:500]}")
        elif etype == "TaskEnd":
            task_end_line = (
                f"[TaskEnd]: status={data.get('status')} steps={data.get('total_steps')} "
                f"error={data.get('error')}"
            )

    if task_end_line is not None:
        lines.append(task_end_line)

    lines.append("--- Cleaned Agent Trajectory ---")
    total_mid = len(middle_events)
    if total_mid <= head_events + tail_events:
        lines.extend(middle_events)
    else:
        omitted = total_mid - head_events - tail_events
        lines.extend(middle_events[:head_events])
        lines.append(f"... (omitted {omitted} middle events to preserve head & tail) ...")
        lines.extend(middle_events[-tail_events:])

    return "\n".join(lines)


async def judge_failure(
    judge_client: LLMClient,
    trajectory_path: Optional[Path],
    verify_result: VerifyResult,
    task_id: str,
    judge_model: str = "qwen3.6-flash",
    temperature: float = 0.1,
    metrics: Optional[TrajectoryMetrics] = None,
    max_steps: Optional[int] = None,
    timed_out: bool = False,
) -> JudgeResult:
    """对单条失败轨迹执行 L3 4 层短路漏斗归因。"""
    # 若 L1 Verifier 已标记 env_error，直接短路返回 ENV_ERROR（零 API 消耗）
    if verify_result.env_error:
        return JudgeResult(
            rationale=f"L1 Verifier 直接检测到环境/导入隔离异常: {verify_result.summary}",
            error_code=BadcaseCategory.ENV_ERROR,
            evidence_step=None,
            judge_model="rule_short_circuit",
        )

    cleaned = format_clean_trajectory(
        trajectory_path,
        verify_result,
        metrics=metrics,
        max_steps=max_steps,
        timed_out=timed_out,
    )
    user_content = f"任务 ID: {task_id}\n\n{cleaned}\n\n请按 4 层短路漏斗输出归因 JSON。"

    response = await judge_client.chat_completion(
        messages=[
            {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        model=judge_model,
        temperature=temperature,
        top_p=0.9,
        tool_choice="none",
        enable_thinking=False,
    )

    raw_text = (response.content or "").strip()
    try:
        parsed = json_repair.loads(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Judge 返回非 JSON 对象: {raw_text[:200]}")
        code_raw = str(parsed.get("error_code", "UNKNOWN")).strip().upper()
        try:
            code = BadcaseCategory(code_raw)
        except ValueError:
            code = BadcaseCategory.UNKNOWN
        ev_step = parsed.get("evidence_step")
        if not isinstance(ev_step, int):
            ev_step = None
        rationale = str(parsed.get("rationale", "")).strip() or raw_text[:400]
        return JudgeResult(
            rationale=rationale,
            error_code=code,
            evidence_step=ev_step,
            judge_model=judge_model,
        )
    except Exception as exc:
        return JudgeResult(
            rationale=f"Judge 解析失败 ({exc}): {raw_text[:300]}",
            error_code=BadcaseCategory.UNKNOWN,
            evidence_step=None,
            judge_model=judge_model,
        )
