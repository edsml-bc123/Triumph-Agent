"""L2 纯代码轨迹多维指标分析器（零 API 成本，抓效率问题与认知死锁）。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


_VERIFY_CMD_RE = re.compile(r"\b(?:pytest|unittest|python3?\s+-m\s+pytest|python3?\s+test)\b", re.IGNORECASE)
_CODE_EDIT_TOOLS = {"write_file", "edit_file"}
_ERROR_PREFIXES = ("Error:", "Error [", "Error executing", "Error reading", "Error writing", "Error editing")


class TrajectoryMetrics(BaseModel):
    """单条任务运行轨迹的确定性过程指标。"""

    total_steps: int = 0
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_sec: float = 0.0

    tool_call_count: int = 0
    tool_error_count: int = 0
    tool_error_rate: float = 0.0

    has_infinite_loop: bool = Field(
        default=False, description="连续 >= 2 次重复完全相同的 (tool_name, normalized_args) 调用"
    )
    missing_verify_step: bool = Field(
        default=False, description="修改过代码，但最后一次代码修改后从未执行测试验证命令"
    )
    redundant_step_ratio: float = Field(
        default=0.0, description="重复只读/完全相同工具调用占总工具调用的比例"
    )
    status: str = "unknown"


def _normalize_args(args: Dict[str, Any]) -> str:
    try:
        return json.dumps(args, ensure_ascii=False, sort_keys=True)
    except Exception:
        return str(args)


def _is_tool_error(output_preview: str) -> bool:
    s = (output_preview or "").lstrip()
    if any(s.startswith(p) for p in _ERROR_PREFIXES):
        return True
    if "Traceback (most recent call last):" in s:
        return True
    return False


def _is_verify_command(tool_name: str, args: Dict[str, Any]) -> bool:
    if tool_name != "bash":
        return False
    cmd = str(args.get("command", ""))
    return bool(_VERIFY_CMD_RE.search(cmd))


def analyze_trajectory(trajectory_path: Optional[Path], latency_sec: float = 0.0) -> TrajectoryMetrics:
    """解析 TrajectoryHook 落盘的 trajectory.jsonl，输出 L2 过程指标。"""
    metrics = TrajectoryMetrics(latency_sec=round(latency_sec, 3))
    if trajectory_path is None or not trajectory_path.exists():
        return metrics

    tool_calls: List[Tuple[str, str, Dict[str, Any], str]] = []
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    total_steps = 0
    status = "unknown"

    for raw_line in trajectory_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = event.get("event_type")
        data = event.get("data") or {}

        if etype == "LLMResponse":
            usage = data.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
            completion_tokens += int(usage.get("completion_tokens", 0) or 0)
            total_tokens += int(usage.get("total_tokens", 0) or 0)
        elif etype == "ToolExecution":
            tname = str(data.get("tool_name", ""))
            args = data.get("arguments") if isinstance(data.get("arguments"), dict) else {}
            norm = _normalize_args(args)
            out_preview = str(data.get("output_preview", ""))
            tool_calls.append((tname, norm, args, out_preview))
        elif etype == "TaskEnd":
            total_steps = int(data.get("total_steps", 0) or 0)
            if not total_tokens:
                total_tokens = int(data.get("total_tokens", 0) or 0)
            status = str(data.get("status", "unknown"))

    n_tools = len(tool_calls)
    n_errors = sum(1 for _, _, _, out in tool_calls if _is_tool_error(out))

    # 连续 >=2 次相同 (tool_name, args) 判定为死循环
    has_loop = False
    seen_calls: set[Tuple[str, str]] = set()
    redundant_count = 0
    prev_sig: Optional[Tuple[str, str]] = None
    last_edit_idx = -1
    last_verify_idx = -1

    for idx, (tname, norm, args, _) in enumerate(tool_calls):
        sig = (tname, norm)
        if prev_sig == sig:
            has_loop = True
        if sig in seen_calls:
            redundant_count += 1
        seen_calls.add(sig)
        prev_sig = sig

        if tname in _CODE_EDIT_TOOLS:
            last_edit_idx = idx
        if _is_verify_command(tname, args):
            last_verify_idx = idx

    missing_verify = last_edit_idx >= 0 and last_verify_idx < last_edit_idx

    metrics.total_steps = total_steps
    metrics.prompt_tokens = prompt_tokens
    metrics.completion_tokens = completion_tokens
    metrics.total_tokens = total_tokens or (prompt_tokens + completion_tokens)
    metrics.tool_call_count = n_tools
    metrics.tool_error_count = n_errors
    metrics.tool_error_rate = round(n_errors / n_tools, 4) if n_tools > 0 else 0.0
    metrics.has_infinite_loop = has_loop
    metrics.missing_verify_step = missing_verify
    metrics.redundant_step_ratio = round(redundant_count / n_tools, 4) if n_tools > 0 else 0.0
    metrics.status = status
    return metrics
