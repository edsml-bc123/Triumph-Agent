"""PyTRIO Token-in / Token-out 推理适配器（实现 LLMClient Protocol）。

核心设计（对齐 Rondo-RL / SWE-Gym 最佳实践）：
1. 零 token-text-token 漂移：首轮通过 tokenizer.apply_chat_template 完整渲染，
   后续连续对话直接复用上一轮 (prompt_tokens + completion_tokens) 前缀，仅编码新增
   tool_response / user 消息并拼接，保证 100% 逐 token Prefix 连续；
2. 历史改写自愈：若 ContextCompactor 等组件改写/裁剪了历史消息，自动回退全量重编码，
   由 rl/trajectory.py 的前缀比对自动断链拆 Datum；
3. 完整解析 Qwen3.5 原生 XML `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`
   格式，并兼容 JSON 兜底；
4. 逐轮精确留存 (prompt_tokens, completion_tokens, logprobs)，供 GRPO / DAPO 零误差训练。
"""

from __future__ import annotations

import copy
import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import json_repair
import pytrio as trio

from client import LLMResponse, ToolCall, Usage

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", re.IGNORECASE)
_XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>([\s\S]*?)</function>", re.IGNORECASE)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?([\s\S]*?)\n?</parameter>", re.IGNORECASE)

_GEN_PROMPT_NO_THINK = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
_GEN_PROMPT_THINK = "<|im_start|>assistant\n<think>\n"


@dataclass
class TurnRecord:
    """单轮真实 token 级采样记录（供 rl/trajectory.py 构造 Datum）。"""

    prompt_tokens: List[int]
    completion_tokens: List[int]
    logprobs: List[float]
    text: str
    stop_reason: str = "stop"


def _build_param_schema_map(tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Dict[str, str]]:
    """提取 {tool_name: {param_name: json_schema_type}} 供 XML 参数安全类型转换。"""
    schema_map: Dict[str, Dict[str, str]] = {}
    for tool in tools or []:
        fn = tool.get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        props = (fn.get("parameters") or {}).get("properties") or {}
        schema_map[name] = {
            k: str(v.get("type", "string"))
            for k, v in props.items()
            if isinstance(v, dict)
        }
    return schema_map


def _coerce_param_value(raw_val: str, expected_type: Optional[str]) -> Any:
    """按 JSON Schema 类型安全转换 XML 参数文本值。"""
    stripped = raw_val.strip()
    if expected_type == "integer":
        try:
            return int(stripped)
        except ValueError:
            return raw_val
    if expected_type == "number":
        try:
            return float(stripped)
        except ValueError:
            return raw_val
    if expected_type == "boolean":
        low = stripped.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        return raw_val
    if expected_type in ("array", "object"):
        try:
            return json_repair.loads(stripped)
        except Exception:
            return raw_val
    return raw_val


def _strip_stop_tokens(text: str, stop_seqs: List[str]) -> str:
    cleaned = text
    changed = True
    while changed:
        changed = False
        for s in stop_seqs:
            if s and cleaned.endswith(s):
                cleaned = cleaned[: -len(s)]
                changed = True
    return cleaned


def parse_qwen_tool_calls(
    text: str,
    tools: Optional[List[Dict[str, Any]]] = None,
    stop_seqs: Optional[List[str]] = None,
) -> Tuple[str, List[ToolCall]]:
    """解析 Qwen3.5 回复中的 XML / JSON `<tool_call>` 并剥离 `<think>` 与停止符。"""
    cleaned = _strip_stop_tokens(text, stop_seqs or ["<|im_end|>"])
    cleaned = _THINK_BLOCK_RE.sub("", cleaned)

    schema_map = _build_param_schema_map(tools)
    tool_calls: List[ToolCall] = []

    for match in _TOOL_CALL_RE.finditer(cleaned):
        body = match.group(1).strip()
        if not body:
            continue

        xml_match = _XML_FUNC_RE.search(body)
        if xml_match:
            fn_name = xml_match.group(1).strip()
            params_block = xml_match.group(2)
            fn_schema = schema_map.get(fn_name, {})
            args: Dict[str, Any] = {}
            for pm in _XML_PARAM_RE.finditer(params_block):
                p_name = pm.group(1).strip()
                p_raw = pm.group(2)
                args[p_name] = _coerce_param_value(p_raw, fn_schema.get(p_name))
            tool_calls.append(
                ToolCall(
                    id=f"call_{uuid.uuid4().hex[:12]}",
                    name=fn_name,
                    arguments_raw=json.dumps(args, ensure_ascii=False),
                )
            )
            continue

        # 兜底兼容 JSON 格式 <tool_call>{"name": ..., "arguments": ...}</tool_call>
        try:
            parsed = json_repair.loads(body)
        except Exception:
            continue
        if isinstance(parsed, dict) and parsed.get("name"):
            raw_args = parsed.get("arguments", {})
            args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
            tool_calls.append(
                ToolCall(
                    id=f"call_{uuid.uuid4().hex[:12]}",
                    name=str(parsed["name"]),
                    arguments_raw=args_str,
                )
            )

    content = _TOOL_CALL_RE.sub("", cleaned).strip()
    return content, tool_calls


def _normalize_messages_for_template(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """确保 assistant.tool_calls[].function.arguments 为 dict（Qwen3.5 Jinja 模板硬要求）。"""
    normalized: List[Dict[str, Any]] = []
    for msg in messages:
        copied = copy.deepcopy(msg)
        if copied.get("role") == "assistant" and copied.get("tool_calls"):
            for tc in copied["tool_calls"]:
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    continue
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json_repair.loads(args) if args.strip() else {}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"_raw": parsed}
                    except Exception:
                        fn["arguments"] = {}
        normalized.append(copied)
    return normalized


def _messages_share_prefix(prev: List[Dict[str, Any]], curr: List[Dict[str, Any]]) -> bool:
    """判断 curr 是否是 prev 的纯后缀追加（未发生 Compaction / 历史改写）。"""
    if not prev or len(curr) <= len(prev):
        return False
    return all(prev[i] == curr[i] for i in range(len(prev)))


def _render_incremental_suffix(new_messages: List[Dict[str, Any]], enable_thinking: bool) -> str:
    """按 Qwen3.5 chat template 规则渲染新增 tool / user 消息及下一轮 generation prompt。"""
    parts: List[str] = []
    idx = 0
    while idx < len(new_messages):
        msg = new_messages[idx]
        role = msg.get("role")
        if role == "tool":
            # 连续 tool 消息合并在同一个 <|im_start|>user 块内（对齐官方 template）
            tool_blocks: List[str] = []
            while idx < len(new_messages) and new_messages[idx].get("role") == "tool":
                t_content = str(new_messages[idx].get("content", ""))
                tool_blocks.append(f"<tool_response>\n{t_content}\n</tool_response>")
                idx += 1
            parts.append("<|im_start|>user\n" + "\n".join(tool_blocks) + "<|im_end|>\n")
            continue
        content = str(msg.get("content", ""))
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        idx += 1

    parts.append(_GEN_PROMPT_THINK if enable_thinking else _GEN_PROMPT_NO_THINK)
    return "".join(parts)


class PyTRIOClient:
    """实现 LLMClient Protocol 的 PyTRIO Token-in / Token-out 采样客户端。"""

    def __init__(
        self,
        sampling_client: Any,
        tokenizer: Any,
        model_name: str = "Qwen/Qwen3.5-4B",
        max_tokens: int = 2048,
        default_temperature: float = 0.7,
        default_top_p: float = 0.9,
        enable_thinking: bool = False,
        record_no_tools: bool = False,
    ):
        self.sampling_client = sampling_client
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.default_temperature = default_temperature
        self.default_top_p = default_top_p
        self.enable_thinking = enable_thinking
        self.record_no_tools = record_no_tools

        self.turns: List[TurnRecord] = []
        self._last_messages_snapshot: List[Dict[str, Any]] = []
        self._last_full_tokens: List[int] = []
        self._last_ended_with_eos: bool = False
        self._stop_seqs = self._build_stop_sequences()
        self._eos_token_id: Optional[int] = getattr(tokenizer, "eos_token_id", None)
        self._newline_tokens: List[int] = [
            int(t) for t in tokenizer.encode("\n", add_special_tokens=False)
        ]

    def _build_stop_sequences(self) -> List[str]:
        candidates = [getattr(self.tokenizer, "eos_token", None), "<|im_end|>"]
        return list(dict.fromkeys(str(t) for t in candidates if t))

    def _encode_prompt(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        enable_thinking: bool,
        allow_incremental: bool = True,
    ) -> List[int]:
        """双轨编码：连续对话严格延续上一轮 token 前缀，历史被改写或上轮截断时回退全量 render。"""
        if (
            allow_incremental
            and self._last_ended_with_eos
            and self._last_full_tokens
            and _messages_share_prefix(self._last_messages_snapshot, messages)
        ):
            new_msgs = messages[len(self._last_messages_snapshot) :]
            # 如果上一轮最后是刚加入的 assistant 消息（含 tool_calls），跳过它直接编码后续 tool/user
            while new_msgs and new_msgs[0].get("role") == "assistant":
                new_msgs = new_msgs[1:]
            if new_msgs and all(m.get("role") in ("tool", "user") for m in new_msgs):
                prefix = list(self._last_full_tokens)
                prefix.extend(self._newline_tokens)
                suffix_text = _render_incremental_suffix(new_msgs, enable_thinking=enable_thinking)
                suffix_tokens = [int(t) for t in self.tokenizer.encode(suffix_text, add_special_tokens=False)]
                return prefix + suffix_tokens

        # 首轮、截断后或检测到 Compaction / 历史改写 -> 全量重渲染（后续由 trajectory.py 自动断链拆 Datum）
        norm_msgs = _normalize_messages_for_template(messages)
        prompt_text = self.tokenizer.apply_chat_template(
            norm_msgs,
            tools=tools or None,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        tokens = [int(t) for t in self.tokenizer.encode(prompt_text, add_special_tokens=False)]
        if not tokens:
            raise ValueError("Rendered prompt tokens are empty.")
        return tokens

    async def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        tool_choice: str = "auto",
        enable_thinking: Optional[bool] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        use_thinking = self.enable_thinking if enable_thinking is None else enable_thinking
        eff_temp = self.default_temperature if temperature is None else temperature
        eff_top_p = self.default_top_p if top_p is None else top_p
        eff_max_tokens = int(kwargs.get("max_tokens", self.max_tokens))
        effective_tools = None if tool_choice == "none" else tools
        should_record = bool(effective_tools) or self.record_no_tools

        prompt_tokens = self._encode_prompt(
            messages,
            tools=effective_tools,
            enable_thinking=use_thinking,
            allow_incremental=should_record,
        )
        sampling_params = trio.SamplingParams(
            max_tokens=eff_max_tokens,
            temperature=eff_temp,
            top_p=eff_top_p,
            stop=self._stop_seqs,
        )
        response = await self.sampling_client.sample_async(
            prompt=trio.ModelInput.from_ints(prompt_tokens),
            num_samples=1,
            sampling_params=sampling_params,
            return_text=True,
        )
        if not response.sequences:
            raise RuntimeError("PyTRIO sample_async returned empty sequences.")

        seq = response.sequences[0]
        comp_tokens = [int(t) for t in seq.tokens]
        logprobs = [float(lp) for lp in seq.logprobs]
        if len(comp_tokens) != len(logprobs):
            raise ValueError(
                f"PyTRIO token/logprob length mismatch: len(tokens)={len(comp_tokens)} != len(logprobs)={len(logprobs)}"
            )

        raw_text = seq.text if seq.text is not None else self.tokenizer.decode(comp_tokens, skip_special_tokens=False)
        stop_reason = str(seq.stop_reason or "stop")

        if should_record:
            self.turns.append(
                TurnRecord(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=comp_tokens,
                    logprobs=logprobs,
                    text=raw_text,
                    stop_reason=stop_reason,
                )
            )
            # 仅主策略调用更新前缀快照；仅当本轮正常以 EOS 结束时允许下一轮增量拼接
            self._last_messages_snapshot = copy.deepcopy(messages)
            self._last_full_tokens = prompt_tokens + comp_tokens
            self._last_ended_with_eos = (
                stop_reason != "length"
                and self._eos_token_id is not None
                and bool(comp_tokens)
                and comp_tokens[-1] == self._eos_token_id
            )

        content, tool_calls = parse_qwen_tool_calls(
            raw_text,
            tools=effective_tools,
            stop_seqs=self._stop_seqs,
        )
        if stop_reason == "length":
            finish_reason = "length"
        elif tool_calls:
            finish_reason = "tool_calls"
        else:
            finish_reason = "stop"

        return LLMResponse(
            content=content,
            finish_reason=finish_reason,
            tool_calls=tool_calls,
            usage=Usage(
                prompt_tokens=len(prompt_tokens),
                completion_tokens=len(comp_tokens),
                total_tokens=len(prompt_tokens) + len(comp_tokens),
            ),
            model=model or self.model_name,
            raw_response={"stop_reason": stop_reason},
        )
