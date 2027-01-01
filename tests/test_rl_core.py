"""V7 Phase 2 核心单元测试（零 API 消耗）：覆盖 XML 解析、前缀连续性、断链拆 Datum 与右移对齐。"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

from client import LLMClient
from rl import (
    PyTRIOClient,
    TurnRecord,
    build_chains,
    chains_to_dapo_items,
    chains_to_grpo_datums,
    compute_group_advantages,
    parse_qwen_tool_calls,
)


_SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer"},
                    "verbose": {"type": "boolean"},
                },
                "required": ["path"],
            },
        },
    }
]


class _FakeTokenizer:
    eos_token = "<|im_end|>"
    eos_token_id = 99

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tools: Any = None,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        # 严格校验 Qwen3.5 Jinja template 对 arguments 为 dict 的要求
        for m in messages:
            for tc in m.get("tool_calls") or []:
                assert isinstance(tc["function"]["arguments"], dict)
        parts = [f"{m['role']}:{m.get('content', '')}" for m in messages]
        return "|".join(parts) + "|<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        # 确定性字节级假编码，保留可检验的严格前缀性质
        return [ord(ch) % 90 + 1 for ch in text]

    def decode(self, tokens: List[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(t) for t in tokens)


class _MockSamplingClient:
    def __init__(self, responses: List[tuple[List[int], List[float], str, str]]):
        self._responses = list(responses)
        self.calls: List[List[int]] = []
        self.params: List[Any] = []

    async def sample_async(self, prompt: Any, num_samples: int = 1, sampling_params: Any = None, return_text: bool = True) -> Any:
        self.calls.append(list(prompt.to_ints()))
        self.params.append(sampling_params)
        tokens, logprobs, text, stop_reason = self._responses.pop(0)
        return SimpleNamespace(
            sequences=[
                SimpleNamespace(
                    tokens=tokens,
                    logprobs=logprobs,
                    text=text,
                    stop_reason=stop_reason,
                )
            ]
        )


def test_parse_qwen_xml_tool_calls_and_type_coercion() -> None:
    raw = (
        "<think>\n先读文件\n</think>\n\n"
        "我先查看源码。\n"
        "<tool_call>\n"
        "<function=read_file>\n"
        "<parameter=path>\nsrc/app.py\n</parameter>\n"
        "<parameter=limit>\n50\n</parameter>\n"
        "<parameter=verbose>\ntrue\n</parameter>\n"
        "</function>\n"
        "</tool_call><|im_end|>"
    )
    content, tcs = parse_qwen_tool_calls(raw, tools=_SAMPLE_TOOLS)
    assert content == "我先查看源码。"
    assert len(tcs) == 1
    assert tcs[0].name == "read_file"
    args = json.loads(tcs[0].arguments_raw)
    assert args == {"path": "src/app.py", "limit": 50, "verbose": True}


def test_parse_qwen_json_fallback_and_plain_text() -> None:
    raw_json = '<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call>'
    content, tcs = parse_qwen_tool_calls(raw_json, tools=_SAMPLE_TOOLS)
    assert content == ""
    assert len(tcs) == 1 and tcs[0].parse_arguments() == {"path": "a.py"}

    plain_content, plain_tcs = parse_qwen_tool_calls("<think></think>已完成修复。<|im_end|>")
    assert plain_content == "已完成修复。"
    assert plain_tcs == []


@pytest.mark.asyncio
async def test_pytrio_client_protocol_prefix_and_compaction_break() -> None:
    tok = _FakeTokenizer()
    mock_sc = _MockSamplingClient(
        [
            ([10, 11, 99], [-0.1, -0.2, -0.05], "<tool_call><function=read_file><parameter=path>a.py</parameter></function></tool_call><|im_end|>", "stop"),
            ([20, 21, 99], [-0.3, -0.4, -0.05], "done<|im_end|>", "stop"),
            ([30, 31], [-0.5, -0.6], "after compact", "stop"),
        ]
    )
    client = PyTRIOClient(sampling_client=mock_sc, tokenizer=tok)
    assert isinstance(client, LLMClient)

    msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "fix bug"},
    ]
    r1 = await client.chat_completion(msgs, tools=_SAMPLE_TOOLS)
    assert r1.has_tool_calls and r1.tool_calls[0].name == "read_file"

    # 连续追加 assistant + tool 消息 -> 必须严格延续上一轮 prompt + completion 前缀
    msgs.append(
        {
            "role": "assistant",
            "content": r1.content,
            "tool_calls": [{"id": r1.tool_calls[0].id, "type": "function", "function": {"name": "read_file", "arguments": r1.tool_calls[0].arguments_raw}}],
        }
    )
    msgs.append({"role": "tool", "tool_call_id": r1.tool_calls[0].id, "content": "print(1)"})
    r2 = await client.chat_completion(msgs, tools=_SAMPLE_TOOLS)
    assert not r2.has_tool_calls and r2.content == "done"

    # 模拟 Compaction 改写历史消息 -> 自动回退重编码（前缀断裂）
    compacted_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "SUMMARY_OF_HISTORY"},
    ]
    await client.chat_completion(compacted_msgs, tools=_SAMPLE_TOOLS)

    chains = build_chains(client.turns)
    assert len(chains) == 2  # 前 2 轮合并为 1 链，Compaction 后另起 1 链
    assert chains[0].num_action_tokens == 6  # [10,11,99] + [20,21,99]
    assert chains[1].num_action_tokens == 2  # [30,31]


def test_build_chains_merge_split_and_right_shift_alignment() -> None:
    # 连续 3 轮 -> 合并为 1 条 Datum
    t1 = TurnRecord(prompt_tokens=[1, 2, 3], completion_tokens=[10, 11], logprobs=[-0.1, -0.2], text="a")
    t2 = TurnRecord(prompt_tokens=[1, 2, 3, 10, 11, 4, 5], completion_tokens=[12], logprobs=[-0.3], text="b")
    t3 = TurnRecord(prompt_tokens=[1, 2, 3, 10, 11, 4, 5, 12, 6], completion_tokens=[13, 14], logprobs=[-0.4, -0.5], text="c")
    # 第 4 轮模拟 Compaction 断链 -> 独立第 2 条 Datum
    t4 = TurnRecord(prompt_tokens=[99, 98, 97], completion_tokens=[20, 21], logprobs=[-0.6, -0.7], text="d")

    chains = build_chains([t1, t2, t3, t4])
    assert len(chains) == 2

    grpo_datums = chains_to_grpo_datums(chains, advantage=0.75)
    assert len(grpo_datums) == 2

    d0 = grpo_datums[0]
    inp0 = d0.model_input.to_ints()
    tgt0 = d0.loss_fn_inputs["target_tokens"].data
    lp0 = d0.loss_fn_inputs["logprobs"].data
    adv0 = d0.loss_fn_inputs["advantages"].data
    assert len(inp0) == len(tgt0) == len(lp0) == len(adv0) == len(chains[0].tokens) - 1

    # 右移对齐核验：t=3 (token=10) 落在 target index 2；t=0..2 (obs) 全部为 0 占位
    assert list(tgt0[:2]) == [0, 0]
    assert list(adv0[:2]) == [0.0, 0.0]
    assert tgt0[2] == 10 and np.isclose(lp0[2], -0.1) and np.isclose(adv0[2], 0.75)
    assert tgt0[3] == 11 and np.isclose(lp0[3], -0.2) and np.isclose(adv0[3], 0.75)
    # 中间 obs [4,5] 必须被 mask 为 0
    assert list(tgt0[4:6]) == [0, 0]
    assert list(adv0[4:6]) == [0.0, 0.0]
    assert tgt0[6] == 12 and np.isclose(lp0[6], -0.3) and np.isclose(adv0[6], 0.75)

    # DAPO custom loss 数据结构核验：forward datum 仅含 target_tokens，闭包元数据等长
    dapo_items = chains_to_dapo_items(chains, advantage=-0.25)
    assert len(dapo_items) == 2
    assert list(dapo_items[0].datum.loss_fn_inputs.keys()) == ["target_tokens"]
    assert int(dapo_items[0].action_mask.sum()) == 5
    assert np.allclose(dapo_items[1].advantages[dapo_items[1].action_mask], -0.25)


def test_compute_group_advantages() -> None:
    assert compute_group_advantages([0.0, 0.0, 0.0, 0.0]) is None
    assert compute_group_advantages([1.0, 1.0, 1.0, 1.0]) is None
    assert compute_group_advantages([1.0]) is None

    grpo_adv = compute_group_advantages([1.0, 0.0, 0.0, 0.0], normalize_std=False)
    assert grpo_adv is not None
    assert np.allclose(grpo_adv, [0.75, -0.25, -0.25, -0.25])

    dapo_adv = compute_group_advantages([1.0, 0.0, 0.0, 0.0], normalize_std=True)
    assert dapo_adv is not None
    assert np.isclose(sum(dapo_adv), 0.0, atol=1e-6)
    assert np.isclose(np.std(dapo_adv, ddof=1), 1.0, atol=1e-4)


def test_parse_qwen_multiline_indented_edit_file() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}},
                },
            },
        }
    ]
    raw = (
        "<tool_call>\n"
        "<function=edit_file>\n"
        "<parameter=path>\nfoo.py\n</parameter>\n"
        "<parameter=old_text>\n"
        "def f(x):\n"
        "    if x > 0:\n"
        "\n"
        "        return x\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    _, tcs = parse_qwen_tool_calls(raw, tools=tools)
    assert len(tcs) == 1
    expected = "def f(x):\n    if x > 0:\n\n        return x"
    assert tcs[0].parse_arguments()["old_text"] == expected


@pytest.mark.asyncio
async def test_batch_tool_calls_aux_isolation_and_truncation_guard() -> None:
    tok = _FakeTokenizer()
    seen_tools: List[Any] = []
    orig_apply = tok.apply_chat_template

    def _spy_apply(messages, tools=None, **kw):
        seen_tools.append(tools)
        return orig_apply(messages, tools=tools, **kw)

    tok.apply_chat_template = _spy_apply  # type: ignore[method-assign]

    mock_sc = _MockSamplingClient(
        [
            # 1) 正常批量 2 个 tool_call
            (
                [10, 11, 99],
                [-0.1, -0.2, -0.05],
                "<tool_call><function=read_file><parameter=path>a.py</parameter></function></tool_call>"
                "<tool_call><function=read_file><parameter=path>b.py</parameter></function></tool_call><|im_end|>",
                "stop",
            ),
            # 2) Compactor 辅助摘要调用（tools=None）-> 不得污染 turns
            ([50, 51, 99], [-0.2, -0.2, -0.05], "summary", "stop"),
            # 3) tool_choice="none" -> 不应渲染 tools，也不污染 turns
            ([60, 61, 99], [-0.2, -0.2, -0.05], "no tools", "stop"),
            # 4) 连续 2 条 tool 消息回归主对话 -> 仍应无缝延续 turn 1 前缀
            ([20, 21], [-0.3, -0.4], "<tool_call><function=read_file><parameter=path>c.py", "length"),
            # 5) 截断后下一轮 -> 不得硬拼残缺前缀，应重渲染
            ([30, 31, 99], [-0.5, -0.6, -0.05], "recovered<|im_end|>", "stop"),
        ]
    )
    client = PyTRIOClient(sampling_client=mock_sc, tokenizer=tok, default_temperature=0.7, default_top_p=0.9)

    msgs: List[Dict[str, Any]] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    r1 = await client.chat_completion(msgs, tools=_SAMPLE_TOOLS, temperature=0.3)
    assert len(r1.tool_calls) == 2
    # 显式传入 temperature=0.3 绝不能被 default_temperature=0.7 魔数覆盖
    assert mock_sc.params[0].temperature == 0.3

    # 辅助摘要调用（tools=None）
    await client.chat_completion([{"role": "user", "content": "summarize"}], tools=None)
    assert len(client.turns) == 1

    # tool_choice="none"
    await client.chat_completion([{"role": "user", "content": "judge"}], tools=_SAMPLE_TOOLS, tool_choice="none")
    assert seen_tools[-1] is None
    assert len(client.turns) == 1

    # 回到主对话：追加 assistant + 2 条连续 tool 消息
    msgs.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments_raw}}
                for tc in r1.tool_calls
            ],
        }
    )
    msgs.append({"role": "tool", "tool_call_id": r1.tool_calls[0].id, "content": "code_a"})
    msgs.append({"role": "tool", "tool_call_id": r1.tool_calls[1].id, "content": "code_b"})
    r4 = await client.chat_completion(msgs, tools=_SAMPLE_TOOLS)
    assert r4.finish_reason == "length"  # 截断优先级必须高于半截 tool_call
    assert len(client.turns) == 2

    # 截断后下一轮必须回退全量重渲染（而非硬拼无 EOS 前缀）
    msgs.append({"role": "assistant", "content": r4.content})
    msgs.append({"role": "user", "content": "continue"})
    await client.chat_completion(msgs, tools=_SAMPLE_TOOLS)
    assert len(client.turns) == 3

    chains = build_chains(client.turns)
    # turn 1+2 连续成第 1 链；turn 3 因上轮 length 截断回退重渲染拆成第 2 链
    assert len(chains) == 2


def test_build_chains_skips_empty_and_single_token_chain() -> None:
    empty = TurnRecord(prompt_tokens=[1, 2], completion_tokens=[], logprobs=[], text="")
    valid = TurnRecord(prompt_tokens=[1, 2], completion_tokens=[3], logprobs=[-0.1], text="x")
    chains = build_chains([empty, valid])
    assert len(chains) == 1 and chains[0].num_action_tokens == 1
    assert chains_to_grpo_datums(chains, advantage=0.5)[0].loss_fn_inputs["advantages"].data[-1] == 0.5


def test_compute_episode_reward_grpo_and_dapo_cap() -> None:
    from eval.metrics import TrajectoryMetrics
    from eval.verifier import VerifyResult
    from rl.config import RLConfig
    from rl.rewards import compute_episode_reward

    verify_fail = VerifyResult(passed=False, reward=0.0, summary="fail")
    verify_pass = VerifyResult(passed=True, reward=1.0, summary="pass")
    clean_short = TrajectoryMetrics(total_steps=6, has_infinite_loop=False, redundant_step_ratio=0.0)
    clean_max = TrajectoryMetrics(total_steps=25, has_infinite_loop=False, redundant_step_ratio=0.0)
    bad_metrics = TrajectoryMetrics(total_steps=25, has_infinite_loop=True, redundant_step_ratio=0.5)

    grpo_cfg = RLConfig(run_name="g", preset="grpo")
    g_res = compute_episode_reward(verify_fail, bad_metrics, max_steps=25, config=grpo_cfg)
    assert g_res.base_reward == 0.0 and g_res.process_penalty == 0.0 and g_res.shaped_reward == 0.0

    dapo_cfg = RLConfig(
        run_name="d",
        preset="dapo",
        loop_penalty=0.15,
        redundancy_penalty=0.1,
        soft_step_ratio=0.6,
        overlong_penalty=0.2,
        max_total_penalty=0.35,
    )
    r_short_pass = compute_episode_reward(verify_pass, clean_short, max_steps=25, config=dapo_cfg)
    r_max_pass = compute_episode_reward(verify_pass, clean_max, max_steps=25, config=dapo_cfg)
    r_clean_fail = compute_episode_reward(verify_fail, clean_short, max_steps=25, config=dapo_cfg)
    r_bad_fail = compute_episode_reward(verify_fail, bad_metrics, max_steps=25, config=dapo_cfg)

    assert r_short_pass.shaped_reward == 1.0
    assert r_max_pass.shaped_reward == 0.8
    assert r_clean_fail.shaped_reward == 0.0
    assert r_bad_fail.process_penalty == 0.35  # 严格截断在上限 0.35
    assert r_bad_fail.shaped_reward == -0.35
    assert r_short_pass.shaped_reward > r_max_pass.shaped_reward > r_clean_fail.shaped_reward > r_bad_fail.shaped_reward


def test_dapo_loss_clip_higher_token_mean_and_autograd() -> None:
    import torch
    from rl.dapo_loss import make_dapo_loss_fn

    c1 = build_chains([TurnRecord(prompt_tokens=[1, 2], completion_tokens=[10, 11], logprobs=[-0.5, -0.5], text="a")])
    c2 = build_chains([TurnRecord(prompt_tokens=[1, 2], completion_tokens=[12, 13, 14, 15], logprobs=[-0.5] * 4, text="b")])
    items = chains_to_dapo_items(c1, advantage=1.0) + chains_to_dapo_items(c2, advantage=1.0)

    # 故意让 c1 的当前 logprob 远高于旧策略 (ratio = exp(0.5) ≈ 1.65 > 1.28 -> upper clip)
    lp1 = torch.tensor([0.0, 0.0, 0.0], requires_grad=True)  # len=3 (1 obs + 2 action)
    lp2 = torch.tensor([0.0, -0.5, -0.5, -0.5, -0.5], requires_grad=True)  # len=5 (1 obs + 4 action)

    loss_fn = make_dapo_loss_fn(items, clip_low=0.2, clip_high=0.28)
    loss, metrics = loss_fn([it.datum for it in items], [lp1, lp2])
    loss.backward()

    assert loss.requires_grad
    assert metrics["ppo/train_tokens"] == 6.0
    assert np.isclose(metrics["ppo/upper_clip_fraction"], 2.0 / 6.0, atol=1e-5)
    assert metrics["ppo/lower_clip_fraction"] == 0.0
    # 截断 token 与 obs token 的梯度必须为 0；未截断的 4 个 action token 梯度为 -1/6
    assert torch.allclose(lp1.grad, torch.zeros_like(lp1.grad))
    assert np.isclose(lp2.grad[0].item(), 0.0)
    assert torch.allclose(lp2.grad[1:], torch.full((4,), -1.0 / 6.0))
