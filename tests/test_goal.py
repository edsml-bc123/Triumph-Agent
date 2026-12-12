"""
triumph-agent 目标驱动闭环与双模型裁判 (Goal Loop & Evaluator) 自动化测试
==========================================================================
覆盖：
1. format_transcript 截断保留最近消息与头尾裁剪；
2. parse_evaluation_json 正常/Markdown包裹/畸变JSON修复/非法字段抛出 GoalError；
3. GoalController 6 大裁决全覆盖 (allow / defer / achieved / failed / block / limit / error)；
4. GoalController.handle_command 与 restore() 断点恢复；
5. GoalHook + AgentLoop 端到端对抗闭环（口头宣称被踢回重做、连续超限熔断、裁判崩溃兜底）。
"""

import json
from unittest.mock import AsyncMock, MagicMock
import pytest

from client import LLMResponse, ToolCall, Usage
from goal import (
    CLEAR_ALIASES,
    GoalController,
    GoalError,
    GoalHook,
    PromptGoalEvaluator,
    format_transcript,
    parse_evaluation_json,
)
from runtime.hooks import HookManager
from runtime.loop import AgentLoop
from runtime.state import AgentState, AgentStatus
from tools.registry import ToolRegistry


def _make_text_response(text: str) -> LLMResponse:
    return LLMResponse(
        content=text,
        tool_calls=[],
        finish_reason="stop",
        usage=Usage(total_tokens=10),
    )


def _make_tool_response(tool_name: str, args: dict, call_id: str = "tc_1") -> LLMResponse:
    return LLMResponse(
        content="",
        tool_calls=[
            ToolCall(
                id=call_id,
                name=tool_name,
                arguments_raw=json.dumps(args, ensure_ascii=False),
            )
        ],
        finish_reason="tool_calls",
        usage=Usage(total_tokens=15),
    )


@pytest.fixture
def mock_client():
    client = MagicMock()
    client.default_model = "qwen3.8-flash"
    client.evaluator_model = "qwen3.6-flash"
    client.chat_completion = AsyncMock()
    return client


# ----------------------------------------------------------------------
# 1. format_transcript 与 parse_evaluation_json 测试
# ----------------------------------------------------------------------

def test_format_transcript_skips_system_and_truncates():
    messages = [
        {"role": "system", "content": "secret system prompt"},
        {"role": "user", "content": "old message " + ("x" * 200)},
        {
            "role": "assistant",
            "content": "running test",
            "tool_calls": [{"function": {"name": "bash", "arguments": '{"command": "pytest"}'}}],
        },
        {"role": "tool", "name": "bash", "content": "A" * 500},
    ]
    out = format_transcript(messages, max_total_chars=800, max_msg_chars=120)
    assert "secret system prompt" not in out
    assert "[truncated]" in out
    assert "[tool_call: bash" in out
    assert "[tool_result: bash]" in out


def test_parse_evaluation_json_variants_and_errors():
    ev1 = parse_evaluation_json('{"ok": true, "reason": "pytest exit code 0", "impossible": false}')
    assert ev1.ok is True and ev1.impossible is False

    ev2 = parse_evaluation_json('```json\n{"ok": false, "reason": "no test output"}\n```')
    assert ev2.ok is False and ev2.impossible is False

    ev3 = parse_evaluation_json("结论如下：{'ok': true, 'reason': 'verified'}")
    assert ev3.ok is True and ev3.reason == "verified"

    for bad in ("", "not json", '{"ok": "yes", "reason": "x"}', '{"ok": true, "reason": ""}'):
        with pytest.raises(GoalError):
            parse_evaluation_json(bad)


# ----------------------------------------------------------------------
# 2. GoalController 6 大裁决状态机测试
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_goal_controller_all_decisions(tmp_path, mock_client):
    events_path = tmp_path / "goal_events.jsonl"
    evaluator = PromptGoalEvaluator(client=mock_client)
    ctrl = GoalController(evaluator=evaluator, block_cap=2, events_path=events_path)

    # 1) allow: 无活跃 Goal
    d_allow = await ctrl.evaluate_after_turn([{"role": "user", "content": "hi"}])
    assert d_allow.action == "allow"

    # 2) defer: 后台任务运行中，不调用裁判
    ctrl.set_goal("pytest passes")
    d_defer = await ctrl.evaluate_after_turn(
        [{"role": "user", "content": "run"}], background_running=True
    )
    assert d_defer.action == "defer"
    assert mock_client.chat_completion.call_count == 0
    assert ctrl.active is not None

    # 3) block + limit: 连续拦截 2 次 block，第 3 次触发 limit 且保留 Goal
    mock_client.chat_completion.return_value = _make_text_response(
        '{"ok": false, "reason": "missing pytest exit code", "impossible": false}'
    )
    d_b1 = await ctrl.evaluate_after_turn([{"role": "assistant", "content": "done"}])
    d_b2 = await ctrl.evaluate_after_turn([{"role": "assistant", "content": "done"}])
    d_lim = await ctrl.evaluate_after_turn([{"role": "assistant", "content": "done"}])
    assert d_b1.action == "block"
    assert d_b2.action == "block"
    assert d_lim.action == "limit"
    assert ctrl.active is not None  # 达上限后不伪装清除

    # 4) achieved: 裁判通过并自动清除 Goal
    mock_client.chat_completion.return_value = _make_text_response(
        '{"ok": true, "reason": "all tests passed", "impossible": false}'
    )
    d_ok = await ctrl.evaluate_after_turn([{"role": "tool", "name": "bash", "content": "0"}])
    assert d_ok.action == "achieved"
    assert ctrl.active is None
    assert ctrl.history[-1]["iterations"] >= 1

    # 5) failed: impossible=True 自动清除 Goal
    ctrl.set_goal("access unavailable resource")
    mock_client.chat_completion.return_value = _make_text_response(
        '{"ok": false, "reason": "service permanently removed", "impossible": true}'
    )
    d_fail = await ctrl.evaluate_after_turn([{"role": "assistant", "content": "404"}])
    assert d_fail.action == "failed"
    assert ctrl.active is None
    assert ctrl.history[-1]["iterations"] == 1

    # 6) error: 裁判异常时保留 Goal 并返回 error
    ctrl.set_goal("check build")
    mock_client.chat_completion.side_effect = RuntimeError("API timeout")
    d_err = await ctrl.evaluate_after_turn([{"role": "assistant", "content": "built"}])
    assert d_err.action == "error"
    assert ctrl.active is not None
    assert events_path.is_file()


# ----------------------------------------------------------------------
# 3. handle_command 测试
# ----------------------------------------------------------------------

def test_goal_controller_commands(mock_client):
    ctrl = GoalController(evaluator=PromptGoalEvaluator(client=mock_client))

    msg, cond = ctrl.handle_command("")
    assert "没有活跃的 Goal" in msg and cond is None

    msg, cond = ctrl.handle_command("pytest -q passes")
    assert cond == "pytest -q passes"
    assert ctrl.active is not None

    status_msg, cond2 = ctrl.handle_command("")
    assert "pytest -q passes" in status_msg and cond2 is None

    for alias in sorted(CLEAR_ALIASES):
        ctrl.set_goal("temp goal")
        c_msg, c_cond = ctrl.handle_command(alias)
        assert "已清除" in c_msg and c_cond is None
        assert ctrl.active is None


# ----------------------------------------------------------------------
# 4. GoalHook + AgentLoop 端到端对抗闭环测试
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_goal_hook_blocks_unverified_claim_then_succeeds(tmp_path, mock_client):
    registry = ToolRegistry(workdir=tmp_path)
    registry.register(
        name="run_check",
        description="run check",
        parameters={"type": "object", "properties": {}},
        handler=lambda: "exit_code=0 (all 5 tests passed)",
    )

    evaluator = PromptGoalEvaluator(client=mock_client)
    ctrl = GoalController(evaluator=evaluator, block_cap=3)
    ctrl.set_goal("run_check returns exit_code=0")

    hooks = HookManager()
    hooks.register_plugin(GoalHook(controller=ctrl))

    worker_step = 0

    async def routed_chat(messages, tools=None, model=None, **kwargs):
        nonlocal worker_step
        if model == "qwen3.6-flash":
            # Evaluator 根据对话中是否出现 exit_code=0 裁决
            transcript_msg = messages[-1]["content"]
            if "[tool_result: run_check]" in transcript_msg and "exit_code=0" in transcript_msg:
                return _make_text_response(
                    '{"ok": true, "reason": "Observed exit_code=0 in run_check output", "impossible": false}'
                )
            return _make_text_response(
                '{"ok": false, "reason": "No run_check output found; run run_check first", "impossible": false}'
            )

        worker_step += 1
        if worker_step == 1:
            # 第 1 轮不调工具直接口头宣布完成 -> 应被 GoalHook 踢回
            return _make_text_response("I already fixed it, everything passes!")
        if worker_step == 2:
            # 被踢回后第 2 轮调用验证工具拿到铁证
            return _make_tool_response("run_check", {}, "tc_chk")
        return _make_text_response("Verified: run_check returned exit_code=0.")

    mock_client.chat_completion.side_effect = routed_chat

    loop_engine = AgentLoop(client=mock_client, registry=registry, hooks=hooks)
    state = AgentState(max_steps=10)
    state.add_user_message("Fix and verify")

    await loop_engine.run(state)

    assert state.status == AgentStatus.SUCCESS
    assert state.consecutive_blocks == 1
    assert ctrl.active is None
    assert "exit_code=0" in (state.final_answer or "")


@pytest.mark.asyncio
async def test_goal_hook_limit_and_evaluator_error_fail_closed(tmp_path, mock_client):
    registry = ToolRegistry(workdir=tmp_path)
    evaluator = PromptGoalEvaluator(client=mock_client)
    ctrl = GoalController(evaluator=evaluator, block_cap=1)
    ctrl.set_goal("must pass")

    hooks = HookManager()
    hooks.register_plugin(GoalHook(controller=ctrl))

    async def always_claim_done(messages, tools=None, model=None, **kwargs):
        if model == "qwen3.6-flash":
            return _make_text_response(
                '{"ok": false, "reason": "still no proof", "impossible": false}'
            )
        return _make_text_response("Trust me, it's done.")

    mock_client.chat_completion.side_effect = always_claim_done
    loop_engine = AgentLoop(client=mock_client, registry=registry, hooks=hooks)

    state = AgentState(max_steps=10)
    state.add_user_message("Do work")
    await loop_engine.run(state)

    assert state.status == AgentStatus.FAILED
    assert "Goal limit" in (state.last_error or "")
    assert ctrl.active is not None

    # 裁判异常时同样不能伪装成功
    ctrl.set_goal("must pass")

    async def eval_crash(messages, tools=None, model=None, **kwargs):
        if model == "qwen3.6-flash":
            raise RuntimeError("evaluator network down")
        return _make_text_response("Done.")

    mock_client.chat_completion.side_effect = eval_crash
    state2 = AgentState(max_steps=10)
    state2.add_user_message("Do work")
    await loop_engine.run(state2)

    assert state2.status == AgentStatus.FAILED
    assert "Goal error" in (state2.last_error or "")
    assert ctrl.active is not None
