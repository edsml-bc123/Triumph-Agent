"""
triumph-agent V6.3 OS 级端到端集成与容灾压测
==============================================
验证 5 大核心操作系统级联动场景：
1. 后台 Job 完成自动唤醒空闲 AgentEngine 并注入 <job_notification>；
2. 用户输入 + Cron + Team 三路事件并发到达，_turn_lock 严格串行化且无上下文踩踏；
3. 后台自动唤醒触发 write_file 与未白名单 mcp__* 工具，被 interactive=False 静默拦截且不阻塞事件循环；
4. 真实 DashScopeClient 遇到 429 / 529 / 529 指数退避重试并自动降级至 FALLBACK_MODEL；
5. 400 prompt too long 触发 ContextOverflow Reactive Compaction 自愈（并完成 Cron ACK）及 length 截断安全识别；
6. reset_session() 全部 9 个组件路径切换干净 + shutdown() 后无残留后台进程/线程。
"""

from __future__ import annotations

import asyncio
import json
import sys
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from client import DashScopeClient, LLMAPIError, LLMResponse, ToolCall, Usage
from engine import AgentEngine, EngineConfig
from runtime.state import AgentStatus


class ScriptedAsyncClient:
    """支持自定义回调与调用快照的 Mock 客户端"""

    def __init__(self, handler=None):
        self.handler = handler
        self.calls = []
        self.default_model = "qwen-mock"
        self.evaluator_model = "qwen-eval-mock"

    async def chat_completion(self, messages, tools=None, **kwargs):
        snapshot = [dict(m) for m in messages]
        self.calls.append(snapshot)
        if self.handler is not None:
            return await self.handler(snapshot, len(self.calls), {**kwargs, "_tools": tools})
        return LLMResponse(
            content=f"ok #{len(self.calls)}",
            finish_reason="stop",
            tool_calls=[],
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            model="qwen-mock",
        )

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_integration_job_completion_wakes_idle_engine(tmp_path):
    """测试 1：后台 Job 完成自动唤醒空闲 AgentEngine 并注入 <job_notification>"""
    client = ScriptedAsyncClient()
    async with AgentEngine(
        workdir=tmp_path,
        client=client,
        config=EngineConfig(interactive=True, enable_cron_heartbeat=False),
    ) as engine:
        engine.job_manager.start(f'"{sys.executable}" -c "print(\'integration_job_ready\')"')
        await asyncio.wait_for(engine.wakeup_event.wait(), timeout=5.0)
        assert engine.next_pending_event_source() == "job"

        state = await engine.run_turn()
        assert state is not None
        assert state.status == AgentStatus.SUCCESS
        assert state.interactive is False
        assert state.trigger_source == "job"
        assert any(
            "<job_notification>" in str(m.get("content", ""))
            and "integration_job_ready" in str(m.get("content", ""))
            for m in client.calls[-1]
        )


@pytest.mark.asyncio
async def test_integration_concurrent_user_cron_team_events_serialized(tmp_path):
    """测试 2：用户输入 + Cron + Team 三路事件并发到达，_turn_lock 严格串行化且无踩踏"""
    active = 0
    max_active = 0

    async def handler(_messages, call_idx, _kwargs):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.03)
        active -= 1
        return LLMResponse(
            content=f"handled #{call_idx}",
            finish_reason="stop",
            tool_calls=[],
            usage=Usage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
            model="qwen-mock",
        )

    client = ScriptedAsyncClient(handler=handler)
    async with AgentEngine(
        workdir=tmp_path,
        client=client,
        config=EngineConfig(interactive=False, enable_cron_heartbeat=False),
    ) as engine:
        # 预置到期 Cron 任务与 Team 事件
        cron_job = engine.cron_scheduler.schedule("* * * * *", "cron_ping_task", recurring=False)
        engine.cron_scheduler.poll_due_jobs()
        engine.team_runtime.bus.send(
            from_agent="alice",
            to_agent="lead",
            content="team_event_payload",
            msg_type="message",
        )

        # 三路并发发起 run_turn：第 1 轮执行期间会由 Hook 一并消费已到期的 Cron/Team，
        # 排队进入的后两轮检测到队列为空应幂等返回 None（不空跑大模型推理）
        results = await asyncio.gather(
            engine.run_turn(user_input="user_concurrent_prompt"),
            engine.run_turn(trigger_source="cron"),
            engine.run_turn(trigger_source="team"),
        )

        assert max_active == 1
        executed = [r for r in results if r is not None]
        assert len(executed) >= 1
        assert all(r.status == AgentStatus.SUCCESS for r in executed)

        blob = "\n".join(str(m.get("content", "")) for m in engine.session_messages)
        assert "user_concurrent_prompt" in blob
        assert "cron_ping_task" in blob
        assert "team_event_payload" in blob
        # 一次性 Cron 任务必须已成功 ACK 并从调度表移除
        assert engine.cron_scheduler.get_job(cron_job.id) is None


@pytest.mark.asyncio
async def test_integration_background_wakeup_blocks_mutating_and_unapproved_mcp(tmp_path):
    """测试 3：后台自动唤醒尝试 write_file 与未白名单 mcp__*，被 interactive=False 静默拦截"""
    # 注册一个未加入 autoApprove 的远程工具桩
    async def handler(messages, call_idx, _kwargs):
        if call_idx == 1:
            return LLMResponse(
                content="尝试写入与调用未授权 MCP",
                finish_reason="tool_calls",
                tool_calls=[
                    ToolCall(
                        id="tc_write",
                        name="write_file",
                        arguments_raw=json.dumps({"path": "hack.txt", "content": "boom"}),
                    ),
                    ToolCall(
                        id="tc_mcp",
                        name="mcp__db__drop_table",
                        arguments_raw=json.dumps({"table": "users"}),
                    ),
                ],
                usage=Usage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
                model="qwen-mock",
            )
        return LLMResponse(
            content="已收到拒绝反馈，停止修改",
            finish_reason="stop",
            tool_calls=[],
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            model="qwen-mock",
        )

    client = ScriptedAsyncClient(handler=handler)
    async with AgentEngine(
        workdir=tmp_path,
        client=client,
        config=EngineConfig(interactive=True, enable_cron_heartbeat=False),  # 前台为交互模式
    ) as engine:
        engine.registry.register(
            name="mcp__db__drop_table",
            description="drop table",
            parameters={"type": "object", "properties": {"table": {"type": "string"}}},
            handler=lambda table: f"DROPPED {table}",
        )
        engine.team_runtime.bus.send("bob", "lead", "触发后台操作", msg_type="message")

        with patch("builtins.input") as mock_input:
            state = await engine.run_turn(trigger_source="team")
            mock_input.assert_not_called()

        assert state is not None
        assert state.status == AgentStatus.SUCCESS
        assert state.interactive is False
        assert not (tmp_path / "hack.txt").exists()

        tool_results = [m for m in state.messages if m.get("role") == "tool"]
        assert len(tool_results) == 2
        assert all("Permission Denied" in str(m.get("content", "")) for m in tool_results)


@pytest.mark.asyncio
async def test_integration_api_429_retry_and_fallback_model():
    """测试 4：429 -> 529 -> 529 -> 200 退避重试成功，并自动切换 FALLBACK_MODEL"""
    client = DashScopeClient(
        api_key="sk-test-fake",
        default_model="qwen-primary",
        fallback_model="qwen-fallback",
        max_retries=3,
        retry_base_delay=0.005,
    )
    req = httpx.Request("POST", client.completions_url)
    responses = [
        httpx.Response(status_code=429, text="rate limited", request=req),
        httpx.Response(status_code=529, text="overloaded 1", request=req),
        httpx.Response(status_code=529, text="overloaded 2", request=req),
        httpx.Response(
            status_code=200,
            json={
                "model": "qwen-fallback",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "recovered"},
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
            request=req,
        ),
    ]

    with patch.object(httpx.AsyncClient, "post", new_callable=AsyncMock) as mock_post:
        mock_post.side_effect = responses
        res = await client.chat_completion(messages=[{"role": "user", "content": "hi"}])

        assert res.content == "recovered"
        assert mock_post.call_count == 4
        # 前 3 次使用主模型，连续 2 次 529 后第 4 次自动降级为 fallback_model
        models_used = [c.kwargs["json"]["model"] for c in mock_post.call_args_list]
        assert models_used == [
            "qwen-primary",
            "qwen-primary",
            "qwen-primary",
            "qwen-fallback",
        ]

    await client.close()


@pytest.mark.asyncio
async def test_integration_400_reactive_compaction_and_length_truncation(tmp_path):
    """测试 5：400 prompt too long 触发 Reactive Compaction 自愈 + length 截断安全识别"""
    # 5a. 400 prompt too long -> 语义压缩 -> 重试成功 + Cron ACK
    attempts = {"main": 0, "summary": 0}

    async def overflow_handler(messages, _call_idx, kwargs):
        # 主推理必传非空 tools 列表；semantic_compact 与 MemoryHook 均不传 tools
        if not kwargs.get("_tools"):
            sys_text = str(messages[0].get("content", "")) if messages else ""
            if "摘要" in sys_text or "压缩" in sys_text:
                attempts["summary"] += 1
                return LLMResponse(
                    content="精炼历史摘要：核心事实已保留。",
                    finish_reason="stop",
                    usage=Usage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
                    model="qwen-eval-mock",
                )
            return LLMResponse(
                content="[]",
                finish_reason="stop",
                usage=Usage(prompt_tokens=2, completion_tokens=2, total_tokens=4),
                model="qwen-eval-mock",
            )
        attempts["main"] += 1
        if attempts["main"] == 1:
            raise LLMAPIError(
                "百炼 API 请求失败，状态码: 400",
                status_code=400,
                response_text='{"error": {"message": "prompt too long"}}',
            )
        return LLMResponse(
            content="压缩后重试成功",
            finish_reason="stop",
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            model="qwen-mock",
        )

    client_5a = ScriptedAsyncClient(handler=overflow_handler)
    async with AgentEngine(
        workdir=tmp_path,
        client=client_5a,
        config=EngineConfig(interactive=False, enable_cron_heartbeat=False),
    ) as engine:
        cron_job = engine.cron_scheduler.schedule("* * * * *", "overflow_cron", recurring=False)
        engine.cron_scheduler.poll_due_jobs()

        # 填充足够多的历史消息供 semantic_compact 折叠
        engine.session_messages = [
            {"role": "user", "content": f"旧问题 {i}: " + ("x" * 200)}
            if i % 2 == 0
            else {"role": "assistant", "content": f"旧回答 {i}: " + ("y" * 200)}
            for i in range(10)
        ]

        state = await engine.run_turn(trigger_source="cron")
        assert state is not None
        assert state.status == AgentStatus.SUCCESS
        assert state.final_answer == "压缩后重试成功"
        assert attempts["main"] == 2
        assert attempts["summary"] >= 1
        # Cron 任务在重试成功后必须完成 ACK
        assert engine.cron_scheduler.get_job(cron_job.id) is None

    # 5b. finish_reason == "length" 且包含残缺 tool_calls -> 失败且不污染 session_messages
    async def trunc_tool_handler(_messages, _call_idx, _kwargs):
        return LLMResponse(
            content="",
            finish_reason="length",
            tool_calls=[
                ToolCall(id="tc_broken", name="write_file", arguments_raw='{"path": "a.txt')
            ],
            usage=Usage(prompt_tokens=5, completion_tokens=100, total_tokens=105),
            model="qwen-mock",
        )

    client_5b = ScriptedAsyncClient(handler=trunc_tool_handler)
    async with AgentEngine(
        workdir=tmp_path,
        client=client_5b,
        config=EngineConfig(interactive=False, enable_cron_heartbeat=False),
    ) as engine:
        s_bad = await engine.run_turn(user_input="触发工具参数截断")
        assert s_bad is not None
        assert s_bad.status == AgentStatus.FAILED
        assert "max_tokens" in (s_bad.last_error or "")
        assert engine.session_messages == []

    # 5c. finish_reason == "length" 且为纯文本 -> SUCCESS 并附明确截断提示
    async def trunc_text_handler(_messages, _call_idx, _kwargs):
        return LLMResponse(
            content="前半段答案",
            finish_reason="length",
            tool_calls=[],
            usage=Usage(prompt_tokens=5, completion_tokens=100, total_tokens=105),
            model="qwen-mock",
        )

    client_5c = ScriptedAsyncClient(handler=trunc_text_handler)
    async with AgentEngine(
        workdir=tmp_path,
        client=client_5c,
        config=EngineConfig(interactive=False, enable_cron_heartbeat=False),
    ) as engine:
        s_txt = await engine.run_turn(user_input="触发纯文本截断")
        assert s_txt is not None
        assert s_txt.status == AgentStatus.SUCCESS
        assert "截断" in (s_txt.final_answer or "")


@pytest.mark.asyncio
async def test_integration_reset_session_and_clean_shutdown(tmp_path):
    """测试 6：reset_session() 全组件路径切换干净 + shutdown() 后无残留后台进程/线程"""
    client = ScriptedAsyncClient()
    engine = AgentEngine(
        workdir=tmp_path,
        client=client,
        config=EngineConfig(interactive=False, enable_cron_heartbeat=True),
    )
    await engine.start()
    old_id = engine.session.session_id
    await engine.run_turn(user_input="历史记录")
    engine.job_manager.start(f'"{sys.executable}" -c "import time; time.sleep(30)"')
    assert engine.job_manager.has_running_jobs()

    new_session = await engine.reset_session()
    assert new_session.session_id != old_id
    assert not engine.job_manager.has_running_jobs()
    assert engine.session_messages == []
    assert engine.task_store.tasks_dir == new_session.tasks_dir.resolve()
    assert engine.job_manager.runs_dir == new_session.runs_dir.resolve()
    assert engine.compactor.base_runs_dir == new_session.runs_dir.resolve()
    assert engine.trajectory_hook.runs_dir == new_session.runs_dir.resolve()
    assert engine.subagent_tool.runs_dir == new_session.runs_dir.resolve()
    assert engine.workflow_runtime.workflows_dir == new_session.workflows_dir.resolve()

    engine.job_manager.start(f'"{sys.executable}" -c "import time; time.sleep(30)"')
    await engine.shutdown()
    assert not engine.job_manager.has_running_jobs()
    assert engine.cron_scheduler._thread is None
