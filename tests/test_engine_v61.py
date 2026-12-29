"""
triumph-agent V6.1 集成内核与 4 路事件闭环测试
==============================================
验证目标：
1. AgentEngine 无头 (Headless) 启动、多轮会话延续与 Token 累加；
2. reset_session() 原子级联切换全部 9 个会话级组件目录并清空历史；
3. 后台 Job 完成后跨线程触发 wakeup_event，自主唤醒轮次 interactive=False 并注入通知；
4. PermissionHook 前后台交互隔离与非阻塞 asyncio.to_thread 授权；
5. _turn_lock 严格串行化并发 run_turn，防止覆盖 session_messages；
6. shutdown() 幂等清理资源。
"""

from __future__ import annotations

import asyncio
import sys
import threading
from unittest.mock import patch

import pytest

from client import LLMResponse, Usage
from engine import AgentEngine, EngineConfig
from runtime.state import AgentState, AgentStatus
from security.permission import PermissionHook


class MockAsyncClient:
    """轻量无头 Mock 客户端，记录收到的消息序列"""

    def __init__(self, handler=None):
        self.handler = handler
        self.calls = []
        self.closed = False

    async def chat_completion(self, messages, tools=None, **kwargs):
        # 保存深拷贝快照，防止后续轮次原地修改干扰断言
        snapshot = [dict(m) for m in messages]
        self.calls.append(snapshot)
        if self.handler is not None:
            return await self.handler(snapshot, len(self.calls))
        return LLMResponse(
            content=f"ack #{len(self.calls)}",
            finish_reason="stop",
            tool_calls=[],
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            model="mock-model",
        )

    async def close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_engine_headless_user_turn_and_session_continuity(tmp_path):
    """验证无头注入 Mock Client 后，多轮 run_turn 延续 session_messages 与累加 Token"""
    client = MockAsyncClient()
    async with AgentEngine(
        workdir=tmp_path,
        client=client,
        config=EngineConfig(interactive=False, enable_cron_heartbeat=False),
    ) as engine:
        s1 = await engine.run_turn(user_input="你好，第一轮")
        assert s1 is not None
        assert s1.status == AgentStatus.SUCCESS
        assert s1.trigger_source == "user"
        assert s1.interactive is False
        assert engine.session_total_tokens == 15
        first_depth = len(engine.session_messages)

        s2 = await engine.run_turn(user_input="第二轮继续")
        assert s2 is not None
        assert s2.status == AgentStatus.SUCCESS
        assert engine.session_total_tokens == 30
        assert len(engine.session_messages) > first_depth
        # 第二轮请求体必须携带第一轮的用户消息
        assert any(
            "你好，第一轮" in str(m.get("content", ""))
            for m in client.calls[1]
        )

    # 外部传入的 client 不应被 engine.shutdown() 错误关闭
    assert client.closed is False


@pytest.mark.asyncio
async def test_engine_reset_session_cascades_all_components(tmp_path):
    """验证 reset_session() 原子级联切换全部 9 个会话级组件目录与状态"""
    client = MockAsyncClient()
    async with AgentEngine(
        workdir=tmp_path,
        client=client,
        config=EngineConfig(interactive=False, enable_cron_heartbeat=False),
    ) as engine:
        old_session_id = engine.session.session_id
        old_runs_dir = engine.session.runs_dir
        assert engine.subagent_tool.runs_dir == old_runs_dir.resolve()

        await engine.run_turn(user_input="写入一条历史")
        assert len(engine.session_messages) > 0
        assert engine.session_total_tokens > 0

        new_session = await engine.reset_session()
        assert new_session.session_id != old_session_id
        assert engine.session_messages == []
        assert engine.session_total_tokens == 0

        # 逐一校验全部 9 个会话级组件均已切换到新 Session 作用域
        assert engine.task_store.tasks_dir == new_session.tasks_dir.resolve()
        assert engine.job_manager.runs_dir == new_session.runs_dir.resolve()
        assert engine.cron_scheduler.storage_path == new_session.session_dir / "crons.json"
        assert engine.compactor.base_runs_dir == new_session.runs_dir.resolve()
        assert engine.trajectory_hook.runs_dir == new_session.runs_dir.resolve()
        assert engine.subagent_tool.runs_dir == new_session.runs_dir.resolve()
        assert engine.team_runtime.mailboxes_dir == new_session.mailboxes_dir.resolve()
        assert engine.team_runtime.runs_dir == new_session.runs_dir.resolve()
        assert engine.goal_controller.events_path == new_session.session_dir / "goal_events.jsonl"
        assert engine.workflow_runtime.workflows_dir == new_session.workflows_dir.resolve()


@pytest.mark.asyncio
async def test_engine_job_completed_wakeup_and_non_interactive_turn(tmp_path):
    """验证后台 Job 完成后跨线程触发 wakeup_event，并以 interactive=False 注入通知"""
    client = MockAsyncClient()
    async with AgentEngine(
        workdir=tmp_path,
        client=client,
        config=EngineConfig(interactive=True, enable_cron_heartbeat=False),  # 即便引擎本身是交互模式，后台唤醒轮次也必须强制 non-interactive
    ) as engine:
        cmd = f'"{sys.executable}" -c "print(\'v61_job_ok\')"'
        engine.job_manager.start(cmd)

        # 等待后台守护线程通过 call_soon_threadsafe 唤醒事件循环
        await asyncio.wait_for(engine.wakeup_event.wait(), timeout=5.0)
        assert engine.has_pending_events() is True
        assert engine.next_pending_event_source() == "job"

        state = await engine.run_turn()
        assert state is not None
        assert state.status == AgentStatus.SUCCESS
        assert state.trigger_source == "job"
        assert state.interactive is False

        # 验证 JobHook 已将 <job_notification> 注入本轮发给大模型的消息流
        sent_messages = client.calls[-1]
        assert any(
            "<job_notification>" in str(m.get("content", ""))
            and "v61_job_ok" in str(m.get("content", ""))
            for m in sent_messages
        )
        assert engine.has_pending_events() is False


@pytest.mark.asyncio
async def test_permission_interactive_isolation_and_non_blocking(tmp_path):
    """验证 PermissionHook 前后台隔离以及前台 ASK 不阻塞同一事件循环"""
    hook = PermissionHook(workdir=tmp_path, interactive=True)

    # 1. 后台轮次 (state.interactive=False) 直接拦截且不调用 input()
    bg_state = AgentState(interactive=False, trigger_source="job")
    with patch("builtins.input") as mock_input:
        res = await hook.check("write_file", {"path": "a.txt", "content": "hi"}, state=bg_state)
        assert res is not None
        assert "non-interactive" in res
        mock_input.assert_not_called()

    # 2. 前台轮次 (state.interactive=True) 阻塞等待人类授权时，同循环其他协程仍可正常推进
    fg_state = AgentState(interactive=True, trigger_source="user")
    prompt_entered = threading.Event()
    release_prompt = threading.Event()
    sibling_finished = False

    def slow_confirm(_tool_name, _args, _reason):
        prompt_entered.set()
        release_prompt.wait(timeout=3.0)
        return True

    async def sibling_coro():
        nonlocal sibling_finished
        while not prompt_entered.is_set():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.02)
        sibling_finished = True
        release_prompt.set()

    with patch.object(hook, "ask_human_confirmation", side_effect=slow_confirm):
        res, _ = await asyncio.gather(
            hook.check("write_file", {"path": "a.txt", "content": "hi"}, state=fg_state),
            sibling_coro(),
        )
        assert res is None
        assert sibling_finished is True


@pytest.mark.asyncio
async def test_engine_turn_lock_serializes_concurrent_turns(tmp_path):
    """验证并发发起两个 run_turn 时，_turn_lock 保证严格串行不发生上下文竞态"""
    active = 0
    max_active = 0

    async def slow_handler(messages, call_idx):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.05)
        active -= 1
        return LLMResponse(
            content=f"done #{call_idx}",
            finish_reason="stop",
            tool_calls=[],
            usage=Usage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
            model="mock-model",
        )

    client = MockAsyncClient(handler=slow_handler)
    async with AgentEngine(
        workdir=tmp_path,
        client=client,
        config=EngineConfig(interactive=False, enable_cron_heartbeat=False),
    ) as engine:
        t1 = asyncio.create_task(engine.run_turn(user_input="并发任务 A"))
        t2 = asyncio.create_task(engine.run_turn(user_input="并发任务 B"))
        s1, s2 = await asyncio.gather(t1, t2)

        assert max_active == 1
        assert s1.status == AgentStatus.SUCCESS
        assert s2.status == AgentStatus.SUCCESS
        assert engine.session_total_tokens == 20
        final_blob = "\n".join(str(m.get("content", "")) for m in engine.session_messages)
        assert "并发任务 A" in final_blob
        assert "并发任务 B" in final_blob


@pytest.mark.asyncio
async def test_engine_shutdown_idempotent(tmp_path):
    """验证 shutdown() 可重复调用且安全回收后台 Cron 线程与 Job"""
    client = MockAsyncClient()
    engine = AgentEngine(
        workdir=tmp_path,
        client=client,
        config=EngineConfig(interactive=False, enable_cron_heartbeat=True),
    )
    await engine.start()
    engine.job_manager.start(f'"{sys.executable}" -c "import time; time.sleep(30)"')

    await engine.shutdown()
    await engine.shutdown()  # 第二次调用必须幂等不报错

    assert engine.cron_scheduler._thread is None
    assert not engine.job_manager.has_running_jobs()
