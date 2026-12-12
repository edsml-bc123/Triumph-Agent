"""
triumph-agent 多智能体战队运行时 (Agent Teams Runtime) 自动化测试
===================================================================
覆盖：
1. MessageBus 原子收发、异步唤醒与路径穿越拦截；
2. ProtocolTracker 状态机、重放防御与类型错配拦截；
3. TaskStore 并发认领竞争、single_active_per_owner 与就绪扫描；
4. PlanGateHook 破坏性门禁校验（无任务阻断、未审批阻断修改型工具、只读放行）；
5. TeamRuntime 端到端闭环（result/idle_notification 分离、IDLE 自动认领下游、计划审批与 work_version 防过期、平滑关机、cwd_resolver 失败绝不回退）。
"""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
import pytest

from client import LLMResponse, ToolCall, Usage
from orchestration.dag import DAGTaskStatus, TaskStore
from orchestration.team import (
    MessageBus,
    PlanGateHook,
    ProtocolTracker,
    TeamHook,
    TeamRuntime,
    TeamTool,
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
# 1. MessageBus 测试
# ----------------------------------------------------------------------

def test_message_bus_send_peek_read_and_path_traversal(tmp_path):
    bus = MessageBus(tmp_path / "mailboxes")
    assert not bus.peek("lead")

    bus.send("alice", "lead", "hello lead", msg_type="message")
    assert bus.peek("lead")

    msgs = bus.read_inbox("lead")
    assert len(msgs) == 1
    assert msgs[0]["from"] == "alice"
    assert msgs[0]["content"] == "hello lead"
    assert not bus.peek("lead")
    assert bus.read_inbox("lead") == []

    # 非法名称与路径穿越拦截
    with pytest.raises(ValueError):
        bus.send("alice", "../evil", "hack")
    with pytest.raises(ValueError):
        bus.read_inbox("a/b")


@pytest.mark.asyncio
async def test_message_bus_async_wakeup(tmp_path):
    bus = MessageBus(tmp_path / "mailboxes")

    async def delayed_send():
        await asyncio.sleep(0.05)
        bus.send("lead", "alice", "wake up")

    sender = asyncio.create_task(delayed_send())
    msgs = await bus.wait_for_messages("alice", timeout=1.0)
    await sender
    assert len(msgs) == 1
    assert msgs[0]["content"] == "wake up"


# ----------------------------------------------------------------------
# 2. ProtocolTracker 测试
# ----------------------------------------------------------------------

def test_protocol_tracker_state_machine_and_replay():
    tracker = ProtocolTracker()
    req = tracker.create_request(
        req_type="plan_approval",
        sender="alice",
        target="lead",
        payload="step 1, step 2",
        work_version=1,
        task_id="task_12345678",
    )
    assert req.status == "pending"

    # 类型错配拦截
    ok, msg, _ = tracker.resolve(req.request_id, expected_type="shutdown", approved=True)
    assert not ok
    assert "mismatch" in msg.lower()

    # 正常批准
    ok, msg, resolved = tracker.resolve(
        req.request_id, expected_type="plan_approval", approved=True, feedback="LGTM"
    )
    assert ok
    assert resolved is not None
    assert resolved.status == "approved"
    assert resolved.feedback == "LGTM"

    # 重放拦截
    ok, msg, _ = tracker.resolve(req.request_id, expected_type="plan_approval", approved=False)
    assert not ok
    assert "already approved" in msg.lower()


# ----------------------------------------------------------------------
# 3. TaskStore 并发认领与就绪扫描测试
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_task_store_concurrent_claim_and_single_active(tmp_path):
    store = TaskStore(workdir=tmp_path, tasks_dir=tmp_path / ".tasks")
    t1 = store.create("Task 1")
    t2 = store.create("Task 2")

    # 并发竞争认领同一任务，仅 1 个能成功
    results = await asyncio.gather(
        asyncio.to_thread(store.claim, t1.id, "alice"),
        asyncio.to_thread(store.claim, t1.id, "bob"),
        asyncio.to_thread(store.claim, t1.id, "carol"),
    )
    successes = [r for r in results if r[0]]
    assert len(successes) == 1

    winner = store.load(t1.id).owner
    assert winner in {"alice", "bob", "carol"}

    # 同一队友在完成当前任务前禁止认领第二个任务
    ok, msg = store.claim(t2.id, owner=winner)
    assert not ok
    assert "must complete its current task first" in msg

    assert store.find_in_progress_by_owner(winner).id == t1.id
    ready = store.scan_unclaimed_ready()
    assert [t.id for t in ready] == [t2.id]


# ----------------------------------------------------------------------
# 4. PlanGateHook 破坏性门禁测试
# ----------------------------------------------------------------------

def test_plan_gate_hook_blocking(tmp_path, mock_client):
    store = TaskStore(workdir=tmp_path, tasks_dir=tmp_path / ".tasks")
    runtime = TeamRuntime(
        client=mock_client,
        task_store=store,
        workdir=tmp_path,
        mailboxes_dir=tmp_path / "mailboxes",
        runs_dir=tmp_path / "runs",
    )
    hook = PlanGateHook(runtime=runtime, teammate_name="alice")
    state = AgentState()

    # 无 assignment 时阻断所有工作区工具
    assert hook.on_pre_tool_use("read_file", {"path": "a.py"}, state) is not None
    assert hook.on_pre_tool_use("bash", {"command": "ls"}, state) is not None

    # 分配任务且 gate=required 时，允许只读、阻断修改型工具
    runtime.assignments["alice"] = {"task_id": "task_11111111", "cwd": tmp_path}
    for gate_state in ("required", "pending", "rejected"):
        runtime.plan_gates["alice"] = gate_state
        assert hook.on_pre_tool_use("read_file", {"path": "a.py"}, state) is None
        blocked = hook.on_pre_tool_use("write_file", {"path": "a.py", "content": "x"}, state)
        assert blocked is not None and "Blocked" in blocked
        assert hook.on_pre_tool_use("bash", {"command": "echo hi"}, state) is not None

    # 审批通过后放行
    runtime.plan_gates["alice"] = "approved"
    assert hook.on_pre_tool_use("write_file", {"path": "a.py", "content": "x"}, state) is None
    assert hook.on_pre_tool_use("bash", {"command": "echo hi"}, state) is None


# ----------------------------------------------------------------------
# 5. TeamRuntime 端到端闭环测试
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_team_runtime_complete_and_auto_claim_downstream(tmp_path, mock_client):
    store = TaskStore(workdir=tmp_path, tasks_dir=tmp_path / ".tasks")
    t1 = store.create("Step 1")
    t2 = store.create("Step 2")
    store.update_dependencies(t2.id, [t1.id])

    call_idx = 0

    async def fake_chat(messages, tools=None):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return _make_tool_response("complete_task", {"task_id": t1.id}, "tc_1")
        if call_idx == 2:
            return _make_text_response("Finished Step 1")
        if call_idx == 3:
            return _make_tool_response("complete_task", {"task_id": t2.id}, "tc_2")
        return _make_text_response("Finished Step 2")

    mock_client.chat_completion.side_effect = fake_chat

    runtime = TeamRuntime(
        client=mock_client,
        task_store=store,
        workdir=tmp_path,
        mailboxes_dir=tmp_path / "mailboxes",
        runs_dir=tmp_path / "runs",
        idle_scan_interval=0.05,
    )

    try:
        res = runtime.spawn_teammate(name="alice", role="backend", task_id=t1.id)
        assert "Spawned teammate 'alice'" in res

        # 等待两个任务都被 alice 自动顺序完成
        for _ in range(60):
            if (
                store.load(t1.id).status == DAGTaskStatus.COMPLETED.value
                and store.load(t2.id).status == DAGTaskStatus.COMPLETED.value
            ):
                break
            await asyncio.sleep(0.05)

        assert store.load(t1.id).status == DAGTaskStatus.COMPLETED.value
        assert store.load(t2.id).status == DAGTaskStatus.COMPLETED.value

        # 等待 Lead 收件箱收到 result 与 idle_notification
        await asyncio.sleep(0.1)
        assert runtime.has_lead_events()
        events = runtime.consume_lead_inbox()
        types = [e["type"] for e in events]
        assert "result" in types
        assert "idle_notification" in types
    finally:
        await runtime.shutdown_all(timeout=2.0)


@pytest.mark.asyncio
async def test_team_runtime_plan_gate_and_shutdown_handshake(tmp_path, mock_client):
    store = TaskStore(workdir=tmp_path, tasks_dir=tmp_path / ".tasks")
    t1 = store.create("Modify config")

    turn_calls = 0

    async def fake_chat(messages, tools=None):
        nonlocal turn_calls
        turn_calls += 1
        if turn_calls == 1:
            # 第一轮尝试直接运行 bash -> 应被 PlanGateHook 拦截，随后提交计划
            return _make_tool_response("bash", {"command": "echo plan_ok"}, "tc_w1")
        if turn_calls == 2:
            # 检查上一步工具结果确实包含 Blocked
            assert "Blocked" in messages[-1]["content"]
            return _make_tool_response("submit_plan", {"plan": "Run echo via bash"}, "tc_p1")
        if turn_calls == 3:
            return _make_text_response("Waiting for plan approval.")
        if turn_calls == 4:
            # 审批通过后再次运行 bash，应放行成功
            return _make_tool_response("bash", {"command": "echo plan_ok"}, "tc_w2")
        if turn_calls == 5:
            assert messages[-1]["content"].strip() == "plan_ok"
            return _make_tool_response("complete_task", {"task_id": t1.id}, "tc_c1")
        return _make_text_response("Config written and task completed.")

    mock_client.chat_completion.side_effect = fake_chat

    runtime = TeamRuntime(
        client=mock_client,
        task_store=store,
        workdir=tmp_path,
        mailboxes_dir=tmp_path / "mailboxes",
        runs_dir=tmp_path / "runs",
        idle_scan_interval=0.05,
    )

    try:
        runtime.spawn_teammate(name="bob", role="devops", task_id=t1.id, require_plan=True)

        # 等待 bob 提交计划并通知 Lead
        req_id = None
        for _ in range(60):
            if runtime.has_lead_events():
                for ev in runtime.consume_lead_inbox():
                    if ev.get("type") == "plan_approval_request":
                        req_id = ev["metadata"]["request_id"]
                if req_id:
                    break
            await asyncio.sleep(0.05)

        assert req_id is not None
        assert runtime.plan_gates["bob"] == "pending"

        # Lead 审批通过
        review_msg = runtime.review_plan(request_id=req_id, approve=True, feedback="Go ahead")
        assert "approved" in review_msg

        # 等待 bob 写文件并完成任务
        for _ in range(60):
            if store.load(t1.id).status == DAGTaskStatus.COMPLETED.value:
                break
            await asyncio.sleep(0.05)

        assert store.load(t1.id).status == DAGTaskStatus.COMPLETED.value

        # 测试平滑关机握手
        shutdown_res = runtime.request_shutdown("bob", reason="All done")
        assert "shutdown_request" in shutdown_res
        for _ in range(40):
            if runtime.teammates["bob"].status == "stopped":
                break
            await asyncio.sleep(0.05)
        assert runtime.teammates["bob"].status == "stopped"
    finally:
        await runtime.shutdown_all(timeout=2.0)


@pytest.mark.asyncio
async def test_team_runtime_stale_work_version_ignored(tmp_path, mock_client):
    store = TaskStore(workdir=tmp_path, tasks_dir=tmp_path / ".tasks")
    t1 = store.create("Task A")
    runtime = TeamRuntime(
        client=mock_client,
        task_store=store,
        workdir=tmp_path,
        mailboxes_dir=tmp_path / "mailboxes",
        runs_dir=tmp_path / "runs",
    )
    mock_client.chat_completion.return_value = _make_text_response("idle")

    try:
        runtime.spawn_teammate(name="carol", role="qa", task_id=t1.id, require_plan=True)
        await asyncio.sleep(0.05)
        # 模拟任务切换导致 work_version 变更后，旧版本的 plan_approval_response 应被忽略
        runtime.work_versions["carol"] = 999
        woke = runtime._handle_teammate_inbox(
            runtime.teammates["carol"],
            [
                {
                    "type": "plan_approval_response",
                    "content": "approved",
                    "metadata": {"approved": True, "work_version": 1, "task_id": t1.id},
                }
            ],
        )
        assert woke
        assert runtime.plan_gates["carol"] == "required"
    finally:
        await runtime.shutdown_all(timeout=2.0)


def test_team_runtime_cwd_resolver_failure_does_not_fallback(tmp_path, mock_client):
    store = TaskStore(workdir=tmp_path, tasks_dir=tmp_path / ".tasks")
    t1 = store.create("Isolated task")

    runtime = TeamRuntime(
        client=mock_client,
        task_store=store,
        workdir=tmp_path,
        mailboxes_dir=tmp_path / "mailboxes",
        runs_dir=tmp_path / "runs",
        cwd_resolver=lambda _task: (None, "broken worktree binding"),
    )

    res = runtime.spawn_teammate(name="dave", role="dev", task_id=t1.id)
    assert res.startswith("Error:")
    assert "broken worktree binding" in res
    assert store.load(t1.id).status == DAGTaskStatus.PENDING.value
    assert store.load(t1.id).owner is None
    assert "dave" not in runtime.teammates


def test_team_hook_injects_events_into_state(tmp_path, mock_client):
    store = TaskStore(workdir=tmp_path, tasks_dir=tmp_path / ".tasks")
    runtime = TeamRuntime(
        client=mock_client,
        task_store=store,
        workdir=tmp_path,
        mailboxes_dir=tmp_path / "mailboxes",
        runs_dir=tmp_path / "runs",
    )
    runtime.bus.send("alice", "lead", "Done!", msg_type="result", metadata={"task_id": "task_12345678"})

    hooks = HookManager()
    hooks.register_plugin(TeamHook(runtime=runtime))
    state = AgentState()
    hooks._hooks["StepStart"][0](state=state)

    assert len(state.messages) == 1
    assert "[Team events]" in state.messages[0]["content"]
    assert "alice" in state.messages[0]["content"]
    assert not runtime.has_lead_events()


def test_agent_state_reset_for_next_turn_refreshes_run_id():
    state = AgentState(max_steps=10)
    old_run_id = state.run_id
    state.add_user_message("hello")
    state.step_count = 7
    state.total_tokens = 1234
    state.budget_warned = True
    state.consecutive_blocks = 2
    state.mark_success("done")

    new_run_id = state.reset_for_next_turn(max_steps=25)
    assert new_run_id != old_run_id
    assert state.run_id == new_run_id
    assert state.status == AgentStatus.RUNNING
    assert state.step_count == 0
    assert state.total_tokens == 0
    assert state.budget_warned is False
    assert state.consecutive_blocks == 0
    assert state.last_error is None
    assert state.final_answer is None
    assert state.max_steps == 25
    assert len(state.messages) == 1


@pytest.mark.asyncio
async def test_teammate_multi_turn_creates_distinct_run_dirs(tmp_path, mock_client):
    store = TaskStore(workdir=tmp_path, tasks_dir=tmp_path / ".tasks")
    t1 = store.create("Task 1")
    t2 = store.create("Task 2")
    store.update_dependencies(t2.id, [t1.id])

    call_idx = 0

    async def fake_chat(messages, tools=None):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return _make_tool_response("complete_task", {"task_id": t1.id}, "tc_1")
        if call_idx == 2:
            return _make_text_response("Turn 1 done")
        if call_idx == 3:
            return _make_tool_response("complete_task", {"task_id": t2.id}, "tc_2")
        return _make_text_response("Turn 2 done")

    mock_client.chat_completion.side_effect = fake_chat

    runs_dir = tmp_path / "runs"
    runtime = TeamRuntime(
        client=mock_client,
        task_store=store,
        workdir=tmp_path,
        mailboxes_dir=tmp_path / "mailboxes",
        runs_dir=runs_dir,
        idle_scan_interval=0.05,
    )

    try:
        runtime.spawn_teammate(name="alice", role="dev", task_id=t1.id)
        for _ in range(60):
            if store.load(t2.id).status == DAGTaskStatus.COMPLETED.value:
                break
            await asyncio.sleep(0.05)

        await asyncio.sleep(0.1)
        alice_runs = sorted((runs_dir / "teammates" / "alice").glob("run_*"))
        assert len(alice_runs) >= 2
        for run_dir in alice_runs:
            assert (run_dir / "trajectory.jsonl").is_file()
    finally:
        await runtime.shutdown_all(timeout=2.0)


@pytest.mark.asyncio
async def test_agent_loop_cancelled_error_marks_failed(tmp_path, mock_client):
    async def slow_chat(messages, tools=None):
        await asyncio.sleep(5.0)
        return _make_text_response("unreachable")

    mock_client.chat_completion.side_effect = slow_chat

    stop_statuses = []
    hooks = HookManager()
    hooks.register("Stop", lambda state: stop_statuses.append(state.status))

    registry = ToolRegistry(workdir=tmp_path)
    loop_engine = AgentLoop(client=mock_client, registry=registry, hooks=hooks)
    state = AgentState(max_steps=5)
    state.add_user_message("run forever")

    task = asyncio.create_task(loop_engine.run(state))
    await asyncio.sleep(0.05)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert state.status == AgentStatus.FAILED
    assert "CancelledError" in (state.last_error or "")
    assert stop_statuses == [AgentStatus.FAILED]
