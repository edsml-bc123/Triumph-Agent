"""
triumph-agent 多智能体战队运行时与协作协议 (Agent Teams Runtime)
==================================================================
核心设计思想（对标 learn-claude-code s13_agent_teams）：
1. 持久队友生命周期 (WORK <-> IDLE <-> STOPPED)：
   - 不同于一次性 Subagent，Teammate 拥有独立 AgentLoop 与跨任务保留的上下文；
   - 通过 asyncio 原生协程与主循环共享同一事件循环，零线程安全隐患。
2. 邮箱异步通讯总线 (MessageBus)：
   - 基于 `.sessions/{session_id}/mailboxes/{name}.jsonl` 持久化收件箱；
   - 线程锁保护原子读写 + asyncio.Event 实现无轮询即时唤醒。
3. 类型化控制协议 (ProtocolTracker + PlanGateHook)：
   - shutdown_request / shutdown_response 平滑关机握手；
   - plan_approval_request / plan_approval_response 计划审批与 work_version 防过期校验；
   - PlanGateHook 在 PreToolUse 拦截未认领或未获批的修改型工具。
4. 共享任务板自主认领 + Worktree 扩展预留：
   - IDLE 时先查收件箱 -> 恢复自身未完成任务 -> 扫描并原子认领 ready task；
   - 通过可注入的 cwd_resolver(task) 预留后续 worktree.py 无缝挂载点。
"""

from __future__ import annotations

import asyncio
import json
import re
import secrets
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from loguru import logger

from client import DashScopeClient
from context.compactor import CompactionConfig, CompactorHook, ContextCompactor
from orchestration.dag import DAGTask, DAGTaskStatus, TaskStore
from runtime.event import TrajectoryHook
from runtime.hooks import HookManager
from runtime.loop import AgentLoop
from runtime.state import AgentState
from security.permission import PermissionHook
from tools.builtin import BuiltinTool
from tools.registry import ToolRegistry

RESERVED_NAMES = {"lead", "agent", "system", "all"}
VALID_NAME_PATTERN = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]{0,31}$")
WORKSPACE_TOOLS = {"bash", "read_file", "write_file", "edit_file", "glob"}
MUTATING_TOOLS = {"bash", "write_file", "edit_file"}

CwdResolver = Callable[[DAGTask], Tuple[Optional[Path], Optional[str]]]


def _validate_mailbox_name(name: str) -> None:
    if not isinstance(name, str) or not VALID_NAME_PATTERN.fullmatch(name):
        raise ValueError(f"Invalid agent mailbox name: {name!r}")


def _validate_teammate_name(name: str) -> None:
    _validate_mailbox_name(name)
    if name.lower() in RESERVED_NAMES:
        raise ValueError(f"Agent name '{name}' is reserved")


class MessageBus:
    """
    文件收件箱 + 异步事件唤醒总线
    每个 Agent 拥有独立 JSONL 收件箱文件，读取即消费并删除。
    """

    def __init__(
        self,
        mailboxes_dir: Path,
        on_lead_message: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.mailboxes_dir = mailboxes_dir.resolve()
        self.on_lead_message = on_lead_message
        self._lock = threading.RLock()
        self._events: Dict[str, asyncio.Event] = {}
        self._loops: Dict[str, asyncio.AbstractEventLoop] = {}

    def _get_event(self, agent: str) -> asyncio.Event:
        ev = self._events.get(agent)
        if ev is None:
            ev = asyncio.Event()
            self._events[agent] = ev
        try:
            self._loops[agent] = asyncio.get_running_loop()
        except RuntimeError:
            pass
        return ev

    def _signal_event_threadsafe(self, agent: str, ev: asyncio.Event) -> None:
        """安全触发 asyncio.Event.set()：跨线程时通过 call_soon_threadsafe 唤醒事件循环"""
        loop = self._loops.get(agent)
        if loop is not None and not loop.is_closed():
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            if running_loop is not loop:
                loop.call_soon_threadsafe(ev.set)
                return
        ev.set()

    def _path(self, agent: str) -> Path:
        _validate_mailbox_name(agent)
        path = (self.mailboxes_dir / f"{agent}.jsonl").resolve()
        if not path.is_relative_to(self.mailboxes_dir):
            raise ValueError(f"Mailbox path escapes directory: {agent!r}")
        return path

    def send(
        self,
        from_agent: str,
        to_agent: str,
        content: str,
        msg_type: str = "message",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """向目标 Agent 投递消息并触发异步唤醒"""
        _validate_mailbox_name(from_agent)
        path = self._path(to_agent)
        msg = {
            "id": uuid.uuid4().hex[:10],
            "from": from_agent,
            "to": to_agent,
            "content": content,
            "type": msg_type,
            "metadata": metadata or {},
            "ts": time.time(),
        }
        with self._lock:
            self.mailboxes_dir.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(msg, ensure_ascii=False) + "\n")
            ev = self._events.get(to_agent)
            if ev is not None:
                self._signal_event_threadsafe(to_agent, ev)
        if to_agent == "lead" and self.on_lead_message is not None:
            try:
                self.on_lead_message(msg)
            except Exception as cb_err:
                logger.warning(f"[MessageBus] on_lead_message 回调执行异常: {cb_err}")
        return msg

    def peek(self, agent: str) -> bool:
        """检查目标收件箱是否有待消费消息"""
        path = self._path(agent)
        with self._lock:
            return path.is_file() and path.stat().st_size > 0

    def read_inbox(self, agent: str) -> List[Dict[str, Any]]:
        """原子读取并清空目标收件箱"""
        path = self._path(agent)
        with self._lock:
            if not path.is_file():
                ev = self._events.get(agent)
                if ev is not None:
                    ev.clear()
                return []
            raw_lines = path.read_text(encoding="utf-8").splitlines()
            path.unlink(missing_ok=True)
            ev = self._events.get(agent)
            if ev is not None:
                ev.clear()

        messages: List[Dict[str, Any]] = []
        for line in raw_lines:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                messages.append(json.loads(stripped))
            except json.JSONDecodeError:
                continue
        return messages

    async def wait_for_messages(
        self, agent: str, timeout: Optional[float] = 0.5
    ) -> List[Dict[str, Any]]:
        """异步等待收件箱新消息到达，支持超时返回"""
        msgs = self.read_inbox(agent)
        if msgs:
            return msgs

        ev = self._get_event(agent)
        # 二次检查防止 read_inbox 与 _get_event 之间存在竞态投递
        if self.peek(agent):
            return self.read_inbox(agent)

        try:
            await asyncio.wait_for(ev.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            return []
        return self.read_inbox(agent)


@dataclass
class ProtocolState:
    """类型化控制协议状态实体"""

    request_id: str
    type: str
    sender: str
    target: str
    status: str = "pending"
    payload: str = ""
    work_version: Optional[int] = None
    task_id: Optional[str] = None
    feedback: str = ""


class ProtocolTracker:
    """关机与计划审批协议状态机追踪器"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._requests: Dict[str, ProtocolState] = {}

    def create_request(
        self,
        req_type: str,
        sender: str,
        target: str,
        payload: str = "",
        work_version: Optional[int] = None,
        task_id: Optional[str] = None,
    ) -> ProtocolState:
        with self._lock:
            request_id = f"req_{secrets.token_hex(4)}"
            state = ProtocolState(
                request_id=request_id,
                type=req_type,
                sender=sender,
                target=target,
                status="pending",
                payload=payload,
                work_version=work_version,
                task_id=task_id,
            )
            self._requests[request_id] = state
            return state

    def get(self, request_id: str) -> Optional[ProtocolState]:
        with self._lock:
            return self._requests.get(request_id)

    def resolve(
        self,
        request_id: str,
        expected_type: str,
        approved: bool,
        feedback: str = "",
    ) -> Tuple[bool, str, Optional[ProtocolState]]:
        with self._lock:
            req = self._requests.get(request_id)
            if req is None:
                return False, f"Protocol request not found: {request_id}", None
            if req.type != expected_type:
                return (
                    False,
                    f"Protocol type mismatch for {request_id}: expected {expected_type}, got {req.type}",
                    req,
                )
            if req.status != "pending":
                return (
                    False,
                    f"Protocol request {request_id} is already {req.status}",
                    req,
                )
            req.status = "approved" if approved else "rejected"
            req.feedback = feedback
            return True, f"Request {request_id} {req.status}", req


class PlanGateHook:
    """
    队友工具门禁切面 (PreToolUse Hook)
    1. 未认领任务时阻断所有工作区工具；
    2. 计划门禁未获批时阻断修改型工具 (bash / write_file / edit_file)。
    """

    def __init__(self, runtime: TeamRuntime, teammate_name: str):
        self.runtime = runtime
        self.teammate_name = teammate_name

    def register_to(self, manager: HookManager) -> None:
        manager.register("PreToolUse", self.on_pre_tool_use)

    def on_pre_tool_use(
        self, tool_name: str, args: Dict[str, Any], state: AgentState
    ) -> Optional[str]:
        if tool_name in WORKSPACE_TOOLS:
            if self.runtime.assignments.get(self.teammate_name) is None:
                return (
                    "Blocked: No active task assignment. "
                    "Claim a task before using workspace tools."
                )
        if tool_name in MUTATING_TOOLS:
            gate = self.runtime.plan_gates.get(self.teammate_name, "not_required")
            if gate not in {"not_required", "approved"}:
                return (
                    f"Blocked: Plan gate status is '{gate}'. "
                    "Submit a plan with submit_plan and wait for Lead approval "
                    "before modifying files or running bash."
                )
        return None


@dataclass
class TeammateInfo:
    """队友运行时元数据与状态"""

    name: str
    role: str
    status: str  # "working" | "idle" | "stopped"
    state: AgentState
    registry: ToolRegistry
    builtin_tool: BuiltinTool
    permission_hook: PermissionHook
    max_steps_per_turn: int = 25
    last_error: Optional[str] = None
    shutdown_requested: bool = False


def _build_teammate_system_prompt(name: str, role: str, cwd: Path) -> str:
    return (
        f"你是多智能体团队中的持久队友 '{name}'，职责角色：{role}。\n"
        f"当前任务工作目录：{cwd}\n"
        "协作规范：\n"
        "1. 每次认领任务后，优先使用 read_file 完整阅读相关文件，避免用 bash 反复分段 sed/cat 重读已读文件；\n"
        "2. 若当前任务开启了计划审批门禁（plan gate），在执行 bash/write_file/edit_file 前必须先调用 submit_plan 提交计划等待 Lead 审批；\n"
        "3. 产出结论后，**必须先调用 complete_task(task_id=...) 标记任务完成**再结束本轮回复，否则下游依赖任务将一直被阻塞；\n"
        "4. 非交互环境下若 write_file/edit_file 被权限拦截，不要反复重试，直接将完整结果作为最终文本回复即可；\n"
        "5. 可以使用 send_message 与 'lead' 或其他队友沟通；收到关机请求时调用 respond_shutdown。"
    )


class TeamRuntime:
    """
    多智能体团队协调运行时
    管理队友协程生命周期、收件箱通信、协议状态机与任务认领租约。
    """

    def __init__(
        self,
        client: DashScopeClient,
        task_store: TaskStore,
        workdir: Path,
        mailboxes_dir: Path,
        runs_dir: Path,
        idle_scan_interval: float = 0.3,
        cwd_resolver: Optional[CwdResolver] = None,
        on_lead_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.client = client
        self.task_store = task_store
        self.workdir = workdir.resolve()
        self.mailboxes_dir = mailboxes_dir.resolve()
        self.runs_dir = runs_dir.resolve()
        self.idle_scan_interval = idle_scan_interval
        self.cwd_resolver: CwdResolver = cwd_resolver or (lambda _task: (self.workdir, None))
        self._on_lead_event = on_lead_event

        self.bus = MessageBus(self.mailboxes_dir, on_lead_message=self._on_lead_event)
        self.protocols = ProtocolTracker()
        self.teammates: Dict[str, TeammateInfo] = {}
        self.assignments: Dict[str, Dict[str, Any]] = {}
        self.plan_gates: Dict[str, str] = {}
        self.work_versions: Dict[str, int] = {}
        self.tasks: Dict[str, asyncio.Task] = {}

    def reset_session(self, mailboxes_dir: Path, runs_dir: Path) -> None:
        """会话轮转时重置邮箱与轨迹目录"""
        self.mailboxes_dir = mailboxes_dir.resolve()
        self.runs_dir = runs_dir.resolve()
        self.bus = MessageBus(self.mailboxes_dir, on_lead_message=self._on_lead_event)
        self.protocols = ProtocolTracker()
        self.teammates.clear()
        self.assignments.clear()
        self.plan_gates.clear()
        self.work_versions.clear()
        self.tasks.clear()

    def _resolve_task_cwd(self, task: DAGTask) -> Tuple[Optional[Path], Optional[str]]:
        cwd, err = self.cwd_resolver(task)
        if err:
            return None, err
        if cwd is None:
            return None, "Resolved cwd is None"
        return Path(cwd).resolve(), None

    def _bump_work_version(self, name: str) -> int:
        ver = self.work_versions.get(name, 0) + 1
        self.work_versions[name] = ver
        return ver

    def _set_assignment(self, name: str, task_id: str, cwd: Path) -> None:
        info = self.teammates[name]
        self.assignments[name] = {"task_id": task_id, "cwd": cwd}
        self._bump_work_version(name)
        info.registry.workdir = cwd
        info.builtin_tool.workdir = cwd
        info.permission_hook.workdir = cwd

    def _clear_assignment(self, name: str) -> None:
        self.assignments.pop(name, None)
        self._bump_work_version(name)
        self.plan_gates[name] = "not_required"

    def _build_teammate_registry(self, name: str, cwd: Path) -> Tuple[ToolRegistry, BuiltinTool]:
        registry = ToolRegistry(workdir=cwd)
        builtin_tool = BuiltinTool(workdir=cwd)
        registry.register_plugin(builtin_tool)

        # 受限任务工具（队友只能 list / get / claim / complete，禁止改写任务图）
        def run_list_tasks() -> str:
            tasks = self.task_store.list()
            if not tasks:
                return "No tasks."
            lines = []
            for t in tasks:
                owner = f" [{t.owner}]" if t.owner else ""
                deps = f" (blockedBy: {', '.join(t.blockedBy)})" if t.blockedBy else ""
                lines.append(f"- {t.id}: {t.subject} [{t.status}]{owner}{deps}")
            return "\n".join(lines)

        def run_get_task(task_id: str) -> str:
            try:
                return json.dumps(self.task_store.load(task_id).to_dict(), indent=2, ensure_ascii=False)
            except Exception as e:
                return f"Error: {e}"

        def run_claim_task(task_id: str) -> str:
            try:
                task = self.task_store.load(task_id)
                resolved_cwd, err = self._resolve_task_cwd(task)
                if err or resolved_cwd is None:
                    return f"Error: Cannot claim {task_id}: {err}"
                ok, msg = self.task_store.claim(task_id=task_id, owner=name)
                if ok:
                    self._set_assignment(name, task_id, resolved_cwd)
                return msg
            except Exception as e:
                return f"Error: {e}"

        def run_complete_task(task_id: str) -> str:
            try:
                _, msg, unblocked = self.task_store.complete(task_id=task_id, owner=name)
                if unblocked:
                    msg += f"\nUnblocked: {', '.join(unblocked)}"
                # 注意：此处不立刻清除 assignment，保留到本轮结束返回 IDLE 时再释放
                return msg
            except Exception as e:
                return f"Error: {e}"

        registry.register(
            name="list_tasks",
            description="查看共享任务板上的所有任务状态。",
            parameters={"type": "object", "properties": {}},
            handler=run_list_tasks,
        )
        registry.register(
            name="get_task",
            description="获取指定任务 ID 的详细信息。",
            parameters={
                "type": "object",
                "properties": {"task_id": {"type": "string"}},
                "required": ["task_id"],
            },
            handler=run_get_task,
        )
        registry.register(
            name="claim_task",
            description="认领一个前置依赖已完成且无人认领的 pending 任务。",
            parameters={
                "type": "object",
                "properties": {"task_id": {"type": "string"}},
                "required": ["task_id"],
            },
            handler=run_claim_task,
        )
        registry.register(
            name="complete_task",
            description="将自己当前正在进行的任务标记为 completed。",
            parameters={
                "type": "object",
                "properties": {"task_id": {"type": "string"}},
                "required": ["task_id"],
            },
            handler=run_complete_task,
        )

        # 队友协作协议工具
        def run_send_message(to: str, content: str) -> str:
            try:
                self.bus.send(from_agent=name, to_agent=to, content=content, msg_type="message")
                return f"Sent message to {to}"
            except Exception as e:
                return f"Error: {e}"

        def run_submit_plan(plan: str) -> str:
            assignment = self.assignments.get(name)
            task_id = assignment["task_id"] if assignment else None
            work_ver = self.work_versions.get(name, 0)
            req = self.protocols.create_request(
                req_type="plan_approval",
                sender=name,
                target="lead",
                payload=plan,
                work_version=work_ver,
                task_id=task_id,
            )
            self.plan_gates[name] = "pending"
            self.bus.send(
                from_agent=name,
                to_agent="lead",
                content=plan,
                msg_type="plan_approval_request",
                metadata={
                    "request_id": req.request_id,
                    "task_id": task_id,
                    "work_version": work_ver,
                },
            )
            return f"Submitted plan for approval (request_id={req.request_id}). Wait for Lead review."

        def run_respond_shutdown(request_id: str, approve: bool = True, reason: str = "") -> str:
            ok, msg, _ = self.protocols.resolve(
                request_id=request_id,
                expected_type="shutdown",
                approved=approve,
                feedback=reason,
            )
            if not ok:
                return f"Error: {msg}"
            self.bus.send(
                from_agent=name,
                to_agent="lead",
                content=reason or ("Approved shutdown" if approve else "Rejected shutdown"),
                msg_type="shutdown_response",
                metadata={"request_id": request_id, "approved": approve},
            )
            if approve and name in self.teammates:
                self.teammates[name].shutdown_requested = True
            return msg

        registry.register(
            name="send_message",
            description="向 Lead ('lead') 或其他队友发送消息。",
            parameters={
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "接收方名称（如 'lead'）"},
                    "content": {"type": "string", "description": "消息正文"},
                },
                "required": ["to", "content"],
            },
            handler=run_send_message,
        )
        registry.register(
            name="submit_plan",
            description="当任务要求计划审批时，向 Lead 提交执行计划等待批准。",
            parameters={
                "type": "object",
                "properties": {"plan": {"type": "string", "description": "具体的实施步骤计划"}},
                "required": ["plan"],
            },
            handler=run_submit_plan,
        )
        registry.register(
            name="respond_shutdown",
            description="响应 Lead 发来的关机请求。",
            parameters={
                "type": "object",
                "properties": {
                    "request_id": {"type": "string"},
                    "approve": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["request_id", "approve"],
            },
            handler=run_respond_shutdown,
        )

        return registry, builtin_tool

    def spawn_teammate(
        self,
        name: str,
        role: str,
        task_id: str,
        require_plan: bool = False,
        max_steps_per_turn: int = 25,
    ) -> str:
        """派生并启动一个持久队友协程，启动前原子认领初始任务"""
        try:
            _validate_teammate_name(name)
        except ValueError as e:
            return f"Error: {e}"

        existing = self.teammates.get(name)
        if existing is not None and existing.status != "stopped":
            return f"Error: Teammate '{name}' is already active (status={existing.status})"

        try:
            task = self.task_store.load(task_id)
        except Exception as e:
            return f"Error: Cannot load task {task_id}: {e}"

        resolved_cwd, err = self._resolve_task_cwd(task)
        if err or resolved_cwd is None:
            return f"Error: Cannot resolve working directory for {task_id}: {err}"

        ok, claim_msg = self.task_store.claim(task_id=task_id, owner=name)
        if not ok:
            return f"Error: Failed to claim {task_id}: {claim_msg}"

        registry, builtin_tool = self._build_teammate_registry(name, resolved_cwd)
        perm_hook = PermissionHook(workdir=resolved_cwd, interactive=False)
        state = AgentState(max_steps=max_steps_per_turn)
        state.messages.append(
            {"role": "system", "content": _build_teammate_system_prompt(name, role, resolved_cwd)}
        )
        state.add_user_message(
            f"[Assigned task {task.id}] {task.subject}\n"
            f"Description: {task.description or '(none)'}\n"
            f"Working directory: {resolved_cwd}"
        )
        state.current_goal = task.subject

        info = TeammateInfo(
            name=name,
            role=role,
            status="working",
            state=state,
            registry=registry,
            builtin_tool=builtin_tool,
            permission_hook=perm_hook,
            max_steps_per_turn=max_steps_per_turn,
        )
        self.teammates[name] = info
        self._set_assignment(name, task.id, resolved_cwd)
        self.plan_gates[name] = "required" if require_plan else "not_required"

        self.tasks[name] = asyncio.create_task(
            self._teammate_loop(name), name=f"teammate-{name}"
        )
        logger.info(f"[Team] 派生队友 '{name}' ({role}) -> 任务 {task.id} | cwd={resolved_cwd}")
        return f"Spawned teammate '{name}' ({role}) on {task.id} (cwd: {resolved_cwd})"

    def _release_completed_assignment_if_needed(self, name: str) -> None:
        assignment = self.assignments.get(name)
        if not assignment:
            return
        task_id = assignment["task_id"]
        try:
            task = self.task_store.load(task_id)
            if task.status != DAGTaskStatus.IN_PROGRESS.value or task.owner != name:
                self._clear_assignment(name)
        except Exception:
            self._clear_assignment(name)

    def _build_teammate_hooks(self, info: TeammateInfo) -> HookManager:
        hooks = HookManager()
        teammate_runs_dir = (self.runs_dir / "teammates" / info.name).resolve()
        hooks.register_plugin(TrajectoryHook(runs_dir=teammate_runs_dir))
        hooks.register_plugin(PlanGateHook(runtime=self, teammate_name=info.name))
        hooks.register_plugin(info.permission_hook)
        compactor_cfg = CompactionConfig(
            max_single_tool_output_chars=25_000,
            preview_chars=1500,
            soft_threshold_chars=160_000,
            max_history_messages=60,
            keep_recent_tool_results=6,
            hard_threshold_chars=999_999_999,
        )
        compactor = ContextCompactor(
            workdir=info.registry.workdir,
            base_runs_dir=teammate_runs_dir,
            config=compactor_cfg,
        )
        hooks.register_plugin(CompactorHook(compactor=compactor))
        return hooks

    async def _teammate_loop(self, name: str) -> None:
        info = self.teammates[name]
        turn_index = 0
        try:
            while not info.shutdown_requested:
                # ---------------- WORK 阶段 ----------------
                info.status = "working"
                if turn_index > 0:
                    info.state.reset_for_next_turn(max_steps=info.max_steps_per_turn)
                turn_index += 1

                hooks = self._build_teammate_hooks(info)
                loop_engine = AgentLoop(
                    client=self.client,
                    registry=info.registry,
                    hooks=hooks,
                    system_prompt=info.state.messages[0]["content"],
                )
                try:
                    await loop_engine.run(info.state)
                except Exception as e:
                    info.state.mark_failed(f"Teammate loop error: {e}")
                    info.last_error = str(e)

                current_assignment = self.assignments.get(name) or {}
                current_task_id = current_assignment.get("task_id")
                task_status = None
                if current_task_id:
                    try:
                        task_status = self.task_store.load(current_task_id).status
                    except Exception:
                        task_status = None

                result_text = (
                    (info.state.final_answer or "").strip()
                    or info.state.last_error
                    or "Turn finished without text output."
                )
                if (
                    task_status == DAGTaskStatus.IN_PROGRESS.value
                    and not result_text.startswith("[Task still in_progress")
                ):
                    result_text = (
                        f"[Task still in_progress: {current_task_id} 未调用 complete_task] "
                        + result_text
                    )
                self.bus.send(
                    from_agent=name,
                    to_agent="lead",
                    content=result_text,
                    msg_type="result",
                    metadata={
                        "status": info.state.status.value,
                        "task_id": current_task_id,
                        "task_status": task_status,
                    },
                )
                self._release_completed_assignment_if_needed(name)

                if info.shutdown_requested:
                    break

                info.status = "idle"
                self.bus.send(
                    from_agent=name,
                    to_agent="lead",
                    content="Waiting for more work.",
                    msg_type="idle_notification",
                )

                # ---------------- IDLE 阶段 ----------------
                woke_up = False
                while not info.shutdown_requested and not woke_up:
                    inbox = await self.bus.wait_for_messages(name, timeout=self.idle_scan_interval)
                    if inbox:
                        woke_up = self._handle_teammate_inbox(info, inbox)
                        if info.shutdown_requested or woke_up:
                            break
                        continue

                    if self.plan_gates.get(name) == "pending":
                        continue

                    # 优先恢复自身未完成的 in_progress 任务
                    task = self.task_store.find_in_progress_by_owner(name)
                    if task is not None:
                        resolved_cwd, err = self._resolve_task_cwd(task)
                        if err or resolved_cwd is None:
                            info.last_error = f"Resume cwd error for {task.id}: {err}"
                            continue
                        if (self.assignments.get(name) or {}).get("task_id") != task.id:
                            self._set_assignment(name, task.id, resolved_cwd)
                        info.state.add_user_message(
                            f"[Resume task {task.id}] {task.subject}\n"
                            f"Description: {task.description or '(none)'}\n"
                            f"Working directory: {resolved_cwd}"
                        )
                        info.state.current_goal = task.subject
                        woke_up = True
                        break

                    # 其次扫描共享任务板认领 ready task
                    for candidate in self.task_store.scan_unclaimed_ready():
                        resolved_cwd, err = self._resolve_task_cwd(candidate)
                        if err or resolved_cwd is None:
                            continue
                        ok, _ = self.task_store.claim(task_id=candidate.id, owner=name)
                        if ok:
                            self._set_assignment(name, candidate.id, resolved_cwd)
                            info.state.add_user_message(
                                f"[Auto-claimed task {candidate.id}] {candidate.subject}\n"
                                f"Description: {candidate.description or '(none)'}\n"
                                f"Working directory: {resolved_cwd}"
                            )
                            info.state.current_goal = candidate.subject
                            woke_up = True
                            break
        except asyncio.CancelledError:
            info.status = "stopped"
            raise
        finally:
            info.status = "stopped"

    def _handle_teammate_inbox(
        self, info: TeammateInfo, inbox: List[Dict[str, Any]]
    ) -> bool:
        """处理队友收件箱消息，返回 True 表示需要立即唤醒进入 WORK"""
        woke_up = False
        for msg in inbox:
            mtype = msg.get("type", "message")
            meta = msg.get("metadata") or {}
            content = msg.get("content", "")

            if mtype == "shutdown_request":
                req_id = meta.get("request_id", "")
                if req_id:
                    self.protocols.resolve(
                        request_id=req_id,
                        expected_type="shutdown",
                        approved=True,
                        feedback="Teammate acknowledged shutdown",
                    )
                self.bus.send(
                    from_agent=info.name,
                    to_agent="lead",
                    content="Shutting down gracefully.",
                    msg_type="shutdown_response",
                    metadata={"request_id": req_id, "approved": True},
                )
                info.shutdown_requested = True
                return False

            if mtype == "plan_request":
                self.plan_gates[info.name] = "required"
                info.state.add_user_message(
                    f"[Lead plan_request] {content or 'Please submit your plan with submit_plan before making edits.'}"
                )
                woke_up = True

            elif mtype == "plan_approval_response":
                approved = bool(meta.get("approved", False))
                req_ver = meta.get("work_version")
                req_task = meta.get("task_id")
                cur_ver = self.work_versions.get(info.name)
                cur_task = (self.assignments.get(info.name) or {}).get("task_id")
                if req_ver == cur_ver and req_task == cur_task:
                    self.plan_gates[info.name] = "approved" if approved else "rejected"
                    status_label = "APPROVED" if approved else "REJECTED"
                    info.state.add_user_message(
                        f"[Plan {status_label}] {content}"
                    )
                    woke_up = True
                else:
                    info.state.add_user_message(
                        "[Plan approval ignored] Task or work version changed since submission."
                    )
                    woke_up = True

            else:
                sender = msg.get("from", "lead")
                info.state.add_user_message(f"[Message from {sender}] {content}")
                woke_up = True

        return woke_up

    # ------------------------------------------------------------------
    # Lead 侧控制与事件消费接口
    # ------------------------------------------------------------------

    def list_teammates(self) -> str:
        if not self.teammates:
            return "No active or recorded teammates."
        lines = []
        for name, info in self.teammates.items():
            assignment = self.assignments.get(name)
            task_str = assignment["task_id"] if assignment else "none"
            gate = self.plan_gates.get(name, "not_required")
            lines.append(
                f"- {name} ({info.role}) | status={info.status} | task={task_str} | plan_gate={gate}"
            )
        return "\n".join(lines)

    def send_lead_message(self, to: str, content: str) -> str:
        if to not in self.teammates:
            return f"Error: Unknown teammate '{to}'"
        self.bus.send(from_agent="lead", to_agent=to, content=content, msg_type="message")
        return f"Sent message to {to}"

    def request_plan(self, teammate: str, reason: str = "") -> str:
        info = self.teammates.get(teammate)
        if info is None or info.status == "stopped":
            return f"Error: Teammate '{teammate}' is not active"
        self.plan_gates[teammate] = "required"
        self.bus.send(
            from_agent="lead",
            to_agent=teammate,
            content=reason or "Lead requires a plan before further modifications.",
            msg_type="plan_request",
        )
        return f"Requested plan from '{teammate}'"

    def review_plan(self, request_id: str, approve: bool, feedback: str = "") -> str:
        ok, msg, req = self.protocols.resolve(
            request_id=request_id,
            expected_type="plan_approval",
            approved=approve,
            feedback=feedback,
        )
        if not ok or req is None:
            return f"Error: {msg}"

        self.bus.send(
            from_agent="lead",
            to_agent=req.sender,
            content=feedback or ("Plan approved." if approve else "Plan rejected."),
            msg_type="plan_approval_response",
            metadata={
                "request_id": request_id,
                "approved": approve,
                "work_version": req.work_version,
                "task_id": req.task_id,
            },
        )
        return f"Plan {request_id} for '{req.sender}' {'approved' if approve else 'rejected'}"

    def request_shutdown(self, teammate: str, reason: str = "") -> str:
        info = self.teammates.get(teammate)
        if info is None or info.status == "stopped":
            return f"Error: Teammate '{teammate}' is not active"
        req = self.protocols.create_request(
            req_type="shutdown",
            sender="lead",
            target=teammate,
            payload=reason,
        )
        self.bus.send(
            from_agent="lead",
            to_agent=teammate,
            content=reason or "Shutdown requested by Lead.",
            msg_type="shutdown_request",
            metadata={"request_id": req.request_id},
        )
        return f"Sent shutdown_request ({req.request_id}) to '{teammate}'"

    def has_lead_events(self) -> bool:
        return self.bus.peek("lead")

    def has_active_teammates(self) -> bool:
        """检查当前是否存在处于 working 状态的队友"""
        return any(t.status == "working" for t in self.teammates.values())

    def consume_lead_inbox(self) -> List[Dict[str, Any]]:
        messages = self.bus.read_inbox("lead")
        for msg in messages:
            mtype = msg.get("type", "")
            meta = msg.get("metadata") or {}
            if mtype == "shutdown_response":
                req_id = meta.get("request_id")
                if req_id:
                    req = self.protocols.get(req_id)
                    if req is not None and req.status == "pending":
                        self.protocols.resolve(
                            request_id=req_id,
                            expected_type="shutdown",
                            approved=bool(meta.get("approved", True)),
                            feedback=msg.get("content", ""),
                        )
        return messages

    @staticmethod
    def format_lead_events(events: List[Dict[str, Any]]) -> str:
        lines = ["[Team events]"]
        for ev in events:
            sender = ev.get("from", "unknown")
            mtype = ev.get("type", "message")
            content = ev.get("content", "")
            meta = ev.get("metadata") or {}
            extra = ""
            if "request_id" in meta:
                extra = f" (request_id={meta['request_id']})"
            elif meta.get("task_id"):
                extra = f" (task_id={meta['task_id']})"
            lines.append(f"- [{mtype}] from {sender}{extra}: {content}")
        return "\n".join(lines)

    async def shutdown_all(self, timeout: float = 5.0) -> None:
        """优雅关闭所有活跃队友，超时后取消剩余协程"""
        active_names = [
            name for name, info in self.teammates.items() if info.status != "stopped"
        ]
        for name in active_names:
            self.request_shutdown(name, reason="Session closing")

        pending_tasks = [t for t in self.tasks.values() if not t.done()]
        if pending_tasks:
            _, pending = await asyncio.wait(pending_tasks, timeout=timeout)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)


class TeamTool:
    """
    Lead 侧团队编排工具插件 (符合 ClosablePlugin 协议)
    """

    def __init__(self, runtime: TeamRuntime):
        self.runtime = runtime

    def register_to(self, registry: ToolRegistry) -> None:
        registry.register(
            name="spawn_teammate",
            description="派生一个持久队友协程去认领并执行指定任务（必须先取得用户确认再调用）。",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "队友唯一名称（如 alice、bob）"},
                    "role": {"type": "string", "description": "队友职责角色描述"},
                    "task_id": {"type": "string", "description": "初始分配的任务 ID"},
                    "require_plan": {
                        "type": "boolean",
                        "description": "是否在修改文件或运行命令前强制要求先提交计划审批，默认 false",
                    },
                },
                "required": ["name", "role", "task_id"],
            },
            handler=self.runtime.spawn_teammate,
        )
        registry.register(
            name="list_teammates",
            description="列出当前所有团队队友的运行状态、认领任务与计划门禁状态。",
            parameters={"type": "object", "properties": {}},
            handler=self.runtime.list_teammates,
        )
        registry.register(
            name="send_message",
            description="向指定队友发送指导消息或反馈。",
            parameters={
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "队友名称"},
                    "content": {"type": "string", "description": "消息内容"},
                },
                "required": ["to", "content"],
            },
            handler=self.runtime.send_lead_message,
        )
        registry.register(
            name="request_plan",
            description="要求指定队友在继续修改前提交实施计划供审批。",
            parameters={
                "type": "object",
                "properties": {
                    "teammate": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["teammate"],
            },
            handler=self.runtime.request_plan,
        )
        registry.register(
            name="review_plan",
            description="审批队友提交的计划（根据 request_id 批准或驳回）。",
            parameters={
                "type": "object",
                "properties": {
                    "request_id": {"type": "string"},
                    "approve": {"type": "boolean"},
                    "feedback": {"type": "string"},
                },
                "required": ["request_id", "approve"],
            },
            handler=self.runtime.review_plan,
        )
        registry.register(
            name="request_shutdown",
            description="向指定队友发送平滑关机请求。",
            parameters={
                "type": "object",
                "properties": {
                    "teammate": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["teammate"],
            },
            handler=self.runtime.request_shutdown,
        )

    async def close(self) -> None:
        await self.runtime.shutdown_all()


class TeamHook:
    """
    Lead 侧收件箱事件投递切面 (符合 HookPlugin 协议)
    在 UserPromptSubmit 与 StepStart 自动消费 Lead 收件箱并注入 [Team events]。
    """

    def __init__(self, runtime: TeamRuntime):
        self.runtime = runtime

    def register_to(self, manager: HookManager) -> None:
        manager.register("UserPromptSubmit", self._on_user_prompt)
        manager.register("StepStart", self._on_step_start)

    def _inject_events(self, state: AgentState) -> None:
        if self.runtime.has_lead_events():
            events = self.runtime.consume_lead_inbox()
            if events:
                state.add_user_message(self.runtime.format_lead_events(events))

    def _on_user_prompt(self, prompt: str, state: AgentState) -> None:
        self._inject_events(state)

    def _on_step_start(self, state: AgentState) -> None:
        self._inject_events(state)
