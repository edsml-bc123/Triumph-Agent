"""
triumph-agent 集成操作系统内核 (Integrated Agent Engine)
========================================================
V6.1 核心架构：
1. 内核与终端外壳彻底解耦：
   - 统一装配并托管全部 15 个子系统，支持无头 (Headless) Python API 与测试直接驱动；
   - main.py / 未来的 HTTP/WS 服务仅作为薄外壳适配器调用本内核。
2. 4 路统一异步事件唤醒 (Unified Event Wakeup)：
   - 完整覆盖 user / cron / team / job 四类事件源；
   - 后台线程 (CronScheduler / JobManager) 严格通过 loop.call_soon_threadsafe 唤醒事件循环；
   - _turn_lock (asyncio.Lock) 严格串行化 Lead 轮次，防止并发踩踏 session_messages。
3. 前后台执行模式隔离：
   - 前台用户输入遵循 engine.interactive；
   - 后台自主唤醒轮次强制 state.interactive = False，遇到 ASK 权限静默拒绝，绝不抢占 stdin。
4. 统一会话生命周期治理：
   - reset_session() 原子级联切换全部 9 个会话级组件目录与状态，根治 /clear 状态撕裂；
   - shutdown() 幂等逆序优雅回收所有后台线程、队友协程、子进程组、MCP 连接与 HTTP 连接池。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from loguru import logger

from client import AsyncCloseable, DashScopeClient, LLMClient
from context import BudgetHook, CompactionConfig, CompactorHook, CompactTool, ContextCompactor
from goal import GoalController, GoalHook, PromptGoalEvaluator
from mcp import MCPTool
from memory import MemoryHook, MemoryManager
from orchestration import (
    CronHook,
    CronScheduler,
    CronTool,
    DAGTaskTool,
    JobHook,
    JobManager,
    JobTool,
    SubAgentTool,
    TaskStore,
    TeamHook,
    TeamRuntime,
    TeamTool,
    WorktreeManager,
    WorktreeTool,
)
from runtime.event import TrajectoryHook
from runtime.hooks import HookManager
from runtime.loop import AgentLoop
from runtime.session import SessionContext
from runtime.state import AgentState, AgentStatus
from security import PermissionHook
from skills import SkillLoader, SkillTool
from tools import BuiltinTool, ToolRegistry
from workflow import (
    DashScopeAgentRunner,
    WorkflowRuntime,
    WorkflowTool,
    create_default_workflow_registry,
)


@dataclass
class EngineConfig:
    """AgentEngine 运行时配置对象（取代散装构造参数）"""

    interactive: bool = True
    max_total_tokens: int = 250000
    max_steps: int = 20
    auto_approve_writes: bool = False
    enable_memory: bool = True
    enable_goal_gate: bool = True
    enable_cron_heartbeat: bool = True
    compactor_config: Optional[CompactionConfig] = None
    mcp_config_path: Optional[Path] = None
    readonly_mcp_tools: Optional[Iterable[str]] = None
    skills_dir: Optional[Path] = None
    inline_skills: bool = False
    trajectories_dir: Optional[Path] = None
    extra_env: Optional[Dict[str, str]] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    enable_thinking: Optional[bool] = None

    @classmethod
    def for_eval(
        cls,
        *,
        max_steps: int,
        max_total_tokens: int = 250_000,
        extra_env: Optional[Dict[str, str]] = None,
        enable_goal_gate: bool = False,
        enable_memory: bool = False,
        skills_dir: Optional[Path] = None,
        inline_skills: bool = False,
        trajectories_dir: Optional[Path] = None,
        compactor_config: Optional[CompactionConfig] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        enable_thinking: Optional[bool] = None,
    ) -> "EngineConfig":
        """无头评测/RL 专用工厂配置"""
        return cls(
            interactive=False,
            max_total_tokens=max_total_tokens,
            max_steps=max_steps,
            auto_approve_writes=True,
            enable_memory=enable_memory,
            enable_goal_gate=enable_goal_gate,
            enable_cron_heartbeat=False,
            skills_dir=skills_dir,
            inline_skills=inline_skills,
            trajectories_dir=trajectories_dir,
            extra_env=extra_env,
            compactor_config=compactor_config,
            temperature=temperature,
            top_p=top_p,
            enable_thinking=enable_thinking,
        )


class AgentEngine:
    """
    triumph-agent 核心运行内核 (Single-Event-Loop Async OS Kernel)
    """

    def __init__(
        self,
        workdir: Optional[Path] = None,
        client: Optional[LLMClient] = None,
        config: Optional[EngineConfig] = None,
    ):
        cfg = config or EngineConfig()
        self.config = cfg
        self.workdir = (workdir or Path.cwd()).resolve()
        self.interactive = cfg.interactive
        self.max_total_tokens = cfg.max_total_tokens
        self.max_steps = cfg.max_steps
        self.enable_cron_heartbeat = cfg.enable_cron_heartbeat
        self.enable_memory = cfg.enable_memory
        self.enable_goal_gate = cfg.enable_goal_gate

        # Client 托管（允许外部注入 Mock Client；内部创建时在 shutdown 中负责关闭）
        self._owns_client = client is None
        self.client: LLMClient = client if client is not None else DashScopeClient()

        # 运行时并发与唤醒原语
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._turn_lock = asyncio.Lock()
        self.wakeup_event = asyncio.Event()
        self._started = False
        self._closed = False

        # 会话级上下文状态
        self.session = SessionContext(workdir=self.workdir)
        self.session_messages: List[Dict[str, Any]] = []
        self.session_total_tokens: int = 0

        # 1. 基础容器与存储层
        self.registry = ToolRegistry(workdir=self.workdir)
        self.job_manager = JobManager(
            workdir=self.workdir,
            runs_dir=self.session.runs_dir,
            on_complete=self._on_background_event,
        )
        self.task_store = TaskStore(workdir=self.workdir, tasks_dir=self.session.tasks_dir)
        self.skill_loader = SkillLoader(skills_dir=(cfg.skills_dir or (self.workdir / "skills")))

        # 2. 上下文压缩与长期记忆
        effective_compactor_cfg = cfg.compactor_config or CompactionConfig(
            max_single_tool_output_chars=20_000,
            preview_chars=1200,
            max_history_messages=30,
            keep_recent_tool_results=2,
            soft_threshold_chars=35_000,
            hard_threshold_chars=80_000,
        )
        self.compactor = ContextCompactor(
            workdir=self.workdir,
            config=effective_compactor_cfg,
            base_runs_dir=self.session.runs_dir,
        )
        self.memory_mgr = MemoryManager(workdir=self.workdir)

        # 3. 调度、隔离、工作流、目标闭环与团队协同
        self.cron_scheduler = CronScheduler(
            storage_path=self.session.session_dir / "crons.json",
            on_due=self._on_background_event,
        )
        self.worktree_manager = WorktreeManager(workdir=self.workdir, task_store=self.task_store)
        self.goal_evaluator = PromptGoalEvaluator(client=self.client)
        self.goal_controller = GoalController(
            evaluator=self.goal_evaluator,
            events_path=self.session.session_dir / "goal_events.jsonl",
        )
        self.workflow_registry = create_default_workflow_registry()
        self.workflow_runtime = WorkflowRuntime(
            registry=self.workflow_registry,
            runner=DashScopeAgentRunner(client=self.client),
            workflows_dir=self.session.workflows_dir,
            workdir=self.workdir,
        )
        self.team_runtime = TeamRuntime(
            client=self.client,
            task_store=self.task_store,
            workdir=self.workdir,
            mailboxes_dir=self.session.mailboxes_dir,
            runs_dir=self.session.runs_dir,
            cwd_resolver=self.worktree_manager.resolve_task_cwd,
            on_lead_event=self._on_background_event,
        )

        # 4. 装配工具插件（修复 SubAgentTool 显式绑定 session.runs_dir）
        self.subagent_tool = SubAgentTool(
            client=self.client,
            workdir=self.workdir,
            runs_dir=self.session.runs_dir,
        )
        resolved_mcp_cfg = cfg.mcp_config_path or (self.workdir / "mcp.json")
        self.mcp_tool = (
            MCPTool.from_config(resolved_mcp_cfg, workdir=self.workdir)
            if resolved_mcp_cfg.exists()
            else MCPTool()
        )
        self.cron_tool = CronTool(scheduler=self.cron_scheduler)

        self.registry.register_plugin(
            BuiltinTool(workdir=self.workdir, job_manager=self.job_manager, extra_env=cfg.extra_env)
        )
        self.registry.register_plugin(JobTool(manager=self.job_manager))
        self.registry.register_plugin(DAGTaskTool(store=self.task_store))
        self.registry.register_plugin(self.subagent_tool)
        self.registry.register_plugin(SkillTool(loader=self.skill_loader))
        self.registry.register_plugin(self.mcp_tool)
        self.registry.register_plugin(CompactTool(compactor=self.compactor, client=self.client))
        self.registry.register_plugin(self.cron_tool)
        self.registry.register_plugin(TeamTool(runtime=self.team_runtime))
        self.registry.register_plugin(WorktreeTool(manager=self.worktree_manager))
        self.registry.register_plugin(WorkflowTool(runtime=self.workflow_runtime))

        # 5. 装配生命周期切面钩子 (AOP)
        self.trajectory_hook = TrajectoryHook(runs_dir=cfg.trajectories_dir or self.session.runs_dir)
        self.permission_hook = PermissionHook(
            workdir=self.workdir,
            interactive=self.interactive,
            auto_approve_writes=cfg.auto_approve_writes,
            readonly_mcp_tools=(
                self.mcp_tool.auto_approved_tools
                if cfg.readonly_mcp_tools is None
                else cfg.readonly_mcp_tools
            ),
        )
        has_bg_work = lambda: (
            self.job_manager.has_running_jobs() or self.team_runtime.has_active_teammates()
        )

        self.hooks = HookManager()
        self.hooks.register_plugin(self.trajectory_hook)
        self.hooks.register_plugin(self.permission_hook)
        self.hooks.register_plugin(BudgetHook(max_total_tokens=self.max_total_tokens))
        self.hooks.register_plugin(CompactorHook(compactor=self.compactor, client=self.client))
        if self.enable_memory:
            self.hooks.register_plugin(MemoryHook(manager=self.memory_mgr, client=self.client))
        self.hooks.register_plugin(JobHook(manager=self.job_manager))
        self.hooks.register_plugin(CronHook(scheduler=self.cron_scheduler))
        self.hooks.register_plugin(TeamHook(runtime=self.team_runtime))
        if self.enable_goal_gate:
            self.hooks.register_plugin(
                GoalHook(controller=self.goal_controller, background_check=has_bg_work)
            )

        # 6. 核心执行循环引擎
        self.loop_engine = AgentLoop(
            client=self.client,
            registry=self.registry,
            hooks=self.hooks,
            skill_loader=self.skill_loader,
            inline_skills=cfg.inline_skills,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            enable_thinking=cfg.enable_thinking,
        )

    # ------------------------------------------------------------------
    # 跨线程安全唤醒桥接
    # ------------------------------------------------------------------

    def _on_background_event(self, _payload: Any = None) -> None:
        self.notify_wakeup()

    def notify_wakeup(self) -> None:
        """
        统一唤醒通知入口：
        - 后台 OS 线程 (Cron/Job) 调用时通过 loop.call_soon_threadsafe 安全投递；
        - 主事件循环线程调用时直接 set()；
        - 事件循环尚未绑定或已关闭时安全忽略。
        """
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is loop:
            self.wakeup_event.set()
        else:
            try:
                loop.call_soon_threadsafe(self.wakeup_event.set)
            except RuntimeError:
                pass

    def has_pending_events(self) -> bool:
        """检查三类后台事件源（Cron / Team / Job）是否存在待处理事件"""
        return (
            self.cron_scheduler.has_pending_jobs()
            or self.team_runtime.has_lead_events()
            or self.job_manager.has_unnotified_completions()
        )

    def next_pending_event_source(self) -> Optional[str]:
        """按优先级返回下一待处理的后台事件源名称"""
        if self.cron_scheduler.has_pending_jobs():
            return "cron"
        if self.team_runtime.has_lead_events():
            return "team"
        if self.job_manager.has_unnotified_completions():
            return "job"
        return None

    # ------------------------------------------------------------------
    # 生命周期管理 (Start / Reset / Shutdown)
    # ------------------------------------------------------------------

    async def start(self) -> AgentEngine:
        """绑定当前运行事件循环并按需启动后台心跳服务"""
        self._loop = asyncio.get_running_loop()
        self._closed = False
        if not self._started:
            if self.enable_cron_heartbeat:
                self.cron_scheduler.start()
            self._started = True
        return self

    async def __aenter__(self) -> AgentEngine:
        return await self.start()

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.shutdown()

    async def reset_session(self) -> SessionContext:
        """
        原子级联重置会话：
        清空会话消息与 Token 统计，并将全部 9 个会话级组件统一切换到全新 Session 目录。
        """
        async with self._turn_lock:
            await self.team_runtime.shutdown_all()
            self.session_messages.clear()
            self.session_total_tokens = 0
            self.session.reset()

            # 统一级联重置所有会话作用域组件
            self.task_store.reset_session(tasks_dir=self.session.tasks_dir)
            self.job_manager.reset_session(runs_dir=self.session.runs_dir)
            self.cron_scheduler.reset_session(storage_path=self.session.session_dir / "crons.json")
            self.compactor.reset_session(base_runs_dir=self.session.runs_dir)
            self.trajectory_hook.reset_session(runs_dir=self.session.runs_dir)
            self.subagent_tool.reset_session(runs_dir=self.session.runs_dir)
            self.team_runtime.reset_session(
                mailboxes_dir=self.session.mailboxes_dir,
                runs_dir=self.session.runs_dir,
            )
            self.goal_controller.reset_session(
                events_path=self.session.session_dir / "goal_events.jsonl"
            )
            self.workflow_runtime.reset_session(self.session.workflows_dir)
            self.wakeup_event.clear()

            return self.session

    async def shutdown(self) -> None:
        """
        幂等优雅关停：
        严格按依赖逆序回收 Cron -> Teammates -> Jobs -> Registry/MCP -> Client -> Terminal。
        """
        if self._closed:
            return
        self._closed = True

        try:
            self.cron_scheduler.stop()
        except Exception as e:
            logger.warning(f"[AgentEngine] 关闭 CronScheduler 异常: {e}")

        try:
            await self.team_runtime.shutdown_all()
        except Exception as e:
            logger.warning(f"[AgentEngine] 关闭 TeamRuntime 异常: {e}")

        try:
            self.job_manager.shutdown_all()
        except Exception as e:
            logger.warning(f"[AgentEngine] 关闭 JobManager 异常: {e}")

        try:
            await self.registry.close()
        except Exception as e:
            logger.warning(f"[AgentEngine] 关闭 ToolRegistry/MCP 异常: {e}")

        if self._owns_client and isinstance(self.client, AsyncCloseable):
            try:
                await self.client.close()
            except Exception as e:
                logger.warning(f"[AgentEngine] 关闭 LLMClient 异常: {e}")

    # ------------------------------------------------------------------
    # 宿主控制面 (Host Control Plane)
    # ------------------------------------------------------------------

    def get_status(self) -> str:
        """返回 OS 运行时全景状态快照"""
        jobs = self.job_manager.list_jobs()
        running_jobs = sum(1 for j in jobs if j.status.value == "running")
        unnotified_jobs = int(self.job_manager.has_unnotified_completions())
        crons = self.cron_scheduler.list_jobs()
        pending_crons = sum(1 for c in crons if c.pending_delivery)
        connected_mcp = sorted(self.mcp_tool.clients.keys())
        mcp_summary = ", ".join(connected_mcp) if connected_mcp else "(none)"
        active_teammates = sum(
            1 for t in self.team_runtime.teammates.values() if t.status != "stopped"
        )

        lines = [
            "=== triumph-agent OS Status ===",
            f"Session ID: {self.session.session_id}",
            f"Workdir: {self.workdir}",
            f"Context Messages: {len(self.session_messages)}",
            f"Tokens: {self.session_total_tokens} / {self.max_total_tokens}",
            f"MCP Servers (connected): {mcp_summary}",
            f"Jobs: total={len(jobs)}, running={running_jobs}, pending_notify={unnotified_jobs}",
            f"Cron: total={len(crons)}, pending_delivery={pending_crons}",
            f"Teammates (active): {active_teammates}",
            self.team_runtime.list_teammates(),
            "Worktrees:",
            self.worktree_manager.list_worktrees(),
            "Goal:",
            self.goal_controller.status(current_tokens=self.session_total_tokens),
        ]
        return "\n".join(lines)

    def remove_worktree(self, name: str, discard_changes: bool = False) -> str:
        """宿主侧安全移除 Worktree 目录（自动校验活跃队友租约）"""
        return self.worktree_manager.remove(
            name=name,
            discard_changes=discard_changes,
            active_assignments=self.team_runtime.assignments,
        )

    # ------------------------------------------------------------------
    # 核心执行入口
    # ------------------------------------------------------------------

    async def run_turn(
        self,
        user_input: Optional[str] = None,
        trigger_source: Optional[str] = None,
    ) -> Optional[AgentState]:
        """
        在 _turn_lock 保护下串行执行一轮 Lead AgentLoop：
        - user_input 非空且 trigger_source 为 None/'user'：前台用户轮次（interactive=self.interactive）；
        - user_input 为空或指定后台事件源：自动消费待处理事件并以 interactive=False 自主执行。
        """
        async with self._turn_lock:
            if self._loop is None:
                self._loop = asyncio.get_running_loop()

            if user_input is not None and trigger_source in (None, "user"):
                source = "user"
                effective_interactive = self.interactive
            else:
                source = trigger_source or self.next_pending_event_source()
                if source is None:
                    self.wakeup_event.clear()
                    return None
                effective_interactive = False

            state = AgentState(
                max_steps=self.max_steps,
                interactive=effective_interactive,
                trigger_source=source,
            )
            if self.session_messages:
                state.messages.extend(self.session_messages)

            if source == "cron":
                if not self.cron_scheduler.has_pending_jobs():
                    if not self.has_pending_events():
                        self.wakeup_event.clear()
                    return None
                state.current_goal = "执行已到期的定时调度任务"
                task_desc = "定时任务"
            elif source == "team":
                events = self.team_runtime.consume_lead_inbox()
                if not events:
                    if not self.has_pending_events():
                        self.wakeup_event.clear()
                    return None
                state.add_user_message(self.team_runtime.format_lead_events(events))
                state.current_goal = "处理团队队友回传事件并继续协调推进"
                task_desc = "团队事件"
            elif source == "job":
                if not self.job_manager.has_unnotified_completions():
                    if not self.has_pending_events():
                        self.wakeup_event.clear()
                    return None
                state.add_user_message("检测到后台长作业已结束，请根据随后注入的作业通知汇总结果并继续推进。")
                state.current_goal = "处理已完成的后台长作业通知"
                task_desc = "后台作业完成事件"
            else:
                state.add_user_message(user_input or "")
                state.current_goal = user_input or ""
                task_desc = "用户指令任务"

            logger.info(
                "启动{} | Run ID: {} | interactive={} | 携带历史上下文: {} 条消息",
                task_desc,
                state.run_id,
                state.interactive,
                len(self.session_messages),
            )
            start_time = self._loop.time()

            try:
                await self.loop_engine.run(state)
            except Exception as e:
                state.mark_failed(f"未知异常中断: {e}")
                logger.error("运行时出现未捕获异常: {}", e)

            elapsed = self._loop.time() - start_time
            self.session_total_tokens += state.total_tokens

            if state.status == AgentStatus.SUCCESS:
                self.session_messages = list(state.messages)
                logger.success(
                    "{}执行成功 | 步数: {} | 耗时: {:.2f}s | Token开销: {} | 当前会话上下文深度: {} 条",
                    task_desc,
                    state.step_count,
                    elapsed,
                    state.total_tokens,
                    len(self.session_messages),
                )
            else:
                logger.error(
                    "{}执行中断/失败 | 状态: {} | 步数: {} | 错误: {}",
                    task_desc,
                    state.status.value,
                    state.step_count,
                    state.last_error,
                )

            if not self.has_pending_events():
                self.wakeup_event.clear()

            return state
