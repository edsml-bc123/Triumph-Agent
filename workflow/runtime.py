"""
triumph-agent 确定性工作流运行时与编排原语 (Workflow Runtime)
================================================================
对标 learn-claude-code s16_workflow_runtime (The plan is code)：
1. 原生 asyncio 编排原语 (ExecutionContext)：
   - agent(): 单步无工具子推理 + 语义 Hash 缓存命中 + Schema 校验与失败自动重试 1 次；
   - parallel(): 等齐屏障并发执行（即使某分支失败也等待其他已启动分支落盘 journal 再抛错）；
   - pipeline(): 多 item 异步流水线，单 item 串行推进阶段，多 item 间并发执行；
   - phase() / log(): 结构化进度事件流；
2. 可信脚本注册表 (WorkflowRegistry) 与安全工具适配 (WorkflowTool)：
   - 模型仅能按枚举名触发宿主预注册的可信工作流并传入参数，绝不执行模型临时代码。
"""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from loguru import logger

from client import DashScopeClient
from tools.registry import ToolRegistry
from workflow.journal import (
    MISS,
    VALID_WORKFLOW_NAME,
    WorkflowJournal,
    stable_call_key,
)
from workflow.schema import (
    SimpleJsonSchema,
    WorkflowSchemaError,
    parse_structured_json,
)

CST = timezone(timedelta(hours=8))


class WorkflowError(Exception):
    """工作流运行时基础异常"""


class WorkflowInputError(WorkflowError):
    """工作流元数据或入参校验异常"""


def validate_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    """启动前校验宿主注册的工作流元数据"""
    if not isinstance(meta, dict):
        raise WorkflowInputError("Workflow meta must be a dict")
    name = meta.get("name")
    desc = meta.get("description")
    if not isinstance(name, str) or not VALID_WORKFLOW_NAME.fullmatch(name) or ".." in name:
        raise WorkflowInputError(f"Invalid workflow name slug: {name!r}")
    if not isinstance(desc, str) or not desc.strip():
        raise WorkflowInputError("Workflow meta must contain a non-empty description")
    if "phases" in meta:
        phases = meta["phases"]
        if not isinstance(phases, list) or not all(isinstance(p, str) and p.strip() for p in phases):
            raise WorkflowInputError("Workflow meta 'phases' must be a list of non-empty strings")
    return meta


class DashScopeAgentRunner:
    """基于 DashScopeClient 的无工具单步子推理执行器"""

    def __init__(self, client: DashScopeClient, model: Optional[str] = None):
        self.client = client
        self.model = model

    async def run(
        self,
        prompt: str,
        schema: Optional[Dict[str, Any]] = None,
        label: str = "",
    ) -> Tuple[Any, int]:
        system_prompt = (
            "你是一个确定性工作流中的单步分析子代理，不持有任何外部工具。\n"
            "请仅根据输入内容给出准确、客观的分析结果。"
        )
        user_prompt = prompt
        if schema is not None:
            schema_str = json.dumps(schema, ensure_ascii=False)
            system_prompt += (
                "\n必须严格只输出一个符合指定 JSON Schema 的纯 JSON 对象，不要包含任何额外解释。"
            )
            user_prompt += f"\n\n[Output JSON Schema]\n{schema_str}"

        extra_kwargs: Dict[str, Any] = {}
        if schema is not None and schema.get("type") == "object":
            extra_kwargs["response_format"] = {"type": "json_object"}

        logger.debug(
            f"[WorkflowRunner] 执行子推理 | label={label or 'anonymous'} | model={self.model or self.client.default_model}"
        )
        response = await self.client.chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            tools=None,
            model=self.model,
            temperature=0.2,
            **extra_kwargs,
        )
        tokens = response.usage.total_tokens if response.usage else 0
        if schema is not None:
            return parse_structured_json(response.content), tokens
        return (response.content or "").strip(), tokens


@dataclass
class LocalWorkflowTask:
    """单次工作流运行的生命周期状态与进度事件流"""

    task_id: str
    run_id: str
    meta: Dict[str, Any]
    status: str = "running"
    agent_count: int = 0
    cached_count: int = 0
    total_tokens: int = 0
    events: List[Dict[str, Any]] = field(default_factory=list)

    def progress_event(self, event_type: str, **data: Any) -> None:
        self.events.append({"type": event_type, "ts": time.time(), **data})


class ExecutionContext:
    """暴露给工作流脚本的确定性编排原语上下文"""

    def __init__(
        self,
        task: LocalWorkflowTask,
        journal: WorkflowJournal,
        runner: Any,
        args: Dict[str, Any],
        workdir: Optional[Path] = None,
        max_agents: int = 64,
        max_tokens: int = 500_000,
    ):
        self.task = task
        self.journal = journal
        self.runner = runner
        self.args = args
        self.workdir = (workdir or Path.cwd()).resolve()
        self.max_agents = max_agents
        self.max_tokens = max_tokens
        self.current_phase: Optional[str] = None

    def safe_path(self, rel_path: str) -> Path:
        """只读路径防逃逸校验，限制仅能访问工作区内部文件"""
        if not isinstance(rel_path, str) or not rel_path.strip():
            raise WorkflowInputError("Path must be a non-empty string")
        target = (self.workdir / rel_path).resolve()
        if not target.is_relative_to(self.workdir):
            raise WorkflowInputError(f"Path escapes workspace: {rel_path!r}")
        return target

    def phase(self, title: str) -> None:
        self.current_phase = title
        self.task.progress_event("workflow_phase", title=title)
        logger.info(f"[Workflow {self.task.run_id}] Phase -> {title}")

    def log(self, message: str) -> None:
        self.task.progress_event("workflow_log", message=message)
        logger.info(f"[Workflow {self.task.run_id}] {message}")

    async def agent(
        self,
        prompt: str,
        schema: Optional[Dict[str, Any]] = None,
        label: str = "",
        phase: Optional[str] = None,
    ) -> Any:
        eff_label = label or "agent"
        eff_phase = phase or self.current_phase
        key = stable_call_key("agent", eff_label, prompt, schema)

        cached = self.journal.cached(key)
        if cached is not MISS:
            self.task.cached_count += 1
            self.task.progress_event(
                "workflow_agent", label=eff_label, phase=eff_phase, status="cached"
            )
            return cached

        if self.task.agent_count >= self.max_agents:
            raise WorkflowError(
                f"Workflow exceeded max_agents limit ({self.max_agents})"
            )
        if self.task.total_tokens >= self.max_tokens:
            raise WorkflowError(
                f"Workflow exceeded max_tokens budget ({self.max_tokens})"
            )

        self.task.agent_count += 1
        self.task.progress_event(
            "workflow_agent", label=eff_label, phase=eff_phase, status="started"
        )

        value, tokens = await self.runner.run(prompt=prompt, schema=schema, label=eff_label)
        self.task.total_tokens += tokens

        if schema is not None:
            validator = SimpleJsonSchema(schema)
            ok, err = validator.validate(value)
            if not ok:
                retry_prompt = (
                    f"{prompt}\n\n"
                    f"[上一次输出未通过 Schema 校验: {err}]\n"
                    "请严格修正并只输出符合 JSON Schema 的合法 JSON。"
                )
                value, retry_tokens = await self.runner.run(
                    prompt=retry_prompt, schema=schema, label=eff_label
                )
                self.task.total_tokens += retry_tokens
                tokens += retry_tokens
                ok, err = validator.validate(value)
                if not ok:
                    raise WorkflowSchemaError(
                        f"agent({eff_label}) output invalid after retry: {err}"
                    )

        self.journal.record(key, value)
        self.task.progress_event(
            "workflow_agent",
            label=eff_label,
            phase=eff_phase,
            status="completed",
            tokens=tokens,
        )
        return value

    async def parallel(
        self, thunks: List[Callable[[], Awaitable[Any]]]
    ) -> List[Any]:
        """等齐屏障：等待所有分支执行完毕（确保成功分支落盘 journal）后再抛出异常"""
        if not thunks:
            return []
        results = await asyncio.gather(
            *[thunk() for thunk in thunks], return_exceptions=True
        )
        for item in results:
            if isinstance(item, BaseException):
                raise item
        return list(results)

    async def pipeline(
        self,
        items: List[Any],
        *stages: Callable[[Any, Any, int], Awaitable[Any]],
    ) -> List[Any]:
        """异步流水线：每个 item 独立串行推进各 stage，多 item 间并发执行"""
        async def _run_item(item: Any, idx: int) -> Any:
            val = item
            for stage in stages:
                val = await stage(val, item, idx)
            return val

        return await self.parallel(
            [lambda it=it, i=i: _run_item(it, i) for i, it in enumerate(items)]
        )


WorkflowScript = Callable[[ExecutionContext, Dict[str, Any]], Awaitable[Any]]


class WorkflowRegistry:
    """可信工作流脚本注册表"""

    def __init__(self) -> None:
        self._workflows: Dict[str, Tuple[Dict[str, Any], WorkflowScript]] = {}

    def register(self, meta: Dict[str, Any], script_fn: WorkflowScript) -> None:
        validated = validate_meta(meta)
        self._workflows[validated["name"]] = (validated, script_fn)

    def get(self, name: str) -> Tuple[Dict[str, Any], WorkflowScript]:
        if name not in self._workflows:
            raise WorkflowInputError(f"Unknown workflow: {name!r}")
        return self._workflows[name]

    def names(self) -> List[str]:
        return list(self._workflows.keys())

    def describe_all(self) -> str:
        if not self._workflows:
            return "(no workflows registered)"
        return "\n".join(
            f"- {name}: {meta['description']}"
            for name, (meta, _) in self._workflows.items()
        )


class WorkflowRuntime:
    """
    确定性工作流调度运行时
    负责生成 run_id、管理并发续跑锁、持久化快照/Journal/输出。
    """

    def __init__(
        self,
        registry: WorkflowRegistry,
        runner: Any,
        workflows_dir: Path,
        workdir: Optional[Path] = None,
        max_agents: int = 64,
        max_tokens: int = 500_000,
    ):
        self.registry = registry
        self.runner = runner
        self.workflows_dir = workflows_dir.resolve()
        self.workdir = (workdir or Path.cwd()).resolve()
        self.max_agents = max_agents
        self.max_tokens = max_tokens
        self._run_locks: Dict[str, asyncio.Lock] = {}

    def reset_session(self, workflows_dir: Path) -> None:
        self.workflows_dir = workflows_dir.resolve()
        self._run_locks.clear()

    def _get_lock(self, run_id: str) -> asyncio.Lock:
        lock = self._run_locks.get(run_id)
        if lock is None:
            lock = asyncio.Lock()
            self._run_locks[run_id] = lock
        return lock

    @staticmethod
    def _new_run_id(name: str) -> str:
        ts = datetime.now(CST).strftime("%Y%m%d_%H%M%S")
        return f"wf_{name}_{ts}_{secrets.token_hex(3)}"

    async def execute(
        self,
        name: str,
        args: Optional[Dict[str, Any]] = None,
        resume_from_run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        meta, script_fn = self.registry.get(name)
        clean_args = args or {}
        if not isinstance(clean_args, dict):
            raise WorkflowInputError("Workflow args must be a JSON object")

        is_resume = resume_from_run_id is not None
        run_id = resume_from_run_id or self._new_run_id(meta["name"])

        lock = self._get_lock(run_id)
        async with lock:
            journal = WorkflowJournal(
                workflows_dir=self.workflows_dir,
                run_id=run_id,
                resume=is_resume,
            )
            if is_resume:
                snap = journal.load_snapshot()
                if snap is None:
                    raise WorkflowInputError(
                        f"Cannot resume unknown workflow run_id: {run_id!r}"
                    )
                if snap.get("workflow") != meta["name"]:
                    raise WorkflowInputError(
                        f"Run {run_id} belongs to workflow '{snap.get('workflow')}', not '{meta['name']}'"
                    )

            task = LocalWorkflowTask(
                task_id=f"wftask_{secrets.token_hex(4)}",
                run_id=run_id,
                meta=meta,
            )
            task.progress_event("task_started", workflow=meta["name"], resume=is_resume)

            journal.save_snapshot(
                {
                    "run_id": run_id,
                    "task_id": task.task_id,
                    "workflow": meta["name"],
                    "args": clean_args,
                    "status": "running",
                    "updated_at": time.time(),
                }
            )

            ctx = ExecutionContext(
                task=task,
                journal=journal,
                runner=self.runner,
                args=clean_args,
                workdir=self.workdir,
                max_agents=self.max_agents,
                max_tokens=self.max_tokens,
            )

            try:
                result = await script_fn(ctx, clean_args)
                task.status = "completed"
                output_path = journal.save_output(result)
                journal.save_snapshot(
                    {
                        "run_id": run_id,
                        "task_id": task.task_id,
                        "workflow": meta["name"],
                        "args": clean_args,
                        "status": "completed",
                        "agent_count": task.agent_count,
                        "cached_count": task.cached_count,
                        "total_tokens": task.total_tokens,
                        "output_file": str(output_path),
                        "updated_at": time.time(),
                    }
                )
                task.progress_event("task_notification", status="completed")
                return {
                    "run_id": run_id,
                    "task_id": task.task_id,
                    "workflow": meta["name"],
                    "status": "completed",
                    "agent_count": task.agent_count,
                    "cached_count": task.cached_count,
                    "total_tokens": task.total_tokens,
                    "output_file": str(output_path),
                    "result": result,
                }
            except Exception as exc:
                task.status = "failed"
                journal.save_snapshot(
                    {
                        "run_id": run_id,
                        "task_id": task.task_id,
                        "workflow": meta["name"],
                        "args": clean_args,
                        "status": "failed",
                        "error": str(exc),
                        "agent_count": task.agent_count,
                        "cached_count": task.cached_count,
                        "total_tokens": task.total_tokens,
                        "updated_at": time.time(),
                    }
                )
                task.progress_event("task_notification", status="failed", error=str(exc))
                raise


class WorkflowTool:
    """
    主 Agent 侧工作流工具插件 (符合 ToolPlugin 协议)
    暴露唯一工具 `run_workflow`，严格限定只能调用已注册的可信工作流。
    """

    def __init__(self, runtime: WorkflowRuntime):
        self.runtime = runtime

    def register_to(self, registry: ToolRegistry) -> None:
        names = self.runtime.registry.names()
        desc_catalog = self.runtime.registry.describe_all()

        async def run_workflow(
            name: str,
            args: Optional[Dict[str, Any]] = None,
            resume_from_run_id: Optional[str] = None,
        ) -> str:
            try:
                out = await self.runtime.execute(
                    name=name,
                    args=args,
                    resume_from_run_id=resume_from_run_id,
                )
                return json.dumps(out, indent=2, ensure_ascii=False)
            except Exception as exc:
                return f"Error: {exc}"

        name_schema: Dict[str, Any] = {"type": "string", "description": "已注册的工作流名称"}
        if names:
            name_schema["enum"] = names

        registry.register(
            name="run_workflow",
            description=(
                "运行一个预注册的确定性多智能体工作流（一次调用完成并行编排、Schema 校验与断点续跑）。\n"
                f"可用工作流:\n{desc_catalog}"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "name": name_schema,
                    "args": {
                        "type": "object",
                        "description": "传给工作流脚本的 JSON 参数对象",
                    },
                    "resume_from_run_id": {
                        "type": "string",
                        "description": "可选：从此前中断的 run_id 断点续跑（已完成步骤零 Token 复用）",
                    },
                },
                "required": ["name"],
                "additionalProperties": False,
            },
            handler=run_workflow,
        )
