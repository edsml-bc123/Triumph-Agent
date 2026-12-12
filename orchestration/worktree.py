"""
triumph-agent Git Worktree 物理隔离工作区管理器 (Worktree Isolation)
====================================================================
核心设计思想（对标 learn-claude-code s12 & s13）：
1. 按需物理目录隔离 (Opt-in Worktree Isolation)：
   - Task.worktree 为可选字段；未绑定 worktree 的任务使用主仓库 workdir；
   - Lead 可为 pending 且无人认领的任务创建并绑定 `.worktrees/<name>` (分支 `wt/<name>`)；
2. Fail-Closed 路径解析契约：
   - 提供 `resolve_task_cwd(task)` 作为 TeamRuntime 的 `cwd_resolver`；
   - 若任务绑定了 worktree 但未在 Git 注册、目录缺失或分支不匹配，直接返回错误，绝不静默回退主仓库；
3. 创建归模型、删除归宿主：
   - `WorktreeTool` 仅向模型暴露 `create_worktree` 与 `list_worktrees`；
   - `remove()` 仅限宿主/人类调用，且拒绝移除绑定未完成任务、仍在租约使用中或含未提交变更的工作区，移除后保留 `wt/<name>` 分支；
4. 生命周期事件流：
   - `.worktrees/events.jsonl` 持久化记录创建与移除生命周期事件。
"""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from loguru import logger

from orchestration.dag import DAGTask, DAGTaskStatus, TaskStore
from tools.registry import ToolRegistry

VALID_WORKTREE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_worktree_name(name: str) -> Optional[str]:
    """校验 worktree 名称合法性，防止路径穿越与非法字符"""
    if not isinstance(name, str) or not VALID_WORKTREE_NAME.fullmatch(name):
        return (
            "worktree name must be 1-64 letters, digits, dots, "
            "underscores, or dashes, and start with a letter or digit"
        )
    if name in {".", ".."} or ".." in name:
        return "worktree name cannot contain '..'"
    return None


def worktree_branch(name: str) -> str:
    """返回标准 worktree 分支名"""
    return f"wt/{name}"


class WorktreeEventLog:
    """持久化记录 `.worktrees/events.jsonl` 生命周期事件流"""

    def __init__(self, events_path: Path):
        self.events_path = events_path.resolve()
        self._lock = threading.RLock()

    def emit(
        self,
        event: str,
        name: str,
        task_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        record = {
            "event": event,
            "name": name,
            "task_id": task_id,
            "details": details or {},
            "ts": time.time(),
        }
        with self._lock:
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            with self.events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")


class WorktreeManager:
    """
    Git Worktree 物理隔离管理器 (Thread-Safe)
    管理 `.worktrees/<name>` 的创建、Git 注册校验、任务绑定与宿主级安全移除。
    """

    def __init__(
        self,
        workdir: Path,
        task_store: TaskStore,
        worktrees_dir: Optional[Path] = None,
    ):
        self.workdir = workdir.resolve()
        self.task_store = task_store
        self.worktrees_dir = (worktrees_dir or (self.workdir / ".worktrees")).resolve()
        self._lock = threading.RLock()
        self.events = WorktreeEventLog(self.worktrees_dir / "events.jsonl")

    def _worktree_path(self, name: str) -> Path:
        err = validate_worktree_name(name)
        if err:
            raise ValueError(err)
        path = (self.worktrees_dir / name).resolve()
        if (
            not self.worktrees_dir.is_relative_to(self.workdir)
            or not path.is_relative_to(self.worktrees_dir)
            or path == self.worktrees_dir
        ):
            raise ValueError(f"Worktree path escapes directory: {name!r}")
        return path

    def _run_git(
        self, args: List[str], cwd: Optional[Path] = None
    ) -> Tuple[bool, str]:
        """无 shell 插值执行 Git 命令，捕获异常与超时"""
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=cwd or self.workdir,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"{type(exc).__name__}: {exc}"
        output = (result.stdout + result.stderr).strip()
        return result.returncode == 0, output or "(no output)"

    def registered_worktrees(self) -> Tuple[Dict[Path, Dict[str, str]], Optional[str]]:
        """解析 `git worktree list --porcelain` 注册表"""
        ok, output = self._run_git(["worktree", "list", "--porcelain"])
        if not ok:
            return {}, f"cannot read Git worktree registry: {output}"
        entries: Dict[Path, Dict[str, str]] = {}
        current: Dict[str, str] = {}
        for line in output.splitlines() + [""]:
            if not line:
                raw_path = current.get("worktree")
                if raw_path:
                    entries[Path(raw_path).resolve()] = current
                current = {}
                continue
            key, _, value = line.partition(" ")
            current[key] = value
        return entries, None

    def registered_worktree(self, name: str) -> Tuple[Optional[Path], Optional[str]]:
        """校验指定 worktree 是否已在 Git 注册、目录存在且位于预期分支"""
        try:
            path = self._worktree_path(name)
        except ValueError as exc:
            return None, str(exc)

        entries, error = self.registered_worktrees()
        if error:
            return None, error
        if path not in entries:
            return None, f"worktree '{name}' is not registered with Git"
        if not path.is_dir():
            return None, f"worktree '{name}' is missing at {path}"
        expected_branch = f"refs/heads/{worktree_branch(name)}"
        if entries[path].get("branch") != expected_branch:
            return None, (
                f"worktree '{name}' is not registered on expected "
                f"branch '{worktree_branch(name)}'"
            )
        return path, None

    def resolve_task_cwd(self, task: DAGTask) -> Tuple[Optional[Path], Optional[str]]:
        """
        CwdResolver 契约实现：
        - 未绑定 worktree 返回主仓库 workdir；
        - 已绑定 worktree 时严格校验，失败返回 (None, error)，绝不静默回退。
        """
        if not task.worktree:
            return self.workdir, None
        path, error = self.registered_worktree(task.worktree)
        if error:
            return None, error
        return path, None

    def create(self, name: str, task_id: str) -> str:
        """创建并绑定独立 Git Worktree 到指定 pending 且无人认领的任务"""
        err = validate_worktree_name(name)
        if err:
            return f"Error: {err}"
        try:
            path = self._worktree_path(name)
        except ValueError as exc:
            return f"Error: {exc}"
        branch = worktree_branch(name)

        with self._lock:
            try:
                task = self.task_store.load(task_id)
            except Exception as exc:
                return f"Error: Task {task_id} not found ({exc})"

            if task.status != DAGTaskStatus.PENDING.value or task.owner is not None:
                return f"Error: Task {task_id} must be pending and unowned"
            if task.worktree:
                return f"Error: Task {task_id} already uses worktree '{task.worktree}'"
            if any(t.worktree == name for t in self.task_store.list() if t.id != task_id):
                return f"Error: Worktree '{name}' is already bound to another task"
            if path.exists():
                return f"Error: Worktree path already exists: {path}"

            ok, root = self._run_git(["rev-parse", "--show-toplevel"])
            if not ok or Path(root).resolve() != self.workdir:
                return "Error: Working directory must be the root of a Git repository"

            ok, branch_check = self._run_git(["check-ref-format", "--branch", branch])
            if not ok:
                return f"Error: Invalid worktree branch '{branch}': {branch_check}"

            branch_exists, _ = self._run_git(
                ["show-ref", "--verify", "--quiet", f"refs/heads/{branch}"]
            )
            if branch_exists:
                return f"Error: Branch '{branch}' already exists"

            entries, registry_error = self.registered_worktrees()
            if registry_error:
                return f"Error: {registry_error}"
            if path in entries:
                return f"Error: Worktree path is already registered: {path}"

            self.worktrees_dir.mkdir(parents=True, exist_ok=True)
            ok, result = self._run_git(
                ["worktree", "add", "-b", branch, str(path), "HEAD"]
            )
            if not ok:
                entries_after, reg_err_after = self.registered_worktrees()
                branch_after, _ = self._run_git(
                    ["show-ref", "--verify", "--quiet", f"refs/heads/{branch}"]
                )
                artifacts: List[str] = []
                if path.exists():
                    artifacts.append(f"checkout path '{path}'")
                if reg_err_after is None and path in entries_after:
                    artifacts.append("registered Git worktree")
                if branch_after:
                    artifacts.append(f"branch '{branch}'")

                self.events.emit(
                    "worktree.create.failed",
                    name=name,
                    task_id=task_id,
                    details={"error": result, "artifacts": artifacts},
                )
                if artifacts:
                    return (
                        "Partial operation: git worktree add reported an error "
                        f"after leaving {', '.join(artifacts)}. Task {task_id} "
                        "remains unbound and no Git data was deleted. "
                        f"Git error: {result}"
                    )
                return f"Git error: {result}"

            try:
                task.worktree = name
                self.task_store.save(task)
            except Exception as exc:
                self.events.emit(
                    "worktree.create.failed",
                    name=name,
                    task_id=task_id,
                    details={"error": f"task binding failed: {exc}"},
                )
                return (
                    f"Partial success: Worktree '{name}' was created at {path} "
                    f"on branch '{branch}', but task binding failed: {exc}. "
                    "Git data was retained for manual recovery."
                )

            self.events.emit(
                "worktree.create.after",
                name=name,
                task_id=task_id,
                details={"path": str(path), "branch": branch},
            )
            logger.info(f"[Worktree] 创建并绑定隔离目录: {name} -> {path} (task={task_id})")
            return f"Worktree '{name}' created at {path} (branch: {branch}) for task {task_id}"

    def list_worktrees(self) -> str:
        """列出当前工作区内注册在 `.worktrees/` 下的全部 worktree 及其绑定任务"""
        entries, error = self.registered_worktrees()
        if error:
            return f"Error: {error}"

        tasks_by_wt: Dict[str, List[DAGTask]] = {}
        for t in self.task_store.list():
            if t.worktree:
                tasks_by_wt.setdefault(t.worktree, []).append(t)

        lines: List[str] = []
        for path, meta in sorted(entries.items(), key=lambda item: str(item[0])):
            if not path.is_relative_to(self.worktrees_dir) or path == self.worktrees_dir:
                continue
            name = path.name
            branch = meta.get("branch", "(detached)")
            bound = tasks_by_wt.get(name, [])
            if bound:
                task_desc = ", ".join(f"{t.id} [{t.status}]" for t in bound)
            else:
                task_desc = "unbound"
            lines.append(f"- {name} | branch={branch} | path={path} | tasks={task_desc}")

        if not lines:
            return "No active worktrees."
        return "\n".join(lines)

    def remove(
        self,
        name: str,
        discard_changes: bool = False,
        active_assignments: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> str:
        """
        宿主级安全移除已注册的 worktree 目录（始终保留 `wt/<name>` 分支）。
        绝不暴露给大模型。
        """
        err = validate_worktree_name(name)
        if err:
            return f"Error: {err}"

        with self._lock:
            path, error = self.registered_worktree(name)
            if error or path is None:
                return f"Error: {error}"

            bound = [t for t in self.task_store.list() if t.worktree == name]
            if not bound:
                return f"Error: Worktree '{name}' is not bound to a task"

            active = [t for t in bound if t.status != DAGTaskStatus.COMPLETED.value]
            if active:
                return (
                    f"Error: Worktree '{name}' is bound to active task "
                    f"{active[0].id} ({active[0].status}); complete it before removal"
                )

            if active_assignments:
                leased = [
                    owner
                    for owner, assignment in active_assignments.items()
                    if Path(assignment["cwd"]).resolve() == path.resolve()
                ]
                if leased:
                    return (
                        f"Error: Worktree '{name}' is still in use by "
                        f"{', '.join(sorted(leased))}; wait for the turn to end"
                    )

            ok, status_out = self._run_git(
                ["status", "--porcelain", "--ignored"], cwd=path
            )
            if not ok:
                return f"Error: Cannot verify worktree '{name}' status: {status_out}"
            if status_out != "(no output)" and not discard_changes:
                changed = len([line for line in status_out.splitlines() if line.strip()])
                return (
                    f"Error: Worktree '{name}' has {changed} uncommitted "
                    "change(s); preserve or discard them manually"
                )

            args = ["worktree", "remove"]
            if discard_changes:
                args.append("--force")
            args.append(str(path))

            ok, result = self._run_git(args)
            if not ok:
                self.events.emit(
                    "worktree.remove.failed",
                    name=name,
                    details={"error": result},
                )
                return f"Git error: {result}"

            try:
                for task in bound:
                    task.worktree = None
                    self.task_store.save(task)
            except Exception as exc:
                self.events.emit(
                    "worktree.remove.failed",
                    name=name,
                    details={"error": f"task unbinding failed: {exc}"},
                )
                return (
                    f"Partial success: Worktree '{name}' was removed and branch "
                    f"'{worktree_branch(name)}' retained, but task unbinding failed: "
                    f"{exc}. Manual recovery is required."
                )

            self.events.emit(
                "worktree.remove.after",
                name=name,
                task_id=",".join(t.id for t in bound),
                details={"branch": worktree_branch(name)},
            )
            logger.info(f"[Worktree] 已安全移除工作区目录: {name} (保留分支 {worktree_branch(name)})")
            return f"Worktree '{name}' removed; branch '{worktree_branch(name)}' retained"


class WorktreeTool:
    """
    Lead 侧 Worktree 工具插件 (符合 ToolPlugin 协议)
    严格遵循“创建归模型、删除归宿主”原则，仅暴露 create_worktree 与 list_worktrees。
    """

    def __init__(self, manager: WorktreeManager):
        self.manager = manager

    def register_to(self, registry: ToolRegistry) -> None:
        registry.register(
            name="create_worktree",
            description=(
                "为处于 pending 且无人认领的任务创建并绑定独立的 Git Worktree 工作目录"
                "（位于 .worktrees/<name>，分支 wt/<name>），避免多队友并发修改冲突。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Worktree 唯一名称（如 auth-refactor、ui-login）",
                    },
                    "task_id": {
                        "type": "string",
                        "description": "要绑定的 pending 任务 ID",
                    },
                },
                "required": ["name", "task_id"],
            },
            handler=self.manager.create,
        )
        registry.register(
            name="list_worktrees",
            description="列出当前所有已注册的 Git Worktree 目录、分支及绑定的任务状态。",
            parameters={"type": "object", "properties": {}},
            handler=self.manager.list_worktrees,
        )
