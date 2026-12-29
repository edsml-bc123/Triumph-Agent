"""评测/训练沙箱物化与防污染守卫（落地 3 条工程红线）。

红线 1：SWE-smith 物理剥离 .git，使用无 .git 快照拷贝后再打 Bug 补丁，杜绝 git diff / checkout 作弊；
红线 2：返回实例级 extra_env（PYTHONPATH=<workdir>），绝不修改全局 os.environ；
红线 3：EvalSandboxGuardHook 通过 PreToolUse 拦截 pip/uv/conda/setup.py 安装命令，防止污染共享 .venv。
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from runtime.hooks import HookManager
from runtime.state import AgentState

from .datasets.schema import EvalTask


# 拦截会污染共享 .venv 的包安装命令
_FORBIDDEN_ENV_CMD_PATTERNS = [
    re.compile(r"\bpip3?\s+install\b", re.IGNORECASE),
    re.compile(r"\buv\s+pip\b", re.IGNORECASE),
    re.compile(r"\bpython3?\s+-m\s+pip\b", re.IGNORECASE),
    re.compile(r"\bsetup\.py\s+(?:install|develop)\b", re.IGNORECASE),
    re.compile(r"\beasy_install\b", re.IGNORECASE),
    re.compile(r"\bconda\s+install\b", re.IGNORECASE),
]


class EvalSandboxGuardHook:
    """Eval / RL 专用 PreToolUse 守卫：阻断一切修改共享 Python 环境的操作。"""

    def register_to(self, manager: HookManager) -> None:
        manager.register("PreToolUse", self.on_pre_tool_use)

    async def on_pre_tool_use(
        self,
        tool_name: str,
        args: Dict[str, Any],
        state: Optional[AgentState] = None,
    ) -> str | None:
        if tool_name != "bash":
            return None
        cmd = str(args.get("command", "")).strip()
        for pattern in _FORBIDDEN_ENV_CMD_PATTERNS:
            if pattern.search(cmd):
                return (
                    "Error [EvalSandboxGuard]: Eval/RL 模式下禁止执行包安装命令"
                    "（pip/uv/conda/setup.py），当前沙箱已通过 PYTHONPATH 隔离目标代码并预装全部依赖。"
                )
        return None


def materialize_workspace(task: EvalTask, workdir: Path, repos_dir: Path) -> Dict[str, str]:
    """为单条 EvalTask 物化隔离工作区并返回实例级 extra_env。

    :return: 仅注入到当前 session 子进程的 extra_env（如 PYTHONPATH, MPLBACKEND）
    """
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    if task.source == "bigcodebench":
        assert task.code_prompt is not None and task.smoke_test is not None
        (workdir / "task_spec.md").write_text(task.prompt.strip() + "\n", encoding="utf-8")
        (workdir / "solution.py").write_text(task.code_prompt.rstrip() + "\n", encoding="utf-8")
        (workdir / "test_smoke.py").write_text(task.smoke_test, encoding="utf-8")
        # 严格禁止将 hidden_test 写入 Agent 工作区
        return {
            "PYTHONPATH": str(workdir),
            "MPLBACKEND": "Agg",
            "PYTHONDONTWRITEBYTECODE": "1",
        }

    if task.source == "swesmith":
        assert task.repo_slug is not None and task.bug_patch is not None
        src_repo = (repos_dir / task.repo_slug).resolve()
        if not src_repo.exists():
            raise FileNotFoundError(f"SWE-smith 本地底板仓库不存在: {src_repo}")

        # 物理剥离 .git 目录，彻底阻断 git diff / git checkout / git log 作弊
        shutil.copytree(
            src_repo,
            workdir,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"),
        )
        if (workdir / ".git").exists():
            raise RuntimeError(f"安全断言失败：工作区仍存在 .git -> {workdir}")

        # 注入 SWE-smith 反向造 Bug 补丁（git apply 无需 .git 目录）
        apply_proc = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            cwd=workdir,
            input=task.bug_patch,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if apply_proc.returncode != 0:
            raise RuntimeError(
                f"为任务 {task.task_id} 注入 bug_patch 失败: {apply_proc.stderr.strip()}"
            )

        py_entries = [str(workdir)]
        if task.src_subpath:
            py_entries.insert(0, str(workdir / task.src_subpath))
        return {
            "PYTHONPATH": ":".join(py_entries),
            "PYTHONDONTWRITEBYTECODE": "1",
        }

    raise ValueError(f"Unsupported task source: {task.source}")
