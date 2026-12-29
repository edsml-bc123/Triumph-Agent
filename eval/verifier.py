"""L1 确定性 Verifier（零幻觉、零成本、100% 可复现，直接复用为 RL Verifiable Reward）。"""

from __future__ import annotations

import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict

from pydantic import BaseModel, Field

from .datasets.schema import EvalTask


class VerifyResult(BaseModel):
    """单次任务 L1 确定性验证结果。"""

    passed: bool = Field(..., description="是否全部通过")
    reward: float = Field(..., description="确定性奖励（1.0 或 0.0）")
    env_error: bool = Field(default=False, description="是否命中环境/导入隔离异常（归因时记 N/A 剔除）")
    summary: str = Field(..., description="简明判定摘要")
    stdout_tail: str = Field(default="", description="pytest 输出尾部（供 L3 Judge 摘录证据）")
    duration_sec: float = Field(default=0.0, description="验证耗时（秒）")


def _tail_lines(text: str, max_chars: int = 1500) -> str:
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return "...\n" + cleaned[-max_chars:]


def _last_summary_line(stdout: str, stderr: str, fallback: str) -> str:
    for text in (stdout, stderr):
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if lines:
            return lines[-1][:200]
    return fallback


def _run_pytest(
    pytest_args: list[str],
    workdir: Path,
    env: Dict[str, str],
    timeout_sec: int,
    fallback_summary: str,
) -> tuple[bool, bool, str, str]:
    """统一执行 pytest 子进程并返回 (passed, timed_out, summary_line, output_tail)。"""
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--no-header",
                "-W",
                "ignore::pytest.PytestDeprecationWarning",
                *pytest_args,
            ],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return False, True, f"pytest 超时 ({timeout_sec}s)", ""

    output = (proc.stdout + "\n" + proc.stderr).strip()
    passed = proc.returncode == 0
    summary_line = _last_summary_line(proc.stdout, proc.stderr, fallback_summary)
    return passed, False, summary_line, _tail_lines(output)


def verify_task(
    task: EvalTask,
    workdir: Path,
    extra_env: Dict[str, str],
    timeout_sec: int = 30,
    p2p_limit: int = 30,
    p2p_seed: int = 42,
) -> VerifyResult:
    """在 Agent 结束后独立运行隐藏测试套件进行确定性判分。"""
    t0 = time.monotonic()
    workdir = workdir.resolve()
    env = os.environ.copy()
    env.update(extra_env)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    def _result(passed: bool, summary: str, stdout_tail: str = "", env_error: bool = False) -> VerifyResult:
        return VerifyResult(
            passed=passed,
            reward=1.0 if passed else 0.0,
            env_error=env_error,
            summary=summary,
            stdout_tail=stdout_tail,
            duration_sec=round(time.monotonic() - t0, 3),
        )

    if task.source == "bigcodebench":
        assert task.hidden_test is not None
        hidden_file = workdir / "_eval_hidden_test.py"
        hidden_file.write_text(task.hidden_test, encoding="utf-8")
        try:
            passed, timed_out, last_line, tail = _run_pytest(
                ["test_smoke.py", hidden_file.name], workdir, env, timeout_sec, "failed"
            )
        finally:
            hidden_file.unlink(missing_ok=True)
        if timed_out:
            return _result(False, last_line)
        return _result(passed, last_line, tail)

    if task.source == "swesmith":
        assert task.python_import_pkg is not None
        # 1. 硬断言导入路径位于当前临时沙箱内（防包阴影覆盖）
        check_cmd = (
            f"import {task.python_import_pkg}, pathlib; "
            f"p = pathlib.Path({task.python_import_pkg}.__file__).resolve(); "
            f"w = pathlib.Path({str(workdir)!r}).resolve(); "
            f"assert p.is_relative_to(w), f'shadowed: {{p}} not in {{w}}'"
        )
        imp_proc = subprocess.run(
            [sys.executable, "-c", check_cmd],
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
        )
        if imp_proc.returncode != 0:
            return _result(False, "包导入路径隔离断言失败", _tail_lines(imp_proc.stderr or imp_proc.stdout), env_error=True)

        # 2. 运行全部 FAIL_TO_PASS
        f2p_ok, f2p_timeout, f2p_line, f2p_tail = _run_pytest(
            list(task.fail_to_pass), workdir, env, timeout_sec, "FAIL_TO_PASS failed"
        )
        if f2p_timeout:
            return _result(False, f"FAIL_TO_PASS {f2p_line}")
        if not f2p_ok:
            return _result(False, f"FAIL_TO_PASS 未通过: {f2p_line[:160]}", f2p_tail)

        # 3. 回归保护 PASS_TO_PASS（默认固定种子抽检 30 个，p2p_limit=0 时全量运行）
        if task.pass_to_pass:
            rng = random.Random(p2p_seed)
            p2p_nodes = (
                rng.sample(task.pass_to_pass, p2p_limit)
                if p2p_limit > 0 and len(task.pass_to_pass) > p2p_limit
                else list(task.pass_to_pass)
            )
            p2p_ok, p2p_timeout, p2p_line, p2p_tail = _run_pytest(
                p2p_nodes, workdir, env, timeout_sec, "PASS_TO_PASS regression"
            )
            if p2p_timeout:
                return _result(False, f"PASS_TO_PASS 回归测试超时 ({timeout_sec}s)")
            if not p2p_ok:
                return _result(False, f"PASS_TO_PASS 回归失败: {p2p_line[:160]}", p2p_tail)

        return _result(True, f"FAIL_TO_PASS ({len(task.fail_to_pass)}) 与 PASS_TO_PASS 回归全部通过", f2p_tail)

    raise ValueError(f"Unsupported task source: {task.source}")
