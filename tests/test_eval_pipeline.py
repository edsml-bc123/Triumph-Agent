"""V7 Phase 1 全链路离线单元测试（零 API 消耗，覆盖 L1/L2/L3 与不可篡改归档）。"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from client import LLMResponse, Usage
from eval.config import EvalConfig
from eval.datasets.schema import EvalTask
from eval.judge import BadcaseCategory, format_clean_trajectory, judge_failure
from eval.metrics import TrajectoryMetrics, analyze_trajectory
from eval.runner import load_tasks, run_eval
from eval.sandbox import EvalSandboxGuardHook, materialize_workspace
from eval.verifier import VerifyResult, verify_task
from runtime.state import AgentState


ROOT_DIR = Path(__file__).resolve().parent.parent
VAL_PATH = ROOT_DIR / "eval" / "datasets" / "val.jsonl"
REPOS_DIR = ROOT_DIR / "eval" / "datasets" / "repos"


class _StaticMockLLM:
    def __init__(self, content: str):
        self.content = content
        self.calls = 0

    async def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        model: Optional[str] = None,
        temperature: float = 0.3,
        top_p: float = 0.7,
        tool_choice: str = "auto",
        enable_thinking: bool = False,
        **kwargs: Any,
    ) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            content=self.content,
            finish_reason="stop",
            usage=Usage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
            model=model or "mock-eval",
        )


@pytest.mark.asyncio
async def test_sandbox_guard_blocks_pip_and_allows_pytest() -> None:
    guard = EvalSandboxGuardHook()
    state = AgentState()

    for bad_cmd in (
        "pip install -e .",
        "pip3 install numpy",
        "uv pip install pytest",
        "python -m pip install requests",
        "python setup.py develop",
        "conda install pandas",
    ):
        res = await guard.on_pre_tool_use("bash", {"command": bad_cmd}, state)
        assert res is not None and "EvalSandboxGuard" in res

    assert await guard.on_pre_tool_use("bash", {"command": "python -m pytest -q"}, state) is None
    assert await guard.on_pre_tool_use("read_file", {"path": "solution.py"}, state) is None


def test_bcb_sandbox_and_l1_verifier(tmp_path: Path) -> None:
    tasks = load_tasks(VAL_PATH, limit_bcb=1, limit_swe=0)
    task = tasks[0]
    assert task.source == "bigcodebench"

    ws = tmp_path / "bcb_ws"
    extra_env = materialize_workspace(task, ws, REPOS_DIR)
    assert (ws / "task_spec.md").exists()
    assert (ws / "solution.py").exists()
    assert (ws / "test_smoke.py").exists()
    assert not (ws / "_eval_hidden_test.py").exists()

    # 空骨架必挂
    fail_res = verify_task(task, ws, extra_env, timeout_sec=15)
    assert not fail_res.passed
    assert fail_res.reward == 0.0
    assert not (ws / "_eval_hidden_test.py").exists()


def test_swesmith_sandbox_no_git_and_dual_verify(tmp_path: Path) -> None:
    tasks = load_tasks(VAL_PATH, limit_bcb=0, limit_swe=1)
    task = tasks[0]
    assert task.source == "swesmith"

    ws = tmp_path / "swe_ws"
    extra_env = materialize_workspace(task, ws, REPOS_DIR)
    assert not (ws / ".git").exists()

    # 故障态必挂
    fail_res = verify_task(task, ws, extra_env, timeout_sec=30, p2p_limit=5)
    assert not fail_res.passed
    assert not fail_res.env_error

    # 使用 reverse bug_patch 还原为标准答案后必过
    proc = subprocess.run(
        ["git", "apply", "--reverse", "--whitespace=nowarn", "-"],
        cwd=ws,
        input=task.bug_patch,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr

    pass_res = verify_task(task, ws, extra_env, timeout_sec=30, p2p_limit=5)
    assert pass_res.passed, pass_res.stdout_tail
    assert pass_res.reward == 1.0


def test_l2_metrics_loop_and_missing_verify(tmp_path: Path) -> None:
    traj = tmp_path / "trajectory.jsonl"
    events = [
        {"event_type": "StepStart", "data": {"step": 1}},
        {"event_type": "LLMResponse", "data": {"usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}},
        {"event_type": "ToolExecution", "data": {"tool_name": "read_file", "arguments": {"path": "a.py"}, "output_preview": "code"}},
        {"event_type": "ToolExecution", "data": {"tool_name": "read_file", "arguments": {"path": "a.py"}, "output_preview": "code"}},
        {"event_type": "ToolExecution", "data": {"tool_name": "write_file", "arguments": {"path": "a.py", "content": "x=1"}, "output_preview": "Error: permission denied"}},
        {"event_type": "TaskEnd", "data": {"total_steps": 3, "total_tokens": 120, "status": "success"}},
    ]
    traj.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    m = analyze_trajectory(traj, latency_sec=2.5)
    assert m.total_steps == 3
    assert m.total_tokens == 120
    assert m.tool_call_count == 3
    assert m.tool_error_count == 1
    assert m.has_infinite_loop is True
    assert m.missing_verify_step is True
    assert m.redundant_step_ratio > 0


@pytest.mark.asyncio
async def test_l3_judge_cot_first_and_funnel_short_circuit() -> None:
    # 1. env_error=True 必须直接短路，零 LLM 调用
    mock_env_judge = _StaticMockLLM("{}")
    res_env = await judge_failure(
        judge_client=mock_env_judge,
        trajectory_path=None,
        verify_result=VerifyResult(passed=False, reward=0.0, env_error=True, summary="shadowed import"),
        task_id="t1",
    )
    assert res_env.error_code == BadcaseCategory.ENV_ERROR
    assert mock_env_judge.calls == 0

    # 2. 正常失败轨迹：解析 CoT-first JSON
    mock_judge = _StaticMockLLM(
        '{"rationale": "Step 2 改完代码后未执行 pytest 即交卷", "error_code": "STRATEGY_LOOP", "evidence_step": 2}'
    )
    res_loop = await judge_failure(
        judge_client=mock_judge,
        trajectory_path=None,
        verify_result=VerifyResult(passed=False, reward=0.0, env_error=False, summary="assert failed"),
        task_id="t2",
        judge_model="qwen3.6-flash",
    )
    assert res_loop.error_code == BadcaseCategory.STRATEGY_LOOP
    assert res_loop.evidence_step == 2
    assert "pytest" in res_loop.rationale
    assert mock_judge.calls == 1


def test_l3_format_clean_trajectory_preserves_task_end_on_long_trace(tmp_path: Path) -> None:
    traj = tmp_path / "long_trajectory.jsonl"
    events = []
    for step in range(1, 26):
        events.append({"event_type": "StepStart", "data": {"step": step}})
        events.append(
            {
                "event_type": "LLMResponse",
                "data": {"content": f"thinking {step}", "tool_calls": [{"name": "read_file", "arguments": '{"path":"a.py"}'}]},
            }
        )
        events.append({"event_type": "ToolExecution", "data": {"tool_name": "read_file", "output_preview": f"line {step}"}})
    events.append({"event_type": "TaskEnd", "data": {"status": "failed", "total_steps": 25, "error": "max steps reached"}})
    traj.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    metrics = TrajectoryMetrics(total_steps=25, status="failed", tool_call_count=25, tool_error_count=0)
    cleaned = format_clean_trajectory(
        traj,
        VerifyResult(passed=False, reward=0.0, env_error=False, summary="1 failed"),
        metrics=metrics,
        max_steps=25,
    )
    assert "hit_max_steps=True" in cleaned
    assert "[TaskEnd]: status=failed steps=25 error=max steps reached" in cleaned
    assert "omitted" in cleaned


@pytest.mark.asyncio
async def test_eval_runner_end_to_end_and_immutable_archive(tmp_path: Path) -> None:
    cfg = EvalConfig(
        run_name="unit_smoke",
        dataset_path="eval/datasets/val.jsonl",
        repos_dir="eval/datasets/repos",
        runs_dir=str(tmp_path / "runs"),
        backend="mock",
        model="mock-agent",
        concurrency=2,
        n_samples_bcb=1,
        n_samples_swe=1,
        limit_bcb=1,
        limit_swe=1,
        p2p_limit=5,
        judge_enabled=True,
        judge_model="mock-judge",
    )
    agent_mock = _StaticMockLLM("done without editing")
    judge_mock = _StaticMockLLM(
        '{"rationale": "模型未调用任何工具修改代码，直接结束", "error_code": "STRATEGY_LOOP", "evidence_step": 1}'
    )

    run_dir = await run_eval(cfg, root_dir=ROOT_DIR, client=agent_mock, judge_client=judge_mock)
    assert (run_dir / "config_snapshot.yaml").exists()
    assert (run_dir / "results.jsonl").exists()
    assert (run_dir / "summary.json").exists()

    lines = [l for l in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 2

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["overall"]["num_tasks"] == 2
    assert summary["by_source"]["bigcodebench"]["num_tasks"] == 1
    assert summary["by_source"]["swesmith"]["num_tasks"] == 1
    assert summary["overall"]["badcase_counts"].get("STRATEGY_LOOP") == 2


def test_harness_config_and_debug_skill_loading() -> None:
    from skills import SkillLoader

    cfg = EvalConfig.from_yaml(ROOT_DIR / "eval" / "configs" / "baseline_qwen35_4b_harness.yaml")
    assert cfg.enable_skills is True
    assert cfg.inline_skills is True
    assert cfg.max_total_tokens == 600_000
    assert cfg.compactor_keep_recent_tools == 6
    assert cfg.compactor_soft_threshold_chars == 70_000

    loader = SkillLoader(ROOT_DIR / "eval" / "skills")
    assert "debug-workflow" in loader.skills
    body = loader.skills["debug-workflow"].body
    assert "`grep` / `glob`" not in body
    assert "`glob` 与 `bash`" in body


def test_inline_skills_in_agent_loop(tmp_path: Path) -> None:
    from runtime.hooks import HookManager
    from runtime.loop import AgentLoop
    from skills import SkillLoader
    from tools import ToolRegistry

    loader = SkillLoader(ROOT_DIR / "eval" / "skills")
    loop = AgentLoop(
        registry=ToolRegistry(workdir=tmp_path),
        client=_StaticMockLLM("ok"),
        hooks=HookManager(),
        skill_loader=loader,
        inline_skills=True,
    )
    assert "### Skill: debug-workflow" in loop.system_prompt
    assert "load_skill(name=...)" not in loop.system_prompt


def test_pass_at_1_ignores_completion_order() -> None:
    from eval.runner import TaskEvalRecord, _compute_bucket_stats

    # 故意让 sample_idx=1（失败）排在 sample_idx=0（成功）前面，模拟并发乱序落盘
    r1 = TaskEvalRecord(
        run_id="r",
        task_id="t1",
        source="swesmith",
        difficulty="medium",
        sample_idx=1,
        max_steps=25,
        verify=VerifyResult(passed=False, reward=0.0, summary="fail"),
        metrics=TrajectoryMetrics(total_steps=5),
    )
    r0 = TaskEvalRecord(
        run_id="r",
        task_id="t1",
        source="swesmith",
        difficulty="medium",
        sample_idx=0,
        max_steps=25,
        verify=VerifyResult(passed=True, reward=1.0, summary="pass"),
        metrics=TrajectoryMetrics(total_steps=10),
    )
    stats = _compute_bucket_stats([r1, r0])
    assert stats["pass_at_1"] == 1.0
    assert stats["avg_at_k"] == 0.5
    assert stats["pass_at_k"] == 1.0


def test_format_clean_trajectory_includes_timed_out() -> None:
    text = format_clean_trajectory(
        trajectory_path=None,
        verifier_result=VerifyResult(passed=False, reward=0.0, summary="timeout"),
        metrics=TrajectoryMetrics(total_steps=12, status="running"),
        max_steps=25,
        timed_out=True,
    )
    assert "timed_out=True" in text
