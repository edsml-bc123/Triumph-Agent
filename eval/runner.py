"""无头并发 AgentEngine 评测 Runner（不可篡改 run_id 目录归档 + 分桶指标汇总）。"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger
from pydantic import BaseModel

from client import AsyncCloseable, DashScopeClient, LLMClient
from engine import AgentEngine, EngineConfig

from .config import EvalConfig
from .datasets.schema import EvalTask
from .judge import BadcaseCategory, JudgeResult, judge_failure
from .metrics import TrajectoryMetrics, analyze_trajectory
from .sandbox import EvalSandboxGuardHook, materialize_workspace
from .verifier import VerifyResult, verify_task

CST = timezone(timedelta(hours=8))


class TaskEvalRecord(BaseModel):
    """单条 (task_id, sample_idx) 不可篡改评测记录（写入 results.jsonl）。"""

    run_id: str
    task_id: str
    source: str
    difficulty: str
    sample_idx: int
    max_steps: int
    timed_out: bool = False
    engine_error: Optional[str] = None
    verify: VerifyResult
    metrics: TrajectoryMetrics
    judge: Optional[JudgeResult] = None
    trajectory_path: Optional[str] = None


def load_tasks(
    dataset_path: Path,
    limit_bcb: Optional[int] = None,
    limit_swe: Optional[int] = None,
) -> List[EvalTask]:
    tasks = [
        EvalTask.model_validate_json(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit_bcb is None and limit_swe is None:
        return tasks

    bcb = [t for t in tasks if t.source == "bigcodebench"]
    swe = [t for t in tasks if t.source == "swesmith"]
    if limit_bcb is not None:
        bcb = bcb[:limit_bcb]
    if limit_swe is not None:
        swe = swe[:limit_swe]
    return bcb + swe


def _build_eval_prompt(task: EvalTask) -> str:
    if task.source == "bigcodebench":
        return (
            f"请阅读当前工作区的 `task_spec.md`、`solution.py` 和 `test_smoke.py`，"
            f"在 `solution.py` 中完整实现 `{task.entry_point}`（含所有边界异常），"
            f"并使用 `bash` 运行 `python -m pytest -q test_smoke.py` 自测通过后再回复总结。\n\n"
            f"任务要求：\n{task.prompt}"
        )
    return (
        f"请排查并修复当前仓库中的以下 Bug。\n"
        f"工作要求：\n"
        f"1. 使用 `glob`/`read_file` 定位相关源码与测试文件；\n"
        f"2. 使用 `edit_file` 做最小化局部修复，避免破坏现有功能；\n"
        f"3. 使用 `bash` 运行 `python -m pytest` 验证相关测试通过后再总结。\n\n"
        f"Issue 描述：\n{task.prompt}"
    )


def _is_env_error(r: TaskEvalRecord) -> bool:
    return bool(r.verify.env_error or (r.judge and r.judge.error_code == BadcaseCategory.ENV_ERROR))


def _compute_bucket_stats(records: List[TaskEvalRecord]) -> Dict[str, Any]:
    if not records:
        return {"num_records": 0, "num_tasks": 0}

    by_task: Dict[str, List[TaskEvalRecord]] = defaultdict(list)
    for r in records:
        by_task[r.task_id].append(r)

    valid_records = [r for r in records if not _is_env_error(r)]
    avg_k = sum(1 for r in valid_records if r.verify.passed) / len(valid_records) if valid_records else 0.0

    # Pass@1：严格按 sample_idx == 0 统计（排除 env_error，避免并发完成顺序偏差）
    first_samples: List[TaskEvalRecord] = []
    for rs in by_task.values():
        ordered = sorted(rs, key=lambda r: r.sample_idx)
        first = next((r for r in ordered if r.sample_idx == 0), ordered[0])
        if not _is_env_error(first):
            first_samples.append(first)
    pass_1 = sum(1 for r in first_samples if r.verify.passed) / len(first_samples) if first_samples else 0.0

    # Pass@k：任一次采样通过即通过
    valid_tasks = [rs for rs in by_task.values() if any(not _is_env_error(r) for r in rs)]
    pass_k = sum(1 for rs in valid_tasks if any(r.verify.passed for r in rs)) / len(valid_tasks) if valid_tasks else 0.0

    badcase_counts = Counter(
        r.judge.error_code.value for r in records if not r.verify.passed and r.judge is not None
    )
    n_rec = len(records)
    return {
        "num_tasks": len(by_task),
        "num_records": n_rec,
        "num_valid_records": len(valid_records),
        "pass_at_1": round(pass_1, 4),
        "avg_at_k": round(avg_k, 4),
        "pass_at_k": round(pass_k, 4),
        "avg_steps": round(sum(r.metrics.total_steps for r in records) / n_rec, 2),
        "avg_tokens": round(sum(r.metrics.total_tokens for r in records) / n_rec, 1),
        "avg_latency_sec": round(sum(r.metrics.latency_sec for r in records) / n_rec, 2),
        "infinite_loop_rate": round(sum(1 for r in records if r.metrics.has_infinite_loop) / n_rec, 4),
        "missing_verify_rate": round(sum(1 for r in records if r.metrics.missing_verify_step) / n_rec, 4),
        "avg_tool_error_rate": round(sum(r.metrics.tool_error_rate for r in records) / n_rec, 4),
        "badcase_counts": dict(badcase_counts),
    }


def build_summary(run_id: str, config: EvalConfig, records: List[TaskEvalRecord]) -> Dict[str, Any]:
    bcb_records = [r for r in records if r.source == "bigcodebench"]
    swe_records = [r for r in records if r.source == "swesmith"]
    return {
        "run_id": run_id,
        "run_name": config.run_name,
        "model": config.model,
        "created_at_cst": datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S CST"),
        "harness": {
            "enable_skills": config.enable_skills,
            "inline_skills": config.inline_skills,
            "enable_goal_gate": config.enable_goal_gate,
            "enable_memory": config.enable_memory,
            "max_total_tokens": config.max_total_tokens,
            "compactor_keep_recent_tools": config.compactor_keep_recent_tools,
            "compactor_soft_threshold_chars": config.compactor_soft_threshold_chars,
        },
        "overall": _compute_bucket_stats(records),
        "by_source": {
            "bigcodebench": _compute_bucket_stats(bcb_records),
            "swesmith": _compute_bucket_stats(swe_records),
        },
    }


def _build_agent_client(config: EvalConfig) -> LLMClient:
    if config.backend == "pytrio":
        pytrio_key = (os.getenv("PYTRIO_API_KEY") or "").strip()
        if not pytrio_key:
            raise ValueError("未找到 PYTRIO_API_KEY，请在 .env 中配置后重试。")
        base_url = config.base_url or os.getenv("PYTRIO_OPENAI_BASE_URL") or "https://pytrio.com/api/openai/v1"
        return DashScopeClient(
            api_key=pytrio_key,
            base_url=base_url,
            default_model=config.model,
        )
    return DashScopeClient(base_url=config.base_url, default_model=config.model)


async def run_eval(
    config: EvalConfig,
    root_dir: Path,
    client: Optional[LLMClient] = None,
    judge_client: Optional[LLMClient] = None,
) -> Path:
    """执行完整 3 层评测管线并返回不可篡改 run 目录路径。"""
    dataset_path = (root_dir / config.dataset_path).resolve()
    repos_dir = (root_dir / config.repos_dir).resolve()
    runs_dir = (root_dir / config.runs_dir).resolve()
    skills_dir = (root_dir / config.skills_dir).resolve() if config.skills_dir else None

    tasks = load_tasks(dataset_path, limit_bcb=config.limit_bcb, limit_swe=config.limit_swe)
    if not tasks:
        raise ValueError(f"数据集为空或筛选后无任务: {dataset_path}")

    timestamp = datetime.now(CST).strftime("%Y%m%d_%H%M%S")
    run_id = f"{timestamp}_{config.run_name}_{uuid.uuid4().hex[:6]}"
    run_dir = runs_dir / run_id
    traj_root = run_dir / "trajectories"
    traj_root.mkdir(parents=True, exist_ok=True)
    (run_dir / "config_snapshot.yaml").write_text(config.to_yaml(), encoding="utf-8")
    results_file = run_dir / "results.jsonl"

    owns_client = client is None
    owns_judge_client = judge_client is None and config.judge_enabled
    if client is None:
        client = _build_agent_client(config)
    if judge_client is None and config.judge_enabled:
        judge_client = DashScopeClient(default_model=config.judge_model)

    work_items: List[tuple[EvalTask, int]] = []
    for t in tasks:
        n_samples = config.n_samples_bcb if t.source == "bigcodebench" else config.n_samples_swe
        for idx in range(n_samples):
            work_items.append((t, idx))

    semaphore = asyncio.Semaphore(config.concurrency)
    write_lock = asyncio.Lock()
    records: List[TaskEvalRecord] = []

    async def _run_one(task: EvalTask, sample_idx: int) -> None:
        async with semaphore:
            t0 = time.monotonic()
            source_steps = config.max_steps_bcb if task.source == "bigcodebench" else config.max_steps_swe
            max_steps = source_steps or task.max_steps
            timed_out = False
            engine_error: Optional[str] = None
            traj_path: Optional[Path] = None
            verify_res: VerifyResult

            with tempfile.TemporaryDirectory(prefix=f"eval_{task.source}_") as tmp:
                workdir = Path(tmp) / "ws"
                try:
                    extra_env = materialize_workspace(task, workdir, repos_dir)
                except Exception as exc:
                    engine_error = str(exc)
                    verify_res = VerifyResult(
                        passed=False,
                        reward=0.0,
                        env_error=True,
                        summary=f"沙箱物化失败: {exc}",
                        stdout_tail=str(exc)[:1000],
                    )
                else:
                    engine = AgentEngine(
                        workdir=workdir,
                        client=client,
                        config=EngineConfig.for_eval(
                            max_steps=max_steps,
                            max_total_tokens=config.max_total_tokens,
                            extra_env=extra_env,
                            enable_goal_gate=config.enable_goal_gate,
                            enable_memory=config.enable_memory,
                            skills_dir=skills_dir if config.enable_skills else None,
                            inline_skills=config.inline_skills,
                            trajectories_dir=traj_root,
                            compactor_config=config.build_compactor_config(),
                            temperature=config.temperature,
                            top_p=config.top_p,
                            enable_thinking=config.enable_thinking,
                        ),
                    )
                    # 挂载 Eval 专用防污染守卫（拦截 pip/uv/conda/setup.py）
                    engine.hooks.register_plugin(EvalSandboxGuardHook())

                    try:
                        state = await asyncio.wait_for(
                            engine.run_turn(_build_eval_prompt(task)),
                            timeout=config.task_timeout_sec,
                        )
                        if state is not None and state.last_error:
                            engine_error = state.last_error
                    except asyncio.TimeoutError:
                        timed_out = True
                        engine_error = f"task_timeout ({config.task_timeout_sec}s)"
                    except Exception as exc:
                        engine_error = f"{type(exc).__name__}: {exc}"
                    finally:
                        await engine.shutdown()
                        traj_path = engine.trajectory_hook.last_trajectory_path

                    verify_res = verify_task(
                        task=task,
                        workdir=workdir,
                        extra_env=extra_env,
                        timeout_sec=config.verifier_timeout_sec,
                        p2p_limit=config.p2p_limit,
                    )

            metrics = analyze_trajectory(traj_path, latency_sec=time.monotonic() - t0)
            judge_res = None
            if not verify_res.passed and config.judge_enabled and judge_client is not None:
                try:
                    judge_res = await judge_failure(
                        judge_client=judge_client,
                        trajectory_path=traj_path,
                        verify_result=verify_res,
                        task_id=task.task_id,
                        judge_model=config.judge_model,
                        temperature=config.judge_temperature,
                        metrics=metrics,
                        max_steps=max_steps,
                        timed_out=timed_out,
                    )
                except Exception as exc:
                    logger.warning(f"[Eval] L3 Judge 调用失败 ({task.task_id}): {exc}")

            record = TaskEvalRecord(
                run_id=run_id,
                task_id=task.task_id,
                source=task.source,
                difficulty=task.difficulty,
                sample_idx=sample_idx,
                max_steps=max_steps,
                timed_out=timed_out,
                engine_error=engine_error,
                verify=verify_res,
                metrics=metrics,
                judge=judge_res,
                trajectory_path=str(traj_path.relative_to(run_dir)) if traj_path and traj_path.exists() else None,
            )

            async with write_lock:
                records.append(record)
                with results_file.open("a", encoding="utf-8") as f:
                    f.write(record.model_dump_json() + "\n")
                    f.flush()
                logger.info(
                    f"[Eval {len(records)}/{len(work_items)}] {task.task_id}#{sample_idx} "
                    f"pass={record.verify.passed} steps={record.metrics.total_steps} "
                    f"loop={record.metrics.has_infinite_loop} no_verify={record.metrics.missing_verify_step} "
                    f"judge={record.judge.error_code.value if record.judge else '-'}"
                )

    try:
        await asyncio.gather(*(_run_one(t, idx) for t, idx in work_items))
    finally:
        if owns_client and isinstance(client, AsyncCloseable):
            await client.close()
        if owns_judge_client and isinstance(judge_client, AsyncCloseable):
            await judge_client.close()

    summary = build_summary(run_id, config, records)
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return run_dir
