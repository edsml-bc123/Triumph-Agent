"""triumph-agent V7 Phase 2：轻量 Harness GRPO / DAPO 训练主循环。

启动方式：
  python -m rl.train --config rl/configs/smoke_2step.yaml
  python -m rl.train --config rl/configs/exp1_grpo.yaml
  python -m rl.train --config rl/configs/exp2_dapo.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytrio as trio
import swanlab
from dotenv import load_dotenv
from loguru import logger

from engine import AgentEngine, EngineConfig
from eval.datasets.schema import EvalTask
from eval.metrics import TrajectoryMetrics, analyze_trajectory
from eval.runner import _build_eval_prompt, load_tasks
from eval.sandbox import EvalSandboxGuardHook, materialize_workspace
from eval.verifier import VerifyResult, verify_task

from .config import RLConfig
from .dapo_loss import make_dapo_loss_fn
from .pytrio_client import PyTRIOClient
from .rewards import RewardBreakdown, compute_episode_reward
from .trajectory import (
    DapoDatumItem,
    TrajectoryChain,
    build_chains,
    chains_to_dapo_items,
    chains_to_grpo_datums,
    compute_group_advantages,
)

CST = timezone(timedelta(hours=8))


@dataclass
class EpisodeResult:
    task_id: str
    source: str
    chains: List[TrajectoryChain]
    reward: RewardBreakdown
    metrics: TrajectoryMetrics
    timed_out: bool = False
    error: Optional[str] = None


def _build_task_cycle(tasks: List[EvalTask], seed: int) -> List[EvalTask]:
    """分层洗牌，确保 BCB / SWE 按原 7:3 比例均匀交错。"""
    rng = random.Random(seed)
    bcb = [t for t in tasks if t.source == "bigcodebench"]
    swe = [t for t in tasks if t.source == "swesmith"]
    rng.shuffle(bcb)
    rng.shuffle(swe)

    merged: List[EvalTask] = []
    bi = si = 0
    while bi < len(bcb) or si < len(swe):
        for _ in range(2):
            if bi < len(bcb):
                merged.append(bcb[bi])
                bi += 1
        if si < len(swe):
            merged.append(swe[si])
            si += 1
    return merged


async def _run_episode(
    task: EvalTask,
    sampling_client: Any,
    tokenizer: Any,
    config: RLConfig,
    repos_dir: Path,
    traj_root: Path,
    sem: asyncio.Semaphore,
) -> EpisodeResult:
    async with sem:
        t0 = time.monotonic()
        max_steps = config.max_steps_bcb if task.source == "bigcodebench" else config.max_steps_swe
        timed_out = False
        err: Optional[str] = None
        traj_path: Optional[Path] = None

        pytrio_client = PyTRIOClient(
            sampling_client=sampling_client,
            tokenizer=tokenizer,
            model_name=config.base_model,
            max_tokens=config.max_tokens,
            default_temperature=config.temperature,
            default_top_p=config.top_p,
            enable_thinking=config.enable_thinking,
        )

        with tempfile.TemporaryDirectory(prefix=f"rl_{task.source}_") as tmp:
            workdir = Path(tmp) / "ws"
            try:
                extra_env = materialize_workspace(task, workdir, repos_dir)
            except Exception as exc:
                verify_res = VerifyResult(
                    passed=False,
                    reward=0.0,
                    env_error=True,
                    summary=f"沙箱物化失败: {exc}",
                )
                metrics = TrajectoryMetrics(latency_sec=round(time.monotonic() - t0, 3))
                breakdown = compute_episode_reward(verify_res, metrics, max_steps, config)
                return EpisodeResult(task.task_id, task.source, [], breakdown, metrics, error=str(exc))

            engine = AgentEngine(
                workdir=workdir,
                client=pytrio_client,
                config=EngineConfig.for_eval(
                    max_steps=max_steps,
                    max_total_tokens=config.max_total_tokens,
                    extra_env=extra_env,
                    enable_goal_gate=False,
                    enable_memory=False,
                    skills_dir=None,
                    trajectories_dir=traj_root,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    enable_thinking=config.enable_thinking,
                ),
            )
            engine.hooks.register_plugin(EvalSandboxGuardHook())

            try:
                state = await asyncio.wait_for(
                    engine.run_turn(_build_eval_prompt(task)),
                    timeout=config.task_timeout_sec,
                )
                if state is not None and state.last_error:
                    err = state.last_error
            except asyncio.TimeoutError:
                timed_out = True
                err = f"task_timeout ({config.task_timeout_sec}s)"
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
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
        breakdown = compute_episode_reward(verify_res, metrics, max_steps, config)
        chains = build_chains(pytrio_client.turns)
        return EpisodeResult(
            task_id=task.task_id,
            source=task.source,
            chains=chains,
            reward=breakdown,
            metrics=metrics,
            timed_out=timed_out,
            error=err,
        )


def _is_effective_group(episodes: List[EpisodeResult]) -> bool:
    """按原始 pytest correctness 判断是否为有效对比组（避免过程惩罚伪造对比信号）。"""
    valid = [ep for ep in episodes if not ep.reward.env_error and ep.chains]
    if len(valid) < 2:
        return False
    correct_count = sum(1 for ep in valid if ep.reward.passed)
    return 0 < correct_count < len(valid)


def _append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        f.flush()


async def train(config: RLConfig, root_dir: Path) -> Path:
    load_dotenv(root_dir / ".env")
    dataset_path = (root_dir / config.train_dataset_path).resolve()
    repos_dir = (root_dir / config.repos_dir).resolve()
    runs_dir = (root_dir / config.runs_dir).resolve()

    tasks = load_tasks(dataset_path)
    if not tasks:
        raise ValueError(f"训练数据集为空: {dataset_path}")
    task_cycle = _build_task_cycle(tasks, config.seed)
    cursor = 0

    timestamp = datetime.now(CST).strftime("%Y%m%d_%H%M%S")
    run_id = f"{timestamp}_{config.run_name}_{uuid.uuid4().hex[:6]}"
    run_dir = runs_dir / run_id
    traj_root = run_dir / "trajectories"
    traj_root.mkdir(parents=True, exist_ok=True)
    (run_dir / "config_snapshot.yaml").write_text(config.to_yaml(), encoding="utf-8")
    metrics_file = run_dir / "metrics.jsonl"
    ckpt_file = run_dir / "checkpoints.jsonl"

    swanlab.init(
        project=config.swanlab_project,
        experiment_name=run_id,
        config=config.model_dump(mode="json"),
        mode=config.swanlab_mode,
        logdir=str(run_dir / "swanlog"),
    )

    service = trio.ServiceClient()
    trainer = await service.create_lora_training_client_async(
        base_model=config.base_model,
        rank=config.lora_rank,
        seed=config.seed,
        display_name=config.run_name,
        description=f"triumph-agent V7 Phase 2 ({config.preset}) on {dataset_path.name}",
    )
    tokenizer = trainer.get_tokenizer()
    sem = asyncio.Semaphore(config.concurrency)
    sampler: Any = await service.create_sampling_client_async(base_model=config.base_model)

    logger.info(
        f"[RL Start] run_id={run_id} preset={config.preset} steps={config.steps} "
        f"tasks_per_step={config.tasks_per_step} group_size={config.group_size}"
    )

    try:
        for step in range(1, config.steps + 1):
            step_t0 = time.monotonic()
            candidate_groups = 0
            all_episodes: List[EpisodeResult] = []
            effective_groups: List[List[EpisodeResult]] = []

            max_candidates = config.max_candidate_groups if config.preset == "dapo" else config.tasks_per_step
            rollout_t0 = time.monotonic()
            while len(effective_groups) < config.tasks_per_step and candidate_groups < max_candidates:
                # 分波次并发：把当前波次全部 (task, sample) 放进同一 gather 由 Semaphore 满负荷调度，消除按题串行长尾阻塞
                wave_size = min(config.tasks_per_step - len(effective_groups), max_candidates - candidate_groups)
                wave_tasks = [task_cycle[(cursor + i) % len(task_cycle)] for i in range(wave_size)]
                cursor += wave_size
                candidate_groups += wave_size

                coros = [
                    _run_episode(task, sampler, tokenizer, config, repos_dir, traj_root, sem)
                    for task in wave_tasks
                    for _ in range(config.group_size)
                ]
                wave_results = list(await asyncio.gather(*coros))
                for i, task in enumerate(wave_tasks):
                    group = wave_results[i * config.group_size : (i + 1) * config.group_size]
                    all_episodes.extend(group)
                    if _is_effective_group(group):
                        effective_groups.append(group)
                    logger.info(
                        f"[Step {step}/{config.steps} | Cand {candidate_groups}/{max_candidates}] "
                        f"{task.task_id} rewards={[round(e.reward.shaped_reward, 2) for e in group]} "
                        f"pass={[e.reward.passed for e in group]} eff={len(effective_groups)}/{config.tasks_per_step}"
                    )
            rollout_seconds = round(time.monotonic() - rollout_t0, 2)

            grpo_datums: List[trio.Datum] = []
            dapo_items: List[DapoDatumItem] = []
            total_chains = 0
            total_episodes_in_batch = 0

            for group in effective_groups:
                valid = [ep for ep in group if not ep.reward.env_error and ep.chains]
                rewards = [ep.reward.shaped_reward for ep in valid]
                advs = compute_group_advantages(
                    rewards,
                    normalize_std=(config.preset == "dapo"),
                )
                if advs is None:
                    continue
                for ep, adv in zip(valid, advs):
                    total_episodes_in_batch += 1
                    total_chains += len(ep.chains)
                    if config.preset == "grpo":
                        grpo_datums.extend(chains_to_grpo_datums(ep.chains, advantage=adv))
                    else:
                        dapo_items.extend(chains_to_dapo_items(ep.chains, advantage=adv))

            trainer_metrics: Dict[str, float] = {}
            updated = False
            train_t0 = time.monotonic()
            if config.preset == "grpo" and grpo_datums:
                fb_future = await trainer.forward_backward_async(grpo_datums, loss_fn="importance_sampling")
                fb_out = await fb_future
                trainer_metrics = {
                    k: float(v) for k, v in (fb_out.metrics or {}).items() if isinstance(v, (int, float))
                }
                opt_future = await trainer.optim_step_async(trio.AdamParams(learning_rate=config.learning_rate))
                await opt_future
                updated = True
            elif config.preset == "dapo" and dapo_items:
                loss_fn = make_dapo_loss_fn(
                    dapo_items,
                    clip_low=config.clip_low,
                    clip_high=config.clip_high,
                )
                fb_future = await trainer.forward_backward_custom_async(
                    [it.datum for it in dapo_items],
                    loss_fn,
                )
                fb_out = await fb_future
                trainer_metrics = {
                    k: float(v) for k, v in (fb_out.metrics or {}).items() if isinstance(v, (int, float))
                }
                opt_future = await trainer.optim_step_async(trio.AdamParams(learning_rate=config.learning_rate))
                await opt_future
                updated = True

            if updated:
                sampler = await trainer.save_weights_and_get_sampling_client_async(
                    display_name=f"{config.run_name}-step-{step}",
                )
            train_seconds = round(time.monotonic() - train_t0, 2)

            n_ep = max(len(all_episodes), 1)
            log_payload: Dict[str, float] = {
                "reward/base_mean": sum(e.reward.base_reward for e in all_episodes) / n_ep,
                "reward/penalty_mean": sum(e.reward.process_penalty for e in all_episodes) / n_ep,
                "reward/shaped_mean": sum(e.reward.shaped_reward for e in all_episodes) / n_ep,
                "rollout/candidate_groups": float(candidate_groups),
                "rollout/effective_groups": float(len(effective_groups)),
                "rollout/effective_group_ratio": len(effective_groups) / max(candidate_groups, 1),
                "rollout/infinite_loop_rate": sum(1 for e in all_episodes if e.metrics.has_infinite_loop) / n_ep,
                "rollout/avg_steps": sum(e.metrics.total_steps for e in all_episodes) / n_ep,
                "rollout/avg_tokens": sum(e.metrics.total_tokens for e in all_episodes) / n_ep,
                "rollout/train_datums": float(len(grpo_datums) if config.preset == "grpo" else len(dapo_items)),
                "rollout/split_chain_ratio": (
                    max(total_chains - total_episodes_in_batch, 0) / max(total_episodes_in_batch, 1)
                ),
                "rollout/updated": 1.0 if updated else 0.0,
                "time/rollout_seconds": rollout_seconds,
                "time/train_seconds": train_seconds,
                "time/step_seconds": round(time.monotonic() - step_t0, 2),
            }
            log_payload.update(trainer_metrics)
            swanlab.log(log_payload, step=step)
            _append_jsonl(metrics_file, {"step": step, **log_payload})
            logger.info(
                f"[Step {step}/{config.steps} Done] updated={updated} base_r={log_payload['reward/base_mean']:.3f} "
                f"eff={len(effective_groups)}/{candidate_groups} datums={int(log_payload['rollout/train_datums'])} "
                f"sec={log_payload['time/step_seconds']:.1f}s"
            )

            if step % config.save_every == 0 or step == config.steps:
                ckpt_name = f"{config.run_name}-step-{step:03d}"
                save_future = await trainer.save_weights_for_sampler_async(
                    name=ckpt_name,
                    display_name=ckpt_name,
                    description=f"step={step} preset={config.preset} base_r={log_payload['reward/base_mean']:.3f}",
                )
                save_res = await save_future
                ckpt_entry = {
                    "step": step,
                    "name": ckpt_name,
                    "path": getattr(save_res, "path", None) or getattr(save_res, "uri", None) or str(save_res),
                    "created_at_cst": datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S CST"),
                }
                _append_jsonl(ckpt_file, ckpt_entry)
                logger.info(f"[Checkpoint Saved] step={step} -> {ckpt_entry['path']}")
    finally:
        swanlab.finish()

    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run triumph-agent V7 Phase 2 Harness RL training")
    parser.add_argument("--config", required=True, help="RL YAML 配置文件路径")
    args = parser.parse_args()

    root_dir = Path(__file__).resolve().parent.parent
    cfg = RLConfig.from_yaml(Path(args.config).resolve())
    run_dir = asyncio.run(train(cfg, root_dir=root_dir))
    print(f"\nRL training finished -> {run_dir}")


if __name__ == "__main__":
    main()
