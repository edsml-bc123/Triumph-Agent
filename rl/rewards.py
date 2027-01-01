"""RL 奖励函数：复用 Phase 1 L1 pytest Verifier 与 L2 过程指标。"""

from __future__ import annotations

from dataclasses import dataclass

from eval.metrics import TrajectoryMetrics
from eval.verifier import VerifyResult

from .config import RLConfig


@dataclass(frozen=True)
class RewardBreakdown:
    """单条 rollout 轨迹的奖励拆解明细（便于监控与防 Reward Hacking）。"""

    base_reward: float
    process_penalty: float
    shaped_reward: float
    passed: bool
    env_error: bool
    has_infinite_loop: bool
    redundant_step_ratio: float


def compute_episode_reward(
    verify: VerifyResult,
    metrics: TrajectoryMetrics,
    max_steps: int,
    config: RLConfig,
) -> RewardBreakdown:
    """计算单条轨迹奖励。

    - GRPO preset：纯 L1 确定性 pytest 0/1 结果奖励；
    - DAPO preset：主奖励 0/1 + 轻量过程惩罚（软超长步数 / 死循环 / 过高冗余），
      总惩罚严格截断在 `config.max_total_penalty <= 0.35`，保证正确性主信号永远占主导。
    """
    base_reward = 1.0 if verify.passed else 0.0
    penalty = 0.0

    if config.preset == "dapo" and not verify.env_error:
        soft_start = max_steps * config.soft_step_ratio
        if metrics.total_steps > soft_start:
            over_ratio = min(1.0, (metrics.total_steps - soft_start) / max(max_steps - soft_start, 1e-6))
            penalty += over_ratio * config.overlong_penalty
        if metrics.has_infinite_loop:
            penalty += config.loop_penalty
        if metrics.redundant_step_ratio > config.redundancy_threshold:
            penalty += config.redundancy_penalty
        penalty = min(penalty, config.max_total_penalty)

    return RewardBreakdown(
        base_reward=base_reward,
        process_penalty=round(penalty, 4),
        shaped_reward=round(base_reward - penalty, 4),
        passed=verify.passed,
        env_error=verify.env_error,
        has_infinite_loop=metrics.has_infinite_loop,
        redundant_step_ratio=metrics.redundant_step_ratio,
    )
