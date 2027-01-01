"""声明式 RL 训练配置（统一支持 Exp 1 GRPO 与 Exp 2 DAPO 对照）。"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class RLConfig(BaseModel):
    """单次 Harness RL 训练实验的完整配置。"""

    run_name: str = Field(..., description="实验名称（写入 rl/runs/<run_id>）")
    preset: Literal["grpo", "dapo"] = Field(default="grpo", description="算法预设：grpo 或 dapo")
    base_model: str = Field(default="Qwen/Qwen3.5-4B")
    lora_rank: int = Field(default=32, ge=4, le=128)

    # 数据与输出
    train_dataset_path: str = Field(default="eval/datasets/train.jsonl")
    repos_dir: str = Field(default="eval/datasets/repos")
    runs_dir: str = Field(default="rl/runs")
    seed: int = Field(default=42)

    # 训练超参
    steps: int = Field(default=16, ge=1)
    tasks_per_step: int = Field(default=4, ge=1)
    group_size: int = Field(default=4, ge=2)
    max_candidate_groups: int = Field(default=8, ge=1, description="DAPO 有界动态采样每步候选组上限")
    learning_rate: float = Field(default=1e-4, gt=0.0)
    max_tokens: int = Field(default=2048, ge=128)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    enable_thinking: bool = Field(default=False)

    # Agent 沙箱预算（对齐 Phase 1 B2 紧凑上下文基线）
    concurrency: int = Field(default=4, ge=1)
    max_steps_bcb: int = Field(default=15, ge=1)
    max_steps_swe: int = Field(default=25, ge=1)
    max_total_tokens: int = Field(default=250_000, ge=10_000)
    task_timeout_sec: int = Field(default=240, ge=30)
    verifier_timeout_sec: int = Field(default=30, ge=5)
    p2p_limit: int = Field(default=30, ge=0)

    # DAPO 算法与轻量过程惩罚参数（严格低于 1.0 主奖励）
    clip_low: float = Field(default=0.2, gt=0.0, lt=1.0)
    clip_high: float = Field(default=0.28, gt=0.0)
    loop_penalty: float = Field(default=0.15, ge=0.0, le=0.5)
    redundancy_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    redundancy_penalty: float = Field(default=0.1, ge=0.0, le=0.5)
    soft_step_ratio: float = Field(default=0.6, gt=0.0, lt=1.0, description="超过该步数比例开始线性施加软超长惩罚")
    overlong_penalty: float = Field(default=0.2, ge=0.0, le=0.5, description="达到 max_steps 时的最大软超长惩罚")
    max_total_penalty: float = Field(default=0.35, ge=0.0, le=0.5)

    # Checkpoint 与 SwanLab
    save_every: int = Field(default=5, ge=1)
    swanlab_project: str = Field(default="triumph-agent-v7-rl")
    swanlab_mode: Literal["cloud", "local", "disabled"] = Field(default="cloud")

    @classmethod
    def from_yaml(cls, path: Path) -> "RLConfig":
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), allow_unicode=True, sort_keys=False)
