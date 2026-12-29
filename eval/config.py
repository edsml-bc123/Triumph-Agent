"""声明式评测配置（借鉴 OpenAI Evals Registry 解耦设计）。"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field

from context import CompactionConfig


class EvalConfig(BaseModel):
    """单次评测实验的完整声明式配置。"""

    run_name: str = Field(..., description="实验名称（写入不可篡改 run_id）")
    dataset_path: str = Field(default="eval/datasets/val.jsonl", description="题目 JSONL 路径")
    repos_dir: str = Field(default="eval/datasets/repos", description="SWE-smith 本地底板仓库目录")
    runs_dir: str = Field(default="eval/runs", description="评测输出归档根目录")

    # 模型与推理后端
    backend: Literal["dashscope", "pytrio", "mock"] = Field(default="dashscope")
    base_url: Optional[str] = Field(default=None, description="可选自定义 OpenAI 兼容 Base URL")
    model: str = Field(default="qwen3.8-flash")
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    top_p: float = Field(default=0.7, gt=0.0, le=1.0)
    enable_thinking: bool = Field(default=False)

    # Harness 工程变量开关（便于 Baseline 对照消融）
    enable_skills: bool = Field(default=False)
    skills_dir: Optional[str] = Field(default=None)
    inline_skills: bool = Field(default=False, description="是否将 skills_dir 下的 SKILL.md 正文直接内联注入 System Prompt")
    enable_goal_gate: bool = Field(default=False)
    enable_memory: bool = Field(default=False)
    max_total_tokens: int = Field(default=250_000, ge=10_000, description="单轨迹 Token 预算熔断上限")
    compactor_keep_recent_tools: Optional[int] = Field(default=None, ge=1)
    compactor_soft_threshold_chars: Optional[int] = Field(default=None, ge=1000)

    # 采样、并发与超时预算
    concurrency: int = Field(default=2, ge=1)
    n_samples_bcb: int = Field(default=1, ge=1, description="BigCodeBench 每题采样次数")
    n_samples_swe: int = Field(default=1, ge=1, description="SWE-smith 每题采样次数（推荐 Val 设 4）")
    max_steps_bcb: Optional[int] = Field(default=None, ge=1, description="BigCodeBench 步数上限覆盖")
    max_steps_swe: Optional[int] = Field(default=None, ge=1, description="SWE-smith 步数上限覆盖")
    task_timeout_sec: int = Field(default=180, ge=10)
    verifier_timeout_sec: int = Field(default=30, ge=5)
    p2p_limit: int = Field(default=30, ge=0, description="SWE-smith 回归测试抽检上限（0 表示全量）")

    # L3 失败归因 LLM-as-a-Judge 配置
    judge_enabled: bool = Field(default=True)
    judge_model: str = Field(default="qwen3.6-flash")
    judge_temperature: float = Field(default=0.1, ge=0.0, le=1.0)

    # 可选题量限制（冒烟测试用）
    limit_bcb: Optional[int] = Field(default=None, ge=0)
    limit_swe: Optional[int] = Field(default=None, ge=0)

    def build_compactor_config(self) -> Optional[CompactionConfig]:
        """按需构造 CompactionConfig，未显式覆盖时返回 None 使用内核默认。"""
        if self.compactor_keep_recent_tools is None and self.compactor_soft_threshold_chars is None:
            return None
        soft_chars = self.compactor_soft_threshold_chars or 80_000
        return CompactionConfig(
            keep_recent_tool_results=self.compactor_keep_recent_tools or 3,
            soft_threshold_chars=soft_chars,
            hard_threshold_chars=max(140_000, int(soft_chars * 1.5)),
            max_history_messages=60,
        )

    @classmethod
    def from_yaml(cls, path: Path) -> "EvalConfig":
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), allow_unicode=True, sort_keys=False)
