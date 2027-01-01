"""triumph-agent V7 Phase 2：轻量 Harness RL（PyTRIO GRPO / DAPO）。"""

from .pytrio_client import PyTRIOClient, TurnRecord, parse_qwen_tool_calls
from .trajectory import (
    DapoDatumItem,
    TrajectoryChain,
    build_chains,
    chains_to_dapo_items,
    chains_to_grpo_datums,
    compute_group_advantages,
)

__all__ = [
    "PyTRIOClient",
    "TurnRecord",
    "parse_qwen_tool_calls",
    "TrajectoryChain",
    "DapoDatumItem",
    "build_chains",
    "chains_to_grpo_datums",
    "chains_to_dapo_items",
    "compute_group_advantages",
]
