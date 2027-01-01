"""多轮 Agent 轨迹 → PyTRIO Datum 构造器（Prefix 比对 + 断链拆 Datum + Action-only Mask）。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import pytrio as trio

from .pytrio_client import TurnRecord


@dataclass
class TrajectoryChain:
    """单条前缀连续的 token 链（三列表严格等长）。"""

    tokens: List[int] = field(default_factory=list)
    logprobs: List[float] = field(default_factory=list)
    action_mask: List[bool] = field(default_factory=list)

    def extend_obs(self, obs_tokens: Sequence[int]) -> None:
        if not obs_tokens:
            return
        self.tokens.extend(int(t) for t in obs_tokens)
        self.logprobs.extend([0.0] * len(obs_tokens))
        self.action_mask.extend([False] * len(obs_tokens))

    def extend_action(self, comp_tokens: Sequence[int], comp_logprobs: Sequence[float]) -> None:
        if len(comp_tokens) != len(comp_logprobs):
            raise ValueError(
                f"completion token/logprob 长度不一致: {len(comp_tokens)} != {len(comp_logprobs)}"
            )
        self.tokens.extend(int(t) for t in comp_tokens)
        self.logprobs.extend(float(lp) for lp in comp_logprobs)
        self.action_mask.extend([True] * len(comp_tokens))

    @property
    def num_action_tokens(self) -> int:
        return sum(1 for m in self.action_mask if m)


@dataclass
class DapoDatumItem:
    """供 DAPO forward_backward_custom_async 使用的 forward Datum 与闭包元数据。"""

    datum: trio.Datum
    old_logprobs: np.ndarray
    advantages: np.ndarray
    action_mask: np.ndarray


def build_chains(turns: Sequence[TurnRecord]) -> List[TrajectoryChain]:
    """将单次 session 的逐轮 TurnRecord 归并为前缀连续的 TrajectoryChain 列表。

    - 连续轮次（next_prompt 以 prev_tokens 开头）：仅追加新增 observation（mask=0）与本轮 completion（mask=1）；
    - 前缀断裂（如 ContextCompactor 摘要改写）：封存旧链，以完整 next_prompt 开启新链。
    """
    chains: List[TrajectoryChain] = []
    current: Optional[TrajectoryChain] = None

    for turn in turns:
        if not turn.completion_tokens:
            continue
        if len(turn.completion_tokens) != len(turn.logprobs):
            raise ValueError(
                f"TurnRecord token/logprob 长度不一致: {len(turn.completion_tokens)} != {len(turn.logprobs)}"
            )
        if not turn.prompt_tokens:
            raise ValueError("TurnRecord.prompt_tokens 不能为空。")

        if (
            current is not None
            and len(turn.prompt_tokens) >= len(current.tokens)
            and turn.prompt_tokens[: len(current.tokens)] == current.tokens
        ):
            delta_obs = turn.prompt_tokens[len(current.tokens) :]
            current.extend_obs(delta_obs)
            current.extend_action(turn.completion_tokens, turn.logprobs)
        else:
            if current is not None and current.num_action_tokens > 0:
                chains.append(current)
            current = TrajectoryChain()
            current.extend_obs(turn.prompt_tokens)
            current.extend_action(turn.completion_tokens, turn.logprobs)

    if current is not None and current.num_action_tokens > 0:
        chains.append(current)
    return chains


def chains_to_grpo_datums(
    chains: Sequence[TrajectoryChain],
    advantage: float,
) -> List[trio.Datum]:
    """将 TrajectoryChain 列表转为 PyTRIO importance_sampling Datum（严格右移 + obs 零占位）。"""
    datums: List[trio.Datum] = []
    adv_val = float(advantage)

    for chain in chains:
        if len(chain.tokens) < 2 or chain.num_action_tokens == 0:
            continue
        model_input = trio.ModelInput.from_ints(chain.tokens[:-1])
        seq_len = len(chain.tokens) - 1

        target_tokens = np.zeros(seq_len, dtype=np.int64)
        logprobs = np.zeros(seq_len, dtype=np.float32)
        advantages = np.zeros(seq_len, dtype=np.float32)

        for t in range(1, len(chain.tokens)):
            if chain.action_mask[t]:
                idx = t - 1
                target_tokens[idx] = chain.tokens[t]
                logprobs[idx] = chain.logprobs[t]
                advantages[idx] = adv_val

        datums.append(
            trio.Datum(
                model_input=model_input,
                loss_fn_inputs={
                    "target_tokens": target_tokens,
                    "logprobs": logprobs,
                    "advantages": advantages,
                },
            )
        )
    return datums


def chains_to_dapo_items(
    chains: Sequence[TrajectoryChain],
    advantage: float,
) -> List[DapoDatumItem]:
    """将 TrajectoryChain 列表转为 DAPO custom loss 所需的 Datum + 闭包张量元数据。"""
    items: List[DapoDatumItem] = []
    adv_val = float(advantage)

    for chain in chains:
        if len(chain.tokens) < 2 or chain.num_action_tokens == 0:
            continue
        model_input = trio.ModelInput.from_ints(chain.tokens[:-1])
        shifted_targets = np.asarray(chain.tokens[1:], dtype=np.int64)
        shifted_mask = np.asarray(chain.action_mask[1:], dtype=bool)
        shifted_logprobs = np.where(
            shifted_mask,
            np.asarray(chain.logprobs[1:], dtype=np.float32),
            np.float32(0.0),
        )
        shifted_advs = np.where(
            shifted_mask,
            np.float32(adv_val),
            np.float32(0.0),
        )
        datum = trio.Datum(
            model_input=model_input,
            loss_fn_inputs={"target_tokens": shifted_targets},
        )
        items.append(
            DapoDatumItem(
                datum=datum,
                old_logprobs=shifted_logprobs,
                advantages=shifted_advs,
                action_mask=shifted_mask,
            )
        )
    return items


def compute_group_advantages(
    rewards: Sequence[float],
    normalize_std: bool = False,
    eps: float = 1e-6,
) -> Optional[List[float]]:
    """计算同题组内相对 Advantage；若整组 reward 完全相同（零优势），返回 None 以跳过。"""
    n = len(rewards)
    if n < 2:
        return None
    mean = sum(rewards) / n
    centered = [float(r) - mean for r in rewards]
    if all(abs(c) < 1e-9 for c in centered):
        return None
    if not normalize_std:
        return centered
    var = sum(c * c for c in centered) / (n - 1)
    std = math.sqrt(var)
    if std < 1e-9:
        return None
    return [c / (std + eps) for c in centered]
