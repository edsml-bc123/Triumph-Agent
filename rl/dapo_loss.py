"""DAPO 本地 PyTorch Custom PPO Loss（Clip-Higher + Token-level Mean）。"""

from __future__ import annotations

from typing import Callable, Dict, Sequence, Tuple

import torch

from .trajectory import DapoDatumItem


def make_dapo_loss_fn(
    items: Sequence[DapoDatumItem],
    clip_low: float = 0.2,
    clip_high: float = 0.28,
) -> Callable[[Sequence[object], Sequence[torch.Tensor]], Tuple[torch.Tensor, Dict[str, float]]]:
    """构造绑定当前 batch 快照的 DAPO custom loss 闭包（严格适配 forward_backward_custom_async）。"""
    snapshot = tuple(items)
    low_bound = 1.0 - float(clip_low)
    high_bound = 1.0 + float(clip_high)

    def loss_fn(
        data: Sequence[object],
        logprobs: Sequence[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        if not (len(data) == len(logprobs) == len(snapshot)):
            raise ValueError(
                f"DAPO loss batch 长度不匹配: data={len(data)}, logprobs={len(logprobs)}, items={len(snapshot)}"
            )

        token_losses = []
        lower_clipped = 0
        upper_clipped = 0
        total_active = 0

        for lp_tensor, item in zip(logprobs, snapshot):
            if lp_tensor.numel() != len(item.action_mask):
                raise ValueError(
                    f"DAPO token 长度不匹配: logprobs={lp_tensor.numel()} != mask={len(item.action_mask)}"
                )
            mask = torch.as_tensor(item.action_mask, dtype=torch.bool, device=lp_tensor.device)
            if not bool(mask.any()):
                continue

            cur_lp = lp_tensor.reshape(-1)[mask]
            old_lp = torch.as_tensor(item.old_logprobs, dtype=cur_lp.dtype, device=cur_lp.device)[mask]
            adv = torch.as_tensor(item.advantages, dtype=cur_lp.dtype, device=cur_lp.device)[mask]

            # 严格保持 autograd 计算图，不对 cur_lp 调用 detach
            ratio = torch.exp(cur_lp - old_lp)
            clipped_ratio = torch.clamp(ratio, low_bound, high_bound)
            surr1 = ratio * adv
            surr2 = clipped_ratio * adv
            obj = torch.minimum(surr1, surr2)
            token_losses.append(-obj)

            with torch.no_grad():
                lower_clipped += int((ratio < low_bound).sum().item())
                upper_clipped += int((ratio > high_bound).sum().item())
                total_active += int(mask.sum().item())

        if not token_losses:
            zero = sum((t.sum() * 0.0 for t in logprobs), torch.tensor(0.0))
            return zero, {
                "ppo/loss": 0.0,
                "ppo/clip_fraction": 0.0,
                "ppo/lower_clip_fraction": 0.0,
                "ppo/upper_clip_fraction": 0.0,
                "ppo/train_tokens": 0.0,
            }

        # Token-level mean reduction：合并全部 action token 后统一求均值
        all_losses = torch.cat(token_losses, dim=0)
        loss = all_losses.mean()
        denom = float(max(total_active, 1))
        return loss, {
            "ppo/loss": float(loss.detach().item()),
            "ppo/clip_fraction": float((lower_clipped + upper_clipped) / denom),
            "ppo/lower_clip_fraction": float(lower_clipped / denom),
            "ppo/upper_clip_fraction": float(upper_clipped / denom),
            "ppo/train_tokens": float(total_active),
        }

    return loss_fn
