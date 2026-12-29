"""Eval 命令行入口：python -m eval.cli --config eval/configs/smoke_5.yaml"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .config import EvalConfig
from .runner import run_eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Run triumph-agent 3-layer eval pipeline")
    parser.add_argument("--config", required=True, help="YAML 配置文件路径")
    parser.add_argument("--no-judge", action="store_true", help="跳过 L3 LLM-as-a-Judge 归因")
    parser.add_argument("--limit-bcb", type=int, default=None, help="覆盖 BigCodeBench 题数上限")
    parser.add_argument("--limit-swe", type=int, default=None, help="覆盖 SWE-smith 题数上限")
    args = parser.parse_args()

    root_dir = Path(__file__).resolve().parent.parent
    cfg = EvalConfig.from_yaml(Path(args.config).resolve())
    if args.no_judge:
        cfg.judge_enabled = False
    if args.limit_bcb is not None:
        cfg.limit_bcb = args.limit_bcb
    if args.limit_swe is not None:
        cfg.limit_swe = args.limit_swe

    run_dir = asyncio.run(run_eval(cfg, root_dir=root_dir))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    print(f"\nEval finished -> {run_dir}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
