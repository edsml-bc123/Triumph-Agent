"""
triumph-agent 确定性工作流断点续跑日志引擎 (Workflow Journal)
==============================================================
对标 learn-claude-code s16_workflow_runtime：
1. 稳定语义 Hash 键 (stable_call_key)：
   - 对 kind + label + prompt + canonical JSON(schema) 计算 SHA-256；
   - 不依赖 parallel/pipeline 并发完成顺序，确保续跑时缓存 100% 精确对齐；
2. 增量持久化与原子快照：
   - `<run_id>.journal.jsonl`：每完成一步立刻 flush 落盘，断电/崩溃不丢已完成分支；
   - `<run_id>.json` & `<run_id>.output.json`：临时文件 + os.replace 原子落盘；
3. 路径防穿越：
   - 严格校验 run_id 与 workflow 名称合法性。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

MISS = object()

VALID_WORKFLOW_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
VALID_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")


def stable_call_key(
    kind: str,
    label: str,
    prompt: str,
    schema: Optional[Dict[str, Any]] = None,
) -> str:
    """计算与并发顺序无关的稳定 SHA-256 语义调用键"""
    schema_canon = json.dumps(schema, sort_keys=True, ensure_ascii=False)
    basis = f"{kind}|{label}|{prompt}|{schema_canon}"
    digest = hashlib.sha256(basis.encode("utf-8")).hexdigest()
    return f"{kind}-{digest[:12]}"


class WorkflowJournal:
    """
    线程安全的增量工作流执行日志与快照存储
    """

    def __init__(self, workflows_dir: Path, run_id: str, resume: bool = False):
        if not isinstance(run_id, str) or not VALID_RUN_ID.fullmatch(run_id) or ".." in run_id:
            raise ValueError(f"Invalid workflow run_id: {run_id!r}")

        self.workflows_dir = workflows_dir.resolve()
        self.run_id = run_id
        self._lock = threading.RLock()
        self.cache: Dict[str, Any] = {}

        self.workflows_dir.mkdir(parents=True, exist_ok=True)
        self.journal_path = self._safe_file(f"{run_id}.journal.jsonl")
        self.snapshot_path = self._safe_file(f"{run_id}.json")
        self.output_path = self._safe_file(f"{run_id}.output.json")

        if resume:
            self._load_journal()

    def _safe_file(self, filename: str) -> Path:
        path = (self.workflows_dir / filename).resolve()
        if not path.is_relative_to(self.workflows_dir):
            raise ValueError(f"Workflow artifact path escapes directory: {filename!r}")
        return path

    def _load_journal(self) -> None:
        if not self.journal_path.is_file():
            return
        with self._lock:
            for line in self.journal_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    entry = json.loads(stripped)
                    if isinstance(entry, dict) and "key" in entry and "value" in entry:
                        self.cache[entry["key"]] = entry["value"]
                except json.JSONDecodeError:
                    continue

    def cached(self, key: str) -> Any:
        """查询语义键缓存，未命中返回 MISS 哨兵"""
        with self._lock:
            return self.cache.get(key, MISS)

    def record(self, key: str, value: Any) -> None:
        """原子追加记录并立即刷新磁盘，同时写入内存缓存"""
        entry = {"key": key, "value": value, "ts": time.time()}
        with self._lock:
            self.workflows_dir.mkdir(parents=True, exist_ok=True)
            with self.journal_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                handle.flush()
            self.cache[key] = value

    def _atomic_write_json(self, path: Path, data: Any) -> Path:
        with self._lock:
            self.workflows_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.parent / f".{path.name}.{secrets.token_hex(4)}.tmp"
            tmp.write_text(
                json.dumps(data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp, path)
            return path

    def save_snapshot(self, data: Dict[str, Any]) -> Path:
        return self._atomic_write_json(self.snapshot_path, data)

    def load_snapshot(self) -> Optional[Dict[str, Any]]:
        if not self.snapshot_path.is_file():
            return None
        with self._lock:
            return json.loads(self.snapshot_path.read_text(encoding="utf-8"))

    def save_output(self, data: Any) -> Path:
        return self._atomic_write_json(self.output_path, data)
