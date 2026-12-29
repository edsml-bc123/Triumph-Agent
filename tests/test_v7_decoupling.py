"""V7 Phase 1 第一步单元测试：验证 LLMClient Protocol 解耦与 BuiltinTool 实例级 extra_env 隔离。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from client import DashScopeClient, LLMClient, LLMResponse, ToolCall, Usage
from engine import AgentEngine, EngineConfig
from tools import BuiltinTool, ToolRegistry


class _MinimalProtocolClient:
    """仅实现单一 chat_completion 方法的极简客户端（无 api_key、无 close）。"""

    def __init__(self, responses: List[LLMResponse]):
        self._responses = list(responses)
        self.calls: int = 0

    async def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        model: Optional[str] = None,
        temperature: float = 0.3,
        top_p: float = 0.7,
        tool_choice: str = "auto",
        enable_thinking: bool = False,
        **kwargs: Any,
    ) -> LLMResponse:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]


def test_dashscope_client_satisfies_llm_client_protocol() -> None:
    client = DashScopeClient(api_key="sk-test-protocol-check")
    assert isinstance(client, LLMClient)


@pytest.mark.asyncio
async def test_minimal_protocol_client_runs_in_engine(tmp_path: Path) -> None:
    fake_client = _MinimalProtocolClient(
        [
            LLMResponse(
                content="ok from minimal protocol client",
                finish_reason="stop",
                usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                model="mock-v7",
            )
        ]
    )
    assert isinstance(fake_client, LLMClient)
    assert not hasattr(fake_client, "close")

    engine = AgentEngine(
        workdir=tmp_path,
        client=fake_client,
        config=EngineConfig(interactive=False, enable_cron_heartbeat=False),
    )
    try:
        state = await engine.run_turn("ping")
        assert state is not None
        assert state.messages[-1]["content"] == "ok from minimal protocol client"
        assert fake_client.calls >= 1  # 主推理 + MemoryHook 等子系统均通过 LLMClient Protocol 调用
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_builtin_extra_env_isolation_without_mutating_os_environ(tmp_path: Path) -> None:
    dir_a = tmp_path / "slot_a"
    dir_b = tmp_path / "slot_b"
    dir_a.mkdir()
    dir_b.mkdir()

    env_key = "TRIUMPH_TEST_SLOT_ISO"
    os.environ.pop(env_key, None)
    orig_pythonpath = os.environ.get("PYTHONPATH")

    reg_a = ToolRegistry(workdir=dir_a)
    reg_a.register_plugin(
        BuiltinTool(workdir=dir_a, extra_env={env_key: "A", "PYTHONPATH": str(dir_a)})
    )
    reg_b = ToolRegistry(workdir=dir_b)
    reg_b.register_plugin(
        BuiltinTool(workdir=dir_b, extra_env={env_key: "B", "PYTHONPATH": str(dir_b)})
    )

    out_a = await reg_a.execute("bash", {"command": f"python -c \"import os; print(os.environ['{env_key}'], os.environ['PYTHONPATH'])\""})
    out_b = await reg_b.execute("bash", {"command": f"python -c \"import os; print(os.environ['{env_key}'], os.environ['PYTHONPATH'])\""})

    assert out_a.strip() == f"A {dir_a}"
    assert out_b.strip() == f"B {dir_b}"
    assert env_key not in os.environ
    assert os.environ.get("PYTHONPATH") == orig_pythonpath


@pytest.mark.asyncio
async def test_agent_engine_forwards_extra_env_to_builtin_bash(tmp_path: Path) -> None:
    fake_client = _MinimalProtocolClient(
        [
            LLMResponse(
                content="",
                finish_reason="tool_calls",
                tool_calls=[
                    ToolCall(
                        id="call_env_1",
                        name="bash",
                        arguments_raw='{"command": "python -c \\"import os; print(os.environ.get(\'EVAL_SANDBOX_ID\'))\\""}',
                    )
                ],
                usage=Usage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
                model="mock-v7",
            ),
            LLMResponse(
                content="checked",
                finish_reason="stop",
                usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                model="mock-v7",
            ),
        ]
    )

    engine = AgentEngine(
        workdir=tmp_path,
        client=fake_client,
        config=EngineConfig(
            interactive=False,
            enable_cron_heartbeat=False,
            extra_env={"EVAL_SANDBOX_ID": "slot_7"},
        ),
    )
    try:
        state = await engine.run_turn("check env")
        assert state is not None
        tool_msgs = [m for m in state.messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert "slot_7" in tool_msgs[0]["content"]
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_builtin_bash_redacts_secret_api_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTRIO_API_KEY", "sk-secret-pytrio")
    monkeypatch.setenv("SWANLAB_API_KEY", "sk-secret-swanlab")
    monkeypatch.setenv("ALIBABACLOUD_API_KEY", "sk-secret-dashscope")

    reg = ToolRegistry(workdir=tmp_path)
    reg.register_plugin(BuiltinTool(workdir=tmp_path))
    out = await reg.execute(
        "bash",
        {
            "command": (
                "python -c \"import os; print("
                "os.environ.get('PYTRIO_API_KEY'), "
                "os.environ.get('SWANLAB_API_KEY'), "
                "os.environ.get('ALIBABACLOUD_API_KEY'))\""
            )
        },
    )
    assert out.strip() == "None None None"
