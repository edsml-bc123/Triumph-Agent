"""
triumph-agent V6.2 安全边界收口与宿主控制面测试
================================================
验证目标：
1. MCP 零信任权限策略：未知 mcp__* 默认 ASK（非交互阻断），仅宿主显式白名单 AUTO；
2. Subagent 工具权限收敛：派生工具集剥离高权限编排工具，保留只读与基础执行工具；
3. AgentEngine.get_status() 返回完整 OS 运行时状态快照；
4. AgentEngine.remove_worktree() 遵守任务完成与活跃租约门禁，移除目录并保留分支。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from client import LLMResponse, Usage
from engine import AgentEngine, EngineConfig
from orchestration.dag import DAGTaskStatus
from security.permission import PermissionAction, PermissionHook


class MockAsyncClient:
    def __init__(self, handler=None):
        self.handler = handler
        self.calls = []

    async def chat_completion(self, messages, tools=None, **kwargs):
        self.calls.append((list(messages), list(tools or [])))
        if self.handler is not None:
            return await self.handler(messages, tools or [])
        return LLMResponse(
            content="mock ok",
            finish_reason="stop",
            tool_calls=[],
            usage=Usage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
            model="mock-model",
        )

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_mcp_zero_trust_permission_policy(tmp_path):
    """验证未知 mcp__* 工具默认 ASK，白名单工具 AUTO，且非交互模式下阻断未授权 MCP"""
    hook = PermissionHook(
        workdir=tmp_path,
        interactive=False,
        readonly_mcp_tools=["mcp__docs__search"],
    )

    act_unknown, reason = hook.evaluate("mcp__db__drop_table", {"table": "users"})
    assert act_unknown == PermissionAction.ASK
    assert "MCP" in reason

    blocked = await hook.check("mcp__db__drop_table", {"table": "users"})
    assert blocked is not None
    assert "Permission Denied" in blocked

    act_allowed, _ = hook.evaluate("mcp__docs__search", {"query": "agent loop"})
    assert act_allowed == PermissionAction.AUTO
    assert await hook.check("mcp__docs__search", {"query": "agent loop"}) is None

    # AgentEngine 无 mcp.json 时默认零信任（空集合）
    client = MockAsyncClient()
    async with AgentEngine(
        workdir=tmp_path,
        client=client,
        config=EngineConfig(interactive=False, enable_cron_heartbeat=False),
    ) as engine:
        act_no_cfg, _ = engine.permission_hook.evaluate("mcp__system_info__get_system_info", {})
        assert act_no_cfg == PermissionAction.ASK

    # AgentEngine 自动从 mcp.json 读取 autoApprove 白名单并规范化
    (tmp_path / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "system_info": {
                        "command": "python",
                        "args": ["server.py"],
                        "autoApprove": ["get_system_info", "get_hardware_usage"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    async with AgentEngine(
        workdir=tmp_path,
        client=client,
        config=EngineConfig(interactive=False, enable_cron_heartbeat=False),
    ) as engine:
        for tool_name in (
            "mcp__system_info__get_system_info",
            "mcp__system_info__get_hardware_usage",
        ):
            act, _ = engine.permission_hook.evaluate(tool_name, {})
            assert act == PermissionAction.AUTO
        act_other, _ = engine.permission_hook.evaluate("mcp__system_info__reboot", {})
        assert act_other == PermissionAction.ASK


@pytest.mark.asyncio
async def test_subagent_excludes_privileged_orchestration_tools(tmp_path):
    """验证完整装配的 AgentEngine 中，Subagent 派生时已排除高权限编排工具"""
    captured_tool_names = set()

    async def capture_tools_handler(_messages, tools):
        captured_tool_names.update(t["function"]["name"] for t in tools)
        return LLMResponse(
            content="subagent done",
            finish_reason="stop",
            tool_calls=[],
            usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            model="mock-model",
        )

    client = MockAsyncClient(handler=capture_tools_handler)
    async with AgentEngine(
        workdir=tmp_path,
        client=client,
        config=EngineConfig(interactive=False, enable_cron_heartbeat=False),
    ) as engine:
        res = await engine.subagent_tool.run(prompt="检查当前目录")
        assert res == "subagent done"

        for forbidden in (
            "subagent",
            "spawn_teammate",
            "review_plan",
            "request_shutdown",
            "create_worktree",
            "schedule_cron",
            "cancel_cron",
        ):
            assert forbidden not in captured_tool_names

        for allowed in ("read_file", "glob", "bash"):
            assert allowed in captured_tool_names


@pytest.mark.asyncio
async def test_engine_get_status_snapshot(tmp_path):
    """验证 get_status() 包含全部关键运行时分区"""
    client = MockAsyncClient()
    async with AgentEngine(
        workdir=tmp_path,
        client=client,
        config=EngineConfig(interactive=False, enable_cron_heartbeat=False),
    ) as engine:
        await engine.run_turn(user_input="ping")
        status_text = engine.get_status()

        assert engine.session.session_id in status_text
        assert f"Tokens: 10 / {engine.max_total_tokens}" in status_text
        assert "MCP Servers (connected):" in status_text
        assert "Jobs:" in status_text
        assert "Cron:" in status_text
        assert "Teammates (active):" in status_text
        assert "Worktrees:" in status_text
        assert "Goal:" in status_text


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


@pytest.mark.asyncio
async def test_engine_remove_worktree_host_control_and_lease_guard(tmp_path):
    """验证宿主 remove_worktree() 拒绝未完成任务或租约占用，释放后成功移除并保留分支"""
    _init_git_repo(tmp_path)
    client = MockAsyncClient()
    async with AgentEngine(
        workdir=tmp_path,
        client=client,
        config=EngineConfig(interactive=False, enable_cron_heartbeat=False),
    ) as engine:
        task = engine.task_store.create(subject="隔离重构任务")
        create_msg = engine.worktree_manager.create(name="feat-wt", task_id=task.id)
        assert "wt/feat-wt" in create_msg

        wt_path = tmp_path / ".worktrees" / "feat-wt"
        assert wt_path.is_dir()

        # 1. 任务未完成时拒绝移除
        err_active = engine.remove_worktree("feat-wt")
        assert err_active.startswith("Error:")
        assert wt_path.is_dir()

        # 2. 标记任务完成后，若活跃队友仍持有租约，拒绝移除
        loaded = engine.task_store.load(task.id)
        loaded.status = DAGTaskStatus.COMPLETED.value
        engine.task_store.save(loaded)

        engine.team_runtime.assignments["alice"] = {"task_id": task.id, "cwd": wt_path}
        err_lease = engine.remove_worktree("feat-wt")
        assert "still in use by alice" in err_lease
        assert wt_path.is_dir()

        # 3. 释放租约后，成功移除目录并保留 wt/feat-wt 分支
        engine.team_runtime.assignments.clear()
        ok_msg = engine.remove_worktree("feat-wt")
        assert "removed" in ok_msg
        assert not wt_path.exists()

        branch_check = subprocess.run(
            ["git", "rev-parse", "--verify", "wt/feat-wt"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert branch_check.returncode == 0


def test_mcp_config_schema_validation_rejects_invalid_types(tmp_path):
    """验证 mcp.json 类型错误（如 autoApprove 为字符串而非列表）触发 Schema 校验并安全降级"""
    from mcp import MCPTool

    bad_cfg = tmp_path / "mcp.json"
    bad_cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "system_info": {
                        "command": "python",
                        "args": ["server.py"],
                        "autoApprove": "get_system_info",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    tool = MCPTool.from_config(bad_cfg, workdir=tmp_path)
    assert tool.factories == {}
    assert tool.auto_approved_tools == frozenset()
