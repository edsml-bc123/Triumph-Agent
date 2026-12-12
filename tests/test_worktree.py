"""
triumph-agent Git Worktree 物理隔离工作区 (Worktree Isolation) 自动化测试
===========================================================================
覆盖：
1. 名称校验与路径穿越防御；
2. create 完整闭环（目录、wt/<name> 分支、task.worktree 绑定、events.jsonl、list_worktrees）；
3. create 前置守卫拦截（任务不存在、非 pending/已认领、重复绑定、分支冲突、非 Git 仓库）；
4. resolve_task_cwd Fail-Closed 校验（目录缺失或分支漂移时绝不回退主仓库）；
5. remove 宿主级安全守卫（未完成任务、活跃租约、脏工作区拦截，保留 wt/<name> 分支并清空绑定）；
6. WorktreeTool 权限边界（不向模型暴露 remove_worktree）；
7. WorktreeManager + TeamRuntime 端到端集成（队友 cwd 物理切换与损坏拒绝启动）。
"""

import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
import pytest

from client import LLMResponse, ToolCall, Usage
from orchestration.dag import DAGTaskStatus, TaskStore
from orchestration.team import TeamRuntime
from orchestration.worktree import (
    WorktreeManager,
    WorktreeTool,
    validate_worktree_name,
    worktree_branch,
)
from tools.registry import ToolRegistry


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )


def _init_git_repo(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.name", "Test User")
    _git(repo_dir, "config", "user.email", "test@example.com")
    (repo_dir / "README.md").write_text("# Demo\n", encoding="utf-8")
    _git(repo_dir, "add", "README.md")
    _git(repo_dir, "commit", "-m", "init")
    return repo_dir


def _make_text_response(text: str) -> LLMResponse:
    return LLMResponse(
        content=text,
        tool_calls=[],
        finish_reason="stop",
        usage=Usage(total_tokens=10),
    )


def _make_tool_response(tool_name: str, args: dict, call_id: str = "tc_1") -> LLMResponse:
    return LLMResponse(
        content="",
        tool_calls=[
            ToolCall(
                id=call_id,
                name=tool_name,
                arguments_raw=json.dumps(args, ensure_ascii=False),
            )
        ],
        finish_reason="tool_calls",
        usage=Usage(total_tokens=15),
    )


# ----------------------------------------------------------------------
# 1. 名称校验与路径穿越防御
# ----------------------------------------------------------------------

def test_validate_worktree_name_and_branch():
    assert validate_worktree_name("auth-refactor") is None
    assert validate_worktree_name("v1.0_ui") is None
    assert worktree_branch("auth-refactor") == "wt/auth-refactor"

    for bad in ("", ".", "..", "../evil", "a/b", "-leading-dash", "a..b", "bad space"):
        assert validate_worktree_name(bad) is not None


# ----------------------------------------------------------------------
# 2. create 完整闭环与 events.jsonl
# ----------------------------------------------------------------------

def test_worktree_create_and_list(tmp_path):
    repo = _init_git_repo(tmp_path / "repo")
    store = TaskStore(workdir=repo, tasks_dir=repo / ".tasks")
    t1 = store.create("Auth refactor")
    mgr = WorktreeManager(workdir=repo, task_store=store)

    res = mgr.create("auth-refactor", t1.id)
    assert "Worktree 'auth-refactor' created" in res

    wt_path = (repo / ".worktrees" / "auth-refactor").resolve()
    assert wt_path.is_dir()
    assert (wt_path / "README.md").is_file()
    assert store.load(t1.id).worktree == "auth-refactor"

    listed = mgr.list_worktrees()
    assert "auth-refactor" in listed
    assert "refs/heads/wt/auth-refactor" in listed
    assert t1.id in listed

    events_file = repo / ".worktrees" / "events.jsonl"
    assert events_file.is_file()
    events = [json.loads(line) for line in events_file.read_text(encoding="utf-8").splitlines()]
    assert any(e["event"] == "worktree.create.after" and e["task_id"] == t1.id for e in events)


# ----------------------------------------------------------------------
# 3. create 前置守卫拦截
# ----------------------------------------------------------------------

def test_worktree_create_guards(tmp_path):
    # 非 Git 目录拦截
    non_git = tmp_path / "plain"
    non_git.mkdir()
    plain_store = TaskStore(workdir=non_git, tasks_dir=non_git / ".tasks")
    tp = plain_store.create("Plain task")
    plain_mgr = WorktreeManager(workdir=non_git, task_store=plain_store)
    assert "Git repository" in plain_mgr.create("wt-plain", tp.id)

    # Git 仓库内各类状态拦截
    repo = _init_git_repo(tmp_path / "repo")
    store = TaskStore(workdir=repo, tasks_dir=repo / ".tasks")
    t1 = store.create("Task 1")
    t2 = store.create("Task 2")
    mgr = WorktreeManager(workdir=repo, task_store=store)

    assert "not found" in mgr.create("wt1", "task_00000000")
    assert "Worktree 'wt1' created" in mgr.create("wt1", t1.id)

    # 同一任务重复绑定
    assert "already uses worktree" in mgr.create("wt2", t1.id)
    # 同名 worktree 绑定其他任务
    assert "already bound" in mgr.create("wt1", t2.id)

    # 已认领/非 pending 任务拦截
    store.claim(t2.id, owner="alice")
    assert "pending and unowned" in mgr.create("wt2", t2.id)

    # 分支已存在拦截
    t3 = store.create("Task 3")
    _git(repo, "branch", "wt/existing-branch")
    assert "already exists" in mgr.create("existing-branch", t3.id)


# ----------------------------------------------------------------------
# 4. resolve_task_cwd Fail-Closed 校验
# ----------------------------------------------------------------------

def test_resolve_task_cwd_fail_closed(tmp_path):
    repo = _init_git_repo(tmp_path / "repo")
    store = TaskStore(workdir=repo, tasks_dir=repo / ".tasks")
    t_plain = store.create("Plain")
    t_iso = store.create("Isolated")
    mgr = WorktreeManager(workdir=repo, task_store=store)

    # 未绑定任务返回主仓库
    cwd, err = mgr.resolve_task_cwd(t_plain)
    assert err is None
    assert cwd == repo.resolve()

    # 正常绑定返回 worktree 路径
    mgr.create("iso-wt", t_iso.id)
    t_iso = store.load(t_iso.id)
    cwd, err = mgr.resolve_task_cwd(t_iso)
    assert err is None
    assert cwd == (repo / ".worktrees" / "iso-wt").resolve()

    # 分支漂移时 Fail-Closed（绝不回退主仓库）
    _git(cwd, "checkout", "--detach")
    bad_cwd, err = mgr.resolve_task_cwd(t_iso)
    assert bad_cwd is None
    assert err is not None and "expected branch" in err

    # 目录被删除时 Fail-Closed
    shutil.rmtree(cwd)
    bad_cwd2, err2 = mgr.resolve_task_cwd(t_iso)
    assert bad_cwd2 is None
    assert err2 is not None


# ----------------------------------------------------------------------
# 5. remove 宿主级安全守卫
# ----------------------------------------------------------------------

def test_worktree_remove_safety_guards(tmp_path):
    repo = _init_git_repo(tmp_path / "repo")
    store = TaskStore(workdir=repo, tasks_dir=repo / ".tasks")
    t1 = store.create("Feature A")
    mgr = WorktreeManager(workdir=repo, task_store=store)
    mgr.create("feat-a", t1.id)
    wt_path = (repo / ".worktrees" / "feat-a").resolve()

    # 未完成任务禁止移除
    assert "active task" in mgr.remove("feat-a")

    # 模拟认领并完成
    store.claim(t1.id, owner="alice")
    store.complete(t1.id, owner="alice")

    # 活跃租约占用中禁止移除
    busy = mgr.remove("feat-a", active_assignments={"alice": {"task_id": t1.id, "cwd": wt_path}})
    assert "still in use by alice" in busy

    # 脏工作区禁止移除（discard_changes=False）
    (wt_path / "dirty.txt").write_text("uncommitted\n", encoding="utf-8")
    dirty = mgr.remove("feat-a", discard_changes=False)
    assert "uncommitted change" in dirty

    # 强制移除后目录删除、wt/feat-a 分支保留、task.worktree 清空
    ok_msg = mgr.remove("feat-a", discard_changes=True)
    assert "removed" in ok_msg
    assert not wt_path.exists()
    assert store.load(t1.id).worktree is None

    branches = _git(repo, "branch", "--list", "wt/feat-a").stdout
    assert "wt/feat-a" in branches


# ----------------------------------------------------------------------
# 6. WorktreeTool 权限边界（不暴露 remove_worktree）
# ----------------------------------------------------------------------

def test_worktree_tool_does_not_expose_remove(tmp_path):
    repo = _init_git_repo(tmp_path / "repo")
    store = TaskStore(workdir=repo, tasks_dir=repo / ".tasks")
    mgr = WorktreeManager(workdir=repo, task_store=store)

    reg = ToolRegistry(workdir=repo)
    reg.register_plugin(WorktreeTool(manager=mgr))
    names = {spec["function"]["name"] for spec in reg.get_tools_spec()}

    assert names == {"create_worktree", "list_worktrees"}
    assert "remove_worktree" not in names


# ----------------------------------------------------------------------
# 7. WorktreeManager + TeamRuntime 端到端集成测试
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_team_runtime_uses_worktree_cwd_and_fails_closed(tmp_path):
    repo = _init_git_repo(tmp_path / "repo")
    store = TaskStore(workdir=repo, tasks_dir=repo / ".tasks")
    t1 = store.create("Work in isolated dir")
    t_broken = store.create("Broken worktree task")
    mgr = WorktreeManager(workdir=repo, task_store=store)

    mgr.create("wt-alice", t1.id)
    expected_cwd = (repo / ".worktrees" / "wt-alice").resolve()

    # 为 t_broken 手动写入一个不存在的 worktree 绑定，验证 Fail-Closed
    t_broken.worktree = "nonexistent-wt"
    store.save(t_broken)

    mock_client = MagicMock()
    mock_client.chat_completion = AsyncMock()

    step = 0

    async def fake_chat(messages, tools=None):
        nonlocal step
        step += 1
        if step == 1:
            return _make_tool_response("bash", {"command": "pwd"}, "tc_pwd")
        if step == 2:
            # 验证队友的 bash 确实在 worktree 隔离目录内执行
            assert Path(messages[-1]["content"].strip()).resolve() == expected_cwd
            return _make_tool_response("complete_task", {"task_id": t1.id}, "tc_done")
        return _make_text_response("Done in worktree.")

    mock_client.chat_completion.side_effect = fake_chat

    runtime = TeamRuntime(
        client=mock_client,
        task_store=store,
        workdir=repo,
        mailboxes_dir=repo / "mailboxes",
        runs_dir=repo / "runs",
        idle_scan_interval=0.05,
        cwd_resolver=mgr.resolve_task_cwd,
    )

    try:
        # 1. 损坏 worktree 的任务应直接拒绝启动，且保持 pending/unowned
        err_res = runtime.spawn_teammate(name="bob", role="dev", task_id=t_broken.id)
        assert err_res.startswith("Error:")
        assert store.load(t_broken.id).status == DAGTaskStatus.PENDING.value
        assert store.load(t_broken.id).owner is None

        # 2. 正常绑定 worktree 的任务在隔离目录执行并完成
        ok_res = runtime.spawn_teammate(name="alice", role="dev", task_id=t1.id)
        assert "Spawned teammate 'alice'" in ok_res

        for _ in range(60):
            if store.load(t1.id).status == DAGTaskStatus.COMPLETED.value:
                break
            await asyncio.sleep(0.05)

        assert store.load(t1.id).status == DAGTaskStatus.COMPLETED.value
        assert store.load(t1.id).owner == "alice"
    finally:
        await runtime.shutdown_all(timeout=2.0)
