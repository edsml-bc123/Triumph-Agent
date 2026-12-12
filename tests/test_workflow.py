"""
triumph-agent 确定性代码化工作流 (Workflow Runtime) 自动化测试
=================================================================
覆盖：
1. SimpleJsonSchema 递归校验（含 bool-vs-int 边界）与 parse_structured_json 容错；
2. stable_call_key 确定性（不依赖 dict 键顺序）与 WorkflowJournal 落盘/续跑/防穿越；
3. ExecutionContext.agent 校验失败自动重试 1 次成功、连续 2 次失败抛出 WorkflowSchemaError；
4. parallel 分支异常时保留已成功分支 journal，resume_from_run_id 零 Token 命中缓存；
5. pipeline 多 item 异步流水线执行顺序与聚合；
6. 内置 review-changes 红蓝对抗审查工作流端到端测试；
7. WorkflowTool 注册 Schema 校验（枚举约束与未知工作流错误回填）。
"""

import asyncio
import json
import subprocess
from pathlib import Path
import pytest

from tools.registry import ToolRegistry
from workflow import (
    MISS,
    SimpleJsonSchema,
    WorkflowInputError,
    WorkflowJournal,
    WorkflowRegistry,
    WorkflowRuntime,
    WorkflowSchemaError,
    WorkflowTool,
    create_default_workflow_registry,
    parse_structured_json,
    stable_call_key,
)


# ----------------------------------------------------------------------
# 1. Schema 校验与容错 JSON 解析测试
# ----------------------------------------------------------------------

def test_simple_json_schema_and_parse_structured_json():
    schema = SimpleJsonSchema(
        {
            "type": "object",
            "properties": {
                "count": {"type": "integer"},
                "score": {"type": "number"},
                "status": {"type": "string", "enum": ["ok", "warn"]},
                "items": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            },
            "required": ["count", "status"],
            "additionalProperties": False,
        }
    )

    ok, err = schema.validate({"count": 2, "score": 0.95, "status": "ok", "items": ["a"]})
    assert ok and err is None

    # bool 不能当成 integer / number
    ok_bool, err_bool = schema.validate({"count": True, "status": "ok"})
    assert not ok_bool and "expected integer" in err_bool

    ok_extra, err_extra = schema.validate({"count": 1, "status": "ok", "extra": 1})
    assert not ok_extra and "unexpected property" in err_extra

    # parse_structured_json 容错（含 Markdown 包裹与字段内嵌 ```...``` 不误伤）
    parsed = parse_structured_json("结果如下：\n```json\n{'count': 1, 'status': 'ok'}\n```")
    assert parsed == {"count": 1, "status": "ok"}

    embedded_fence = '{"findings": [{"title": "ReDoS", "detail": "regex ```(?:json)?\\\\s*([\\\\s\\\\S]*?)``` bad"}]}'
    parsed_embedded = parse_structured_json(embedded_fence)
    assert isinstance(parsed_embedded, dict)
    assert parsed_embedded["findings"][0]["title"] == "ReDoS"

    with pytest.raises(WorkflowSchemaError):
        parse_structured_json("")


# ----------------------------------------------------------------------
# 2. stable_call_key 与 WorkflowJournal 测试
# ----------------------------------------------------------------------

def test_stable_call_key_and_journal_persistence(tmp_path):
    s1 = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}}}
    s2 = {"properties": {"b": {"type": "integer"}, "a": {"type": "string"}}, "type": "object"}
    assert stable_call_key("agent", "lbl", "hello", s1) == stable_call_key("agent", "lbl", "hello", s2)
    assert stable_call_key("agent", "lbl", "hello", s1) != stable_call_key("agent", "lbl", "world", s1)

    wf_dir = tmp_path / "workflows"
    j1 = WorkflowJournal(workflows_dir=wf_dir, run_id="wf_demo_001", resume=False)
    assert j1.cached("k1") is MISS
    j1.record("k1", {"answer": 42})

    j2 = WorkflowJournal(workflows_dir=wf_dir, run_id="wf_demo_001", resume=True)
    assert j2.cached("k1") == {"answer": 42}

    with pytest.raises(ValueError):
        WorkflowJournal(workflows_dir=wf_dir, run_id="../evil")


# ----------------------------------------------------------------------
# 3. agent() Schema 校验失败自动重试 1 次与二次失败抛错
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_agent_schema_retry_and_failure(tmp_path):
    class RetryRunner:
        def __init__(self, fail_forever: bool = False):
            self.calls = 0
            self.fail_forever = fail_forever

        async def run(self, prompt, schema=None, label=""):
            self.calls += 1
            if self.fail_forever or self.calls == 1:
                return {"wrong": 123}, 10
            return {"ok": True}, 12

    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    async def wf(ctx, args):
        return await ctx.agent("check", schema=schema, label="chk")

    reg = WorkflowRegistry()
    reg.register({"name": "retry-wf", "description": "test retry"}, wf)

    # 重试一次成功
    r1 = RetryRunner(fail_forever=False)
    rt1 = WorkflowRuntime(registry=reg, runner=r1, workflows_dir=tmp_path / "wf1")
    out = await rt1.execute("retry-wf")
    assert out["result"] == {"ok": True}
    assert out["total_tokens"] == 22
    assert r1.calls == 2

    # 连续两次失败抛出 WorkflowSchemaError
    r2 = RetryRunner(fail_forever=True)
    rt2 = WorkflowRuntime(registry=reg, runner=r2, workflows_dir=tmp_path / "wf2")
    with pytest.raises(WorkflowSchemaError):
        await rt2.execute("retry-wf")
    assert r2.calls == 2


# ----------------------------------------------------------------------
# 4. parallel 容灾落盘与 resume_from_run_id 零 Token 续跑
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_parallel_partial_failure_and_zero_token_resume(tmp_path):
    class FlakyParallelRunner:
        def __init__(self):
            self.fail_b = True
            self.calls = []

        async def run(self, prompt, schema=None, label=""):
            self.calls.append(label)
            if label == "branch_a":
                await asyncio.sleep(0.01)
                return {"branch": "a"}, 50
            if label == "branch_b" and self.fail_b:
                await asyncio.sleep(0.03)
                raise RuntimeError("transient error on B")
            return {"branch": "b"}, 60

    async def wf(ctx, args):
        ctx.phase("ParallelPhase")
        res = await ctx.parallel(
            [
                lambda: ctx.agent("do A", label="branch_a"),
                lambda: ctx.agent("do B", label="branch_b"),
            ]
        )
        return {"items": res}

    reg = WorkflowRegistry()
    reg.register({"name": "par-wf", "description": "parallel resume"}, wf)
    runner = FlakyParallelRunner()
    rt = WorkflowRuntime(registry=reg, runner=runner, workflows_dir=tmp_path / "workflows")

    # 首次执行：branch_b 失败，但 branch_a 已落盘 journal
    with pytest.raises(RuntimeError, match="transient error on B"):
        await rt.execute("par-wf")

    snap_files = list((tmp_path / "workflows").glob("wf_par-wf_*.json"))
    assert len(snap_files) == 1
    run_id = snap_files[0].stem
    snap = json.loads(snap_files[0].read_text(encoding="utf-8"))
    assert snap["status"] == "failed"

    # 修复 branch_b 后断点续跑：branch_a 应零 Token 命中缓存，只执行 branch_b
    runner.fail_b = False
    runner.calls.clear()
    resumed = await rt.execute("par-wf", resume_from_run_id=run_id)
    assert resumed["status"] == "completed"
    assert resumed["cached_count"] == 1
    assert resumed["agent_count"] == 1
    assert resumed["total_tokens"] == 60
    assert runner.calls == ["branch_b"]
    assert resumed["result"] == {"items": [{"branch": "a"}, {"branch": "b"}]}


# ----------------------------------------------------------------------
# 5. pipeline 异步流水线与内置 review-changes 红蓝对抗测试
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_builtin_review_changes_pipeline_filters_false_positives(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=repo, check=True, capture_output=True)
    (repo / "app.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    # 制造工作区真实改动
    (repo / "app.py").write_text(
        'def login(u):\n    return f"SELECT * FROM users WHERE id={u}"\n',
        encoding="utf-8",
    )

    seen_prompts = []

    class ReviewMockRunner:
        async def run(self, prompt, schema=None, label=""):
            seen_prompts.append(prompt)
            if label == "audit:Security":
                return {
                    "findings": [
                        {"title": "SQL Injection", "severity": "high", "detail": "raw f-string"},
                        {"title": "False Alarm", "severity": "low", "detail": "harmless"},
                    ]
                }, 20
            if label.startswith("audit:"):
                return {"findings": []}, 10
            if label == "verify:Security:SQL Injection":
                return {"is_real": True, "reason": "Confirmed unescaped input"}, 15
            if label == "verify:Security:False Alarm":
                return {"is_real": False, "reason": "Not reachable"}, 15
            raise AssertionError(f"Unexpected label: {label}")

    reg = create_default_workflow_registry()
    rt = WorkflowRuntime(
        registry=reg,
        runner=ReviewMockRunner(),
        workflows_dir=tmp_path / "workflows",
        workdir=repo,
    )

    # 1) paths + git_diff 引用读取真实代码
    out = await rt.execute("review-changes", args={"paths": ["app.py"], "git_diff": "working"})
    assert out["status"] == "completed"
    assert any("=== FILE: app.py ===" in p and "SELECT * FROM users" in p for p in seen_prompts)
    assert any("=== GIT DIFF (working) ===" in p for p in seen_prompts)
    confirmed = out["result"]["confirmed"]
    assert len(confirmed) == 1
    assert confirmed[0]["title"] == "SQL Injection"
    assert confirmed[0]["dimension"] == "Security"
    assert Path(out["output_file"]).is_file()

    # 2) 路径穿越拦截
    with pytest.raises(WorkflowInputError, match="escapes workspace"):
        await rt.execute("review-changes", args={"paths": ["../secret.txt"]})


# ----------------------------------------------------------------------
# 6. WorkflowTool 注册 Schema 与防御性错误回填测试
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_workflow_tool_registration_and_error_handling(tmp_path):
    reg_wf = create_default_workflow_registry()
    rt = WorkflowRuntime(
        registry=reg_wf,
        runner=object(),
        workflows_dir=tmp_path / "workflows",
    )
    tool_reg = ToolRegistry(workdir=tmp_path)
    tool_reg.register_plugin(WorkflowTool(runtime=rt))

    specs = {s["function"]["name"]: s for s in tool_reg.get_tools_spec()}
    assert "run_workflow" in specs
    assert specs["run_workflow"]["function"]["parameters"]["properties"]["name"]["enum"] == [
        "review-changes"
    ]

    err_out = await tool_reg.execute("run_workflow", {"name": "unknown-wf"})
    assert err_out.startswith("Error:")

    err_args = await tool_reg.execute("run_workflow", {"name": "review-changes", "args": {}})
    assert err_args.startswith("Error:")
