"""
triumph-agent 内置可信工作流库 (Builtin Workflows)
==================================================
提供开箱即用的确定性编排工作流：
- `review-changes`: 按引用（paths / git_diff）读取真实代码与变更，执行多维度红蓝对抗审查
"""

from __future__ import annotations

import subprocess
from typing import Any, Dict, List

from workflow.runtime import ExecutionContext, WorkflowInputError, WorkflowRegistry

REVIEW_DIMENSIONS = ["Security", "Reliability", "Concurrency"]
MAX_REVIEW_CHARS = 120_000

FINDINGS_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "severity": {"type": "string", "enum": ["high", "medium", "low"]},
                    "detail": {"type": "string"},
                },
                "required": ["title", "severity", "detail"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["findings"],
    "additionalProperties": False,
}

VERDICT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "is_real": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["is_real", "reason"],
    "additionalProperties": False,
}

REVIEW_CHANGES_META: Dict[str, Any] = {
    "name": "review-changes",
    "description": (
        "按引用读取本地文件或 Git 变更，执行多维度并行审计与红蓝对抗验证，输出确认问题清单"
        "（args: {paths?: string[], git_diff?: 'working' | 'staged' | '<rev-range>'}，至少提供其一）"
    ),
    "phases": ["Review", "Verify", "Summarize"],
}


def _load_review_material(ctx: ExecutionContext, args: Dict[str, Any]) -> str:
    """按引用（paths / git_diff）从工作区安全读取待审查源码与变更"""
    paths = args.get("paths")
    git_diff = args.get("git_diff")
    if paths is None and git_diff is None:
        raise WorkflowInputError(
            "review-changes requires args.paths (list of relative paths) or args.git_diff"
        )

    sections: List[str] = []

    if paths is not None:
        if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
            raise WorkflowInputError("args.paths must be a list of file path strings")
        for rel in paths:
            file_path = ctx.safe_path(rel)
            if not file_path.is_file():
                raise WorkflowInputError(f"File not found: {rel!r}")
            try:
                content = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                raise WorkflowInputError(f"Binary or non-UTF8 file cannot be reviewed: {rel!r}") from exc
            sections.append(f"=== FILE: {rel} ===\n{content}")

    if git_diff is not None:
        if not isinstance(git_diff, str) or not git_diff.strip():
            raise WorkflowInputError("args.git_diff must be a non-empty string")
        spec = git_diff.strip()
        if spec == "working":
            cmd = ["git", "diff"]
        elif spec == "staged":
            cmd = ["git", "diff", "--cached"]
        else:
            if spec.startswith("-"):
                raise WorkflowInputError(f"Invalid git_diff range: {spec!r}")
            cmd = ["git", "diff", spec]

        try:
            res = subprocess.run(
                cmd,
                cwd=ctx.workdir,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise WorkflowInputError(f"Failed to run git diff: {exc}") from exc
        if res.returncode != 0:
            raise WorkflowInputError(f"git diff failed: {(res.stderr or res.stdout).strip()}")
        diff_text = res.stdout.strip()
        if diff_text:
            sections.append(f"=== GIT DIFF ({spec}) ===\n{diff_text}")

    material = "\n\n".join(sections).strip()
    if not material:
        raise WorkflowInputError("No reviewable content found from paths/git_diff")
    if len(material) > MAX_REVIEW_CHARS:
        material = (
            material[:MAX_REVIEW_CHARS]
            + f"\n\n[Truncated at {MAX_REVIEW_CHARS} characters]"
        )
    return material


async def review_changes_workflow(
    ctx: ExecutionContext, args: Dict[str, Any]
) -> Dict[str, Any]:
    material = _load_review_material(ctx, args)

    ctx.phase("Review")

    async def audit(_val: Any, dimension: str, _idx: int) -> Dict[str, Any]:
        out = await ctx.agent(
            prompt=(
                f"请从【{dimension}】维度严格审查以下代码或变更，列出潜在缺陷（若无缺陷返回 {{\"findings\": []}}）：\n\n"
                f"{material}"
            ),
            schema=FINDINGS_SCHEMA,
            label=f"audit:{dimension}",
            phase="Review",
        )
        return {"dimension": dimension, "findings": out["findings"]}

    async def verify(audited: Dict[str, Any], dimension: str, _idx: int) -> Dict[str, Any]:
        findings: List[Dict[str, Any]] = audited["findings"]
        if not findings:
            return {"dimension": dimension, "confirmed": []}

        ctx.phase("Verify")
        verdicts = await ctx.parallel(
            [
                (
                    lambda f=f: ctx.agent(
                        prompt=(
                            "请作为对抗性审查裁判，核查以下代码或变更与疑似缺陷是否真实存在、"
                            "而非过度推断或误报：\n\n"
                            f"[代码与变更内容]\n{material}\n\n"
                            f"[疑似缺陷]\n{f}"
                        ),
                        schema=VERDICT_SCHEMA,
                        label=f"verify:{dimension}:{f['title']}",
                        phase="Verify",
                    )
                )
                for f in findings
            ]
        )
        confirmed = [
            {**f, "dimension": dimension, "verify_reason": v["reason"]}
            for f, v in zip(findings, verdicts)
            if v and v.get("is_real")
        ]
        return {"dimension": dimension, "confirmed": confirmed}

    results = await ctx.pipeline(REVIEW_DIMENSIONS, audit, verify)

    ctx.phase("Summarize")
    confirmed_all = [
        item for dim_res in results if dim_res for item in dim_res.get("confirmed", [])
    ]
    ctx.log(f"审查完成，共确认 {len(confirmed_all)} 个真实问题")
    return {"dimensions": REVIEW_DIMENSIONS, "confirmed": confirmed_all}


def create_default_workflow_registry() -> WorkflowRegistry:
    """构建并预注册全部内置可信工作流"""
    registry = WorkflowRegistry()
    registry.register(REVIEW_CHANGES_META, review_changes_workflow)
    return registry
