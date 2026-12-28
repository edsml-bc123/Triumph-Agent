"""统一评测与 RL 训练任务 Schema（支持 BigCodeBench-Instruct 与 SWE-smith 双栖数据集）。"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator


TaskSource = Literal["bigcodebench", "swesmith"]
TaskSplit = Literal["train", "val"]


class EvalTask(BaseModel):
    """单条可验证任务的标准契约，供 eval/ 与 rl/ 模块共用。"""

    task_id: str = Field(..., description="全局唯一任务 ID（如 BigCodeBench/12 或 swesmith::marshmallow__...）")
    source: TaskSource = Field(..., description="任务来源子集")
    split: TaskSplit = Field(..., description="严格切分：train 或 val")
    difficulty: str = Field(default="full", description="难度分层标签（如 full / hard / repo_bugfix）")
    prompt: str = Field(..., description="呈现给 Agent 的自然语言任务描述")
    max_steps: int = Field(..., ge=1, description="分题型步数上限（BigCodeBench=10，SWE-smith=20）")
    tags: list[str] = Field(default_factory=list, description="依赖库或仓库标签")
    metadata: dict[str, Any] = Field(default_factory=dict, description="附加元信息（如准入耗时、原始字段等）")

    # ---- BigCodeBench 专属字段 ----
    entry_point: Optional[str] = Field(default=None, description="目标函数名（如 task_func）")
    code_prompt: Optional[str] = Field(default=None, description="函数签名与 import 骨架")
    smoke_test: Optional[str] = Field(default=None, description="拆入 Agent 工作区的公开冒烟单测")
    hidden_test: Optional[str] = Field(default=None, description="仅在外部 L1 Verifier 运行的隐藏测试套件")
    libs: list[str] = Field(default_factory=list, description="官方声明的依赖库列表")

    # ---- SWE-smith 专属字段 ----
    repo: Optional[str] = Field(default=None, description="GitHub 仓库名（如 marshmallow-code/marshmallow）")
    repo_slug: Optional[str] = Field(default=None, description="本地缓存目录名（如 marshmallow）")
    base_commit: Optional[str] = Field(default=None, description="仓库锚定提交（可选，以实际数据集为准）")
    bug_patch: Optional[str] = Field(default=None, description="SWE-smith 注入 Bug 的反向补丁（标准修复为 reverse）")
    fail_to_pass: list[str] = Field(default_factory=list, description="注入 Bug 后必挂、修复后必过的 pytest 节点")
    pass_to_pass: list[str] = Field(default_factory=list, description="回归保护测试节点")
    python_import_pkg: Optional[str] = Field(default=None, description="用于断言 __file__ 隔离的包导入名")
    src_subpath: str = Field(default="", description="源码子目录（如 src 或空字符串）")

    @model_validator(mode="after")
    def _validate_source_fields(self) -> "EvalTask":
        if self.source == "bigcodebench":
            missing = [
                name
                for name in ("entry_point", "code_prompt", "smoke_test", "hidden_test")
                if not getattr(self, name)
            ]
            if missing:
                raise ValueError(f"bigcodebench task {self.task_id} missing required fields: {missing}")
        elif self.source == "swesmith":
            missing = [
                name
                for name in ("repo", "repo_slug", "bug_patch", "python_import_pkg")
                if not getattr(self, name)
            ]
            if missing or not self.fail_to_pass:
                raise ValueError(
                    f"swesmith task {self.task_id} missing required fields: {missing}"
                    + (" or fail_to_pass" if not self.fail_to_pass else "")
                )
        return self
