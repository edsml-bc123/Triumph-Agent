"""
triumph-agent 多智能体与编排系统 (Orchestration Engine)
======================================================
包含：
1. SubAgentTool: 纯净上下文子智能体复合工具插件
2. 后续阶段逐步扩展: background (长任务), dag (任务图编排), team & worktree (战队协同)
"""

from .job import (
    BackgroundJob,
    JobHook,
    JobManager,
    JobStatus,
    JobTool,
)
from .dag import (
    DAGTask,
    DAGTaskStatus,
    DAGTaskTool,
    TaskStore,
)
from .subagent import (
    SubAgentTool,
)
from .cron import (
    CronHook,
    CronJob,
    CronScheduler,
    CronTool,
    cron_matches,
    validate_cron,
)
from .team import (
    MessageBus,
    PlanGateHook,
    ProtocolState,
    ProtocolTracker,
    TeamHook,
    TeamRuntime,
    TeamTool,
    TeammateInfo,
)
from .worktree import (
    WorktreeEventLog,
    WorktreeManager,
    WorktreeTool,
    validate_worktree_name,
    worktree_branch,
)

__all__ = [
    "SubAgentTool",
    "BackgroundJob",
    "JobHook",
    "JobManager",
    "JobTool",
    "JobStatus",
    "DAGTask",
    "DAGTaskStatus",
    "TaskStore",
    "DAGTaskTool",
    "CronJob",
    "CronScheduler",
    "CronHook",
    "CronTool",
    "validate_cron",
    "cron_matches",
    "MessageBus",
    "ProtocolState",
    "ProtocolTracker",
    "PlanGateHook",
    "TeammateInfo",
    "TeamRuntime",
    "TeamTool",
    "TeamHook",
    "WorktreeEventLog",
    "WorktreeManager",
    "WorktreeTool",
    "validate_worktree_name",
    "worktree_branch",
]