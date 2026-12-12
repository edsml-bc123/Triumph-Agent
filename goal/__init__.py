"""
triumph-agent 目标驱动闭环与裁判系统 (Goal Loop Module)
======================================================
"""

from .evaluator import (
    CLEAR_ALIASES,
    GoalController,
    GoalError,
    GoalEvaluation,
    GoalHook,
    GoalState,
    PromptGoalEvaluator,
    StopDecision,
    format_transcript,
    parse_evaluation_json,
)

__all__ = [
    "CLEAR_ALIASES",
    "GoalError",
    "GoalState",
    "GoalEvaluation",
    "StopDecision",
    "PromptGoalEvaluator",
    "GoalController",
    "GoalHook",
    "format_transcript",
    "parse_evaluation_json",
]
