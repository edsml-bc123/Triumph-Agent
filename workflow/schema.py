"""
triumph-agent 工作流结构化输出校验与容错解析 (Workflow Schema)
==============================================================
对标 learn-claude-code s16_workflow_runtime：
1. 轻量级递归 JSON Schema 校验器 (SimpleJsonSchema)：
   - 零外部重型依赖，支持 object / array / string / integer / number / boolean / null；
   - 严格区分 bool 与 int/float（Python 中 isinstance(True, int) 为 True，必须显式排除）；
   - 支持 enum / required / properties / additionalProperties / items / minItems。
2. 容错 JSON 提取器 (parse_structured_json)：
   - 剥离 Markdown 代码块与前后缀，使用 json_repair 容错修复大模型畸变 JSON。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import json_repair


class WorkflowSchemaError(Exception):
    """结构化输出解析或 Schema 校验失败"""


class SimpleJsonSchema:
    """轻量递归 JSON Schema 校验器"""

    def __init__(self, schema: Dict[str, Any]):
        self.schema = schema

    def validate(
        self,
        value: Any,
        schema: Optional[Dict[str, Any]] = None,
        path: str = "$",
    ) -> Tuple[bool, Optional[str]]:
        spec = self.schema if schema is None else schema
        if not isinstance(spec, dict):
            return False, f"{path}: schema specification must be a dict"

        if "enum" in spec and value not in spec["enum"]:
            return False, f"{path}: expected one of {spec['enum']!r}, got {value!r}"

        expected_type = spec.get("type")
        if expected_type is not None:
            ok, err = self._check_type(value, expected_type, path)
            if not ok:
                return False, err

        if isinstance(value, dict):
            for req in spec.get("required", []):
                if req not in value:
                    return False, f"{path}: missing required field '{req}'"

            props = spec.get("properties") or {}
            additional = spec.get("additionalProperties", True)
            for k, v in value.items():
                if k in props:
                    ok, err = self.validate(v, props[k], path=f"{path}.{k}")
                    if not ok:
                        return False, err
                elif additional is False:
                    return False, f"{path}: unexpected property '{k}'"
                elif isinstance(additional, dict):
                    ok, err = self.validate(v, additional, path=f"{path}.{k}")
                    if not ok:
                        return False, err

        elif isinstance(value, list):
            min_items = spec.get("minItems")
            if isinstance(min_items, int) and len(value) < min_items:
                return False, f"{path}: expected at least {min_items} items, got {len(value)}"
            item_schema = spec.get("items")
            if isinstance(item_schema, dict):
                for idx, item in enumerate(value):
                    ok, err = self.validate(item, item_schema, path=f"{path}[{idx}]")
                    if not ok:
                        return False, err

        return True, None

    @staticmethod
    def _check_type(value: Any, expected: str, path: str) -> Tuple[bool, Optional[str]]:
        if expected == "object":
            ok = isinstance(value, dict)
        elif expected == "array":
            ok = isinstance(value, list)
        elif expected == "string":
            ok = isinstance(value, str)
        elif expected == "boolean":
            ok = isinstance(value, bool)
        elif expected == "integer":
            ok = isinstance(value, int) and not isinstance(value, bool)
        elif expected == "number":
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif expected == "null":
            ok = value is None
        else:
            return False, f"{path}: unsupported schema type '{expected}'"

        if not ok:
            return False, f"{path}: expected {expected}, got {type(value).__name__}"
        return True, None


def parse_structured_json(text: str) -> Any:
    """从模型文本响应中容错解析 JSON 对象或数组（直接由 json_repair 处理包裹与畸变）"""
    raw = (text or "").strip()
    if not raw:
        raise WorkflowSchemaError("Model returned empty response when JSON was expected")

    try:
        parsed = json_repair.loads(raw)
    except Exception as exc:
        raise WorkflowSchemaError(f"Failed to parse structured JSON: {exc}") from exc

    if not isinstance(parsed, (dict, list)):
        raise WorkflowSchemaError(
            f"Expected JSON object or array, got {type(parsed).__name__}"
        )
    return parsed
