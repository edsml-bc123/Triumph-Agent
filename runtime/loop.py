"""
triumph-agent 核心执行循环引擎 (Agent Loop)
==============================================
核心设计思想：
1. 遵循 learn-claude-code 的精简内循环设计（The pattern is small）：
   状态机驱动，保持循环控制流高内聚、职责单一；
2. 批量工具调用与结果汇聚 (Batch Execution)：
   单轮次中处理模型发起的全部 tool_calls，保持协议完整闭环；
3. 透明的可观测性终端反馈 (Observability)：
   清晰高亮展示 Agent 的思考、工具调用与物理执行回执；
4. 异常隔离与安全硬熔断：
   以 state.is_terminal 作为唯一生命周期守卫，彻底消灭死循环。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Optional

# 确保项目根目录在 sys.path 中
_current_dir = Path(__file__).resolve().parent
_root_dir = _current_dir.parent
if str(_root_dir) not in sys.path:
    sys.path.insert(0, str(_root_dir))

import time
from loguru import logger

from client import LLMAPIError, LLMClient
from runtime.hooks import HookManager
from runtime.state import AgentState, current_run_id_var, current_state_var
from skills.loader import SkillLoader
from tools import ToolRegistry

_CONTEXT_OVERFLOW_PATTERNS = (
    "context_length_exceeded",
    "maximum context length",
    "prompt is too long",
    "prompt too long",
    "context length",
    "range of input length",
)


def is_context_length_error(exc: Exception) -> bool:
    """识别百炼 / OpenAI 兼容接口返回的 400 上下文长度超限错误"""
    if not isinstance(exc, LLMAPIError) or exc.status_code != 400:
        return False
    blob = f"{exc.response_text or ''} {exc}".lower()
    return any(pattern in blob for pattern in _CONTEXT_OVERFLOW_PATTERNS)
# ----------------------------------------------------------------------
# AgentLoop 核心执行引擎
# ----------------------------------------------------------------------

class AgentLoop:
    """
    自主 ReAct 执行循环引擎
    调度 client、state 与 tools，并通过 HookManager 驱动生命周期切面 (AOP)。
    """

    def __init__(
        self,
        registry: ToolRegistry,
        client: LLMClient,
        hooks: HookManager,
        system_prompt: Optional[str] = None,
        skill_loader: Optional[SkillLoader] = None,
        inline_skills: bool = False,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        enable_thinking: Optional[bool] = None,
    ):
        self.registry = registry
        self.client = client
        self.hooks = hooks
        self.skill_loader = skill_loader
        self.inline_skills = inline_skills
        self.temperature = temperature
        self.top_p = top_p
        self.enable_thinking = enable_thinking
        self.system_prompt = system_prompt or self._default_system_prompt()

    def _default_system_prompt(self) -> str:
        prompt = (
            f"你是一个拥有自主代码编写和系统操作能力的 Coding Agent，当前工作目录是: {self.registry.workdir}。\n"
            "你可以使用系统提供的全套工具来分析和解决工程问题。\n"
            "工作原则：\n"
            "1. 务实求真：用实际操作和工具验证结果，严禁口头臆造；运行验证命令后，将命令与真实输出或退出码明确写进对话，以便独立裁判核查；\n"
            "2. 操作主动性：当需要修改代码、读取文件或执行终端命令时，主动调用对应工具；\n"
            "3. 复杂任务追踪：规划多步骤任务时，使用任务工具（create_task / update_task / claim_task / complete_task / list_tasks）跟踪依赖与进度。"
            "先创建所有任务节点，获取运行时 ID 后使用 update_task 绑定前置依赖；依赖完成后先认领（claim_task）再执行，完成后标记完成以解锁下游任务；\n"
            "4. 后台长作业托管：启动本地服务器、长期构建或耗时命令时，开启 bash(..., run_in_background=True) 避免阻塞，使用 check_job/list_jobs 管理后台作业；\n"
            "5. 探索隔离：面对独立的复杂子问题或开放性探索时，使用 subagent 派生子智能体在干净上下文中完成；\n"
            "6. 多智能体团队协作：当任务适合并行拆分由多个持久队友完成时，先向用户提出团队分工方案并等待用户确认，确认后再使用 spawn_teammate 派生队友；若多个队友存在并发修改代码冲突风险，在派生前使用 create_worktree(name, task_id) 为待办任务绑定独立 Git 工作区；无需轮询收件箱，团队事件会在后台由运行时自动投递为 [Team events]；禁止用 bash 翻看 .sessions/ 下的队友轨迹文件，若队友熔断或未调用 complete_task，直接用 send_message 指示其收尾；\n"
            "7. 确定性工作流：面对固定多步流程（如多维度代码审查）时，优先使用 run_workflow 一次调用完成确定性编排与断点续跑；\n"
            "8. 任务闭环：所有步骤达成后，给出清晰扼要的总结。"
        )
        if self.skill_loader and self.skill_loader.skills:
            if self.inline_skills:
                inlined = "\n\n".join(
                    f"### Skill: {spec.name}\n{spec.body}"
                    for spec in self.skill_loader.skills.values()
                )
                prompt += f"\n\n## 已激活工程工作流规范\n{inlined}"
            else:
                catalog = self.skill_loader.catalog()
                prompt += (
                    f"\n\n可用专业技能库 (Skills):\n{catalog}\n"
                    "当任务涉及上述领域时，使用 load_skill(name=...) 读取该技能的详细执行规范和指引。"
                )
        return prompt

    async def run(self, state: AgentState) -> AgentState:
        """
        驱动 AgentState 在自主 ReAct 循环中向前流转，直至终态。
        通过统一 trigger 接口广播生命周期切面事件。
        :param state: 内存状态机实例
        :return: 达到终态（SUCCESS / FAILED）后的状态机
        """
        # 1. 确保首条消息包含系统指令 (System Prompt)
        if not any(m.get("role") == "system" for m in state.messages):
            state.messages.insert(0, {"role": "system", "content": self.system_prompt})

        # 绑定当前异步协程级任务 ID 与状态机上下文 (Ambient Context)
        run_id_token = current_run_id_var.set(state.run_id)
        state_token = current_state_var.set(state)

        try:
            # 提取用户当前最新 prompt 并触发 UserPromptSubmit 切面
            user_prompt = ""
            for m in reversed(state.messages):
                if m.get("role") == "user":
                    user_prompt = m.get("content", "")
                    break
            await self.hooks.trigger("UserPromptSubmit", prompt=user_prompt, state=state)
            if state.is_terminal:
                logger.warning(f"[CircuitBreaker] 任务提交切面触发终态: {state.last_error}")
                return state

            # 2. 核心自主循环：只要未达到终态，持续推进
            while not state.is_terminal:
                # 步数安全递增与硬熔断判定
                if not state.increment_step():
                    logger.warning(f"[CircuitBreaker] {state.last_error}")
                    break

                await self.hooks.trigger("StepStart", state=state)
                if state.is_terminal:
                    logger.warning(f"[CircuitBreaker] 轮次启动切面阻断执行: {state.last_error}")
                    break

                logger.info(f"[Loop Step {state.step_count}/{state.max_steps}] 模型推理中...")

                # 向大模型发起推理请求（注入可用工具 Schema），支持单轮 1 次 Reactive Compaction 自愈
                reactive_compacted = False
                response = None
                while True:
                    try:
                        call_kwargs = {
                            k: v
                            for k, v in (
                                ("temperature", self.temperature),
                                ("top_p", self.top_p),
                                ("enable_thinking", self.enable_thinking),
                            )
                            if v is not None
                        }
                        response = await self.client.chat_completion(
                            messages=state.messages,
                            tools=self.registry.get_tools_spec(),
                            **call_kwargs,
                        )
                        break
                    except Exception as e:
                        if not reactive_compacted and is_context_length_error(e):
                            compacted = await self.hooks.trigger("ContextOverflow", state=state)
                            if compacted:
                                reactive_compacted = True
                                logger.warning("[Reactive Compact] 已完成紧急上下文压缩，重试当前推理步...")
                                continue
                        state.mark_failed(f"通信异常：大模型 API 请求中断: {e}")
                        logger.error(f"[API Error] {state.last_error}")
                        break

                if response is None:
                    break

                # 显式识别 max_tokens 截断：严禁将残缺 tool_calls 写入对话历史
                if response.finish_reason == "length":
                    if response.has_tool_calls:
                        state.mark_failed(
                            "模型输出触发 max_tokens 截断，工具调用参数不完整，已中止本轮以保护对话协议一致性"
                        )
                        logger.error(f"[Truncation Guard] {state.last_error}")
                        break
                    logger.warning("[Truncation Guard] 纯文本输出因 max_tokens 上限被截断")
                    response.content = (
                        f"{response.content}\n\n"
                        "[提示: 本轮输出因达到 max_tokens 上限被截断，如需继续请回复“继续”。]"
                    )

                # 将大模型本轮响应结构化写入状态机（累加 Token，记录 tool_calls）
                state.add_assistant_turn(response)

                # 触发 LLM 响应切面
                await self.hooks.trigger("LLMResponse", response=response, state=state)
                if state.is_terminal:
                    logger.warning(f"[CircuitBreaker] LLM 响应后切面触发熔断: {state.last_error}")
                    break

                # 3. 终态判断分支 (Termination Decision)
                if not response.has_tool_calls:
                    stop_decision = await self.hooks.trigger("BeforeStop", state=state)
                    if stop_decision is not None:
                        if not state.is_terminal:
                            logger.info(f"[Goal Gate] 拦截停止请求 ({stop_decision})，继续推进下一轮...")
                            continue
                        logger.warning(f"[Goal Gate] 终止执行 ({stop_decision}): {state.last_error}")
                        break

                    # 模型未调用任何工具，给出了直接回答
                    # 仅在未处于失败等终态的前提下，正常达标退出并记录为 SUCCESS
                    if not state.is_terminal:
                        state.mark_success(response.content)
                    logger.success(f"[Assistant Answer]\n{response.content}")
                    break

                # 4. 批量工具派发与协议闭环执行 (Batch Tool Execution)
                for tc in response.tool_calls:
                    # 物理执行前置门禁：若前序工具调用已触发终态，终止后续派发
                    if state.is_terminal:
                        logger.warning(f"[CircuitBreaker] 批处理工具执行被阻断，终止后续派发: {state.last_error}")
                        break

                    # 安全反序列化参数（内置 json_repair 容错）
                    try:
                        args = tc.parse_arguments()
                    except Exception as parse_err:
                        # 参数完全不可解析时的防御回填
                        error_msg = f"Error: Failed to parse tool arguments: {parse_err}"
                        state.add_tool_result(tc.id, tc.name, error_msg)
                        logger.warning(f"[Tool Parse Error] {tc.name} -> {error_msg}")
                        continue

                    # 核心拦截点：PreToolUse 权限与安全审查 (非 None 即阻断)
                    blocked_reason = await self.hooks.trigger(
                        "PreToolUse", tool_name=tc.name, args=args, state=state
                    )
                    if state.is_terminal:
                        logger.warning(f"[CircuitBreaker] PreToolUse 切面触发终态熔断: {state.last_error}")
                        break

                    if blocked_reason is not None:
                        logger.warning(f"[Tool Blocked] {tc.name} -> {blocked_reason}")
                        # 被切面阻断时，直接回填拒绝原因，不派发物理执行
                        state.add_tool_result(tool_call_id=tc.id, name=tc.name, result=f"Error: {blocked_reason}")
                        continue

                    logger.info(f"[Tool Call] {tc.name} | args={args}")

                    # 本地安全沙箱派发执行并度量耗时
                    tool_start = time.time()
                    output = await self.registry.execute(tc.name, args)
                    tool_duration_ms = (time.time() - tool_start) * 1000

                    preview = output[:200].replace("\n", " ")
                    if len(output) > 200:
                        preview += "..."
                    logger.debug(f"[Tool Result] {tc.name} -> {preview}")

                    # 触发 PostToolUse 切面（耗时、落盘、脱敏）
                    await self.hooks.trigger(
                        "PostToolUse",
                        tool_name=tc.name,
                        args=args,
                        output=output,
                        duration_ms=tool_duration_ms,
                        tool_call_id=tc.id,
                        state=state,
                    )
                    if state.is_terminal:
                        logger.warning(f"[CircuitBreaker] PostToolUse 切面触发终态熔断: {state.last_error}")
                        break

                    # 将物理结果以标准 role: "tool" 绑定唯一 tool_call_id 回填
                    state.add_tool_result(tool_call_id=tc.id, name=tc.name, result=output)

        except asyncio.CancelledError:
            if not state.is_terminal:
                state.mark_failed("执行循环被外部取消 (CancelledError)")
            logger.warning(f"[Runtime Cancelled] {state.last_error}")
            raise
        except Exception as e:
            # 异常兜底：防止未捕获系统级异常逃逸导致状态机处于悬空状态
            state.mark_failed(f"执行循环崩溃中断: {e}")
            logger.error(f"[Runtime Crash] {state.last_error}")
            raise
        finally:
            try:
                # 无论正常退出、切面熔断还是致命崩溃，100% 触发 Stop 终态切面，确保黑匣子 TaskEnd 必然落盘
                await self.hooks.trigger("Stop", state=state)
            finally:
                current_run_id_var.reset(run_id_token)
                current_state_var.reset(state_token)


        return state



