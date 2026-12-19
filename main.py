"""
triumph-agent 交互式 CLI 终端外壳 (Thin CLI Adapter)
====================================================
只负责终端交互、Banner/提示展示、斜杠命令路由与信号捕获；
全部子系统装配、会话生命周期、事件唤醒与并发控制已下沉至 runtime.engine.AgentEngine。
"""

import asyncio
import signal
import sys
from pathlib import Path
from loguru import logger

# 确保项目根目录在 sys.path 中
_current_dir = Path(__file__).resolve().parent
if str(_current_dir) not in sys.path:
    sys.path.insert(0, str(_current_dir))

# 尝试加载 readline 优化终端输入
try:
    import readline
    readline.parse_and_bind("set bind-tty-special-chars off")
    readline.parse_and_bind("set input-meta on")
    readline.parse_and_bind("set output-meta on")
    readline.parse_and_bind("set convert-meta off")
except ImportError:
    pass

from engine import AgentEngine
from runtime import SessionContext, async_read_terminal_input, disable_bracketed_paste


def print_banner(session: SessionContext) -> None:
    banner = (
        "\n" + "=" * 68 + "\n"
        "  triumph-agent v0.3 (V6.1 Integrated Agent Engine)\n"
        "  基于 AgentEngine 内核 + 四路异步唤醒 + 前后台权限隔离 + 全量 Session 级联治理\n"
        + "=" * 68 + "\n"
        f"  [当前会话 ID]: {session.session_id}\n"
        f"  [会话任务看板]: {session.tasks_dir.relative_to(session.workdir)}\n"
        f"  [会话轨迹目录]: {session.runs_dir.relative_to(session.workdir)}\n"
        + "-" * 68 + "\n"
        "提示: 输入任务指令（如：“查看当前目录下的文件并统计数量”），按回车执行。\n"
        "提示: 支持自动派生子智能体 (subagent) 隔离处理复杂子探索。\n"
        "提示: 支持多智能体团队协作 (spawn_teammate / review_plan / request_shutdown)。\n"
        "提示: 支持 Git Worktree 物理隔离工作区 (create_worktree / list_worktrees)。\n"
        "提示: 支持确定性工作流编排与断点续跑 (run_workflow，内置: review-changes)。\n"
        "提示: 支持 DAG 拓扑多任务拆解编排 (create_task / claim_task / list_tasks)。\n"
        "提示: 支持后台异步作业托管 (run_in_background + list_jobs，完成自动唤醒)。\n"
        "提示: 支持专业技能渐进式按需加载 (load_skill)。\n"
        "提示: 支持跨进程 MCP 标准协议工具扩展 (connect_mcp，内置服务: system_info)。\n"
        "提示: 输入 /clear 重置会话上下文并开启全新 Session 空间。\n"
        "提示: 输入 /memory 查看当前持久化知识库目录。\n"
        "提示: 输入 /status 查看当前 OS 运行时全景状态快照。\n"
        "提示: 输入 /worktrees 查看当前 Git Worktree 隔离工作区列表。\n"
        "提示: 输入 /worktree-rm <name> [--force] 由宿主安全移除已完成的 Worktree。\n"
        "提示: 输入 /goal <条件> 设定目标闭环（/goal 查看状态，/goal clear 清除）。\n"
        "提示: 输入 q 或 exit 退出程序。\n"
    )
    print(banner)


async def main() -> None:
    workdir = Path.cwd()
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    try:
        async with AgentEngine(workdir=workdir, interactive=True) as engine:
            print_banner(engine.session)

            while not stop_event.is_set():
                user_input = await async_read_terminal_input(
                    prompt="\ntriumph >> ",
                    interrupt_check=lambda: stop_event.is_set() or engine.has_pending_events(),
                )

                if stop_event.is_set():
                    logger.info("接收到系统终止信号，triumph-agent 正在安全退出。")
                    break

                if user_input is None:
                    source = engine.next_pending_event_source()
                    if source == "cron":
                        print("\n\n[定时任务自动唤醒] 检测到到期定时任务，立即自主执行...")
                        await engine.run_turn(trigger_source="cron")
                        continue
                    if source == "team":
                        print("\n\n[团队事件自动唤醒] 收到队友回传事件，Lead 自动恢复调度...")
                        await engine.run_turn(trigger_source="team")
                        continue
                    if source == "job":
                        print("\n\n[后台作业自动唤醒] 检测到后台作业已完成，正在汇总结果...")
                        await engine.run_turn(trigger_source="job")
                        continue

                    logger.info("接收到中断退出信号，triumph-agent 正在安全退出。")
                    break

                stripped_cmd = user_input.strip()
                if not stripped_cmd:
                    continue

                lower_cmd = stripped_cmd.lower()
                if lower_cmd in ("q", "quit", "exit"):
                    logger.info("用户主动退出，再见！")
                    break

                if lower_cmd in ("/clear", "clear"):
                    session = await engine.reset_session()
                    print(f"\n[已重置并开启全新 Session 空间]: {session.session_id}")
                    print(f"  [新任务看板]: {session.tasks_dir.relative_to(session.workdir)}")
                    print(f"  [新轨迹目录]: {session.runs_dir.relative_to(session.workdir)}")
                    continue

                if lower_cmd in ("/memory", "memory"):
                    index_text = engine.memory_mgr.storage.read_index()
                    if index_text:
                        print(f"\n[当前长期记忆目录]:\n{index_text}")
                    else:
                        print("\n[当前长期记忆目录为空]")
                    continue

                if lower_cmd in ("/status", "status"):
                    print(f"\n{engine.get_status()}")
                    continue

                if lower_cmd in ("/worktrees", "worktrees"):
                    print(f"\n[当前 Git Worktree 隔离工作区]:\n{engine.worktree_manager.list_worktrees()}")
                    continue

                if lower_cmd == "/worktree-rm" or lower_cmd.startswith("/worktree-rm "):
                    parts = stripped_cmd.split()
                    if len(parts) < 2:
                        print("\n用法: /worktree-rm <worktree_name> [--force]")
                        continue
                    wt_name = parts[1]
                    force = "--force" in parts[2:]
                    print(f"\n{engine.remove_worktree(wt_name, discard_changes=force)}")
                    continue

                if lower_cmd == "/goal" or lower_cmd.startswith("/goal "):
                    raw_arg = stripped_cmd[5:].strip()
                    feedback, new_goal = engine.goal_controller.handle_command(
                        raw_arg, current_tokens=engine.session_total_tokens
                    )
                    print(f"\n{feedback}")
                    if new_goal is None:
                        continue
                    user_input = new_goal

                await engine.run_turn(user_input=user_input)
    finally:
        disable_bracketed_paste()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
