# 🚀 Triumph-Agent

> **核心哲学**：$\text{Agent Product} = \text{Model} + \text{Harness}$  
> 拒绝黑盒上层框架堆叠（零 LangChain / CrewAI 依赖），基于阿里云百炼原生 HTTPX 协议与纯 Python 手写的自主 Agent Runtime / 集成操作系统。

---

## 🌟 当前版本：V6 终极集成操作系统 (Integrated Agent OS)

已完成全部 7 个演进阶段（V0–V6），通过 **200 个自动化测试**（含单元测试、安全边界测试与 OS 级端到端集成压测）。

### 核心能力全景

- **原生通信与容灾 (`client.py`)**：基于 `httpx.AsyncClient` 连接池复用 + `json_repair` 畸变 JSON 修复；内置 `429 / 503 / 529` 与网络异常带随机抖动指数退避重试，连续过载自动降级切换 `FALLBACK_MODEL`。
- **集成内核与薄 CLI (`engine.py` + `main.py`)**：
  - `AgentEngine` 单事件循环异步内核，支持 `async with AgentEngine(...)` 无头（Headless）运行与并发压测；
  - 统一 `user / cron / team / job` 4 路异步唤醒与跨线程安全桥接（`loop.call_soon_threadsafe`）；
  - `_turn_lock` 串行化轮次 + 锁内二次检查（TOCTOU 防空转）；
  - `reset_session()` 原子级联重置全部 9 个会话级组件，`shutdown()` 幂等逆序优雅回收资源。
- **零信任安全与切面总线 (`security/` + `runtime/hooks.py`)**：
  - `Auto / Ask / Deny` 三级策略引擎与工作区路径防逃逸沙箱；
  - 前后台执行模式隔离（后台唤醒强制 `interactive=False` 静默拒绝），前台授权走 `asyncio.to_thread` + 终端互斥锁不冻结事件循环；
  - `mcp.json` 声明式 `autoApprove` 零信任白名单（Pydantic v2 强类型 Schema 校验）；
  - 统一 AOP 生命周期事件总线（`UserPromptSubmit`、`StepStart`、`LLMResponse`、`PreToolUse`、`PostToolUse`、`ContextOverflow`、`BeforeStop`、`Stop`）。
- **上下文压缩、记忆与技能 (`context/` + `memory/` + `skills/`)**：
  - 5 层渐进式上下文压缩 + 捕获 `400 context_length_exceeded` 触发单轮紧急 `ContextOverflow` 响应式自愈；
  - 显式识别 `finish_reason == "length"` 截断（阻止残缺 `tool_calls` 污染历史）；
  - Working / Session / Long-term 三层记忆持久化，以及基于元数据目录的渐进式 Skill 按需加载。
- **异步编排、多智能体与 MCP 生态 (`orchestration/` + `mcp/`)**：
  - DAG 任务看板（两阶段建图 + DFS 环路检测 + 依赖解锁）、独立进程组后台 Job（退出自动唤醒）、5 字段 Cron 调度（两阶段 ACK/Rollback）；
  - Subagent 纯净上下文派生与高权限编排工具收敛；
  - 持久 Agent Team（JSONL `MessageBus` + Plan Gate 审批）与 Git Worktree 物理工作区隔离（创建归模型、删除归宿主）；
  - 标准 STDIO MCP 客户端与动态工具发现。
- **确定性工作流与目标闭环 (`workflow/` + `goal/`)**：
  - 代码化工作流与基于 SHA-256 语义 Hash 的 `WorkflowJournal` 断点续跑；
  - Worker + Evaluator 双模型分工 `BeforeStop` 裁决门禁，不见真实工具证据不放行。

---

## 🛠️ 快速开始

### 1. 安装依赖
```bash
pip install httpx loguru pydantic python-dotenv json-repair pytest pytest-asyncio
```

### 2. 配置环境变量
复制配置模板并填入你的阿里云百炼 API Key：
```bash
cp .env.example .env
```
`.env` 支持的核心配置项：
```dotenv
ALIBABACLOUD_API_KEY=sk-...
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
DEFAULT_MODEL=qwen3.8-flash      # Worker 主模型
EVALUATOR_MODEL=qwen3.6-flash    # Evaluator 裁判模型
FALLBACK_MODEL=qwen3.6-flash     # 连续 503/529 过载自动降级模型
```

### 3. 配置 MCP 零信任白名单（`mcp.json`）
未写入 `autoApprove` 的外部 MCP 工具默认均需要人类确认（`ASK`）：
```json
{
  "mcpServers": {
    "system_info": {
      "command": "python",
      "args": ["mcp/servers/system_server.py"],
      "description": "查询宿主机的操作系统平台、内核版本、CPU架构与硬件磁盘存储负载情况",
      "autoApprove": ["get_system_info", "get_hardware_usage"]
    }
  }
}
```

### 4. 启动交互式 Agent
```bash
python main.py
```

常用终端控制命令：
| 命令 | 作用 |
| :--- | :--- |
| `/status` | 输出当前 OS 运行时全景快照（Session、Token、MCP、Job、Cron、Team、Worktree、Goal） |
| `/clear` | 原子轮转重置会话，切换全新 `.sessions/{session_id}/` 作用域 |
| `/memory` | 查看当前持久化长期记忆目录 |
| `/worktrees` | 列出已注册的 Git Worktree 隔离工作区 |
| `/worktree-rm <name> [--force]` | 宿主侧安全移除已完成任务且无租约占用的 Worktree（保留分支） |
| `/goal <条件>` / `/goal` / `/goal clear` | 设定、查看或清除目标驱动闭环 |
| `q` / `exit` | 优雅退出并回收所有后台线程、队友协程、进程组与连接池 |

### 5. 运行测试套件
```bash
pytest -q
# 当前全量状态: 200 passed
```

---

## 📂 项目结构

```text
triumph-agent/
├── .env.example          # 环境变量脱敏模板
├── AGENT_HARNESS_LEARNING_ROADMAP.md # 架构师成长路线图与演进蓝图
├── client.py             # 原生 HTTPX 客户端（重试/降级/json_repair）
├── engine.py             # AgentEngine 集成操作系统内核（总装配与生命周期治理）
├── main.py               # 薄 CLI 交互外壳（斜杠命令与信号捕获）
├── mcp.json              # 声明式 MCP 服务与 autoApprove 零信任白名单配置
├── runtime/              # 底层执行原语 (loop, state, hooks, event, session, terminal)
├── tools/                # 纯净工具注册表与内置原子工具集 (registry, builtin)
├── security/             # 权限审计引擎 (Auto/Ask/Deny + 前后台隔离 + MCP 零信任)
├── context/              # 5 层渐进式压缩与 ContextOverflow 响应式自愈
├── memory/               # 三层记忆模型与持久化存储
├── skills/               # 专业技能按需渐进式加载
├── mcp/                  # STDIO MCP 客户端、Pydantic Config Schema 与示例服务
├── orchestration/        # DAG、Background Job、Cron、Subagent、Team、Worktree
├── workflow/             # 确定性工作流与 SHA-256 断点续跑 Journal
├── goal/                 # Worker + Evaluator 目标驱动拦截闭环
└── tests/                # 26 个测试文件（200 passed）
```
