---
name: debug-workflow
description: Structured workflow for diagnosing and fixing Python bugs or failing tests without redundant file reads or repetitive loops. Load this skill at the start of debugging or multi-file bug-fix tasks.
---

# Debug Workflow

1. **精准定位**：先用 `glob` 与 `bash`（如 `grep -rn`）定位相关符号与测试文件，读取代码时一次读全目标函数或足够上下文，避免反复分段重读同一文件。
2. **先复现再动手**：定位到对应测试后立即用 `bash` 执行 `python -m pytest <target_test> -q`，拿到精确失败断言与 traceback 再分析根因。
3. **最小化修改**：用 `edit_file` 做最小精确修复，不重写无关代码、不对同一处反复盲改。
4. **验证闭环与止损**：修改后立即运行目标测试（及同文件相关测试）确认通过；若同一错误连续 2 次未解决，停下来重新通读完整 traceback 与上下游调用链，禁止重复执行相同命令。
