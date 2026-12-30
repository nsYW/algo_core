**English** | [简体中文](#安全策略与公开审计)

# Security Policy

`algo_core` is an open-source, offline C++20 algorithm library (GPL-3.0) used by the Clausewitz Performance Accelerator plugins (`EU4-Perf-Accelerator`, `HOI4-Perf-Accelerator`, `Stellaris-Perf-Accelerator`).

- **Zero Network & Zero Telemetry**: Pure algorithmic C++20 library with no networking, filesystem persistence, or telemetry code.
- **Public Verification**: Built and tested automatically via GitHub Actions on every commit, and scanned via GitHub CodeQL and PE static import gates in downstream plugin repositories.
- **Reporting Security Issues**: Please open a [GitHub Security Advisory](https://github.com/nsYW/algo_core/security/advisories/new) or [GitHub Issue](https://github.com/nsYW/algo_core/issues).

---

# 安全策略与公开审计

`algo_core` 是面向 Clausewitz 性能加速插件系列（EU4 / HOI4 / Stellaris）的 100% 开源、纯离线 C++20 核心算法库（GPL-3.0）。

- **零联网、零遥测**：纯计算/数据结构算法库，不包含任何联网、持久化或遥测代码。
- **公开审计与自动测试**：每次提交均由 GitHub Actions 自动构建测试，并在下游三大游戏仓库中接受 CodeQL 与 PE 静态导入表门禁全量扫描。
- **报告安全问题**：欢迎通过 [GitHub Security Advisory](https://github.com/nsYW/algo_core/security/advisories/new) 或 [GitHub Issue](https://github.com/nsYW/algo_core/issues) 反馈。
