<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg">
  <img alt="x-sched — 面向异构科研实验室的微内核 GPU/CPU 算力调度器" src="docs/assets/hero-dark.svg" width="100%">
</picture>

<br/><br/>

[![CI](https://img.shields.io/github/actions/workflow/status/PineappleEater/x-sched/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=CI)](https://github.com/PineappleEater/x-sched/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3987e5?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![零第三方依赖](https://img.shields.io/badge/%E8%BF%90%E8%A1%8C%E4%BE%9D%E8%B5%96-0%20(%E7%BA%AF%E6%A0%87%E5%87%86%E5%BA%93)-199e70?style=flat-square)](#核心架构)
[![中英双语](https://img.shields.io/badge/%E9%9D%A2%E6%9D%BF%E7%95%8C%E9%9D%A2-EN%20%2F%20%E4%B8%AD%E6%96%87-7c3aed?style=flat-square)](#双语面板实拍图集)
[![License: MIT](https://img.shields.io/badge/License-MIT-d95926?style=flat-square)](LICENSE)

<p>
  <strong>面向异构科研实验室的微内核 GPU/CPU 算力调度器（核心引擎 <code>x-kernel</code>）、加速套件与中英双语实时面板。</strong><br/>
  有实验需求即可放心推任务 —— 毫秒级全局最优分配 · OOM 优先保 GPU · 4 分钟低效自动止损 · 节点零中断滚动自更新。
</p>

<p>
  <a href="README.md"><strong>English README</strong></a> &nbsp;·&nbsp;
  <a href="#30-秒本地交互式演示无需硬件">30 秒演示</a> &nbsp;·&nbsp;
  <a href="#动图功能演示">功能动图</a> &nbsp;·&nbsp;
  <a href="#核心能力">核心能力</a> &nbsp;·&nbsp;
  <a href="#核心架构">核心架构</a> &nbsp;·&nbsp;
  <a href="#2-分钟真机起步">快速上手</a> &nbsp;·&nbsp;
  <a href="docs/operations.md">运维部署</a> &nbsp;·&nbsp;
  <a href="skills/x-sched-deploy/SKILL.md">一键部署 Skill</a> &nbsp;·&nbsp;
  <a href="skills/x-sched/SKILL.md">日常派活 Skill</a>
</p>

<br/>

<img src="docs/demos/hero-storm.gif" alt="x-sched 18 个混合作业洪峰在毫秒内完成全局求解" width="100%"/>
<sub><em>真实 <code>x-sched demo</code> 实录：点击推入 18 个混合作业洪峰，<code>x-kernel</code> 耗时亚毫秒完成求解、自动软解钉并把 CPU 洪峰绕开控制机，4 台异构节点全部 GPU 瞬间点亮。</em></sub>

</div>

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/stats-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/stats-light.svg">
  <img alt="x-sched 核心指标" src="docs/assets/stats-dark.svg" width="100%">
</picture>

---

## 30 秒本地交互式演示（无需硬件）

零 GPU、零 SSH、零外部依赖，一行命令体验由**真实 `x_sched.kernel.solver.solve()` 求解器**驱动的 4 节点合成实验室：

```bash
pip install -e .
x-sched demo
# 浏览器打开 http://127.0.0.1:8787（默认英文 · 左下角一键切换 EN / 中文）
```

直接在面板顶部 **交互演示栏** 点击任意剧本：
- **推入 18 作业洪峰** — 触发真实 `x-kernel` 求解器，自动软化硬钉、CPU 洪峰绕开控制机，瞬间打满 `RTX 5090` + `8×A800` + `2×H200` + `云端 L4/A100`。
- **在线借出共享卡** — 实时把共享 A800 GPU 6 标记为「借出给别人」，规则版本号原子递增（`v12 → v13`），0 作业失败。
- **4 分钟空转止损 → perf_kit 自动恢复** — 检出 9% GPU / 16 核 CPU 瓶颈，仅暂停排队兄弟（绝不杀在跑作业），换用 `perf_kit` 验证 94.2% 后自动全队恢复。

---

## 动图功能演示

### 1. 在线用卡与临时借卡（零重启原子生效）
点选共享服务器任意显卡即可切换 **可用 / 借出 / 停用**，微调保底卡数、同卡叠放上限、超出保底让卡阈值与业务线公平权重，全程不中断在跑任务。

<div align="center">
  <img src="docs/demos/live-policy-lend.gif" alt="在线借出共享 A800 显卡" width="96%"/>
</div>

### 2. 4 分钟低效守卫与 `perf_kit` 自动自愈
当问题 DataLoader 打满 16 核 CPU 却让 GPU 仅 9% 忙碌时，`x-sched guard` 在 4 分钟内告警并对同族排队兄弟自动挂起 `family hold (kind=perf)`，**绝不杀在跑作业**；代码修复后验证 GPU 忙碌 ≥ 50% 即自动解除恢复。

<div align="center">
  <img src="docs/demos/waste-guard.gif" alt="4 分钟低效止损与 perf_kit 自动恢复" width="96%"/>
</div>

### 3. 统一命令行（`xctl`）：毫秒级全局态、可解释软解钉与一键实测收据
随时查看全网算力状态、查询某个作业为何被软解钉并绑定硬件公平组，以及直接从实时遥测生成 `perf_gate` 收据。

<div align="center">
  <img src="docs/demos/cli-xctl.gif" alt="xctl 命令行状态、解释与收据生成" width="92%"/>
</div>

---

## 核心能力

<table>
<tr>
<td width="50%" valign="top">

**< 4 ms `x-kernel` 纯函数微内核求解器**  
50 卡 / 1,000 任务求解中位数 **3.7 ms**；重训练优先空卡、轻评测填余量、大显存 `H200` Best-Fit 保护、感知非本池外部进程负载、`fairness_group` 自动锁同档硬件。

</td>
<td width="50%" valign="top">

**CPU 智能分流 + OOM 优先保 GPU**  
按实时 `load1m`、内存余量与核数把 CPU 洪峰自动路由到大内存节点，软保护控制面；发生主机内存压力时，`memory_protect()` 优先牺牲纯 CPU 作业，保住昂贵 GPU 训练。

</td>
</tr>
<tr>
<td width="50%" valign="top">

**单文件自更新 Agent + 运行时自动加速**  
单文件 `agent.py` 支持 HMAC 认证与 SHA 校验滚动自更新（零中断在跑任务）；自动注入 `TF32`、`OPENBLAS`/`MKL`/`OMP` 线程封顶（`PASSIVE`）与子进程 CUDA 上下文泄漏预警。

</td>
<td width="50%" valign="top">

**跨池零摩擦可移植 + 防拖尾并行**  
代码随作业下发（引用 `perf_kit` 自动打包）；跨池 `relay.py` 按实测带宽与 `tar -T` 安全搬运；纯门禁 `--after` 自动放开全网并行；`--array N` 动态领件消除异构慢卡拖尾。

</td>
</tr>
<tr>
<td width="50%" valign="top">

**4 分钟低效守卫 &amp; `perf_kit` 加速套件**  
4 分钟检出 GPU 空转与“GPU 等 CPU”，自动仅暂停排队兄弟；内置零解码二进制分片、防泄漏 CPU→GPU 管线、共享 vLLM KV 预算计算与 `xctl receipt` 一键收据。

</td>
<td width="50%" valign="top">

**中英双语实时监控面板（`EN / 中文`）**  
单进程直连 Hub，默认英文且左下角一键无损切换中文，明暗双主题、实时 GPU 迷你曲线、多尺度趋势图、24h 甘特时间线与网页端原子改规则。

</td>
</tr>
</table>

---

## 核心架构

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/arch-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/arch-light.svg">
  <img alt="x-sched 系统架构图" src="docs/assets/arch-dark.svg" width="100%">
</picture>

延伸阅读：[架构设计](docs/architecture.md) · [配置指南](docs/configuration.md) · [生产部署与运维](docs/operations.md)

---

## 2 分钟真机起步

所有用户与实验室运行**完全相同的 `x-sched` 通用代码** —— 机器拓扑、SSH 别名、数据池与业务线规则全部收敛在**唯一一份配置文件**（[`cluster.json`](examples/cluster.example.json)）中，**一行 `x-sched up` 幂等拉起全集群**。

### 方式 A：AI 编程助手一键部署（Claude Code / Codex / Antigravity / Cursor）

```bash
pip install -e .
# 一键安装内置的 `x-sched-deploy`（自动探测建池部署）与 `x-sched`（日常提交加速）两个 Skill
x-sched install-skill --claude --codex
```

随后直接对你的 AI 助手说：*“用 `x-sched-deploy` 探测我的 GPU 服务器，生成 `~/.xkernel/cluster.json` 并一键拉起 `x-sched`。”*

### 方式 B：单文件配置 + 一行命令拉起（`cluster.json` + `x-sched up`）

```bash
pip install -e .
# 1. 生成单文件 ~/.xkernel/cluster.json 与 HMAC 密钥（多机直接加 --nodes gpu01,gpu02）
x-sched init ~/.xkernel/cluster.json --host workstation --nodes gpu01,gpu02 --work ~/workspace

# 2. 按需微调 ~/.xkernel/cluster.json 后，一行拉起 Hub、双语面板(:8791)、SSH 反向隧道与本机/远端 Agent
#    （远端计算节点无需 git clone、无需 pip install、无需开放任何入站防火墙端口！）
x-sched up ~/.xkernel/cluster.json

# 3. 激活环境变量并提交/观测作业
source ~/.xkernel/env.sh
xctl status
xctl submit --name probe-1 --cmd 'python3 train.py' --gpu-gib 12 --cpu 4
xctl why probe-1
x-sched stats build && x-sched stats node
```

---

## 双语面板实拍图集

| 暗色主题 · 默认英文 | 暗色主题 · 一键切换中文 |
|:---:|:---:|
| ![暗色英文总览](docs/screenshots/overview-dark.png) | ![暗色中文总览](docs/screenshots/overview-zh.png) |

| 明亮主题 · 通透视图 | 24h GPU / CPU 甘特时间线 |
|:---:|:---:|
| ![明亮总览](docs/screenshots/overview-light.png) | ![时间线](docs/screenshots/timeline-dark.png) |

| 在线用卡规则与公平份额配置 |
|:---:|
| ![用卡规则](docs/screenshots/rules-dark.png) |

---

## 测试与脱敏合规检查

```bash
python3 -W ignore::ResourceWarning -m unittest discover -s tests -p "test_*.py"
python3 scripts/scan_hygiene.py .
```

所有私有机器名、SSH 别名、密钥、路径与业务策略均保留在仓外（如 `~/.xkernel/`），本仓库保持 100% 通用干净，可直接作为生产集群的单一代码事实源。
