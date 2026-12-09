<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg">
  <img alt="x-sched — 面向小型科研实验室的无 root、纯标准库 GPU/CPU 作业池" src="docs/assets/hero-dark.svg" width="100%">
</picture>

<br/><br/>

[![CI](https://img.shields.io/github/actions/workflow/status/PineappleEater/x-sched/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=CI)](https://github.com/PineappleEater/x-sched/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3987e5?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![零第三方依赖](https://img.shields.io/badge/%E8%BF%90%E8%A1%8C%E4%BE%9D%E8%B5%96-0%20(%E7%BA%AF%E6%A0%87%E5%87%86%E5%BA%93)-199e70?style=flat-square)](#系统架构)
[![中英双语](https://img.shields.io/badge/%E9%9D%A2%E6%9D%BF%E7%95%8C%E9%9D%A2-EN%20%2F%20%E4%B8%AD%E6%96%87-7c3aed?style=flat-square)](#面板截图)
[![License: MIT](https://img.shields.io/badge/License-MIT-d95926?style=flat-square)](LICENSE)

<p>
  <strong>面向小型科研实验室的无 root、纯标准库 GPU/CPU 作业池：一份配置文件、一条命令，将工作站、共享多卡服务器和弹性云端 GPU 统一纳入同一个队列。</strong>
</p>

<p>
  <a href="README.md"><strong>English README</strong></a> &nbsp;·&nbsp;
  <a href="#本地交互演示">交互演示</a> &nbsp;·&nbsp;
  <a href="#核心设计">核心设计</a> &nbsp;·&nbsp;
  <a href="#同类工具对比">工具对比</a> &nbsp;·&nbsp;
  <a href="#快速开始">快速开始</a> &nbsp;·&nbsp;
  <a href="#参考文档">参考文档</a> &nbsp;·&nbsp;
  <a href="#支持平台">支持平台</a> &nbsp;·&nbsp;
  <a href="docs/operations.md">运维文档</a>
</p>

</div>

无需 GPU 或 SSH 配置，可在本地直接启动包含真实求解器与实时面板的交互演示：

```bash
pip install x-sched && x-sched demo        # 或：uvx x-sched demo
# 从源码安装：
pip install -e . && x-sched demo
# 面板地址：http://127.0.0.1:8787
```

<div align="center">

<img src="docs/demos/hero-storm.gif" alt="x-sched 本地演示：真实求解器将 18 个混合 GPU/CPU 作业分配到 4 台合成节点" width="100%"/>
<sub><em><code>x-sched demo</code> 实录：<code>x_sched.kernel.solver.solve()</code> 将 18 个混合 GPU/CPU 作业分配到 4 台合成节点，自动软化不必要的硬钉并将 CPU 作业绕开控制机。</em></sub>

<br/><br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/stats-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/stats-light.svg">
  <img alt="x-sched 实测指标" src="docs/assets/stats-dark.svg" width="100%">
</picture>

</div>

---

## 本地交互演示

`x-sched demo` 会在 `http://127.0.0.1:8787` 启动本地面板，后端由 4 节点合成实验室（`workstation`、`gpu-node-a` 8x A800、`gpu-node-b` 2x H200 与云端 L4/A100 弹性槽位）及真实生产求解器 `x_sched.kernel.solver.solve()` 驱动，不依赖 GPU、SSH 密钥或第三方库。

面板顶部的 **Demo Bar** 提供三个可触发场景：

- **推入 18 个混合作业** — 将 18 个 GPU/CPU 作业送入 `solver.solve()`，软化可放开的硬钉，将 CPU 作业绕开控制机并填满 4 台节点。
- **在线借出共享显卡** — 将共享 A800 节点的 6 号卡切换为「借出」，原子递增策略版本（`v12 -> v13`），不中断在跑作业。
- **4 分钟低效守卫与 `perf_kit` 恢复** — 检出 9% GPU 利用率 / 16 核 CPU 瓶颈，仅对排队中的同族作业施加 `family hold (kind=perf)`（不终止在跑任务），修复后实测 GPU 忙碌达到 50% 以上即自动恢复。

---

## 核心设计

- **纯函数求解器与共享过滤管线**：`solver.solve(snapshot, now) -> list[Decision]` 无任何 I/O 与墙钟读取，输出完全确定。主机级与槽位级硬约束（`x_sched/kernel/solver_plugins.py` 中的 `HOST_FILTERS` 与 `SLOT_FILTERS`）由 `solve()` 和 `explain()`（`xctl why`）直接共享，保证排障解释与实际调度逻辑严格一致。在 50 卡 / 1,000 排队任务 / 40 在跑任务的基准测试（`tests/test_solver.py`）中，单轮求解耗时为 **中位数 6.60 ms / p95 7.02 ms**（产出 247 条决策）。
- **统一秒制代价模型与影子模式**：在保留原有乘法启发式打分（`scoring='legacy'`）的基础上，v3 引入统一秒制代价模型（`scoring='cost'`），将预计完成时间、同卡竞争开销、对排队重任务/大显存任务造成的等待机会成本及超基线策略惩罚全部折算为秒。线上集群可在 `hub.json` 中开启 `"solver_shadow": "cost"` 进行影子评估，在不改变实际调度的前提下记录决策差异（`SOLVER_SHADOW_DIFF`）并通过 `GET /v1/metrics` 暴露统计计数。
- **离线轨迹驱动模拟器（`x-sched sim`）**：纯 Python 离散事件模拟器（`x_sched/sim/`）可在上线前用合成负载或真实 `.jsonl`/`.jsonl.gz` 历史轨迹对比求解器参数。在 300 任务的异构合成负载对比（`x-sched sim --synthetic 300 --params '{"scoring":"legacy"}' --compare '{"scoring":"cost"}'`）中，`cost` 模型将 p95 排队等待缩短 **19.3%**（`509.4 s -> 410.9 s`），抢占次数减少 **71.3%**（`129 -> 37`），GPU 利用率从 **80.4% 提升至 81.9%**，单轮求解耗时 **0.128 ms**。在一份脱敏的 48 卡、48 小时多机实验室轨迹（19,739 个任务，详见 [docs/cost-model.md](docs/cost-model.md)）中，`cost` 将 p95 排队等待降低 **4.9%**（`8402.6 s -> 7991.7 s`），平均同卡减速比降低 **5.9%**（`1.202 -> 1.131`），抢占次数减少 **15.1%**（`53 -> 45`）。
- **基于实测的校准与同卡竞争学习**：节点 Agent 周期上报 30 秒与 120 秒主机收据（峰值显存、PSS 内存、CPU、GPU 利用率与吞吐）。Hub 据此校准同族任务的 P95 显存/内存/CPU 需求，学习分档配对同卡减速表，按实测余量门控重任务叠加（`stack_gate`），对连续失败家族触发熔断，并通过 `x-sched guard` 与 `x_sched.perf_kit` 在 4 分钟内识别 GPU 空转。
- **单机多卡成组调度（`--gpus N`）**：通过 `# gpus=N` 或 `--gpus N` 可在同一台节点上原子预留 `N` 张 GPU，启动时自动注入 `CUDA_VISIBLE_DEVICES`、`XP_GPUS`、`XP_GPU_INDICES`、`MASTER_ADDR` 与 `MASTER_PORT`，直接适配 DDP 与 `torchrun`。
- **宽松默认策略与可选 `strict-lab` 模式**：新建集群默认使用 `policy_profile: "default"`（`perf_gate_mode="off"`、`pin_gate_mode="off"`），初次执行 `xctl submit` 无需填写 `# kind=`、`# perf_receipt=` 或 `# pin_reason=`。需要团队级效率约束时，可在 `cluster.json` 中切换至 `warn` 或 `strict-lab`，或通过 `x_sched/gates/registry.py` 注册自定义准入规则。
- **零安装单文件 Agent 与弹性 Provider 插件**：`x_sched/agent_src/` 经 `scripts/build_agent.py` 确定性打包为单个纯标准库文件 `x_sched/kernel/agent.py`，由 Hub 通过 HTTP 分发到远端节点（远端无需 `git clone` 或 `pip install`）。Agent 支持 HMAC-SHA256 鉴权、SHA 校验后的 `os.execv` 无中断滚动自更新、主机 OOM 时优先淘汰纯 CPU 任务以保住 GPU 任务、多挂载点磁盘水位与共享存储 I/O 卡顿检测。云端弹性池通过 `Provider` 接口（`ColabProvider`、`ShellProvider`）接入。

---

## 同类工具对比

`x-sched` 面向在用户态管理异构设备的小中型科研团队（个人工作站、与同组其他成员共享的多卡服务器、以及按需补充的云端 GPU），适合没有 root 权限或专职集群运维的场景。在其他规模或需求下，更推荐对应的成熟工具：

| 工具 | 需要 root / 集群管理员 | 共享裸机与外部同事感知 | 多机分布式训练 | 云端虚拟机自动扩缩容 | 主要优势与适用场景 |
|---|:---:|:---:|:---:|:---:|---|
| **x-sched** | 否（纯标准库） | 内置（PID 归属、在线借卡、超基线让卡） | 仅支持单机多卡 `--gpus N` | 通过 Provider 钩子（`Shell` / `Colab`） | 用户态统一调度工作站、共享多卡服务器与弹性云端溢出 |
| **Slurm** | 是（`munge`、`slurmctld`） | 需手动划分分区或 drain | **强**（MPI、NCCL、InfiniBand、千卡规模） | 插件 / Burst | 专职运维的 HPC 集群与大规模多机分布式训练 |
| **Kubernetes / Volcano** | 是（集群管理员） | 不面向宿主机裸跑同事进程 | **强**（PyTorchJob、MPIJob、成组调度） | 集群自动扩缩器 | 多租户容器平台、生产推理服务与云原生基础设施 |
| **SkyPilot** | 否（CLI） | 不面向共享裸机外部进程管理 | **强**（托管多机云端任务） | **强**（多云选型、Spot 抢占恢复） | 跨云虚拟机编排、按成本选区与云端弹性训练 |
| **dstack** | 否（服务端 + CLI） | 有限（支持 SSH 节点，无外部同事让卡） | **强**（多机分布式运行） | **强**（多云 GPU 池与开发环境） | 云端 GPU 编排与可复现云端开发/训练机群 |
| **Ray** | 否 | 无外部进程借卡/让卡机制 | **强**（分布式 Python Actor、Ray Train/Data/Serve） | 内置集群启动器 | 细粒度分布式 Python 计算、强化学习采样与在线推理 |
| **pueue / task-spooler** | 否 | 仅单机 | 否 | 否 | 单台工作站上的轻量本地命令排队 |
| **SSH / tmux** | 否 | 人工口头协调 | 手动 | 手动 | 单机临时交互调试 |

如果你的核心需求是跨多台节点的分布式训练（单作业跨 `>1` 台机器）、自动化多云虚拟机集群编排或强隔离多租户容器调度，建议直接使用 **Slurm**、**Kubernetes/Volcano**、**SkyPilot**、**dstack** 或 **Ray**。

---

## 快速开始

集群拓扑、SSH 别名、存储池和项目线配置统一保存在仓库外部的单文件配置中（默认 `~/.xkernel/cluster.json`，模板见 [examples/cluster.example.json](examples/cluster.example.json)）。

### 方式 A：零摩擦 4 步上手

```bash
# 1. 在工作站或 Hub 主机安装（Python 3.10+，无第三方运行依赖）
pip install -e .

# 2. 一键启动 Hub（:18800）、Web 面板（:8791）与本机 Agent
#    首次运行会自动初始化 ~/.xkernel 并探测本机 GPU（默认宽松策略，不拦作业）
x-sched up

# 3. （可选）接入远端 SSH 服务器 —— 自动探测 GPU 型号/显存、CPU 与内存并上线，无需手写 JSON
x-sched node add gpu01

# 4. 任意终端直接跑作业（无需 source env.sh，自动命名与校验）
x-sched run -- python train.py
x-sched run --gpu 12G --gpus 2 -- torchrun --nproc_per_node=$XP_GPUS train.py
x-sched ps
x-sched logs <job-name>
x-sched why <job-name>
```

如需精细定制多机拓扑或全部低层控制项，可继续使用 `x-sched init` 与 `xctl` / `x-sched ctl`。

### 启用 `strict-lab` 效率策略

若需要开启提交期性能收据检查（`# perf_receipt=`）、小模型打包规则（`# kind=`）与结构化硬钉理由校验（`# pin_reason=`），可在初始化时指定 `--policy-profile strict-lab`（或使用 `--policy-profile warn` 仅输出提醒）：

```bash
x-sched init ~/.xkernel/cluster.json --host workstation --nodes gpu01,gpu02 --policy-profile strict-lab
```

单门控覆盖（`perf_gate_mode`、`pin_gate_mode`）及自定义门控插件配置详见 [docs/configuration.md](docs/configuration.md)。

### 方式 B：Agent 原生模式（Claude Code / Codex / Cursor 一键托管）

内置 **Skill + 零依赖 MCP 服务器（`x-sched mcp`）**，让日常写代码的 AI 助手直接接管集群探测、提交作业、看日志、排查卡住原因与共享卡借还：

```bash
pip install -e .
# 一条命令同时安装内置 Skill 并自动写入 MCP 服务器配置：
x-sched install-agent --claude --codex --cursor
```

装好后直接用自然语言指挥即可：
> *“把我 `~/.ssh/config` 里有 GPU 的服务器接进 x-sched，在空闲卡上跑完这 5 个 seed（别抢同事的卡），跑完把指标汇总给我。”*

无需专门准备一台编排机——直接在本机/笔记本跑 `x-sched up`（合盖休眠不会杀掉远端在跑作业），或在实验室任意一台常开 Linux 服务器上跑一次 `x-sched up` 即可。

---

## 功能演示

### 在线用卡与临时借卡

在面板上直接将共享服务器的任意 GPU 切换为 **可用 / 借出 / 停用**，或调整保底卡数与项目线权重，无需重启 Hub 或中断在跑任务。

<div align="center">
  <img src="docs/demos/live-policy-lend.gif" alt="在线借出共享 A800 显卡" width="96%"/>
</div>

### 4 分钟低效守卫与 `perf_kit` 恢复

当数据加载瓶颈打满主机 CPU 而 GPU 利用率持续偏低时，`x-sched guard` 仅对同族排队作业设置 `family hold (kind=perf)`，不终止在跑任务；代码优化并实测 `gpu_busy >= 50%` 后自动解除暂停。

<div align="center">
  <img src="docs/demos/waste-guard.gif" alt="4 分钟低效守卫与 perf_kit 自动恢复" width="96%"/>
</div>

### 统一命令行（`xctl`）

通过 `xctl status` 查看集群状态，`xctl why` 查看调度与硬钉软化原因，`xctl receipt` 从实时遥测生成 `perf_gate` 收据草稿。

<div align="center">
  <img src="docs/demos/cli-xctl.gif" alt="xctl 命令行状态、解释与收据生成" width="92%"/>
</div>

---

## 系统架构

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/arch-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/arch-light.svg">
  <img alt="x-sched 系统架构图" src="docs/assets/arch-dark.svg" width="100%">
</picture>

## 参考文档

| 文档 | 内容说明 |
|---|---|
| [docs/concepts.md](docs/concepts.md) | 存储池、项目线、家族、任务类型、硬钉/软偏好、槽位、产物、策略档位与任务生命周期状态机 |
| [docs/job-headers.md](docs/job-headers.md) | 脚本头指令 `# key=value` 完整参考（`# gpus=`、`# kind=`、`# after=`、`# needs=`、`# outputs=`、`# env=`、`# pin_reason=`、`# perf_receipt=`、`# items=` 等） |
| [docs/architecture.md](docs/architecture.md) | v3 系统架构：Filter/Score 管线、Hub 子模块、生命周期状态机、Provider 插件、模块化 `agent_src` 与模拟器 |
| [docs/cost-model.md](docs/cost-model.md) | 秒制代价模型（`scoring='cost'`）、影子模式评估与合成/真实轨迹验证结果 |
| [docs/simulator.md](docs/simulator.md) | 离线离散事件模拟器（`x-sched sim`）、轨迹格式、多卡支持与 `--compare` 对比 |
| [docs/configuration.md](docs/configuration.md) | `cluster.json`、`hub.json`、`agent.json`、`policy.json`、策略档位、隐私红名单与 `protected_processes` 完整参考 |
| [docs/api.md](docs/api.md) | Hub HTTP + HMAC 接口参考（`/v1/submit`、`/v1/snapshot`、`/v1/why`、`/v1/health`、`/v1/metrics`、`/v1/policy` 等） |
| [docs/operations.md](docs/operations.md) | 生产部署、日常监控、`legacy -> cost` 影子切换步骤、常见排障与 FAQ |
| [CHANGELOG.md](CHANGELOG.md) | 版本变更记录与 v3 完整更新清单 |

---

## 面板截图

| 暗色主题（默认英文） | 亮色主题 |
|:---:|:---:|
| ![暗色英文总览](docs/screenshots/overview-dark.png) | ![亮色英文总览](docs/screenshots/overview-light.png) |

| 24 小时 GPU / CPU 甘特时间线 | 中文界面（左下角切换） |
|:---:|:---:|
| ![时间线](docs/screenshots/timeline-dark.png) | ![暗色中文总览](docs/screenshots/overview-zh.png) |

| 在线策略、借卡与公平份额配置 |
|:---:|
| ![用卡规则](docs/screenshots/rules-dark.png) |

---

## 支持平台

| 角色 | Linux | macOS | WSL2 | 原生 Windows |
|---|---|---|---|---|
| **Hub + Web 面板 + `xctl` + `x-sched sim`** | 支持（Python 3.10–3.12） | 支持（Python 3.10–3.12） | 支持 | 不支持 |
| **计算节点（`agent.py`）** | 支持（NVIDIA GPU 经 `nvidia-smi`，纯 CPU 经 `/proc`） | 仅 CPU 开发与测试 | 支持（内置 `bwrap` netns 死锁防护） | 不支持 |

- **WSL2 说明**：`agent.py` 会自动检测 WSL2 环境并启用 `bwrap --unshare-net` 死锁防护（`forbid_bwrap_netns` 能力探测与 PATH 包装器）。建议将 Hub 的 SQLite 数据库放在 WSL2 原生 Linux 文件系统而非 `/mnt/c`，以保证 `flock` 和 WAL 模式正常工作。
- **原生 Windows**：因依赖 POSIX 进程组（`os.setsid`、`os.killpg`）、`fcntl.flock` 与 Unix 信号，不支持原生 Windows；Windows 工作站请在 WSL2 中运行。

---

## 测试与发布校验

```bash
# 运行全部单元、属性与集成测试（438 个测试，约 22 秒）
python3 -W ignore::ResourceWarning -m unittest discover -s tests -p "test_*.py"

# 校验单文件 agent.py 与 x_sched/agent_src/ 一致
python3 scripts/build_agent.py --check

# 静态敏感信息、个人路径与内网 IP 扫描
python3 scripts/scan_hygiene.py .

# 完整离线发布校验（版本号、wheel/sdist、agent 打包、敏感词扫描、CJK 扫描）
python3 scripts/release/check_release.py
```

---

## 安全与适用边界

`x-sched` 是面向**可信实验室环境**的调度器，而非不可信多租户安全沙箱。作业在配置的 Unix 用户下运行，应遵守导出的 `CUDA_VISIBLE_DEVICES`、`XP_CPU` 与 `XP_GPU_GIB`。所有私有主机名、SSH 别名、HMAC 密钥与集群策略均应保存在仓库之外（默认 `~/.xkernel/`）。安全问题上报请参见 [SECURITY.md](SECURITY.md)。

## 开源许可

[MIT](LICENSE)
