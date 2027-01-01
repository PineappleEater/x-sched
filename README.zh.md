<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg">
  <img alt="x-sched：面向科研实验室、无需 root 的 GPU 作业池" src="docs/assets/hero-dark.svg" width="100%">
</picture>

<br/>

[![CI](https://img.shields.io/github/actions/workflow/status/PineappleEater/x-sched/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=CI)](https://github.com/PineappleEater/x-sched/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/PineappleEater/x-sched?style=flat-square&color=3987e5&logo=github)](https://github.com/PineappleEater/x-sched/releases)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3987e5?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Runtime deps](https://img.shields.io/badge/runtime%20deps-0%20(stdlib)-199e70?style=flat-square)](#工作原理)
[![MCP](https://img.shields.io/badge/MCP-8%20tools-7c3aed?style=flat-square)](#agent-原生用法)
[![License: MIT](https://img.shields.io/badge/license-MIT-d95926?style=flat-square)](LICENSE)

### 把实验室能连上的每一张 GPU 放进同一个队列

个人工作站、没有 root 权限的共享多卡服务器、临时租用的云端 GPU，统一调度。<br/>
可以自己在终端里用，也可以交给 Claude Code、Codex 或 Cursor 代你操作。

<p>
  <a href="#快速开始"><strong>快速开始</strong></a> &nbsp;·&nbsp;
  <a href="#agent-原生用法">Agent 原生用法</a> &nbsp;·&nbsp;
  <a href="#主要特性">主要特性</a> &nbsp;·&nbsp;
  <a href="#工作原理">工作原理</a> &nbsp;·&nbsp;
  <a href="#同类工具对比">同类工具对比</a> &nbsp;·&nbsp;
  <a href="#参考文档">参考文档</a> &nbsp;·&nbsp;
  <a href="README.md">English</a>
</p>

</div>

<div align="center">
  <img src="docs/demos/dashboard.gif" alt="x-sched 实时面板在真实 4 节点集群上处理突发提交：KPI、单卡显存、排队原因和 GPU 时间线" width="100%"/>
  <sub><em>
    实录：通过命令行批量提交 5 个作业时的真实面板画面。运行真实的 Hub、求解器和节点 Agent
    （<code>x-sched demo --live</code>），仅 GPU 本身由模拟器提供。
  </em></sub>
</div>

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/stats-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/stats-light.svg">
  <img alt="x-sched 实测指标：50 卡 1000 作业单轮求解 6.6 ms，0 个第三方运行依赖，4 分钟发现空转，自更新 0 秒停机" src="docs/assets/stats-dark.svg" width="100%">
</picture>

## 为什么需要 x-sched

大多数科研实验室并没有一套规整的 HPC 集群，手上通常是几类机器混在一起：

- 一台带大显存 GPU 的**个人工作站**；
- 一台和其他课题组共用的 **8 卡服务器**，你没有 root 权限；
- 一些赶截稿时用来补算力的**云端或 Colab 额度**。

Slurm 和 Kubernetes 需要管理员和每台节点的 root 权限；靠 `tmux` 加群聊（“现在谁在用 3 号卡？”）超过两个人就难以维持。**x-sched** 介于两者之间：一个完全运行在用户态的 Python 包，把所有能 SSH 登录的机器当作同一个队列来调度，同时不干扰同事的作业。

## 快速开始

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "git+https://github.com/PineappleEater/x-sched.git"
x-sched demo --live                    # 可选：在笔记本上跑起真实 Hub + 面板 + 4 个 Agent（模拟 GPU）
```

本页介绍的是 3.5.0 版，还没有发布到 [PyPI](https://pypi.org/project/x-sched/)。`pip install x-sched` 目前装到的是 3.4.1，缺少本页的许多功能，也不含[近期的修复](CHANGELOG.md)。

打开终端显示的地址（默认 http://127.0.0.1:8799 ），用 Ctrl+C 结束演示。演示中的 15 张 GPU 和任务负载由模拟器提供。使用 Python 3.10 或以上。

**在自己的机器上跑第一个任务**

```bash
x-sched up                                # 启动 Hub、面板和本机 Agent，自动识别本机 GPU
x-sched run --cpu-only --wait -- python3 -c 'print(sum(range(1001)))'
x-sched node add gpu01                    # 可选：加入任意 SSH 主机，硬件信息自动探测

x-sched run --gpu 16G -- python train.py  # 在项目目录里提交（不指定显存时默认 4G）
x-sched ps                                # 查看运行中、排队中和最近完成的作业
x-sched logs <job> -f                     # 实时查看日志，本机和远程节点都支持
x-sched why <job>                         # 查看作业为什么在排队，或者在哪里运行

# 在同一台主机上使用 2 张卡做 DDP：
x-sched run --gpus 2 -- torchrun --nproc_per_node=2 train.py
```

**作业在哪里运行。** 在你提交时所在的目录和环境里运行，只会分到有这个目录的节点，不复制文件。节点上没有这个项目时，加 [`--code .`](docs/concepts.md#10-where-a-job-runs) 把项目随作业发过去（Git 忽略的文件除外），放在该节点的 `~/workspace` 下，每个项目一个目录。shell 里的环境变量只有虚拟环境或 conda 环境会带上；在本机运行的作业还能看到你运行 `x-sched up` 时已有的变量。其他的用 `--env WANDB_API_KEY` 传过去，或用 `--env LR=0.1` 直接设值。

**取回结果。** 作业写出的文件留在它运行的目录里，`x-sched why <job>` 会显示位置。想自动拷回自己的项目，就在 `.sh` 脚本开头写上 `# outputs=results/run1`（作业写出的文件或目录）和 `# home=<节点>`（你这台机器，名称见 `x-sched status`），再用 `x-sched run ./train.sh` 提交。写在 Python 脚本里不起作用。这样的作业和加了 `--code .` 一样会带上代码，在其他节点上运行于 `~/workspace`，而不是你在那台机器上自己放的项目目录。你已有的文件不会被覆盖。

**作业失败时。** 作业默认只运行一次，这样第二次运行就不会覆盖第一次已经写出的文件。`x-sched why <job>` 会说明失败原因，`x-sched ctl retry <job>` 让它再跑一次；提交时加 `--retries 2`，失败后会自动再跑，最多两次。有两种情况会[自动再试](docs/concepts.md#when-a-job-runs-again)：作业在开头几分钟内就因为节点缺显存、缺命令或缺 Python 模块而停下，这时会换更多显存或换一个节点；脚本里写了 `# resumable=1`，表示它能从断点接着跑。

**批量扫参和共享卡。** 先用 `x-sched run --dry-run --sweep "configs/*.yaml" -- python train.py --config "{config}"` 预览，再去掉 `--dry-run` 提交。[24 个配置的示例](examples/sweep/train.py)使用标准库。面板的用卡规则支持切换三档与修改显存余量。弹性让卡需要作业主动保存检查点，见[接入示例](docs/operations.md#cooperative-checkpoints)。


不需要 `source env.sh`，远程节点也不需要逐台安装：节点 Agent 是一个纯标准库的单文件，由 Hub 通过 HTTP 下发并做 SHA 校验。

<div align="center">
  <img src="docs/demos/terminal.gif" alt="真实终端实录：在 4 节点集群上运行 x-sched run、ps、why 和 logs" width="100%"/>
  <sub><em>真实终端实录：<code>why</code> 逐台解释为什么 40 GiB 作业需要排队，以及最快何时有卡空出。</em></sub>
</div>

<details>
<summary><b>从源码安装及其他选项</b></summary>

```bash
pip install "git+https://github.com/PineappleEater/x-sched.git"   # 最新 main 分支
git clone https://github.com/PineappleEater/x-sched && cd x-sched && pip install -e .
```

集群拓扑、SSH 别名、存储池和项目线都写在 Git 之外的一份配置文件里（默认 `~/.xkernel/cluster.json`，示例见 [examples/cluster.example.json](examples/cluster.example.json)）。需要手工细调时，仍可使用 `x-sched init ~/.xkernel/cluster.json ...` 和完整的底层命令行 `xctl`。

如果实验室希望统一执行效率规范（性能凭据、装箱类型、结构化的绑定理由），可以启用 `strict-lab` 策略档：

```bash
x-sched init ~/.xkernel/cluster.json --host workstation --nodes gpu01,gpu02 --policy-profile strict-lab
```

各项检查的单独开关见 [docs/configuration.md](docs/configuration.md)。

</details>

## Agent 原生用法

x-sched 自带一个**零依赖的 [MCP](https://modelcontextprotocol.io) 服务**和配套的 Agent skill，一条命令即可接入你的编程助手：

```bash
x-sched install-agent --claude --codex --cursor
```

之后直接用自然语言提要求：

> *“在空闲 GPU 上跑 whisper-small 的 4 个随机种子（每个 12 GB），不要动同事的作业，告诉我每个种子落在了哪张卡上。”*

<div align="center">
  <img src="docs/demos/agent.gif" alt="编程助手调用 x-sched 的 MCP 工具 cluster_status、run_job、list_jobs 和 why_job，右侧实时显示集群状态变化" width="100%"/>
  <sub><em>
    工具调用和返回均来自真实的 <code>x-sched mcp</code>（对接实时演示集群），右侧由 Hub 实时状态绘制；提示词与结语为录制脚本。
  </em></sub>
</div>

<br/>

| MCP 工具 | 用途 |
|---|---|
| `cluster_status` | 查看节点、GPU、剩余容量和已借出的卡 |
| `run_job` | 按 GPU/CPU/内存需求提交命令或脚本 |
| `list_jobs` | 列出运行中、排队中和最近完成的作业 |
| `job_logs` | 读取任意节点上作业的标准输出和错误输出 |
| `why_job` | 获取求解器对作业排队原因的解释 |
| `cancel_job` | 取消一个或多个作业 |
| `add_node` | 探测一台 SSH 主机并加入资源池 |
| `set_gpu_access` | 在线借出、收回或停用某张 GPU，不会中断正在运行的作业 |

`install-agent` 会把配置合并进 `~/.claude.json`、`~/.cursor/mcp.json` 和 `~/.codex/config.toml`，不改动已有的其他服务，可重复执行。加 `--dry-run` 可以先预览改动。

## 主要特性

<table>
<tr>
<td width="33%" valign="top">

**无需 root，无第三方依赖**

`pip install` 后即可使用。每台节点只依赖 Python 标准库，不需要编译、容器或 `sudo` 守护进程。

</td>
<td width="33%" valign="top">

**为编程助手设计**

8 个结构化 MCP 工具，并附带 Claude Code、Codex、Cursor 的 skill。常用命令行指令也支持 `--json` 输出，方便脚本调用。

</td>
<td width="33%" valign="top">

**共享服务器上不添乱**

同事的进程按 PID 归属并计入占用。在面板上把某张卡标为借出后立即不再分配，不会终止任何进程。

</td>
</tr>
<tr>
<td width="33%" valign="top">

**快速且可解释的求解器**

纯函数求解器在 50 张卡上为 1000 个排队作业完成一轮分配只需 **6.6 ms**。`why` 与分配共用同一套过滤规则，解释与实际行为始终一致。

</td>
<td width="33%" valign="top">

**基于实测数据校准**

按作业族统计显存和内存的 P95，学习同卡共享带来的减速，用实测运行时长估计完成时间。

</td>
<td width="33%" valign="top">

**及时发现 GPU 空转**

每分钟检查一次，排除冷启动和无法归属的数据。持续低利用率符合条件时，只暂停同族排队作业，保留运行中的任务。

</td>
</tr>
</table>

<details>
<summary><b>设计细节与实测数据</b></summary>

<br/>

- **纯函数求解器与共享过滤链。** `solver.solve(snapshot, now) -> list[Decision]` 不做 I/O、不读系统时钟，结果确定可复现。主机和卡级硬约束（`x_sched/kernel/solver_plugins.py` 中的 `HOST_FILTERS`、`SLOT_FILTERS`）由 `solve()` 与 `explain()`（`x-sched why`）共用。在 50 卡、1000 个排队作业、40 个运行作业的基准测试（`tests/test_solver.py`）中，单轮耗时中位数 **6.60 ms**，p95 **7.02 ms**（247 个决策）。
- **以秒为统一单位的代价模型与影子模式。** 除默认的乘法打分（`scoring='legacy'`）外，`scoring='cost'` 将完成时间、同卡争用、大显存排队作业的机会成本和主机基线惩罚统一折算为秒。在线集群可以通过 `"solver_shadow": "cost"` 试运行：只在 `GET /v1/metrics` 记录决策差异（`SOLVER_SHADOW_DIFF`），不改变实际派发。
- **离线回放模拟器（`x-sched sim`）。** 用真实求解器回放合成负载或记录下来的 `.jsonl(.gz)` 轨迹。在 300 个异构作业的合成负载上，`cost` 使 p95 排队时间下降 **19.3%**（`509.4 s -> 410.9 s`），抢占次数下降 **71.3%**（`129 -> 37`），GPU 利用率从 **80.4%** 提升到 **81.9%**，单轮 **0.128 ms**。在一份脱敏的 48 卡、48 小时实验室轨迹上（19,739 个作业，见 [docs/cost-model.md](docs/cost-model.md)），p95 排队时间下降 **4.9%**，平均同卡减速下降 **5.9%**，抢占次数下降 **15.1%**。代价是作业从提交到完成的中位耗时增加 **21.0%**，48 小时内完成的作业从 18,387 个减少到 18,298 个。默认仍是 `legacy`。
- **基于实测的资源校准。** 节点 Agent 在作业启动 30 秒和 120 秒时上报显存峰值、PSS 内存、CPU、GPU 利用率和吞吐。Hub 据此校准每个作业族的资源需求，学习各卡型的同卡减速表，按实测余量决定能否叠放重作业，并在同族作业连续失败时自动熔断。
- **单机多卡成组调度。** `--gpus N` 在同一台主机上原子地预留 `N` 张卡，并导出 `CUDA_VISIBLE_DEVICES`、`XP_GPUS`、`XP_GPU_INDICES`、`MASTER_ADDR`、`MASTER_PORT`，可直接用于 DDP / `torchrun`。
- **默认宽松，按需收紧。** 新集群使用 `policy_profile: "default"`，直接 `x-sched run` 即可，无需额外的作业头。实验室可以切换到 `warn` 或 `strict-lab`，也可以在 `x_sched/gates/registry.py` 中注册自定义提交检查。
- **免安装节点 Agent 与滚动自更新。** `x_sched/agent_src/` 经 `scripts/build_agent.py` 确定性地构建成单个纯标准库 `agent.py`，由 Hub 通过 HTTP 下发。Agent 使用 HMAC-SHA256 认证，通过 SHA 校验后的 `os.execv` 自更新且不中断作业；主机内存紧张时优先牺牲纯 CPU 作业以保护 GPU 作业，并监控磁盘余量和共享文件系统卡顿。
- **弹性算力与跨池中转。** 云端资源池通过 `Provider` 接口接入（`ShellProvider`、`ColabProvider`）。跨池中转按实测带宽在 SSH/NAS 资源池之间搬运代码、检查点和数据集，并做 SHA-256 校验。

</details>

## 功能演示

<table>
<tr>
<td width="50%" valign="top">

**在线借出 GPU。** 点击共享服务器上的任意一张卡，在 *可用*、*借出*、*停用* 之间切换并点击 *Apply*，立即更新 Hub 策略且不中断正在运行的作业。

<img src="docs/demos/lending.gif" alt="在规则页将共享 A800 的 7 号卡设为借出并实时生效" width="100%"/>

</td>
<td width="50%" valign="top">

**自动空转检测。** 4 分钟是普通长作业的最小观察时长，实际触发还取决于启动宽限、有效样本与同族作业数。 数据加载瓶颈让 CPU 打满而 GPU 闲置时，`x-sched guard` 暂缓同族排队作业（不动正在运行的作业），修复后的作业 GPU 利用率达到 50% 即自动恢复。

<img src="docs/demos/waste-guard.gif" alt="4 分钟 GPU 空转检测与 perf_kit 自动恢复" width="100%"/>

</td>
</tr>
</table>

## 工作原理

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/arch-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/arch-light.svg">
  <img alt="x-sched 系统架构：交互入口、单写者 Hub 与纯函数求解器、异构计算节点" src="docs/assets/arch-dark.svg" width="100%">
</picture>

1. **你或你的编程助手提交作业**：通过命令行、网页面板或 MCP，请求均经 HMAC 签名。
2. **Hub 是唯一的写入方**：状态保存在 SQLite（WAL）中，每轮（以及每次提交后立即）运行一次纯函数求解器。
3. **各节点的 Agent** 长轮询 Hub，在分配给它的资源范围内（`CUDA_VISIBLE_DEVICES`、CPU 与显存预算）启动作业，并上报实测用量，作为下一轮分配的依据。

Hub 可以直接跑在笔记本上（笔记本休眠时，远程节点上已在运行的作业照常继续，唤醒后会自动重新连上各节点，继续派发新作业），也可以放在任意一台常开的 Linux 机器上提供 24 小时队列。不需要额外准备专门的编排机。

## 同类工具对比

x-sched 面向没有专职运维、硬件以用户态方式混合使用的中小型实验室。其他场景下，下列工具可能更合适：

| | 无需 root | 与外部用户共享主机 | 多机分布式训练 | 云端资源开通 | 最适合的场景 |
|---|:---:|:---:|:---:|:---:|---|
| **x-sched** | ✅ | ✅ 按 PID 归属，在线借卡 | ⚠️ 仅单机 `--gpus N` | ⚠️ 通过 `Shell`/`Colab` 接入 | 用一个用户态队列统一工作站、共享服务器和云端补充算力 |
| **Slurm** | ❌ | ⚠️ 需手工划分分区 | ✅ | ⚠️ 插件 | 专用 HPC 集群、多机 MPI/NCCL |
| **Kubernetes / Volcano** | ❌ | ❌ | ✅ | ✅ 自动扩缩容 | 容器化多租户集群与在线服务 |
| **SkyPilot** | ✅ | ❌ | ✅ | ✅ 多云、竞价实例 | 追求成本的多云作业 |
| **dstack** | ✅ | ⚠️ SSH 机群 | ✅ | ✅ | 云端 GPU 机群与开发环境 |
| **Ray** | ✅ | ❌ | ✅ | ✅ 集群启动器 | 分布式 Python 应用、强化学习、模型服务 |
| **pueue / task-spooler** | ✅ | ❌ 仅单机 | ❌ | ❌ | 单台机器上的本地先进先出队列 |

如果主要需求是多机分布式训练、自动开通多云资源或严格的容器隔离，建议选用上面的其他工具。

## 面板截图

`x-sched up` 会打印登录链接。Hub 在服务器上时，先转发端口：`ssh -L 8791:127.0.0.1:8791 <Hub 主机>`。

| 深色（默认） | 浅色 |
|:---:|:---:|
| ![概览，深色主题](docs/screenshots/overview-dark.png) | ![概览，浅色主题](docs/screenshots/overview-light.png) |
| **24 小时 GPU / CPU 时间线** | **中英双语界面（EN / ZH 切换）** |
| ![时间线，深色主题](docs/screenshots/timeline-dark.png) | ![概览，中文界面](docs/screenshots/overview-zh.png) |

<details>
<summary><b>策略、GPU 借出与公平份额规则</b></summary>
<br/>

![规则页，深色主题](docs/screenshots/rules-dark.png)

</details>

## 参考文档

| 文档 | 内容 |
|---|---|
| [核心概念](docs/concepts.md) | 资源池、项目线、作业族、作业类型、绑定、卡槽、产物、策略档与作业生命周期 |
| [作业头](docs/job-headers.md) | `# gpus=`、`# kind=`、`# after=`、`# needs=`、`# outputs=`、`# env=`、`# items=` 等 |
| [系统架构](docs/architecture.md) | 求解器过滤与打分流程、Hub 子系统、生命周期状态机、Provider、Agent 构建 |
| [代价模型](docs/cost-model.md) | `scoring='cost'`、影子模式、合成负载与真实轨迹验证 |
| [模拟器](docs/simulator.md) | `x-sched sim`、轨迹格式、多卡支持、`--compare` 对比 |
| [配置参考](docs/configuration.md) | `cluster.json`、`hub.json`、`agent.json`、`policy.json`、策略档、隐私名单 |
| [HTTP API](docs/api.md) | HMAC 签名的 `/v1/submit`、`/v1/snapshot`、`/v1/why`、`/v1/metrics`、`/v1/policy` 等 |
| [运维指南](docs/operations.md) | 生产部署、监控、影子模式上线、故障排查 |
| [更新日志](CHANGELOG.md) | 版本历史 |

## 支持平台

| 角色 | Linux | macOS | WSL2 | 原生 Windows |
|---|:---:|:---:|:---:|:---:|
| Hub、面板、命令行、MCP、模拟器 | ✅ | ✅ | ✅ | ❌ |
| 计算节点（`agent.py`） | ✅ NVIDIA 经 `nvidia-smi`，CPU 经 `/proc` | ⚠️ 仅 CPU，供开发调试 | ✅ 内置 `bwrap` 网络命名空间防护 | ❌ |

在 WSL2 上请把 Hub 的 SQLite 文件放在 Linux 文件系统内（不要放在 `/mnt/c`），以保证 `flock` 和 WAL 正常工作。原生 Windows 缺少 POSIX 进程组和 `fcntl`，请使用 WSL2。

## 常见问题

<details>
<summary><b>x-sched 会终止同事的作业吗？</b></summary>
<br/>
不会。它只管理自己启动的进程。其他用户的 GPU 进程按 PID 归属并计入已占用显存，标记为<i>借出</i>的卡会立即退出分配。即便是自己的作业，空转检测也只暂缓排队中的同族作业，不会停掉正在运行的那一个。
</details>

<details>
<summary><b>笔记本必须一直开着吗？</b></summary>
<br/>
Hub 休眠时，远程节点上已经在运行的作业会继续运行；Hub 唤醒后会自动重新连上各节点，继续派发排队作业。如果需要 24 小时不间断的队列，把 <code>x-sched up</code> 放到任意一台常开的 Linux 机器上即可。
</details>

<details>
<summary><b>能替代 Slurm 吗？</b></summary>
<br/>
对于几台没有 root 权限的混合机器，多数情况下可以。对于专用 HPC 集群或需要跨多台主机的作业则不行：x-sched 的多卡作业只在单台主机内调度。
</details>

<details>
<summary><b>可以给不受信任的用户使用吗？</b></summary>
<br/>
不可以。x-sched 是面向互信实验室的调度器，不是沙箱。作业以你的 Unix 用户身份运行，需自觉遵守 <code>CUDA_VISIBLE_DEVICES</code>、<code>XP_CPU</code> 和 <code>XP_GPU_GIB</code>。API 请求经 HMAC 签名，所有主机名、密钥和策略都保存在仓库之外（默认 <code>~/.xkernel/</code>）。详见 <a href="SECURITY.md">SECURITY.md</a>。
</details>

## 参与贡献

欢迎提交 Issue 和 Pull Request，请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。全部检查可离线运行，约两分钟：

```bash
python3 -W ignore::ResourceWarning -m unittest discover -s tests -p "test_*.py"
python3 scripts/build_agent.py --check      # 单文件 Agent 与 x_sched/agent_src/ 保持一致
python3 scripts/scan_hygiene.py .           # 密钥、个人路径、内网 IP 扫描
python3 scripts/release/check_release.py    # 版本号、wheel/sdist、Agent 打包、卫生检查
```

## 许可证

[MIT](LICENSE)

<div align="center">
<br/>
<sub>写给想把时间花在训练模型、而不是盯着 GPU 的科研实验室。</sub>
</div>
