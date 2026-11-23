# x-sched

[![CI](https://github.com/PineappleEater/x-sched/actions/workflows/ci.yml/badge.svg)](https://github.com/PineappleEater/x-sched/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![零第三方依赖](https://img.shields.io/badge/运行依赖-纯Python标准库-brightgreen.svg)](#核心特性)
[![中英双语面板](https://img.shields.io/badge/面板界面-默认英文%20%2F%20一键切中文-3987e5.svg)](#双语面板实拍图集)
[![MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **面向异构科研实验室的微内核 GPU/CPU 算力调度器（核心引擎 `x-kernel`）、运行时加速套件与中英双语实时面板。**  
> 有实验需求即可放心推任务（GPU / CPU）—— **`x-kernel`** 在 **< 4 ms** 内完成全网最优分配，自动防护 OOM / 线程雪崩 / GPU 空转，支持全网节点无痛滚动自更新且零中断在跑任务。

[English README](README.md) · [30 秒交互演示](#30-秒本地交互式演示无需硬件) · [架构设计](docs/architecture.md) · [配置指南](docs/configuration.md) · [运维与生产部署](docs/operations.md) · [AI Agent Skill](x_sched/agent/SKILL.md)

![x-sched 18 个混合作业洪峰在毫秒内完成全局求解](docs/demos/hero-storm.gif)

---

## 30 秒本地交互式演示（无需硬件）

```bash
pip install -e .
x-sched demo
# 浏览器打开 http://127.0.0.1:8787（默认英文 · 左下角一键切换 EN / 中文）
```

内置由**真实 `x_sched.kernel.solver.solve()` 求解器**驱动的 4 节点异构合成实验室（本地工作站 RTX 5090 + 8×A800 共享机 + 2×H200 大显存节点 + 按需云端 L4/A100），页面顶部提供交互演示栏，一键触发 4 个真实场景：
- **⚡ 推入 18 作业洪峰**：调用真实 `x-kernel` 毫秒级求解，自动软化硬钉、CPU 洪峰绕开控制机，瞬间点亮 4 台机器全部 GPU。
- **🤝 在线借出共享卡**：直接把共享 A800 GPU 6 标为「借出给别人」，规则版本号原子递增（`v12 → v13`），0 作业失败。
- **🛡️ 触发 4 分钟空转止损 → ✨ perf_kit 修复自动恢复**：检出 9% GPU / 16 核 CPU 瓶颈，仅暂停排队兄弟（绝不杀在跑作业），修复验证 94.2% GPU 后自动恢复全队。

---

## 动图功能演示

### 1. 在线用卡与临时借卡（无需重启集群）
点选共享机任意显卡即可在 **可用 / 借出 / 停用** 之间切换，支持调整保底卡数、同卡叠放上限、超出保底让卡阈值与业务线公平权重，原子生效。

![在线借出共享 A800 显卡](docs/demos/live-policy-lend.gif)

### 2. 4 分钟低效守卫与 `perf_kit` 自动自愈
当错误 DataLoader 打满 16 核 CPU 却让 GPU 仅 9% 忙碌时，守卫在 4 分钟内告警并自动对同族排队兄弟挂 `family hold (kind=perf)`，**在跑作业零中断**；换用 `perf_kit` 验证 GPU 忙碌 ≥ 50% 后自动解除恢复。

![4 分钟低效止损与 perf_kit 自动恢复](docs/demos/waste-guard.gif)

### 3. 统一命令行（`xctl`）：毫秒级全局态、可解释软解钉与一键实测收据
一键查看全网健康、解释某作业为何被智能软解钉到硬件锁定 `fairness_group`，并直接从实时遥测生成 `perf_gate` 收据。

![xctl 命令行状态、解释与收据生成](docs/demos/cli-xctl.gif)

---

## 核心特性

- **< 4 ms 纯函数微内核求解器 `x-kernel`**（`x_sched/kernel/solver.py`）：50 卡 / 1,000 任务求解中位数 **3.7 ms**；重训练优先空卡、轻评测填余量、大卡 Best-Fit 保护、感知非本池外部进程负载、`fairness_group` 自动锁同档硬件。
- **CPU 智能分流 + OOM 优先保 GPU**：按实时 `load1m`、内存余量与核数把 CPU 洪峰路由到大内存算力机，软保护控制面与紧内存节点；发生内存熔断时优先牺牲纯 CPU 作业，保住昂贵 GPU 训练。
- **单文件自更新 Agent + 运行时自动加速**（`agent.py`）：全网节点零停机滚动自更新；默认开启 PyTorch TF32、自动封顶 OpenBLAS/MKL/OMP/NumExpr 线程数并设为 `OMP_WAIT_POLICY=PASSIVE`、实时预警子进程多余 CUDA 上下文泄漏。
- **4 分钟低效守卫与无痛自动止损**（`gates/gpu_idle_guard.py`）：4 分钟检出 GPU 空转与“GPU 等 CPU”，支持短作业批次检测；同族 ≥2 个任务确认严重低效时自动 `family hold (kind=perf)` **仅暂停排队兄弟、绝不杀在跑作业**，修复后实测 `gpu_busy ≥ 50%` 自动恢复。
- **跨池零摩擦可移植 + 并行防暗坑**：代码随作业下发（引用 `perf_kit` 自动打包），跨池接力基于实测带宽与 `tar -T` 搬运校验；纯门禁 `--after`（如 `smoke/preflight`）自动放开全网并行不再锁死单池；内置 `--array N` 动态领件防异构慢卡拖尾。
- **内置高性能原语套件（`perf_kit`）与一键收据**：零解码二进制数据分片、防泄漏 CPU→GPU 管线、共享 vLLM KV 上限与有界沙箱池；`xctl receipt <作业>` 一键从实测回执生成 `perf_gate` 收据草稿。
- **中英双语实时监控面板**（`panel/server.py`）：直连 Hub 快照、秒级遥测与内置 SQLite 历史，默认英文并支持左下角一键无损切换 **`EN / 中文`**（`?lang=en|zh`）、明暗双主题与原子在线改规则。

---

## 2 分钟真机起步

```bash
pip install -e .
x-sched init ~/.xkernel --host workstation --work ~/workspace

# 启动 Hub、本机 Agent 与面板
x-sched hub ~/.xkernel/hub.json &
x-sched agent ~/.xkernel/agent-workstation.json &
x-sched panel --hub http://127.0.0.1:18800 --key-file ~/.xkernel/keys/panel.key --port 8791 &

# 提交与观测作业
export XK_HUB=http://127.0.0.1:18800 XK_KEY_FILE=~/.xkernel/keys/admin.key
xctl submit --name probe-1 --cmd 'python3 train.py' --gpu-gib 12 --cpu 4 --kind train-large --perf-probe 1
xctl status
xctl receipt probe-1 --out perf_receipt.txt
```

---

## 双语面板实拍图集

| 暗色总览（默认英文） | 暗色总览（一键切换中文） |
|---|---|
| ![暗色英文总览](docs/screenshots/overview-dark.png) | ![暗色中文总览](docs/screenshots/overview-zh.png) |

| 明亮主题总览 | 24h GPU/CPU 甘特时间线 |
|---|---|
| ![明亮总览](docs/screenshots/overview-light.png) | ![时间线](docs/screenshots/timeline-dark.png) |

| 在线用卡与让卡规则 |
|---|
| ![用卡规则](docs/screenshots/rules-dark.png) |

---

## 测试与脱敏合规检查

```bash
python3 -W ignore::ResourceWarning -m unittest discover -s tests -p "test_*.py"
python3 scripts/scan_hygiene.py .
```

所有私有机器名、SSH 别名、密钥、路径与业务策略均保留在仓外（如 `~/.xkernel/`），本仓库保持 100% 通用干净，可直接作为生产集群的单一代码事实源（见 [docs/operations.md](docs/operations.md)）。
