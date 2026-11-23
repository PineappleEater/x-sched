# Compute Scheduler（算力调度器 v2）

[![CI](https://github.com/PineappleEater/compute-scheduler/actions/workflows/ci.yml/badge.svg)](https://github.com/PineappleEater/compute-scheduler/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![零第三方依赖](https://img.shields.io/badge/运行依赖-纯Python标准库-brightgreen.svg)](#核心架构)
[![MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **面向异构科研实验室的微内核 GPU/CPU 调度器、运行时算力加速套件与实时监控面板。**  
> 有实验需求即可放心推任务（GPU / CPU）—— 调度器在 **< 4 ms** 内完成全网最优分配，自动防护 OOM / 线程雪崩 / GPU 空转，支持全网节点无痛滚动自更新且零中断在跑任务。

[English README](README.md) · [架构设计](docs/architecture.md) · [配置指南](docs/configuration.md) · [运维与生产部署](docs/operations.md) · [AI Agent Skill](compute_scheduler/agent/SKILL.md)

![监控面板总览（暗色主题）](docs/screenshots/overview-desktop-dark.png)

| 明亮主题总览 | 24h GPU/CPU 甘特时间线 | 在线用卡与让卡规则 |
|---|---|---|
| ![明亮总览](docs/screenshots/overview-desktop.png) | ![时间线](docs/screenshots/timeline-desktop-dark.png) | ![用卡规则](docs/screenshots/rules-desktop-dark.png) |

---

## 30 秒本地交互式演示（无需 GPU / SSH / 凭据）

```bash
pip install -e .
compute-scheduler demo
# 浏览器打开 http://127.0.0.1:8787
```

内置 4 节点异构合成实验室（本地工作站 RTX 5090 + 8×A800 共享机 + 2×H200 大显存节点 + 按需云端 L4/A100），完整体验实时 GPU 迷你曲线、多时间尺度趋势图、GPU/CPU 甘特时间线、依赖队列、明暗双色切换以及在线修改用卡规则。

---

## 核心特性

- **< 4 ms 纯函数微内核求解器**（`compute_scheduler/kernel/solver.py`）：50 卡 / 1,000 任务求解中位数 **3.7 ms**；重训练优先空卡、轻评测填余量、大卡 Best-Fit 保护、感知非本池外部进程负载、`fairness_group` 自动锁同档硬件。
- **CPU 智能分流 + OOM 优先保 GPU**：按实时 `load1m`、内存余量与核数自动把 CPU 洪峰路由到大内存算力机，软保护控制面与紧内存节点；发生内存熔断时优先牺牲纯 CPU 作业，保住昂贵 GPU 训练。
- **单文件自更新 Agent + 运行时自动加速**（`agent.py`）：全网节点零停机滚动自更新；默认开启 PyTorch TF32、自动封顶 OpenBLAS/MKL/OMP/NumExpr 线程数并设为 `OMP_WAIT_POLICY=PASSIVE`、实时预警子进程多余 CUDA 上下文泄漏。
- **4 分钟低效守卫与无痛自动止损**（`gates/gpu_idle_guard.py`）：4 分钟检出 GPU 空转与“GPU 等 CPU”，支持短作业批次检测；同族 ≥2 个任务确认严重低效时自动 `family hold (kind=perf)` **仅暂停排队兄弟、绝不杀在跑作业**，修复后实测 `gpu_busy ≥ 50%` 自动恢复。
- **跨池零摩擦可移植 + 并行防暗坑**：代码随作业下发（引用 `perf_kit` 自动打包），跨池接力基于实测带宽与 `tar -T` 搬运校验；纯门禁 `--after`（如 `smoke/preflight`）自动放开全网并行不再锁死单池；内置 `--array N` 动态领件防异构慢卡拖尾。
- **内置高性能原语套件（`perf_kit`）与一键收据**：零解码二进制数据分片、防泄漏 CPU→GPU 管线、共享 vLLM KV 上限与有界沙箱池；`xctl receipt <作业>` 一键从实测回执生成 `perf_gate` 收据草稿。
- **直连 Hub 的实时监控面板**（`panel/server.py`）：原生读取 Hub 快照、秒级遥测与内置 SQLite 历史，明暗双主题与动态配色，支持从网页端原子修改用卡状态（可用/借出/停用）与业务线权重。

---

## 2 分钟真机起步

```bash
pip install -e .
compute-scheduler init ~/.xkernel --host workstation --work ~/workspace

# 启动 Hub、本机 Agent 与面板
compute-scheduler hub ~/.xkernel/hub.json &
compute-scheduler agent ~/.xkernel/agent-workstation.json &
compute-scheduler panel --hub http://127.0.0.1:18800 --key-file ~/.xkernel/keys/panel.key --port 8791 &

# 提交与观测作业
export XK_HUB=http://127.0.0.1:18800 XK_KEY_FILE=~/.xkernel/keys/admin.key
xctl submit --name probe-1 --cmd 'python3 train.py' --gpu-gib 12 --cpu 4 --kind train-large --perf-probe 1
xctl status
xctl receipt probe-1 --out perf_receipt.txt
```

---

## 测试与脱敏合规检查

```bash
python3 -W ignore::ResourceWarning -m unittest discover -s tests -p "test_*.py"
python3 scripts/scan_hygiene.py .
```

所有私有机器名、SSH 别名、密钥、路径与业务策略均保留在仓外（如 `~/.xkernel/`），本仓库保持 100% 通用干净，可直接作为生产集群的单一代码事实源（见 [docs/operations.md](docs/operations.md)）。
