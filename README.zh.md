# Compute Scheduler

适合小型实验室的算力调度器：本机与 SSH 节点统一排队，在启动前检查规则，
用一个页面查看 GPU、历史分配和调度策略。Python 3.10+，Linux，运行时仅标准库，MIT。

![合成数据演示](docs/screenshots/overview-desktop.png)

```sh
python -m pip install .
compute-scheduler monitor --demo
```

打开 `http://127.0.0.1:8787`。演示只有合成数据，不读取硬件、不访问云服务。
右上角可切换中文、英文与深浅主题。页面包含总览、时间线、规则三个标签页。

本机 CPU 入门：复制 `examples/single-machine.json` 为 `policy.json`，将 `work`
和 `python` 改为现有工作目录与已安装解释器，然后运行：

```sh
compute-scheduler policy validate
compute-scheduler submit --name hello --cmd 'echo "CPU budget: $XP_CPU"'
compute-scheduler router --once
compute-scheduler status
```

持续调度需显式运行 `compute-scheduler router`；不会自动安装守护进程。
`--policy FILE --state DIR` 放在命令前。SSH 节点也要安装此包，凭据留在原机器。

支持依赖链、数据标签、优先级、储备、失败级联恢复、CPU/显存记账、测速闸门，
以及共享卡的保底/超出档和按规则让卡。规则文件是数值的唯一来源；界面只能改模式
和 GPU 优先级，不能越过部署者红线。策略有原子写入、版本检查、差异和回滚。

这是可信用户工具，不是隔离恶意作业的沙箱；框架需遵守分配变量。测速证据由作业
报告，调度器不能保证测量诚实。页面仅绑定本机；远程查看请使用 SSH 隧道。
Colab 适配器只读，不创建会话。需要大集群身份、隔离与公平共享时可用 Slurm。

[配置与 CLI](docs/configuration.md) · [Agent skill](compute_scheduler/agent/SKILL.md) ·
[迁移方案（未执行）](docs/migration-from-workspace.md) · [当前限制](docs/roadmap.md)

CPU 准入使用活跃计数与容器配额；持续低用量后按规则放宽记账，实测负载仍受上限约束。共享卡按整卡压力连续采样、逐个让出最近作业并给检查点留宽限。CPU 时间线、已上报吞吐和冒烟最佳值比例见面板；[移植核对](docs/portability-review.md)列出通用化边界。
