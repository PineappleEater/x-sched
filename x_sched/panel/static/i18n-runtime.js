/* x-sched bilingual UI runtime (default: English; instant EN <-> 中文 toggle via #lang-toggle or ?lang=en|zh) */
(() => {
  window.__DEMO_BAR_ZH = {
    badge: "交互演示 · x-kernel",
    storm: "推入 18 作业洪峰",
    lend: "在线借出共享卡",
    guard: "4 分钟空转止损",
    fix: "perf_kit 自动恢复",
    fast: "+15m",
    reset: "重置",
    idle: "由真实 x-kernel 求解器驱动的 4 节点合成实验室 — 点击上方任意剧本，实时观察毫秒级调度、智能解钉、在线借卡与低效止损。",
  };
  window.__DEMO_TOAST_HI_RE = /(\d+\.\d+\s*ms|\d+\.\d+%|v\d+|9% GPU \/ 16 cores CPU|9% GPU|0 failures|0 running jobs killed|0 失败|在跑作业未中断)/g;

  const qsLang = new URLSearchParams(location.search).get("lang");
  const initLang = (qsLang === "zh" || qsLang === "en") ? qsLang : (localStorage.dash_lang || "en");
  window.__LANG = initLang;
  document.documentElement.lang = initLang === "zh" ? "zh-CN" : "en";

  const EXACT = new Map([
    ["资源日报", "Daily resource report"],
    ["主导航", "Main navigation"],
    ["机器实时状态", "Live state of the machines"],
    ["当前页目录", "On this page"],
    ["调整左栏宽度", "Resize the sidebar"],
    ["这张卡的选卡优先级", "Priority of this GPU"],
    ["让卡阈值滑块", "Yield threshold"],
    ["超出卡让卡阈值", "Yield threshold for excess GPUs"],
    ["GPU 详情", "GPU details"],
    ["机器详情", "Machine details"],
    ["· 低效", "· low efficiency"],
    ["低效卡时", "Low-efficiency GPU·h"],
    ["低效（按线）", "Low efficiency (by line)"],
    ["告警（按线）", "Alerts (by line)"],
    ["CPU 空余", "CPU free"],
    ["核时", "core·h"],
    ["窗口内无本池卡时", "No pool GPU-hours in window"],
    ["算力面板", "x-sched"],
    ["算力与任务卡", "x-sched · GPU/CPU Compute Panel"],
    ["连接中", "Connecting"],
    ["更新中…", "Updating…"],
    ["总览", "Overview"],
    ["时间线", "Timeline"],
    ["用卡规则", "Policy & Rules"],
    ["调度核心", "Scheduler Core"],
    ["全部", "All"],
    ["全池", "All Pool"],
    ["趋势范围", "Window"],
    ["切换主题", "Theme"],
    ["实时指标", "Live Metrics"],
    ["趋势", "Trends"],
    ["任务卡", "Task Cards"],
    ["队列", "Queue"],
    ["机器", "Machines"],
    ["告警", "Alerts"],
    ["显存 · 我们在用", "VRAM · Ours"],
    ["GPU 利用率", "GPU Utilization"],
    ["GPU 利用率 %", "GPU Util %"],
    ["显存占用 %", "VRAM Used %"],
    ["我们的显存 GiB", "Our VRAM GiB"],
    ["CPU %", "CPU %"],
    ["在跑作业数", "Running Jobs"],
    ["可放空卡", "Free GPUs"],
    ["空闲卡", "Idle GPUs"],
    ["作业", "Jobs"],
    ["浪费卡时（今日）", "Wasted GPU·h (Today)"],
    ["效率统计未就绪（hub 每 60 s 刷新）", "Goodput stats pending (refreshes every 60s)"],
    ["点右上角“告警”查看", "Click Alerts (top right) to inspect"],
    ["自动", "Auto"],
    ["1 秒", "1s"],
    ["10 秒", "10s"],
    ["1 分", "1m"],
    ["10 分", "10m"],
    ["30 分", "30m"],
    ["1 小时", "1h"],
    ["30 分钟", "30m"],
    ["6 小时", "6h"],
    ["24 小时", "24h"],
    ["7 天", "7d"],
    ["30 天", "30d"],
    ["当前", "Now"],
    ["区间平均", "Avg"],
    ["峰值", "Peak"],
    ["空闲卡时", "Idle GPU·h"],
    ["缺测", "—"],
    ["缺测留空 · 空闲卡时仅累计有观测时段", "Gaps left blank · Idle GPU·h counts observed intervals only"],
    ["未归线", "Unassigned"],
    ["其他", "External"],
    ["他人", "Others"],
    ["我", "Ours"],
    ["剩", "Free"],
    ["内存", "RAM"],
    ["总 —", "Total —"],
    ["本机", "Local"],
    ["公司", "Shared"],
    ["共享集群共享", "Shared Cluster"],
    ["付费", "On-Demand"],
    ["资源与排队", "Resources & Queue"],
    ["未开 · 按需", "Stopped · On-Demand"],
    ["按需开机 · L4", "On-Demand · L4"],
    ["按需开机 · A100", "On-Demand · A100"],
    ["会话", "Sessions"],
    ["余额", "Balance"],
    ["最近到期", "Next Expiry"],
    ["额度与到期", "Quota & Expiry"],
    ["消耗曲线", "Burn Curve"],
    ["所有机器", "All Hosts"],
    ["没有这一类作业", "No jobs in this filter"],
    ["一切正常", "All healthy"],
    ["节点在跑", "Running"],
    ["节点排队", "Queued"],
    ["未排定队列作业", "Unscheduled queued jobs"],
    ["历史未定位记录", "Historical unlocated records"],
    ["Colab：", "Cloud: "],
    ["会话在跑", " active"],
    ["张 · 可用", " GPUs · usable"],
    ["· 借出", "· lent"],
    ["· 停用", "· off"],
    ["资源冲突按公平份额分配：各线有保底，空闲可借，需要时归还", "Contended GPUs use fair-share weights: guaranteed base share, idle GPUs borrowed & returned on demand."],
    ["没有这一类任务卡", "No task cards in this view"],
    ["没有排队作业", "No queued jobs"],
    ["没有等待作业", "No waiting jobs"],
    ["暂无数据", "No data"],
    ["不可放", "Held"],
    ["等资源", "Waiting resource"],
    ["等资源（不可放）", "Waiting Resource"],
    ["等依赖", "Waiting Dep"],
    ["空闲 · 等派作业", "Idle · Ready"],
    ["空闲", "Idle"],
    ["空", "Idle"],
    ["在用", "Busy"],
    ["借出", "Lent"],
    ["停用", "Off"],
    ["可用", "Usable"],
    ["借出给别人", "Lend to teammate"],
    ["可用显卡", "GPU Access"],
    ["机器与显卡", "Machines & GPUs"],
    ["共享与让卡", "Sharing & Yield"],
    ["红线与共享规则", "Hard Limits & Sharing"],
    ["核心规则", "Core Limits"],
    ["档位与参数", "Profiles & Params"],
    ["保底卡", "Base Cards"],
    ["与他人同卡", "Co-locate Cap"],
    ["超出保底让卡", "Excess Yield"],
    ["不让卡", "No yield"],
    ["只用空卡", "Empty only"],
    ["温润如玉", "Gentle"],
    ["中庸之道", "Balanced"],
    ["饿虎扑食", "Greedy"],
    ["全部收敛", "All Gentle"],
    ["全部正常", "All Balanced"],
    ["全部激进", "All Greedy"],
    ["激进", "Greedy"],
    ["正常", "Balanced"],
    ["收敛", "Gentle"],
    ["重载", "Reload"],
    ["回滚", "Rollback"],
    ["撤销", "Reset"],
    ["应用", "Apply"],
    ["完成", "Done"],
    ["取消", "Cancel"],
    ["确认应用", "Confirm Apply"],
    ["关闭", "Close"],
    ["刷新", "Refresh"],
    ["全部已读", "Mark all read"],
    ["静音 5 分", "Mute 5m"],
    ["预测", "Forecast"],
    ["现在", "Now"],
    ["此刻", "Now"],
    ["‹ 前移", "‹ Earlier"],
    ["后移 ›", "Later ›"],
    ["全部线", "All Lines"],
    ["显示他人任务", "Show Others"],
    ["隐藏全空车道", "Hide Idle Lanes"],
    ["窗口汇总", "Window Summary"],
    ["时间窗口", "Time Window"],
    ["重置缩放", "Reset Zoom"],
    ["机器 / 车道", "Machine / Lane"],
    ["窗口统计", "Window Stats"],
    ["Colab 历史会话", "Cloud Session History"],
    ["按显存", "By VRAM"],
    ["不限", "∞"],
    ["Colab", "Cloud"],
    ["单卡 ≤", "Per-GPU ≤"],
    ["单卡显存 ≤", "Per-GPU VRAM ≤"],
    ["同时启动 ≤", "Max concurrent starts ≤"],
    ["其余机器同时启动 ≤", "Other hosts concurrent starts ≤"],
    ["余量", "Margin"],
    ["核", "cores"],
    ["预留", "Reserve"],
    ["启动间隔", "Start gap"],
    ["叠放", "Stack"],
    ["同时最多", "Max active"],
    ["张", "GPUs"],
    ["个", ""],
    ["小时", "h"],
    ["分钟", "min"],
    ["分钟内", "min window"],
    ["个作业", "jobs"],
    ["启动后", "within"],
    ["秒内失败", "s fail"],
    ["停派", "pause"],
    ["次后隔离", "fails -> isolate"],
    ["隔离", "Isolate"],
    ["连续失败", "Consecutive fails"],
    ["分钟后试探", "min probe"],
    ["在跑", "running"],
    ["未处理", "unread"],
    ["证据与处理记录", "Evidence & action history"],
    ["暂无处理记录", "No actions recorded yet"],
    ["等待调度器支持", "Waiting for scheduler"],
    ["点显卡设 可用 / 借出 / 停用；带蓝点的是改过档位默认值的项", "Click any GPU to set Usable / Lent / Off; blue dot marks overridden defaults"],
    ["每台机器各自设置；虚线方块是借出/停用的卡，点它可改状态", "Configured per host; dashed squares are lent/off GPUs (click to edit)"],
    ["实心为保底卡，有人来也不让；空心按右边的让卡规则处理；虚线为借出/停用，不计入。点实心/空心方块设张数", "Solid = guaranteed base GPUs; hollow = excess (yields per slider); dashed = lent/off. Click to adjust"],
    ["别人的进程利用率低于这个值，才把我们的作业叠到同一张卡上（按机器当前档位保存）", "Only co-locate with external workloads when their GPU util stays below this threshold"],
    ["保底之外的卡上有别人进程、且整卡显存超过这个比例时，按最新启动的作业逐个让出，作业回队重排", "When external users need an excess GPU above this VRAM %, gracefully yield our newest resumable job back to queue"],
    ["这里的数值都写在规则里，改完点底部“应用”生效", "All parameters below are stored in policy.json; click Apply at the bottom to commit"],
    ["机器硬上限", "Host Hard Caps"],
    ["任何档位、任何作业都不超过；空 = 不限（只受机器本身容量限制）", "Never exceeded by any profile or job; blank = unlimited (hardware capacity only)"],
    ["业务线权重", "Line Fair-Share Weights"],
    ["多条线抢同一批卡时按权重分；默认都是 1", "Contested GPUs are split proportionally by line weight (default 1.0)"],
    ["业务线不去的机器", "Line Host Exclusions"],
    ["点亮的机器，这条线的新作业不会派过去（已在跑的不动）", "Highlighted hosts are excluded for new jobs from that line (running jobs stay untouched)"],
    ["存储组错开启动", "Storage-Group Staggered Starts"],
    ["点亮的组，同一线需要数据的新作业依次启动；机器共用存储时合并计时，只影响新派发", "Stagger data-loading startups across highlighted shared-storage groups"],
    ["忙卡叠放", "Co-Location / Packing Gate"],
    ["卡上已有我们的作业时，双方都声明可叠放（packable）且每个都小于上限才再放；上限取“固定值”和“比例 × 整卡显存”中较大的，大卡（如 H200）自动放宽", "Co-locate two packable jobs only when each stays below max(fixed GiB, fraction × card VRAM)"],
    ["每个作业 <", "Per-job <"],
    ["或整卡的", "or card %"],
    ["还没测出速度时同卡最多", "Max per GPU before throughput calibrated"],
    ["主机内存", "Host RAM Admission Guard"],
    ["派发前看机器剩余内存（容器按 cgroup 限额算）：可用 − 保留 − 在跑作业还会涨的部分，放不下新作业就不派（HOST_MEMORY）。作业用 host_mem_gib 声明峰值；没声明按同名/同族历史实测峰值估，再没有用默认值", "Checks free host/cgroup RAM before dispatch (free − reserve − headroom) using declared or historical family peak"],
    ["开关（1 开 0 关）", "Enabled (1=on, 0=off)"],
    ["至少保留", "Min reserve"],
    ["或限额的", "or cap %"],
    ["未声明且无历史按", "Default if unknown"],
    ["历史峰值加", "Historical peak margin"],
    ["共享集群预约", "Shared Cluster Booking"],
    ["预约守护按需订卡、空闲退订；两项都是账号层面的限制", "On-demand acquire/release booking guard (account-level limits)"],
    ["账号同时最多", "Max concurrent GPUs"],
    ["单次预约最长", "Max single booking"],
    ["投递", "Dispatch Concurrency & Circuit Breaker"],
    ["每台机器一次只处理一个请求，同时启动的作业太多会超时；连续多次派不上去就暂停往这台机器派，过一段时间再试一个，成功即恢复", "Caps concurrent job launches per host and temporarily isolates hosts after consecutive dispatch failures"],
    ["连环秒退", "Fast-Fail Circuit Breaker"],
    ["同一计划在同一台机器上接连启动即失败（多半是依赖的数据或服务不在了），就停止往这台机器派它的其余作业；两台以上都这样就整体暂停。只停派，不取消、不重试，并告警给业务线。次数填 0 关闭", "Halts dispatch to a host (or globally across 2+ hosts) when a plan crashes repeatedly right after launch; alerts line without cancelling"],
    ["失败原因重试", "Failure-Aware Auto-Retry"],
    ["作业失败时只看本次的日志判原因，按顺序第一条命中生效：基础设施类（中继/沙箱拒连、ssh 断、CUDA 初始化、节点重启）原名有限次重试，窗口内达到次数就停；确定性错误（缺模块、语法、缺文件、断言、显存不足）直接停。停的时候告警给业务线。分不清是不是本次输出时不重试", "Classifies current-attempt logs: retries transient infra faults (relay/CUDA init/reboot) up to budget; stops immediately on deterministic errors (ImportError/OOM/assert)"],
    ["总开关", "Master switch"],
    ["已关闭", "Disabled"],
    ["已开启", "Enabled"],
    ["大作业防饿死", "Large-Job Anti-Starvation"],
    ["不能抢占的机器（vol）上，不能叠放的大作业等太久时，挑一张最快空出来的卡先留给它：卡上作业照常跑完，只是不再往这张卡放新作业。等待填 0 关闭", "Reserves the soonest-draining GPU for waiting large non-packable jobs on non-preemptive hosts; 0 disables"],
    ["等待超过", "Wait threshold"],
    ["预留最长", "Max reserve"],
    ["每台同时", "Per host max"],
    ["GPU 平均", "Avg GPU"],
    ["显存占用", "VRAM Used"],
    ["物理空闲", "Free VRAM"],
    ["今日空闲卡时", "Idle GPU·h Today"],
    ["近 1h 完成", "Done (1h)"],
    ["吞吐", "Throughput"],
    ["最近 ETA", "Next ETA"],
    ["正在载入", "Loading"],
    ["载入中", "Loading"],
    ["进行中", "Running"],
    ["受阻", "Blocked"],
    ["已完成", "Completed"],
    ["备注", "Note"],
    ["立即停止", "Evict now"],
    ["选卡优先级", "Card priority"],
    ["历史窗口", "History"],
    ["三档参数", "Profile Presets"],
    ["最近发生了什么", "Recent Events"],
    ["接下来的排期", "Upcoming Schedule"],
    ["原始日志", "Raw Logs"],
    ["折叠侧栏", "Collapse sidebar"],
    ["未定位", "Unlocated"],
    ["未调度", "Unscheduled"],
    ["物理显存", "Physical VRAM"],
    ["我们的显存", "Our VRAM"],
    ["整机内存", "Host RAM"],
    ["整机 CPU", "Host CPU"],
    ["磁盘", "Disk"],
    ["线", "Line"],
    ["卡名", "Card"],
    ["状态", "Status"],
    ["阶段", "Stage"],
    ["健康", "Health"],
    ["下一步", "Next"],
    ["更新", "Updated"],
    ["作业名", "Job"],
    ["位置", "Host"],
    ["显存", "VRAM"],
    ["开始", "Started"],
    ["进度", "Progress"],
    ["原因", "Reason"],
    ["优先级", "Priority"],
    ["需求", "Resources"],
    ["预计开始", "Est. Start"],
    ["已等", "Waited"],
    ["按进程属主精确统计", "Exact per-PID attribution"],
    ["进程归属实测", "Exact PID attribution"],
    ["拖动调整左栏宽度；双击恢复默认", "Drag to resize sidebar; double-click to reset"],
    ["向左平移四分之一窗口", "Pan earlier by 25% window"],
    ["重置到此刻实时视角", "Jump back to live Now"],
    ["向右平移四分之一窗口", "Pan later by 25% window"],
    ["共享机器上的他人进程", "External users' processes on shared nodes"],
    ["点击定位，拖拽左右手柄放缩，拖动窗体平移", "Click to jump, drag handles to zoom, drag body to pan"],
    ["拖拽左边界放缩时间", "Drag left handle to zoom"],
    ["拖拽右边界放缩时间", "Drag right handle to zoom"],
    ["搜索作业 / 事件", "Search jobs / events"],
    ["机器说明，点击修改", "Host note (click to edit)"],
    ["单卡显存上限（GiB）", "Per-GPU VRAM cap (GiB)"],
    ["每卡留给波动的显存余量（GiB）", "Per-GPU VRAM fluctuation margin (GiB)"],
    ["CPU 上限（核）", "CPU limit (cores)"],
    ["给他人预留的 CPU（核）", "CPU cores reserved for external users"],
    ["相邻两次启动的最小间隔（秒）", "Minimum gap between job starts (s)"],
    ["每卡叠放：按显存装得下多少放多少", "Packing: fit as many jobs as VRAM permits"],
    ["这台机器同时最多占几张卡；空 = 不限", "Max GPUs used simultaneously on this host; blank = unlimited"],
    ["最近30分钟利用率（15秒均值）", "Last 30m GPU util (15s avg)"],
    ["1 秒只在 30m/1h 可选；拖选放大到 1 h以内即启用", "1s resolution available at 30m/1h windows"],
    ["1 秒只在 30m/1h 可选；拖选放大到 1 h以内即不可用", "1s resolution available at 30m/1h windows"],
    ["1 秒只在 30m/1h 可选；拖选放大到 1 h以内即可用", "1s resolution available at 30m/1h windows"],
    ["仅累计有观测时段：我们可用、10秒均值利用率<15%且无我们作业；缺测不补零。", "Counts observed periods only: usable GPU, 10s avg util <15%, and none of our jobs running."],
    ["未归线：当前没有", "Unassigned: none currently"],
  ]);

  const PATTERNS = [
    [/^实时 · (\d+) 秒 · (.+)$/, "Live · $1s · $2"],
    [/^实时 · (\d+) 秒$/, "Live · $1s"],
    [/^(\d+)\s*\/\s*(\d+)\s*台在线$/, "$1 / $2 online"],
    [/^(\d+)\s*台\s*\+\s*Colab$/, "$1 hosts + Cloud"],
    [/^更新于\s*(.+)$/, "Updated $1"],
    [/^他人\s*([\d.]+)\s*·\s*空闲\s*([\d.]+)\s*GiB$/, "Others $1 · Free $2 GiB"],
    [/^≥50% 的卡\s*(\d+)\s*\/\s*(\d+)\s*·\s*CPU\s*([\d.]+)%$/, "≥50% util: $1/$2 GPUs · CPU $3%"],
    [/^≥50% 的卡\s*(\d+)\s*\/\s*(\d+)\s*·\s*CPU\s*缺测$/, "≥50% util: $1/$2 GPUs · CPU –"],
    [/^最大空块\s*([\d.]+)\s*GiB$/, "Largest free block $1 GiB"],
    [/^\/\s*(\d+)\s*张$/, "/ $1 GPUs"],
    [/^待调度\s*(\d+)\s*·\s*等依赖\s*(\d+)$/, "$1 queued · $2 waiting dep"],
    [/^失败\s*([\d.]+)\s*·\s*淘汰\s*([\d.]+)\s*·\s*叠放\s*([\d.]+)\s*·\s*空闲\s*(.+)$/, "fail $1 · cancel $2 · stack $3 · idle $4"],
    [/^失败\s*([\d.]+)\s*·\s*淘汰\s*([\d.]+)\s*·\s*叠放\s*([\d.]+)$/, "fail $1 · cancel $2 · stack $3"],
    [/^共\s*(\d+)\s*张\s*·\s*可用\s*(\d+)\s*·\s*借出\s*(\d+)\s*·\s*停用\s*(\d+)$/, "$1 GPUs · $2 usable · $3 lent · $4 off"],
    [/^待应用\s*(\d+)\s*项\s*·\s*规则\s*v(\d+)\s*·\s*生效\s*(.+)$/, "$1 pending · policy v$2 · active $3"],
    [/^待应用\s*(\d+)\s*项(.*)$/, "$1 pending$2"],
    [/^应用全部（(\d+)）$/, "Apply all ($1)"],
    [/^(\S+) 高级参数$/, "$1: advanced settings"],
    [/^(\S+) CPU 保底$/, "$1: guaranteed CPU"],
    [/^(\S+) CPU 上限$/, "$1: CPU limit"],
    [/^(\S+) 预留他人$/, "$1: reserved for others"],
    [/^共享集群预约: 同时 ≤(.*) 张，单次 ≤(.*) 小时$/, "Shared cluster booking: at most $1 GPUs at a time, $2 h each"],
    [/^已生效\s*·\s*版本\s*(\d+)\s*·\s*(.+)$/, "Applied · rev $1 · $2"],
    [/^我们\s*([\d.]+%)\s*·\s*空闲\s*([\d.]+)\s*h$/, "ours $1 · idle $2 h"],
    [/^我们\s*([\d.]+%)$/, "ours $1"],
    [/^每卡\s*(\d+)\s*小时$/, "$1h / GPU"],
    [/^每卡\s*(.+)$/, "$1 / GPU"],
    [/^排队\s*(\d+)\s*·\s*空闲卡\s*(\d+)$/, "queued $1 · idle GPUs $2"],
    [/^排队\s*(\d+)\s*·\s*空闲\s*(\d+)\s*·\s*未开\s*(\d+)$/, "queued $1 · idle $2 · stopped $3"],
    [/^(\d+)\s*张\s*·\s*(\d+)\s*张\s*BLOCKED$/, "$1 cards · $2 blocked"],
    [/^(\d+)分(\d+)秒$/, "$1m $2s"],
    [/^(\d+)小时(\d+)分$/, "$1h $2m"],
    [/^(\d+)\s*分$/, "$1m"],
    [/^(\d+)\s*秒$/, "$1s"],
    [/^(.+ · \d+)\s*分(\s*· .+)$/, "$1m$2"],
    [/^(.+ · \d+)\s*秒(\s*· .+)$/, "$1s$2"],
    [/^Colab：(\d+)\s*会话在跑$/, "Cloud: $1 active session"],
    [/^(\d+)\s*会话在跑$/, "$1 active"],
    [/^节点在跑\s*(\d+)$/, "Running $1"],
    [/^节点排队\s*(\d+)$/, "Queued $1"],
    [/^(\d+)\s*·\s*等资源\s*(\d+)\s*·\s*等依赖\s*(\d+)$/, "$1 total · $2 held/res · $3 waiting dep"],
    [/^节点在跑\s*(\d+)$/, "Running $1"],
    [/^节点排队\s*(\d+)$/, "Queued $1"],
    [/^(\d+)\s*台不可放\s*·\s*(.+)$/, "Held ($1 host) · $2"],
    [/^(\d+)\s*\/\s*(\d+)\s*槽$/, "$1 / $2 slots"],
    [/^会话\s*(\d+)$/, "Sessions $1"],
    [/^(\d+)\s*会话$/, "$1 session"],
    [/^Colab：(\d+)\s*会话在跑$/, "Cloud: $1 active session"],
    [/^未排定队列作业\s*(\d+)$/, "Unscheduled queued jobs: $1"],
    [/^历史未定位记录\s*(\d+)$/, "Historical unlocated records: $1"],
    [/^([\d.]+)\s*核时$/, "$1 core·h"],
    [/^(\d+)\s*核$/, "$1 cores"],
    [/^(\d+)\s*个作业$/, "$1 jobs"],
    [/^(\d+)\s*张卡$/, "$1 GPUs"],
    [/^(\d+)\s*张借出\/停用，不计入；点虚线方块可改状态$/, "$1 lent/off (excluded); click dashed pip to edit"],
    [/^让卡已关：其余\s*(\d+)\s*张现在也不会让$/, "Yield off: remaining $1 GPUs won't yield"],
    [/^已用\s*([\d.]+)\s*\/\s*([\d.]+)\s*GiB$/, "Used $1 / $2 GiB"],
    [/^空余\s*([\d.]+)\s*GiB$/, "Free $1 GiB"],
    [/^空闲\s*([\d.]+)\s*GiB$/, "Free $1 GiB"],
    [/^我们\s*([\d.]+)\s*GiB$/, "Ours $1 GiB"],
    [/^剩\s*≈?(.+)$/, "ETA $1"],
    [/^队列\s*(\d+)\s*·\s*等资源\s*(\d+)\s*·\s*等依赖\s*(\d+)$/, "Queue $1 · Waiting resource $2 · Waiting dep $3"],
    [/^任务卡\s*(\d+)\s*张\s*·\s*(\d+)\s*张\s*BLOCKED$/, "Task Cards $1 · $2 blocked"],
    [/^(\d+)\s*台在线$/, "$1 online"],
    [/^等上游：(.+)$/, "Waiting upstream: $1"],
    [/^已放\s*(\d+)$/, "Placed $1"],
    [/^余额\s*([\d.]+)\s*CU$/, "Balance $1 CU"],
    [/^([\d.]+)\s*CU\/h\s*·\s*余额\s*([\d.]+)\s*CU$/, "$1 CU/h · Bal $2 CU"],
    [/^时间窗口\s*(.+)$/, "Window $1"],
    [/^(\d+)\s*秒前$/, "$1s ago"],
    [/^(\d+)\s*分前$/, "$1m ago"],
    [/^([\d.]+)\s*小时前$/, "$1h ago"],
    [/^1秒采样流；距上次收到数据\s*(.+)$/, "1s stream · last packet $1 ago"],
    [/^(.+) GPU(\d+) · 在用$/, "$1 GPU$2 · Busy"],
    [/^(.+) GPU(\d+) · 借出(.*)$/, "$1 GPU$2 · Lent$3"],
    [/^(.+) GPU(\d+) · 停用(.*)$/, "$1 GPU$2 · Off$3"],
    [/^(.+) GPU(\d+) · 空闲$/, "$1 GPU$2 · Idle"],
    [/^业务线权重：(.+)（在下方“核心规则”里改）(.*)$/, "Line fair-share weights: $1 (edit under Core Limits below). "],
    [/^(.+)\s+(\d+)\s*作业$/, "$1 · $2 job(s)"],
    [/^xcluster 面板：.+$/, "x-sched panel: job spans from Hub attempts; GPU utilization sampled every 10s/1m"],
    [/^发给调度 agent；.+$/, "Send command to scheduler agent (Enter to send)"],
    [/^空闲\s*\/\s*观测\s*([\d.]+)\s*h$/, "idle / observed $1h"],
    [/^当前有\s*(\d+)\s*个?作业，受影响清单以调度器预检为准\s*·\s*等待调度器字段：完成时间影响$/, "$1 job(s) on this GPU now; the scheduler's pre-check decides which are affected"],
    [/^当前有\s*(\d+)\s*个?作业，受影响清单以调度器预检为准\s*·?\s*$/, "$1 job(s) on this GPU now; the scheduler's pre-check decides which are affected"],
    [/^等待调度器字段：各线截止作业完成时间影响暂不可用$/, "Per-line deadline impact: not reported by the scheduler yet"],
    [/^等待调度器字段：完成时间影响$/, "Completion-time impact: not reported by the scheduler yet"],
  ];

  function trMultiLine(str) {
    if (!str || !/[\u4e00-\u9fff]/.test(str)) return str;
    if (str.includes("\n")) {
      return str.split("\n").map(tr).join("\n");
    }
    const trimmed = str.trim();
    if (EXACT.has(trimmed)) return str.replace(trimmed, EXACT.get(trimmed));
    for (const [re, rep] of PATTERNS) {
      if (re.test(trimmed)) return str.replace(trimmed, trimmed.replace(re, rep));
    }
    // Safe multi-word phrases only (never replace isolated 1-char CJK like 分/秒/核/个)
    let out = str;
    for (const [zh, en] of [
      ["全池所有已观测物理卡及已开机 Colab VM，与显存KPI同一分母", "All observed physical GPUs + active cloud VMs"],
      ["10秒均值 · 每秒刷新", "10s avg · 1s refresh"],
      ["（紫，作业池作业实测）", " (ours, measured) "],
      ["（灰纹）", " (others) "],
      ["（底轨）", " (free) "],
      ["（紫）统计中", " (ours) measuring"],
      ["点击打开「磁盘占用」详情", "Click to open disk breakdown"],
      ["温润如玉（收敛）", "Gentle (conservative)"],
      ["中庸之道（正常）", "Balanced (default)"],
      ["饿虎扑食（激进）", "Greedy (aggressive)"],
      ["显存、CPU、卡数按可用卡与物理上限推导", "VRAM, CPU & card limits derived from usable GPUs"],
      ["与他人同卡", "Co-locate cap"],
      ["按显存", "By VRAM"],
      ["启动间隔", "Start gap"],
      ["单卡显存", "Per-GPU VRAM"],
      ["利用率", "Util"],
      ["按需", "On-Demand"],
      ["开着", "active"],
      ["未开", "stopped"],
      ["等派作业", "ready"],
      ["空闲卡", "idle GPUs"],
      ["节点在跑", "Running"],
      ["节点排队", "Queued"],
      ["会话在跑", " active"],
      ["Colab：", "Cloud: "],
      ["张 · 可用", " GPUs · usable"],
      ["· 借出", "· lent"],
      ["· 停用", "· off"],
      ["在跑", "running"],
      ["排队", "queued"],
      ["空闲", "idle"],
      ["可用", "usable"],
      ["借出", "lent"],
      ["停用", "off"],
      ["我们", "ours"],
      ["他人", "others"],
      ["剩余", "free"],
      ["内存", "RAM"],
      ["磁盘", "Disk"],
      ["余额", "Balance"],
      ["显存", "VRAM"],
      ["余量", "Margin"],
      ["叠放", "Stack"],
      ["单卡", "Per-GPU"],
      ["未知", "unknown"],
      ["离线", "offline"],
      ["连不上", "unreachable"],
      ["总 ", "Total "],
      ["共 ", "Total "],
      [" 槽", " slots"],
      [" 核", " cores"],
      [" 作业", " jobs"],
      [" 个", ""],
      [" · 空 ", " · free "],
    ]) {
      if (out.includes(zh)) out = out.split(zh).join(en);
    }
    return out;
  }

  function tr(str) { return trMultiLine(str); }

  const origText = new WeakMap();
  const lastEn = new WeakMap();
  const origAttr = new WeakMap();
  const lastAttrEn = new WeakMap();

  function applyNode(node) {
    if (node.nodeType === 3) {
      const p = node.parentNode;
      if (!p || p.tagName === "SCRIPT" || p.tagName === "STYLE") return;
      if (p.id === "lang-toggle") return;
      const cur = node.nodeValue || "";
      if (window.__LANG === "en") {
        if (/[\u4e00-\u9fff]/.test(cur)) {
          origText.set(node, cur);
          const dst = tr(cur);
          lastEn.set(node, dst);
          if (dst !== cur) node.nodeValue = dst;
        } else if (cur === "Colab") {
          origText.set(node, cur);
          lastEn.set(node, "Cloud");
          node.nodeValue = "Cloud";
        } else if (lastEn.has(node) && cur !== lastEn.get(node)) {
          // App replaced this reused text node with fresh non-CJK text (e.g. tab switch)
          origText.delete(node);
          lastEn.delete(node);
        }
      } else if (origText.has(node)) {
        if (!lastEn.has(node) || cur === lastEn.get(node)) {
          const prev = origText.get(node);
          if (cur !== prev) node.nodeValue = prev;
        } else {
          origText.delete(node);
          lastEn.delete(node);
        }
      }
      return;
    }
    if (node.nodeType !== 1 || node.tagName === "SCRIPT" || node.tagName === "STYLE") return;
    for (const attr of ["title", "placeholder", "aria-label"]) {
      const v = node.getAttribute(attr);
      if (!v) continue;
      if (node.id === "lang-toggle") continue;
      let map = origAttr.get(node);
      if (!map) { map = {}; origAttr.set(node, map); }
      let emap = lastAttrEn.get(node);
      if (!emap) { emap = {}; lastAttrEn.set(node, emap); }
      if (window.__LANG === "en") {
        if (/[\u4e00-\u9fff]/.test(v)) {
          map[attr] = v;
          const dst = tr(v);
          emap[attr] = dst;
          if (dst !== v) node.setAttribute(attr, dst);
        } else if (emap[attr] && v !== emap[attr]) {
          delete map[attr];
          delete emap[attr];
        }
      } else if (map[attr] && (!emap[attr] || v === emap[attr]) && v !== map[attr]) {
        node.setAttribute(attr, map[attr]);
      }
    }
    for (const ch of node.childNodes) applyNode(ch);
  }

  // sweep() runs again after each change of the page, so it must not write a text that is already there
  const setText = (el, text) => { if (el && el.textContent !== text) el.textContent = text; };

  let scheduled = false;
  function sweep() {
    scheduled = false;
    const root = document.getElementById("root") || document.body;
    if (root) applyNode(root);
    setText(document.getElementById("lang-toggle"), window.__LANG === "en" ? "中文" : "EN");
    setText(document.querySelector(".brand .txt"), "x-sched");
    const brandWrap = document.querySelector(".brand");
    if (brandWrap && !brandWrap.dataset.xschedLogo) {
      brandWrap.dataset.xschedLogo = "1";
      const oldSvg = brandWrap.querySelector("svg");
      if (oldSvg) {
        oldSvg.outerHTML = '<svg width="20" height="20" viewBox="0 0 64 64" aria-hidden="true"><defs><linearGradient id="xsG" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#4c9aff"/><stop offset="100%" stop-color="#199e70"/></linearGradient></defs><rect x="2" y="2" width="60" height="60" rx="15" fill="#141a24" stroke="#2c384b" stroke-width="2.5"/><path d="M16 18 L32 32 L16 46" fill="none" stroke="url(#xsG)" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/><path d="M48 18 L32 32 L48 46" fill="none" stroke="#f0f6fc" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/><circle cx="32" cy="32" r="4.8" fill="#ff8a4c"/></svg>';
      }
      if (!brandWrap.querySelector(".xsched-ver")) {
        const tag = document.createElement("span");
        tag.className = "xsched-ver";
        tag.textContent = "v" + String(((window.__DASH_CONFIG || {}).app_version || "3").split(".").slice(0, 2).join("."));
        brandWrap.appendChild(tag);
      }
    }
    setText(document.querySelector("title"), window.__LANG === "en" ? "x-sched · GPU/CPU Compute Panel" : "x-sched · 算力调度面板");
  }

  function scheduleSweep() {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(sweep);
  }

  window.__setLang = (lang) => {
    window.__LANG = lang === "zh" ? "zh" : "en";
    localStorage.dash_lang = window.__LANG;
    document.documentElement.lang = window.__LANG === "zh" ? "zh-CN" : "en";
    const url = new URL(location.href);
    url.searchParams.set("lang", window.__LANG);
    history.replaceState(null, "", url.toString());
    if (typeof window.__demoBarRefresh === "function") window.__demoBarRefresh();
    sweep();
    if (typeof Ut === "function") try { Ut(); } catch {}
  };

  function boot() {
    if (!document.getElementById("i18n-zh-css")) {
      const st = document.createElement("style");
      st.id = "i18n-zh-css";
      st.textContent =
        ':root[lang="zh-CN"] .gchip[data-state="use"] .g::after{content:"可用"}' +
        ':root[lang="zh-CN"] .gchip[data-state="lent"] .g::after{content:"借出"}' +
        ':root[lang="zh-CN"] .gchip[data-state="off"] .g::after{content:"停用"}';
      document.head.appendChild(st);
    }
    const foot = document.querySelector(".side-foot");
    if (foot && !document.getElementById("lang-toggle")) {
      const b = document.createElement("button");
      b.className = "btn";
      b.id = "lang-toggle";
      b.title = "Switch English / 中文";
      b.onclick = () => window.__setLang(window.__LANG === "en" ? "zh" : "en");
      const themeBtn = document.getElementById("theme");
      if (themeBtn) themeBtn.after(b);
      else foot.prepend(b);
    }
    sweep();
    const obs = new MutationObserver(scheduleSweep);
    obs.observe(document.getElementById("root") || document.body, { childList: true, subtree: true, characterData: true });
    setInterval(() => { if (!document.hidden && window.__LANG === "en") sweep(); }, 1000);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
