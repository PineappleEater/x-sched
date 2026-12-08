"""xkernel 求解器：纯函数。solve(snapshot, now) -> [Decision]；不碰文件、数据库、网络、时钟，同输入同输出。"""
from __future__ import annotations
import collections, heapq, math, re
from .schema import Req, Decision
_COARSE_RE = re.compile(r'((?:^|(?<=-))(?:p\d+r\d+|v\d+(?:\.\d+)?|r\d+)(?=-|$))|\d+', re.I)

DEFAULTS = dict(pack=0.92, pack_sm=2.0, preempt_tries=4, w_cap=4.0, min_rem_s=60.0, bw=10e6, measure_after_s=180.0, margin=1.15,
                kill_nonresumable=False, allow_stage=False,
                preempt_only_filler=True,
                gpu_cpu_reserve=8.0, gpu_ram_reserve=12.0,
                sm_unknown=0.5,         # 同卡负载估算：未申报/未实测算力占比的轻作业按 0.5 张卡计
                default_compute_sm=0.75,# default effective SM load for unmeasured sm=0 GPU compute jobs (train-*/eval)
                # Colab 溢出判据（compute_policy.json colab.min_gain_s / speed / upload_s 覆盖）：Colab 预计完成要比本地最早早 ≥ 600 s
                colab_min_gain_s=600.0, colab_upload_s=60.0, colab_speed={'l4': 0.5, 'a100': 1.0},
                # Colab 消耗模式（compute_policy colab.burn_mode，用户 11-18 “colab 赶紧跑起来”，472 CU 12-15 过期）：
                # 声明 requires_cap=colab 的作业不再要求“比本地早 10 分钟”，并优先放 Colab（得分 ×0.01）
                colab_burn=False,
                colab_score_mult=1.0,      # Expiry-driven urgency weight (<1.0 prioritizes Colab across all eligible jobs)
                colab_urgency=0.0,
                colab_open_a100=False,
                no_privacy_rules=False,    # Open-compute mode: disable all job/data privacy restrictions across reachable pools
                colab_relay_pool='pool:hub',   # 11-20：Colab 的 work:/work-static: 输入以该池副本为准（colab.py 在 hub-host 打包）
                # 11-19 实测叠放无收益（A800 1→4 个整卡吞吐 2.49→2.40；H200 4→7 个 4.60→4.71；L40S 叠 2 个 1.42 < 单张 4090D 1.83），
                # 重训练叠放闸门（stack_gate）：卡上已有 k≥1 个重训练时，再加一个须满足其一——
                #   a) 卡实测 util < stack_util_max（真有余量；最新作业跑满 stack_util_settle_s 后 util 才算数，避开加载期的低 util）；
                #   b) 本族在该卡型上有叠 k 与 k+1 个的吞吐样本，整卡吞吐增幅 ≥ stack_min_gain（11-19 由 0.10 提到 0.15）；
                #   c) 没有 k+1 样本（探索）：该卡最新的重训练已跑满 stack_probe_s，一次只探 +1，测到速度再走下一步。
                stack_min_gain=0.15,
                stack_heavy=True,
                heavy_sm=0.35,             # 11-19：本族实测平均 GPU 忙碌率 ≥0.35 算重训练；没有实测样本也按重训练（保守）；轻作业不受闸门限制
                stack_util_max=0.80,       # 11-19：卡实测 util < 80% 视为有余量，可再叠一个重训练
                stack_util_settle_s=180.0, # 11-19：卡上最新作业跑满 3 分钟后 util 才可信（加载数据期间 util 偏低，否则会连叠）
                stack_probe_s=600.0,       # 11-19：没有 k+1 吞吐样本时，最近一个重训练跑满 10 分钟（测出速度）才再叠一个
                crit_w=1.0,                # 11-19 关键路径：排队优先级加成 = crit_w·log2(1+传递后代数)（数值越小越先，故从 priority 里减）；588 个评测等上游训练
                crit_solo=5,               # 11-19：后代 ≥5 的重训练不与其他重训练同卡（关键路径跑满速）
                # 11-20 04:3x（vision 请求，paper 定版前最后一轮）：小作业例外——卡 ≥crit_small_card_gib、本作业与卡上已有作业都 ≤crit_small_gib 时，
                # 关键路径闸门放宽到每卡最多 crit_small_max 个（小作业瓶颈在 kernel 启动不在算力，A800 1→4 无增益的实测是大作业）；
                # 其余闸门（每轮每卡加一个、整卡作业、util/吞吐/探索期）照旧。
                crit_small_gib=16.0,
                crit_small_card_gib=70.0,
                crit_small_max=3,
                whole_frac=0.6,            # 11-19 按类型放置：train-large / llm-serve 申请 ≥0.6 卡显存 → 整卡，不与其他重训练同卡（轻作业照填）
                # 11-22（vision 报告 gpu-cluster GPU5）：卡上只有不走作业池的外部进程时，本池账上 u 全为 0、像空卡，
                # 但实测 util 全是别人的。按实测 util 放大预计时长，别把作业塞进正被外部重载的卡（实测慢到 1/8）。
                foreign_util_penalty=3.0,
                foreign_vram_gib=5.0,      # External VRAM shortfall threshold on same-host same-tier GPUs; prefer clean empty cards over foreign-occupied cards
                fill_empty=10.0,           # 11-19：eval/api 在有重训练排队的机器上，空卡（及 util 已满的在用卡）得分 ×10 → 先填有余量的在用卡
                eval_spread_gib=10.0,      # spread medium/large GPU evals to idle cards when no heavy training is queued
                colab_a100_min_gib=22.0,   # 11-18：A100（6.73 CU/h，L4 的 3.5 倍）开机条件：单个作业 >22 GiB（L4 放不下），
                colab_a100_open_gib=20.0,
                reserve_after_s=1200.0,
                quota_release_idle_s=90.0, # fast-release idle reserved slot when another ready task in the same quota_group waits on quota
                # 11-19 用户用卡优先规则：包月/自有（4v）和 win 第一优先；共享机保底卡数内次之，超出保底只在别处放不下时用。
                # 保底按“机器组”数：gpu-cluster 与 gpu-node-c 共用 4 张（同一预约额度组）。
                prime_hosts=(), host_baseline={},
                tier_shared=1.3, tier_over=3.0,
                host_mode_params={},
                line_exclude_hosts={},
                # 同机先叠已在用的卡、卡忙满了再开新卡（11-19 用户：能塞一台机器的不要分到多张卡上，方便让卡）
                open_card=2.0,
                # 11-21 用户批准：Best-Fit 软惩罚 + H200 超大卡保护（别处放得下时小作业不抢 H200，别处全满仍可溢出，不造空卡）
                big_card_gib=100.0,
                big_card_small_gib=60.0,
                big_card_penalty=2.5,
                h200_only_gib=78.0,
                h200_reserve_after_s=60.0,
                # 11-21 用户批准：单卡叠放 CPU 记账上限（防高核作业同卡堆叠把整机 CPU 打爆，如 vol GPU0 叠 4 个 16 核作业）
                # 每张卡上限 = max(card_cpu_min, (cpu_phys / 卡数) × card_cpu_mult)；仅在叠放（卡上已有作业）且已知 cpu_phys 时生效，空卡不拦
                card_cpu_min=16.0,
                card_cpu_mult=1.5,
                # 2026-11-23：纯 CPU 作业智能分流（按剩余核/RAM 占比与实测负载路由，大内存大核机优先，软保护控制面与低内存墙主机）
                cpu_control_hosts=(),
                cpu_control_pen=3.0,
                cpu_low_ram_gib=200.0,
                cpu_low_ram_pen=2.0)   # 防饿死（11-19 sm paper 关键路径 28 GiB 等不到整块显存）：未超份额的线、等满 20 分钟仍放不下的 GPU 作业，预留一张卡（不再往上叠别的作业）；>78G 只能去超大卡的作业等满 60s 即预留  # 或排队的 Colab 兼容小作业显存合计 ≥20 GiB（开机后叠 4–5 个吃满）；已开着的 A100 小作业可以随便叠
                # 其余参数说明：# 叠放：见 stack_gate（11-19 由 stack_saturated 改写）   # 每张在线 GPU 给 GPU 作业预留的 CPU 核：纯 CPU 作业不许把核吃满让 GPU 叠不进（11-18 4v 64 核被 CPU 作业占满）  # 与 v3 一致：只抢填空作业与数组 Worker（“可续跑”声明不可靠：r200 重跑因输出已存在而失败）  # 上线初期：不杀不可续跑作业（剩余时长靠自报 est_s，不可靠）
DRIVE = frozenset({'pool:drive'})
# Colab（pool:drive）护栏，2026-11-18 用户确认：只接声明 requires_cap=colab（自带 Colab 侧输入清单）的 GPU 作业；
# 预计 > 6 h 且不可续跑的不上 Colab；同一作业族首个在 Colab 稳定跑满 60 s 前不扇出第二个；同一时刻最多一台 Colab 在开机。
COLAB_CAP, COLAB_MAX_EST_S, COLAB_STABLE_S = 'colab', 6 * 3600.0, 60.0
# 11-19 自动 Colab 资格：hub 在快照里给满足条件的作业补 colab + colab_auto（判定在 hub.colab_auto_check）。
# colab_auto 的作业只是“排队溢出到 Colab”：burn 模式下不享受 Colab 优先（×0.01），本地有空卡仍先用本地。
COLAB_AUTO = 'colab_auto'
_SOFT_CAPS = frozenset({COLAB_CAP, 'a100', COLAB_AUTO})
_NOSTAGE = (0.0, ())
# 11-19 作业类型（# kind=，用户批准“按任务类型定规则”）；没声明（''）或不认识的值按旧规则
KINDS = frozenset({'train-small', 'train-large', 'eval', 'llm-serve', 'cpu', 'api'})
HEAVY_KINDS = frozenset({'train-small', 'train-large', 'llm-serve'})    # 没实测也按重训练（含打包的 train-small）
WHOLE_KINDS = frozenset({'train-large', 'llm-serve'})                   # 申请 ≥ whole_frac 卡显存：整卡
FILL_KINDS = frozenset({'eval', 'api'})                                 # 有重训练排队时先填在用卡的空余显存


def _heavy(kind, v, hsm):
    """重训练判定：train-*/llm-serve 一律重；eval/api/cpu 只有实测忙碌率 ≥ heavy_sm 才重；未声明类型：实测 ≥ heavy_sm 或没样本（保守）。"""
    if kind in HEAVY_KINDS:
        return True
    if kind in KINDS:
        return v is not None and v >= hsm
    return v is None or v >= hsm


def _max_fit(caps_asc, reqs_asc):
    """1D capacity max-matching between sorted-ascending empty-card VRAMs and pending heavy VRAM demands."""
    i = m = 0
    n = len(reqs_asc)
    for c in caps_asc:
        if i < n and reqs_asc[i] <= c + 1e-9:
            m += 1
            i += 1
    return m


def _cpu_only(s):
    """kind=cpu 永不占 GPU 槽：误报的显存/算力/独占清零，只进 CPU 槽。没有这类作业时原样返回。"""
    if not any(t.kind == 'cpu' and (t.req.vram > 0 or t.exclusive) for t in s.tasks):
        return s
    from dataclasses import replace
    fix = lambda t: replace(t, req=Req(0.0, 0.0, t.req.cpu, t.req.ram), exclusive=False) if t.kind == 'cpu' else t
    return replace(s, tasks=tuple(fix(t) for t in s.tasks))


# 脚本里出现测试/私有数据路径 → 拒收（防止作业读测试集）。11-21 18:4x 收窄：
# 原来 `^test[-_]` / `[-_]test$` 一律挡，把 sm 的卡目录 test-parity-audit、脚本 test_equiv_v1.py 也拒了
# （exp-batch-tpa-ecg-parity-v1、exp-batch-spp-equiv-v1）。代码走代码快照、不算数据；测试数据隔离另有三道：
# 数据标签（needs）、artifact 的 privacy_tier/whitelist、portable._RED。现在 test-* 只在“像数据位置”时挡——
# 带数据扩展名，或路径含数据根目录（data/、splits/、$XP_DATA、/storage 等）。
EXCLUDED = re.compile(r'(^test$|^tests$|^private$|^keys$|^\.env)', re.I)      # sealed/holdout 归 hub 的 Colab 红线与 _RED，不在提交时拒收
TESTISH = re.compile(r'(^tests?[-_]|[-_]tests?$)', re.I)
CODE_EXT = ('.py', '.sh', '.md', '.ipynb', '.gradle', '.kt', '.java', '.ts', '.tsx', '.js', '.jsx', '.xml', '.toml', '.yml', '.yaml')
DATA_EXT = ('.csv', '.tsv', '.json', '.jsonl', '.npz', '.npy', '.parquet', '.h5', '.hdf5', '.pkl', '.pt', '.pth',
            '.bin', '.mat', '.edf', '.avi', '.mp4', '.png', '.jpg')
DATA_ROOTS = ('data', 'datasets', 'splits', 'arrays', '_scratch', 'raw', 'processed', '$XP_DATA', '/storage',
              '/data', '/mnt')


def excluded_seg(tok):
    """路径 token → 命中的危险段（没有返回 ''）。严格段（tests/holdout/sealed/private/keys/.env）一律挡；
    test-* 只在像数据位置时挡，见 EXCLUDED 上方注释。"""
    dataish = tok.endswith(DATA_EXT) or any(s.lower() in DATA_ROOTS for s in tok.split('/'))
    for p in tok.split('/'):
        if not p:
            continue
        if EXCLUDED.search(p):
            return p
        if TESTISH.search(p) and not tok.endswith(CODE_EXT) and dataish:
            return p
    return ''


def demand(req: Req, age_s: float, samples: dict | None, P=DEFAULTS) -> Req:
    """D(family, tier)：前 3 分钟按申请值记账，之后按实测 P95 × 1.15（sm 为 0..1 比例，单作业封顶 1.0；缺的维度仍用申请值）。
    作业仍在主机 RAM 预热/仅建 CUDA 上下文（实测峰值 <1.5 GiB 或 sm 始终 <5%）时，绝不把显存记账压低到声明值以下。"""
    if age_s < P['measure_after_s'] or not samples:
        return req
    def p95(xs):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(0.95 * len(xs)))] * P['margin']
    vals = [p95(samples[k]) if samples.get(k) else getattr(req, k) for k in ('vram', 'sm', 'cpu', 'ram')]
    if req.vram > 0 and samples.get('vram') and vals[0] < req.vram:
        v_max = max(float(x) for x in samples['vram'])
        sm_s = samples.get('sm') or ()
        cold_cuda = req.vram >= 4.0 and v_max < 1.5
        no_gpu_compute = bool(sm_s) and max(float(x) for x in sm_s) < 0.05
        if cold_cuda or no_gpu_compute:
            vals[0] = req.vram
    if samples.get('sm'):
        vals[1] = min(1.0, vals[1])
    return Req(*vals)


def preempt_cost(r, now: float) -> float:
    """未存盘算力（秒）：数组 Worker 在片边界 = 0；可续跑 = now − 上次断点；不可续跑 = now − 启动。"""
    if r.array:
        return 0.0
    base = r.ckpt_ts if (r.resumable and r.ckpt_ts) else r.started_ts
    return max(0.0, now - base)


def _fits(u, vram, rq, excl, pack):
    """u = [vram, sm, n, exclusive]。空卡装满 C；拼装要求 Σ显存 ≤ pack·C（0.92）、Σ忙碌率 ≤ pack_sm 且都未声明 exclusive。
    11-19 显存由 0.85 放宽到 0.92：在跑作业已按实测峰值 ×1.15 记账，0.85 是双重余量，32 GB 卡上恰好差 1–2 GiB 放不下第二个作业。
    11-19 忙碌率由 0.85 放宽到 2.0（用户：单个慢一点也要总吞吐更高）：忙碌率 100% 只表示卡上一直有核函数，不等于算力用尽；
    是否继续叠重训练交给 _Round.stack_gate（11-19：卡 util、叠 k→k+1 实测吞吐增幅 ≥15%、或等 10 分钟测速后只探 +1）。"""
    if u[2] == 0:
        return rq.vram <= vram + 1e-9 and rq.sm <= 1.0 + 1e-9
    if u[3] or excl:
        return False
    return u[0] + rq.vram <= pack * vram + 1e-9 and u[1] + rq.sm <= DEFAULTS['pack_sm'] + 1e-9


def _sv(sl, t):
    """卡对该作业的可用显存上限；只接可续跑作业的卡（resumable_only）对不可续跑作业为 0。"""
    return 0.0 if sl.resumable_only and not t.resumable else sl.vram


def _host_fits(hc, h, rq):
    return hc[0] + rq.cpu <= h.cpu + 1e-9 and (h.ram <= 0 or hc[1] + rq.ram <= h.ram + 1e-9)


def effective_pools(s, t):
    """硬白名单 ∩ 受限 Artifact 白名单；受限数据永不上 pool:drive（Colab）。
    no_privacy_rules=True 时放行所有可达池，但永久排除清单（privacy_hard_exclude 命中的原件/作业）永远受限。"""
    params = s.params or {}
    hard_arts = params.get('hard_exclude_artifacts') or ()
    hard_tasks = params.get('hard_exclude_tasks') or ()
    is_hard = (t.id in hard_tasks) or any(a in hard_arts for a in t.artifacts_in)
    if params.get('no_privacy_rules') and not is_hard:
        return t.pools
    pools, restricted = t.pools, (t.privacy_tier == 'restricted' or is_hard)
    for a in t.artifacts_in:
        info = s.artifacts.get(a)
        if info and (info[1] == 'restricted' or a in hard_arts):
            restricted = True
            if info[2] is not None:
                pools = info[2] if pools is None else pools & info[2]
    if restricted:
        pools = (frozenset(h.pool for h in s.hosts.values()) if pools is None else pools) - DRIVE
    return pools


def stage_plan(s, t, h, P):
    """(缺数据传输秒数, [(artifact, src_pool|None)])：按 Artifact 所在池判断（主机可读本机池 + 共享池），缺的传到本机池。
    某个已登记 Artifact 一份副本都没有、或对应中转正在失败冷却时返回 None。"""
    secs, plan, pool, near = 0.0, [], h.pool, h.pools or (h.pool,)
    drive = pool in DRIVE
    scool = P.get('stage_cool') or {}
    sdet = P.get('stage_det_fail') or {}
    for a in t.artifacts_in:
        info = s.artifacts.get(a)
        if info is None:
            continue                      # 未登记的标签不构成约束（进 advice）
        reps = s.replicas.get(a, frozenset())
        if a.startswith('code:'):
            # 11-20 23:1x：作业代码快照（agent 开跑前从 hub 拉）只计传输代价、不进搬运计划、永不判“去不了”。
            # gpu-cluster/h200 上行实测 50–200 KB/s，48 MB 快照要十几分钟且常断 → 大快照自然先落链路快的池
            if not drive and not any(p in reps for p in near):
                secs += info[0] / s.bw.get(f'{P.get("code_src_pool", "pool:hub")}->{pool}', P['bw'])
            continue
        if drive:
            # 11-20 Colab：env:<tag> 在 VM 上按锁重建（不搬）；work:/work-static: 由 colab.py 从 hub-host 的 XP_WORK 随包带上，
            # 所以“近”= hub-host 副本，缺了就中转到 hub-host；数据集仍只认 pool:drive 副本（不可搬到 Drive）
            if a.startswith('env:'):
                continue
            if a.startswith(('work:', 'work-static:')):
                relay = P.get('colab_relay_pool') or 'pool:hub'
                if relay in reps:
                    continue
                if (a, relay) in s.staging:
                    plan.append((a, None))
                    continue
                if (a, relay) in scool or (a, relay) in sdet or not reps or not P['allow_stage'] or (len(info) > 3 and not info[3]):
                    return None
                bw = lambda p: s.bw.get(f'{p}->{relay}', P['bw'])
                src = max(sorted(reps), key=bw)
                secs += info[0] / bw(src)
                plan.append((a, src))
                continue
        if any(p in reps for p in near):
            continue
        if drive:
            return None                   # 数据集没有 Drive 副本：Colab 去不了
        if (a, pool) in s.staging:
            plan.append((a, None))
            continue
        if (a, pool) in scool or (a, pool) in sdet or not reps or not P['allow_stage'] or (len(info) > 3 and not info[3]):
            return None                   # 2026-11-18：主机之间互不能 ssh；11-20 起 hub 主机中转（relay.py），只搬 info[3]=可搬的 Artifact；2026-11-23：中转冷却中也不可选
        bw = lambda p: s.bw.get(f'{p}->{pool}', P['bw'])
        src = max(sorted(reps), key=bw)
        secs += info[0] / bw(src)
        plan.append((a, src))
    return secs, plan


def _stage_block_reason(s, t, h, P):
    """stage_plan 返回 None 时的精确解释（区分中转冷却、不可搬、无副本），供 explain/why 暴露，避免谎报 fits now。"""
    pool, near = h.pool, h.pools or (h.pool,)
    drive = pool in DRIVE
    scool = P.get('stage_cool') or {}
    sdet = P.get('stage_det_fail') or {}
    for a in t.artifacts_in:
        info = s.artifacts.get(a)
        if info is None or a.startswith('code:'):
            continue
        reps = s.replicas.get(a, frozenset())
        if drive:
            if a.startswith('env:'):
                continue
            if a.startswith(('work:', 'work-static:')):
                relay = P.get('colab_relay_pool') or 'pool:hub'
                if relay in reps or (a, relay) in s.staging:
                    continue
                if (a, relay) in sdet:
                    ek, err = sdet[(a, relay)]
                    return f'artifact {a} staging to {relay} failed [{ek}]' + (f': {err}' if err else '')
                if (a, relay) in scool:
                    rem, err = scool[(a, relay)]
                    return f'artifact {a} staging to {relay} cooling ({rem}s left' + (f': {err}' if err else '') + ')'
                if not reps:
                    return f'needed artifact {a} has no replica anywhere'
                return f'artifact {a} not on {relay} (stage disabled/not stageable; on {sorted(reps)})'
            if any(p in reps for p in near):
                continue
            return f'needed artifact {a} has no pool:drive replica'
        if any(p in reps for p in near) or (a, pool) in s.staging:
            continue
        if (a, pool) in sdet:
            ek, err = sdet[(a, pool)]
            return f'artifact {a} staging to {pool} failed [{ek}]' + (f': {err}' if err else '')
        if (a, pool) in scool:
            rem, err = scool[(a, pool)]
            return f'artifact {a} staging to {pool} cooling ({rem}s left' + (f': {err}' if err else '') + ')'
        if not reps:
            return f'needed artifact {a} has no replica anywhere'
        return f'artifact {a} not on {pool} (stage disabled/not stageable; on {sorted(reps)})'
    return 'needed artifact has no replica anywhere'


class _Round:
    """一次求解的工作区（局部可变状态，solve 返回后丢弃）。"""

    def __init__(self, s, now):
        self.s, self.now, self.P = s, now, {**DEFAULTS, **s.params}
        self.slots = {x.id: x for x in s.slots}
        self.gpu_slots, self.cpu_slot, self.host_tier_max_vram = {}, {}, {}
        for x in sorted(s.slots, key=lambda x: (x.host, x.index is None, str(x.index))):
            if x.index is None:
                self.cpu_slot[x.host] = x.id
            else:
                self.gpu_slots.setdefault(x.host, []).append(x.id)
                tk = (x.host, x.tier)
                if x.vram > self.host_tier_max_vram.get(tk, 0.0):
                    self.host_tier_max_vram[tk] = x.vram
        self.su = {k: [0.0, 0.0, 0, False] for k in self.slots}
        self.fu = {k: [0.0, 0.0, 0, False] for k in self.slots}
        self.su_cpu = {k: 0.0 for k in self.slots}
        self.su_eff_sm = {k: 0.0 for k in self.slots}
        self.hu = {h: [0.0, 0.0] for h in s.hosts}
        self.hf = {h: [0.0, 0.0] for h in s.hosts}
        self.by_slot, self.by_host, self.group_tier, self.lv = {}, {}, {}, {}
        self.slot_families = collections.defaultdict(list)
        self.slot_kinds = collections.defaultdict(list)
        self._coarse_cache = {}
        self._has_paired = bool(s.paired_slowdown)
        for r in s.running:
            self.slot_families[r.slot].append(r.family or r.task)
            self.slot_kinds[r.slot].append(r.kind or '')
            for u, live in ((self.su.get(r.slot), True), (self.fu.get(r.slot), not (r.draining or r.stopping))):
                if u is not None and live:
                    u[0] += r.D.vram; u[1] += r.D.sm; u[2] += 1; u[3] = u[3] or r.exclusive
            if r.slot in self.su_cpu:
                self.su_cpu[r.slot] += r.D.cpu
            if r.slot in self.su_eff_sm and (r.D.vram > 0 or r.exclusive):
                self.su_eff_sm[r.slot] += self._job_eff_sm(r.kind, r.D.sm, r.family or r.task)
            for hc, live in ((self.hu.get(r.host), True), (self.hf.get(r.host), not (r.draining or r.stopping))):
                if hc is not None and live:
                    hc[0] += r.D.cpu; hc[1] += r.D.ram
            self.by_slot.setdefault(r.slot, []).append(r)
            self.by_host.setdefault(r.host, []).append(r)
            if r.fairness_group and r.slot in self.slots:
                self.group_tier.setdefault(r.fairness_group, self.slots[r.slot].tier)
            lv = self.lv.setdefault(r.line, [0.0, 0.0])
            lv[0] += r.D.vram; lv[1] += r.D.cpu
        self.tv = sum(x.vram for x in s.slots if x.index is not None and x.state in ('up', 'booting')) or 1.0
        self.tc = sum(h.cpu for h in s.hosts.values()) or 1.0
        self.gres = {h: self.P['gpu_cpu_reserve'] * sum(1 for x in s.slots if x.host == h and x.index is not None and x.state in ('up', 'booting'))
                     for h in s.hosts}
        # 纯 CPU 作业的记账上限：min(动态上限, 物理核) − 每张在线 GPU 预留（11-18 22:2x：vol 75 个导出把 109 核吃满、
        # 动态上限跟着涨到 218，3 张空 A800 放不进 GPU 作业；按物理核封顶后 CPU 作业最多用到 109−48）
        self.cpu_lim = {h: max(1.0, min(v.cpu, v.cpu_phys or v.cpu) - self.gres.get(h, 0)) for h, v in s.hosts.items()}
        self.card_cpu_lim = {}
        for hname, h in s.hosts.items():
            ng = len(self.gpu_slots.get(hname, ()))
            if h.cpu_phys > 0 and ng > 0 and self.P['card_cpu_mult'] > 0:
                self.card_cpu_lim[hname] = max(self.P['card_cpu_min'], (h.cpu_phys / ng) * self.P['card_cpu_mult'])
        self.hcpu = {h: sum(r.D.cpu for r in s.running if r.host == h and r.slot == self.cpu_slot.get(h)) for h in s.hosts}
        # 11-19：纯 CPU 作业的主机内存也给 GPU 作业留余量——每张在线 GPU 12 GiB、最多留一半；
        # 防止 CPU 作业把主机 ram 记账吃满导致大卡空置放不进 GPU 作业
        self.ram_lim = {h: (v.ram - min(self.P['gpu_ram_reserve'] * self.gres.get(h, 0) / max(self.P['gpu_cpu_reserve'], 1e-9), v.ram / 2))
                        if v.ram > 0 else 0.0 for h, v in s.hosts.items()}
        # 保底卡数按机器组计（gpu-cluster 与 gpu-node-c 同一预约额度组），组内在用卡数实时从 su 数
        self.base_group, self.occ, self.gused = {}, collections.Counter(), collections.Counter()
        for x in s.slots:
            if x.index is not None:
                g = x.quota_group or x.host
                self.base_group[x.host] = g
                if self.su[x.id][2]:
                    self.occ[x.host] += 1
                    self.gused[g] += 1
        self.hram = {h: sum(r.D.ram for r in s.running if r.host == h and r.slot == self.cpu_slot.get(h)) for h in s.hosts}
        lines = {t.line for t in s.tasks} | set(self.lv)
        self.W = sum(s.line_weights.get(l, 1.0) for l in lines) or 1.0
        self.quota_used = {}
        for x in s.slots:
            if x.quota_group and x.state in ('up', 'booting'):
                self.quota_used[x.quota_group] = self.quota_used.get(x.quota_group, 0) + 1
        self.reserved, self.stopped, self.used_now, self.out = {}, set(), set(), []
        self.hosts_sorted = sorted(s.hosts.items())
        self.shares, self.elig, self.fast = {}, {}, {}
        self.room = {}
        for h in s.hosts:
            self.host_room(h)
        self.drive_hosts = {n for n, h in s.hosts.items() if h.pool in DRIVE}
        self.colab_small_gib = sum(t.req.vram for t in s.tasks if COLAB_CAP in t.requires_cap and 0 < t.req.vram <= self.P['colab_a100_min_gib'])
        self.colab_fam = {(r.family or r.task) for r in s.running
                          if r.host in self.drive_hosts and now - (r.started_ts or now) < COLAB_STABLE_S}
        self.colab_booting = any(x.state == 'booting' for x in s.slots if x.host in self.drive_hosts)
        self.leta, self.gain_blocked, self._task_quota_wait = {}, False, set()
        # 11-19 重训练叠放闸门：每卡在跑重训练数 hk、最新一个的启动时刻 hlast、是否有关键路径重训练 hcrit；本轮已加过重训练的卡 hadd
        self.hk, self.hlast, self.hcrit, self.hadd = collections.Counter(), {}, set(), set()
        self.placed_cnt = collections.Counter()
        self.hwhole, self._hh, self._hh_vram, self._hh_pending, self._oh = set(), None, None, None, None      # 11-19 按类型：有整卡作业的卡；待放重训练主机/显存需求；待放超大显存(>h200_only_gib)作业主机
        fsm, hsm, desc, solo = s.fam_sm, self.P['heavy_sm'], s.desc, self.P['crit_solo']
        for r in s.running:
            if r.draining or r.stopping or r.slot not in self.slots:
                continue
            fv = fsm.get(r.family or r.task)
            v = max(r.D.sm, fv) if (r.D.sm > 0 and fv is not None) else (r.D.sm if r.D.sm > 0 else fv)
            if _heavy(r.kind, v, hsm):
                if r.kind in WHOLE_KINDS and r.D.vram >= self.P['whole_frac'] * self.slots[r.slot].vram - 1e-9:
                    self.hwhole.add(r.slot)
                self.hk[r.slot] += 1
                self.hlast[r.slot] = max(self.hlast.get(r.slot, 0.0), r.started_ts or 0.0)
                if desc.get(r.task, 0) >= solo:
                    self.hcrit.add(r.slot)

    def local_eta(self, t, pools):
        """本地（非 Colab）最早完成时间（从现在起的秒数）：等卡 + 开机 + est_s×卡型系数。等卡按卡上在跑作业的
        est_s − 已运行估剩余；任一作业估不出（未自报 est 或已超时）按马上空出算（保守，不溢出）。没有本地可去返回 None。"""
        if t.id in self.leta:
            return self.leta[t.id]
        rq, pack, now, best = t.req, self.P['pack'], self.now, None
        speed = self.s.tier_speed
        for hname, h in self.elig_hosts(t, pools):
            if hname in self.drive_hosts:
                continue
            for sid in self.gpu_slots.get(hname, ()):
                sl = self.slots[sid]
                if sl.state in ('reclaim', 'down') or rq.vram > sl.vram + 1e-9 or (sl.state != 'up' and not self.slot_usable(sl)):
                    continue
                u, wait = list(self.su[sid]), 0.0
                if not _fits(u, _sv(sl, t), rq, t.exclusive, pack):
                    rems = []
                    for r in self.by_slot.get(sid, []):
                        rem = r.est_s - (now - (r.started_ts or now))
                        if not r.est_known or rem <= 0:
                            rems = None
                            break
                        rems.append((rem, r.D.vram, r.D.sm))
                    if rems:
                        wait = max(x[0] for x in rems)
                        for rem, v, sm in sorted(rems):
                            u[0] -= v; u[1] -= sm; u[2] -= 1
                            if u[2] <= 0:
                                u[3] = False
                            if _fits(u, _sv(sl, t), rq, t.exclusive, pack):
                                wait = rem
                                break
                eta = wait + (sl.boot_s if sl.state != 'up' else 0.0) + t.est_s * speed.get(sl.tier, 1.0)
                best = eta if best is None else min(best, eta)
        self.leta[t.id] = best
        return best

    def colab_gain(self, t, pools, sl):
        """'' = 值得开/用这张 Colab 卡；否则返回原因。"""
        P = self.P
        sp = max(1e-3, float((P.get('colab_speed') or {}).get(sl.tier, 1.0)))
        ceta = (0.0 if sl.state == 'up' else sl.boot_s) + P['colab_upload_s'] + t.est_s / sp
        leta = self.local_eta(t, pools)
        urg = float(P.get('colab_urgency', 0.0))
        min_gain = float(P['colab_min_gain_s']) * max(0.0, 1.0 - urg / 0.35) if urg > 0.0 else float(P['colab_min_gain_s'])
        if leta is None or leta - ceta >= min_gain:
            return ''
        return (f'Colab（{sl.tier}）预计 {ceta / 60:.0f} 分钟后完成，本地预计 {leta / 60:.0f} 分钟后，'
                f'未达 {min_gain / 60:.0f} 分钟收益')

    def colab_block(self, t):
        """Colab 主机对该作业的阻挡原因（'' = 可以）。不进 elig 缓存：依赖 est_s/可续跑/族与本轮状态。"""
        if not (t.req.vram > 0 or t.exclusive):
            return 'Colab 只跑 GPU 作业'
        if t.array:
            return 'Colab 暂不支持 TaskArray'
        if t.est_s > COLAB_MAX_EST_S and not t.resumable:
            return f'预计 {t.est_s / 3600:.1f} h > 6 h 且不可续跑，不上 Colab'
        if (t.family or t.id) in self.colab_fam:
            return f'同族作业 {t.family or t.id} 在 Colab 上还没稳定跑满 {COLAB_STABLE_S:.0f} s，暂不扇出'
        return ''

    def share(self, line):
        v = self.shares.get(line)
        if v is None:
            v = self.shares[line] = self.norm(line)
        return v

    def norm(self, line, dv=0.0, dc=0.0):
        v, c = self.lv.get(line, (0.0, 0.0))
        return max((v + dv) / self.tv, (c + dc) / self.tc) / (self.s.line_weights.get(line, 1.0) / self.W)

    def card_cpu_fits(self, sid, hname, rq_cpu):
        """11-21：同卡叠放 CPU 记账上限检查（空卡和 Colab 不限）。"""
        if self.su[sid][2] == 0 or hname in self.drive_hosts:
            return True
        lim = self.card_cpu_lim.get(hname)
        return lim is None or self.su_cpu.get(sid, 0.0) + rq_cpu <= lim + 1e-9

    def slot_usable(self, sl):
        if sl.state in ('up', 'booting'):
            return True
        return sl.state == 'acquirable' and self.quota_used.get(sl.quota_group, 0) < self.s.quotas.get(sl.quota_group, 10**9)

    def _hpar(self, hname, key):
        hm = (self.P.get('host_mode_params') or {}).get(hname)
        if hm and key in hm:
            return hm[key]
        return self.P[key]

    def _job_eff_sm(self, kind, d_sm, fam):
        """Effective per-job SM load for Least-SM cross-card spreading."""
        if d_sm > 0:
            return min(1.0, float(d_sm))
        v = self.s.fam_sm.get(fam) if fam else None
        if v is not None:
            return min(1.0, max(0.1, float(v)))
        if kind in HEAVY_KINDS or kind in ('eval', ''):
            return float(self.P['default_compute_sm'])
        return float(self.P['sm_unknown'])

    def _eval_proven_light(self, t):
        """Return True if task is proven low-SM (< heavy_sm) via request or family telemetry."""
        rq = t.req
        if rq.vram <= 0 and not t.exclusive:
            return False
        hsm = self.P['heavy_sm']
        if 0 < rq.sm < hsm:
            return True
        if rq.sm == 0:
            fam_v = self.s.fam_sm.get(t.family or t.id)
            return fam_v is not None and fam_v < hsm
        return False

    def slot_sm_block(self, t, sl, sid, hname, colab, hv, eval_proven_light):
        """Effective-SM pack cap and saturated-card guard for non-Colab occupied GPU slots.
        Heavy-on-heavy stacking (hv and hk>0) is governed by stack_gate; proven-light jobs
        (req.sm/fam_sm < heavy_sm) may keep packing into spare VRAM."""
        if colab or eval_proven_light or sl.index is None:
            return ''
        u = self.su.get(sid)
        if not u or u[2] == 0:
            return ''
        if hv and self.hk[sid]:
            return ''
        P = self.P
        eff_cur = max(u[1], self.su_eff_sm.get(sid, 0.0))
        job_esm = self._job_eff_sm(t.kind, t.req.sm, t.family or t.id)
        if eff_cur + job_esm > P['pack_sm'] + 1e-9:
            return f'同卡有效 SM 负载 {eff_cur:.2f}+{job_esm:.2f} > 上限 {P["pack_sm"]:.2f}（防多作业抢 SM 拖慢）'
        ut = self.s.slot_util.get(sid)
        if ut is not None and ut >= P['stack_util_max']:
            return f'该卡实测 GPU 利用率已满载（{ut:.0%} ≥ {P["stack_util_max"]:.0%}），不继续叠放未测速/高计算作业'
        return ''

    def host_filter(self, t, h, pools):
        if h.paused:
            return 'host paused (PAUSE file / heartbeat stale / low memory or disk / NAS IO stall)'
        lex = (self.P.get('line_exclude_hosts') or {}).get(t.line)
        if lex and h.name in lex:
            return f'host {h.name} excluded for line {t.line} by line_gates'
        if t.hosts is not None and h.name not in t.hosts:
            return f'host {h.name} not in target hosts {sorted(t.hosts)}'
        if pools is not None and h.pool not in pools:
            return f'pool {h.pool} not in allowed {sorted(pools)}'
        miss = t.requires_cap - h.caps - _SOFT_CAPS   # 2026-11-18：colab = “Colab 兼容”，本地机器照样能放；burn 模式下 Colab 优先；a100 = 允许用 Colab A100
        if miss:
            if 'drive' in miss and 'no_drive' in h.caps:
                return f'missing capability {sorted(miss)} (host marked no_drive: Drive/proxy unreachable)'
            return f'missing capability {sorted(miss)}'
        if h.pool in DRIVE and COLAB_CAP not in t.requires_cap:
            return 'Colab 只接收声明 requires_cap=colab（带 Colab 侧输入清单）的作业'
        return ''

    def candidates(self, t, hname):
        """该主机上任务可用的 Slot 列表（GPU 任务用卡 Slot，纯 CPU 任务用 CPU Slot）。"""
        if t.req.vram > 0 or t.exclusive:
            return self.gpu_slots.get(hname, [])
        c = self.cpu_slot.get(hname)
        return [c] if c else []

    def host_room(self, hname):
        """该主机任一可用卡上还能放下的最大显存（上界，用来快速跳过主机）。"""
        pack, m = self._hpar(hname, 'pack'), -1.0
        for sid in self.gpu_slots.get(hname, ()):
            u, sl = self.su[sid], self.slots[sid]
            if sl.state in ('reclaim', 'down'):
                continue
            m = max(m, sl.vram if u[2] == 0 else -1.0 if u[3] else pack * sl.vram - u[0])
        self.room[hname] = m

    def cpu_host_cost(self, hname):
        """2026-11-23：纯 CPU 作业选机代价因子（越小越优先）：综合 CPU 占用率、实测 load1m、主机内存占用率、物理核容量、
        以及对控制面主机（hub-host）与紧内存主机（gpu-cluster 160G）的软保护，大内存多核机自然承接海量 CPU 任务。"""
        h, P = self.s.hosts[hname], self.P
        c_cap = max(1.0, self.cpu_lim.get(hname, h.cpu))
        c_phys = max(1.0, h.cpu_phys or h.cpu)
        cpu_load = max(self.hu[hname][0] / c_cap, (h.load1m / c_phys) if h.load1m > 0 else 0.0)
        ram_cap = self.ram_lim.get(hname, 0.0) or h.ram
        ram_load = (self.hu[hname][1] / ram_cap) if ram_cap > 0 else 0.0
        cap_factor = 1.0 + 32.0 / max(c_phys, 16.0)
        pen = 1.0
        if hname in P['cpu_control_hosts']:
            pen *= P['cpu_control_pen']
        if 0 < h.ram < P['cpu_low_ram_gib']:
            pen *= P['cpu_low_ram_pen']
        return round((1.0 + cpu_load + ram_load) * cap_factor * pen, 4)

    def best_fast(self, t, pools, vec, gpu):
        """无数据、无偏好、候选 Slot 全是现成自有卡时走懒惰堆快速路径；
        2026-11-23：纯 CPU 作业按 cpu_host_cost（剩余核/RAM/load1m/保护控制面与低内存机）动态排序，不再盲按作业个数平分。"""
        hk = (pools, t.hosts, t.requires_cap, vec)
        heap = self.fast.get(hk)
        if heap is None:
            heap, speeds = [], set()
            for n, h in self.elig_hosts(t, pools):
                if n in self.drive_hosts:
                    continue                    # Colab 只跑 GPU 作业（快速路径只处理纯 CPU 作业）
                for sid in (self.gpu_slots.get(n, ()) if gpu else (self.cpu_slot.get(n),)):
                    sl = sid and self.slots[sid]
                    if not sl or sl.state in ('reclaim', 'down'):
                        continue
                    if sl.state != 'up' or sl.acquire_cost or sl.boot_s:
                        heap = False
                        break
                    speeds.add(self.s.tier_speed.get(sl.tier, 1.0))
                    u = self.su[sid]
                    key0 = u[2] if gpu else self.cpu_host_cost(n)
                    heap.append((key0, u[0] - sl.vram if gpu else u[2], sid, n))
                if heap is False:
                    break
            if heap is not False and len(speeds) > 1:
                heap = False
            if heap:
                heapq.heapify(heap)
            self.fast[hk] = heap
        if heap is False:
            return False
        rq, pack = t.req, self.P['pack']
        while heap:
            k0, k1, sid, hname = heap[0]
            sl, u = self.slots[sid], self.su[sid]
            if sid in self.reserved:
                heapq.heappop(heap)
                continue
            cur0 = u[2] if gpu else self.cpu_host_cost(hname)
            cur1 = u[0] - sl.vram if gpu else u[2]
            if k0 != cur0 or k1 != cur1:
                heapq.heapreplace(heap, (cur0, cur1, sid, hname))
                continue
            if (_fits(u, _sv(sl, t), rq, t.exclusive, self._hpar(hname, 'pack')) and _host_fits(self.hu[hname], self.s.hosts[hname], rq)
                    and (sl.index is None or self.card_cpu_fits(sid, hname, rq.cpu))
                    and (sl.index is not None or (self.hcpu.get(hname, 0) + rq.cpu <= self.cpu_lim[hname] + 1e-9
                                                  and (self.ram_lim[hname] <= 0 or self.hram.get(hname, 0) + rq.ram <= self.ram_lim[hname] + 1e-9)))):
                return (0.0, sid, ())
            heapq.heappop(heap)
        return None

    def elig_hosts(self, t, pools):
        lex = bool((self.P.get('line_exclude_hosts') or {}).get(t.line))
        ek = (pools, t.hosts, t.requires_cap, t.line if lex else '')
        hosts = self.elig.get(ek)
        if hosts is None:
            hosts = self.elig[ek] = [(n, h) for n, h in self.hosts_sorted if not self.host_filter(t, h, pools)]
        return hosts

    def reserve_for(self, t, pools):
        """给放不下的大作业预留一张卡：允许的机器上、卡总显存够、当前已用最少（最快能腾出来）的在线卡；之后别的作业不再往上叠。"""
        best = None
        for hname, h in self.hosts_sorted:
            if hname in self.drive_hosts or self.host_filter(t, h, pools):
                continue
            if t.artifacts_in and stage_plan(self.s, t, h, self.P) is None:
                continue          # 11-19：没有数据副本、也传不过去的机器不预留（曾把 4v/gpu-node-b 的卡白锁给只能在 vol 跑的 e4）
            for sid in self.gpu_slots.get(hname, ()):
                sl, u = self.slots[sid], self.su[sid]
                if sid in self.reserved or sl.state != 'up' or _sv(sl, t) + 1e-9 < t.req.vram or u[3]:
                    continue
                k = (u[0], u[2], sid)
                if best is None or k < best[0]:
                    best = (k, sid)
        if best:
            self.reserved[best[1]] = t.id
            LAST_STARVE[best[1]] = t.id
        return best[1] if best else None

    def best_slot(self, t, pools):
        self._task_quota_wait = set()
        P, best, rq = self.P, None, t.req
        pack = P['pack']
        gpu = rq.vram > 0 or t.exclusive
        lock = self.group_tier.get(t.fairness_group) if t.fairness_group else None
        hosts = self.elig_hosts(t, pools)
        hu, room, gslots, cslot, slots, su, reserved = self.hu, self.room, self.gpu_slots, self.cpu_slot, self.slots, self.su, self.reserved
        speed, est, excl, rv, rs = self.s.tier_speed, t.est_s, t.exclusive, rq.vram + 1e-9, rq.sm
        burn = P.get('colab_burn')
        hv = gpu and self.heavy(t)
        crit = hv and self.s.desc.get(t.id, 0) >= P['crit_solo']
        hk = self.hk
        # 11-19 按类型：eval/api（轻）在有待放重训练可去的机器上先填有余量的在用卡，把装得下重训练的空卡留给重训练；
        # 仅保护待放重训练真正需要的空卡，多余空卡不白留
        fill = gpu and not hv and t.kind in FILL_KINDS
        eval_proven_light = self._eval_proven_light(t)
        smu, est1 = P['sm_unknown'], (est or 3600.0)
        a100_gate = (not P.get('colab_open_a100') and float(P.get('colab_urgency', 0.0)) < 0.5
                     and rq.vram <= P['colab_a100_min_gib'] and 'a100' not in t.requires_cap
                     and self.colab_small_gib < P['colab_a100_open_gib'])
        # 动态超大卡保护：仅当存在可用的中小空卡，或有 >h200_only_gib 超大作业排队时，才对小作业施加 big_card_penalty；
        # 中小卡全忙且无超大作业排队时惩罚自动降为 1.0，立刻把空闲大卡吃满
        has_empty_small = (
            gpu and rq.vram <= P['big_card_small_gib'] + 1e-9 and any(
                not su[s0][2] and s0 not in reserved and slots[s0].vram < P['big_card_gib']
                and rv <= slots[s0].vram + 2e-9 and self.slot_usable(slots[s0])
                and (not lock or slots[s0].tier == lock)
                for hn0, h0 in hosts
                if hn0 not in self.drive_hosts
                and hu[hn0][0] + rq.cpu <= h0.cpu + 1e-9
                and (h0.ram <= 0 or hu[hn0][1] + rq.ram <= h0.ram + 1e-9)
                and (not t.artifacts_in or stage_plan(self.s, t, h0, P) is not None)
                for s0 in gslots.get(hn0, ())
            )
        )
        ov_hosts = self.oversized_hosts() if (gpu and rq.vram <= P['big_card_small_gib'] + 1e-9 and not has_empty_small) else ()
        for hname, h in hosts:
            hc = hu[hname]
            if hc[0] + rq.cpu > h.cpu + 1e-9 or (h.ram > 0 and hc[1] + rq.ram > h.ram + 1e-9):
                continue
            if not gpu and (self.hcpu.get(hname, 0) + rq.cpu > self.cpu_lim[hname] + 1e-9
                            or (self.ram_lim[hname] > 0 and self.hram.get(hname, 0) + rq.ram > self.ram_lim[hname] + 1e-9)):
                continue                                   # 纯 CPU 作业不占给 GPU 预留的核和内存
            if gpu and room[hname] < rq.vram - 1e-9:
                continue
            colab = hname in self.drive_hosts
            if colab and self.colab_block(t):
                continue
            sp = stage_plan(self.s, t, h, P) if t.artifacts_in else _NOSTAGE
            if sp is None:
                continue
            pref = 1.0 if (not t.prefer or h.pool in t.prefer) else 1.25
            hpack = self._hpar(hname, 'pack')
            htier_over = self._hpar(hname, 'tier_over')
            if gpu and not colab:
                gk = self.base_group.get(hname, hname)
                base = P['host_baseline'].get(gk)
                used_cards = self.gused[gk]
                if hname not in P['prime_hosts']:
                    pref *= P['tier_shared']
                occupied = self.occ[hname] > 0
            else:
                base, used_cards, occupied = None, 0, False
            if gpu and not colab and fill:
                empty_up = sorted(
                    (slots[s0].vram, s0) for s0 in gslots.get(hname, ())
                    if not su[s0][2] and slots[s0].state == 'up' and s0 not in reserved
                )
                h_cnt = self.heavy_pending_by_host().get(hname)
                h_fmin = min(h_cnt) if h_cnt else None
                reqs_asc = self._heavy_reqs_asc(hname, len(empty_up)) if (h_cnt and empty_up) else []
                if reqs_asc:
                    caps_asc = [v0 for v0, _ in empty_up]
                    m_all = _max_fit(caps_asc, reqs_asc)
                    needed_empty = {
                        s0 for idx, (_, s0) in enumerate(empty_up)
                        if m_all > 0 and _max_fit(caps_asc[:idx] + caps_asc[idx + 1:], reqs_asc) < m_all
                    }
                    has_unres_empty = any(rv <= v0 + 2e-9 and s0 not in needed_empty for v0, s0 in empty_up)
                else:
                    needed_empty = frozenset()
                    has_unres_empty = (h_fmin is None)
            else:
                h_fmin = None
                needed_empty = frozenset()
                has_unres_empty = True
            for sid in (gslots.get(hname, ()) if gpu else (cslot.get(hname),)):
                if sid is None or sid in reserved:
                    continue
                sl, u = slots[sid], su[sid]
                if sl.resumable_only and not t.resumable:
                    continue      # 只接可续跑作业的卡
                if colab and a100_gate and sl.tier == 'a100' and sl.state != 'up':
                    continue      # 只剩一两个小作业：不为它们点亮 A100（已开着的 A100 照常叠）
                if u[2] == 0:
                    if rv > sl.vram + 2e-9:
                        continue
                elif u[3] or excl or u[0] + rv > hpack * sl.vram + 2e-9 or u[1] + rs > P['pack_sm'] + 1e-9:
                    continue
                if gpu and u[2] > 0 and not self.card_cpu_fits(sid, hname, rq.cpu):
                    continue
                if gpu and u[2] > 0 and self.slot_sm_block(t, sl, sid, hname, colab, hv, eval_proven_light):
                    continue
                if hv and not colab and hk[sid] and self.stack_gate(t, sl, sid, crit):
                    continue      # 11-19 重训练叠放闸门（Colab 不受限：burn 模式要吃满已开的卡，且有同族扇出护栏）
                if sl.state != 'up':
                    if not self.slot_usable(sl) or (colab and sl.state == 'acquirable' and self.colab_booting):
                        if sl.state == 'acquirable' and sl.quota_group and self.quota_used.get(sl.quota_group, 0) >= self.s.quotas.get(sl.quota_group, 10**9):
                            self._task_quota_wait.add(sl.quota_group)
                        continue
                    boot = sl.boot_s
                else:
                    boot = 0.0
                if lock and sl.tier != lock:
                    continue
                colab_mult = float(P.get('colab_score_mult', 1.0))
                colab_urg = float(P.get('colab_urgency', 0.0))
                if colab and not burn and colab_urg < 0.35 and self.colab_gain(t, pools, sl):
                    self.gain_blocked = True
                    continue
                # 11-18 用户“一个作业要跑七八个小时”：vol 每卡叠 5–6 个，整卡吞吐只比单个 4090 多一点，单作业慢 5 倍。
                # 同卡已有作业会分走算力：预计时长按同卡负载拉长（未申报算力的作业按 sm_unknown 计），有空卡先用空卡。
                if gpu:
                    load = max(u[1], self.su_eff_sm.get(sid, 0.0), smu * u[2]) if u[2] else 0.0
                    ut = self.s.slot_util.get(sid)                 # 11-22：本池在这张卡上没有作业时，util 完全是外部占用
                    if ut is not None and not u[2] and ut > 0.0:
                        load += ut * P['foreign_util_penalty']
                    elif ut is not None and u[2] and ut >= P['stack_util_max']:
                        load = max(load, ut)
                    if not colab and not u[2]:
                        ht_max = self.host_tier_max_vram.get((hname, sl.tier), sl.vram)
                        ext_vram = ht_max - sl.vram
                        if ext_vram >= P['foreign_vram_gib']:
                            load += min(0.65, 0.25 + 0.40 * (ext_vram / max(ht_max, 1.0)))
                    score = (sp[0] + boot + est1 * speed.get(sl.tier, 1.0) * self._sharing_factor(t, sl, load)) * (1 + sl.acquire_cost) * pref
                else:
                    load = 0.0
                    # 2026-11-23：纯 CPU 作业按主机综合余量与负载打分，不再把 20 核/39G 控制面与 128 核/1880G 算力机一视同仁
                    score = (sp[0] + boot + est1 * self.cpu_host_cost(hname)) * (1 + sl.acquire_cost) * pref
                card_needed = (
                    (sid in needed_empty)
                    if sl.state == 'up'
                    else (h_fmin is not None and sl.vram + 1e-9 >= h_fmin)
                )
                if fill and h_fmin is not None and not colab and (
                    (not u[2] and card_needed)
                    or (u[2] and (self.s.slot_util.get(sid) or 0.0) >= P['stack_util_max'])
                ):
                    score *= P['fill_empty']              # 仅保护待放重训练真正需要的空卡；util 已满的在用卡也不优先
                if gpu and not colab:
                    over = base is not None and used_cards >= base and hname not in P['prime_hosts']
                    if not u[2]:
                        # 2026-11-23 对齐用户 11-19 23:0x 定案：重训练先去空卡一卡一个（不再受 open_card 2× 惩罚）；
                        # 仅轻作业保留 open_card 优先填在用卡空余显存，且不与超保底 tier_over 叠乘成 6×。
                        mult = 1.0
                        if not hv and occupied and not (fill and not card_needed):
                            mult = max(mult, P['open_card'])
                        if over:
                            mult = max(mult, htier_over)
                        score *= mult
                    elif over and (
                        (hv and (hk[sid] or self.su_eff_sm.get(sid, 0.0) >= P['heavy_sm'] or u[1] >= P['heavy_sm']))
                        or (t.kind in FILL_KINDS and has_unres_empty and (not eval_proven_light or rq.vram >= P['eval_spread_gib'] or u[2] >= 2))
                        or ((self.s.slot_util.get(sid) or 0.0) >= P['stack_util_max'])
                    ):
                        score *= htier_over
                if (gpu and not colab and sl.vram >= P['big_card_gib'] and rq.vram <= P['big_card_small_gib'] + 1e-9
                        and (has_empty_small or hname in ov_hosts)):
                    score *= P['big_card_penalty']        # 动态 Best-Fit 保护：有中小空卡或超大作业排队时保护大卡；否则零惩罚立即吃满空大卡
                if colab:
                    if colab_mult < 1.0:
                        score *= colab_mult
                    elif burn and COLAB_AUTO not in t.requires_cap:
                        score *= 0.01
                if t.avoid_slots and sid in t.avoid_slots:
                    score *= 100.0
                tie = (u[2], round(load, 4) if gpu else 0.0, u[0] - sl.vram, sid)
                if best is None or score < best[0] or (score == best[0] and tie < best[1]):
                    best = (score, tie, sid, sp[1])
        return None if best is None else (best[0], best[2], best[3])

    def heavy(self, t):
        """重计算/高 SM 作业：见 _heavy（train-*/llm-serve 一律重；eval/api 显式 --sm 或收据/同族实测忙碌率 ≥ heavy_sm 亦按重；未声明无样本按重）。纯 CPU 作业不算。"""
        if t.req.vram <= 0 and not t.exclusive:
            return False
        fv = self.s.fam_sm.get(t.family or t.id)
        v = max(t.req.sm, fv) if (t.req.sm > 0 and fv is not None) else (t.req.sm if t.req.sm > 0 else fv)
        return _heavy(t.kind, v, self.P['heavy_sm'])

    def whole(self, t, sl):
        """11-19：train-large / llm-serve 申请 ≥ whole_frac 卡显存 → 整卡（不与其他重训练同卡；轻作业显存够照填）。"""
        return t.kind in WHOLE_KINDS and t.req.vram >= self.P['whole_frac'] * sl.vram - 1e-9

    def heavy_pending_by_host(self):
        """Map hosts reachable by remaining pending heavy GPU tasks to Counter({vram: count})."""
        if self._hh_pending is None:
            hp = {}
            for t in self.s.tasks:
                rem = _instances(t) - self.placed_cnt.get(t.id, 0)
                if rem > 0 and self.heavy(t):
                    v = t.req.vram
                    for n, _ in self.elig_hosts(t, t.pools):
                        c = hp.setdefault(n, collections.Counter())
                        c[v] += rem
            self._hh_pending = hp
        return self._hh_pending

    def _heavy_reqs_asc(self, hname, limit):
        cnt = self.heavy_pending_by_host().get(hname)
        if not cnt or limit <= 0:
            return []
        out = []
        for v in sorted(cnt):
            take = min(cnt[v], limit - len(out))
            out.extend([v] * take)
            if len(out) >= limit:
                break
        return out

    def heavy_min_vram(self):
        """Map hosts reachable by pending heavy GPU tasks to the minimum requested VRAM."""
        hp = self.heavy_pending_by_host()
        return {n: min(c) for n, c in hp.items() if c}

    def heavy_hosts(self):
        """有待放重训练（GPU、还有实例）能去的主机（按池/能力，不看数据副本），eval/api 用来决定是否把空卡留给重训练。"""
        return set(self.heavy_min_vram())

    def oversized_hosts(self):
        """Hosts reachable by pending oversized GPU tasks (req.vram > h200_only_gib); lazily computed once per round."""
        if self._oh is None:
            oh = set()
            lim = float(self.P['h200_only_gib'])
            for t in self.s.tasks:
                if _instances(t) and t.req.vram > lim + 1e-9:
                    oh.update(n for n, _ in self.elig_hosts(t, t.pools))
            self._oh = oh
        return self._oh

    def stack_gate(self, t, sl, sid, crit):
        """11-19 重训练叠放闸门（替换 stack_saturated）。'' = 可以再叠一个重训练；否则返回中文原因。
        只在卡上已有 k≥1 个重训练（含本轮刚加的）时调用；不要求同卡同族（混族也拦）。"""
        P, k = self.P, self.hk[sid]
        if not self._hpar(sl.host, 'stack_heavy'):
            return '收敛模式（禁止同卡叠放第 2 个重作业）'
        if sid in self.hadd:
            return '本轮已往该卡加过一个重训练，每轮每卡最多加一个（等测速后再叠）'
        u = self.su.get(sid) or [0.0, 0.0, 0, False]
        small = (sl.vram >= P['crit_small_card_gib'] and t.req.vram <= P['crit_small_gib'] + 1e-9 and k < P['crit_small_max']
                 and u[0] <= P['crit_small_gib'] * max(u[2], 1) + 1e-9)        # 11-20：小作业例外（卡上已有的也都是小作业）
        if sid in self.hcrit and not small:
            return f'该卡有关键路径重训练（后代 ≥{P["crit_solo"]}），不再叠重训练'
        if crit and not small:
            return f'本作业是关键路径重训练（后代 ≥{P["crit_solo"]}），不与其他重训练同卡'
        if sid in self.hwhole:
            return f'该卡有整卡作业（train-large/llm-serve 申请 ≥{P["whole_frac"]:.0%} 卡显存），不再叠重训练'
        if self.whole(t, sl):
            return f'本作业是 {t.kind}、申请 ≥{P["whole_frac"]:.0%} 卡显存，整卡跑，不与其他重训练同卡'
        age = self.now - self.hlast.get(sid, 0.0)
        ut = self.s.slot_util.get(sid)
        if ut is not None and ut < P['stack_util_max'] and age >= P['stack_util_settle_s']:
            return ''                                     # a) 卡实测还有余量
        st = self.s.thru.get((t.family or t.id, sl.tier)) or {}
        g = P['stack_min_gain']
        if k in st and (k + 1) in st:                     # b) 叠 k → k+1 的实测整卡吞吐增幅
            gain = (k + 1) * st[k + 1] / max(k * st[k], 1e-12) - 1.0
            return '' if gain >= g - 1e-9 else f'该卡重训练已 {k} 个，实测叠加增益 {gain:+.0%} 不足 {g:.0%}'
        if (k + 1) not in st:                             # c) 探索：一次只 +1，最近一个跑满 stack_probe_s 才再叠
            probe_s = self._hpar(sl.host, 'stack_probe_s')
            if age >= probe_s:
                return ''
            return (f'该卡重训练已 {k} 个，最近一个才跑 {max(age, 0) / 60:.0f} 分钟，'
                    f'等满 {probe_s / 60:.0f} 分钟测速后再叠' + (f'（卡 util {ut:.0%}）' if ut is not None else ''))
        return f'该卡重训练已 {k} 个，有叠 {k + 1} 个的样本但缺叠 {k} 个的样本，无法确认增益 ≥{g:.0%}，不再叠'

    def _coarse_fam(self, fam: str) -> str:
        c = self._coarse_cache.get(fam)
        if c is not None:
            return c
        base, sep, k = (fam or '').partition(':pack')
        c = _COARSE_RE.sub(lambda m: m.group(1) if m.group(1) else '#', base) + sep + k
        self._coarse_cache[fam] = c
        return c

    def _lookup_pair_factor(self, tier_map, fam, kind, peer_fam, peer_kind):
        """3-tier measured slowdown lookup: exact family -> coarse calib_key -> kind+tier."""
        ex = (tier_map.get(fam) or {}).get(peer_fam)
        if isinstance(ex, (int, float)):
            return float(ex)
        coarse_map = tier_map.get('_coarse')
        if coarse_map:
            cf = self._coarse_fam(fam)
            cp = self._coarse_fam(peer_fam)
            cv = (coarse_map.get(cf) or {}).get(cp)
            if isinstance(cv, (int, float)):
                return float(cv)
        if kind and peer_kind:
            kmap = tier_map.get('_kind')
            if kmap:
                kv = (kmap.get(kind) or {}).get(peer_kind)
                if isinstance(kv, (int, float)):
                    return float(kv)
        return None

    def _sharing_factor(self, t, sl, load):
        if not self._has_paired:
            return 1.0 + load
        tier_map = self.s.paired_slowdown.get(sl.tier)
        if not tier_map:
            return 1.0 + load
        peers = self.slot_families.get(sl.id)
        if not peers:
            return 1.0 + load
        n = len(peers)
        if self.su[sl.id][2] != n:
            return 1.0 + load
        pkinds = self.slot_kinds.get(sl.id, ())
        fam = t.family or t.id
        if n == 1:
            f = self._lookup_pair_factor(tier_map, fam, t.kind, peers[0], pkinds[0] if pkinds else '')
            return f if f is not None else 1.0 + load
        found_any = False
        excess = 0.0
        for idx, pf in enumerate(peers):
            pk = pkinds[idx] if idx < len(pkinds) else ''
            f = self._lookup_pair_factor(tier_map, fam, t.kind, pf, pk)
            if f is not None:
                found_any = True
                excess += max(0.0, f - 1.0)
            else:
                excess += load / n
        return (1.0 + excess) if found_any else 1.0 + load

    def commit_run(self, t, sid, plan):
        sl, h = self.slots[sid], self.slots[sid].host
        self.placed_cnt[t.id] += 1
        is_hv = (t.req.vram > 0 or t.exclusive) and self.heavy(t)
        if is_hv and self._hh_pending is not None:
            v = t.req.vram
            for n, _ in self.elig_hosts(t, t.pools):
                cnt = self._hh_pending.get(n)
                if cnt and cnt.get(v, 0) > 0:
                    if cnt[v] <= 1:
                        del cnt[v]
                    else:
                        cnt[v] -= 1
        if sl.index is not None and h not in self.drive_hosts and is_hv:
            self.hk[sid] += 1                 # 11-19：本轮往这张卡加了重训练，本轮不再加第二个
            self.hadd.add(sid)
            self.hlast[sid] = self.now
            if self.s.desc.get(t.id, 0) >= self.P['crit_solo']:
                self.hcrit.add(sid)
            if self.whole(t, sl):
                self.hwhole.add(sid)
        deps = tuple(a for a, _ in plan) if plan else ()
        if h in self.drive_hosts:
            self.colab_fam.add(t.family or t.id)
            if sl.state == 'acquirable':
                self.colab_booting = True
        for a, src in plan:
            if src is not None:
                dst = self.s.hosts[h].pool
                if h in self.drive_hosts:                 # 11-20：Colab 的 work 输入中转到 hub-host（colab.py 从那里打包）
                    dst = self.P.get('colab_relay_pool') or 'pool:hub'
                self.out.append(Decision('stage', task=t.id, slot=sid, artifact=a, src=src, dst=dst))
        if sl.state in ('acquirable', 'booting'):
            # 2026-11-18 红线修复：预约/开机未完成的卡绝不提前发 run（曾在 gpu-node-c 未预约状态下跑起 12 个作业）。
            # 只发 acquire 并占住这张卡，等 agent 报回 up 后下一轮再派。
            if sl.state == 'acquirable':
                self.out.append(Decision('acquire', slot=sid))
                self.quota_used[sl.quota_group] = self.quota_used.get(sl.quota_group, 0) + 1
                self.slots[sid] = _replace_state(sl, 'booting')
            self.reserved[sid] = t.id
            self.used_now.add(sid)
            return
        self.out.append(Decision('run', t.id, sid, '', '', '', '', '', deps))
        rq, u = t.req, self.su[sid]
        if self._has_paired:
            self.slot_families[sid].append(t.family or t.id)
            self.slot_kinds[sid].append(t.kind or '')
        was = sl.vram if u[2] == 0 else -1.0 if u[3] else self.P['pack'] * sl.vram - u[0]
        if u[2] == 0 and sl.index is not None:
            self.occ[h] += 1
            self.gused[self.base_group.get(h, h)] += 1
        for u in (u, self.fu[sid]):
            u[0] += rq.vram; u[1] += rq.sm; u[2] += 1; u[3] = u[3] or t.exclusive
        self.su_cpu[sid] = self.su_cpu.get(sid, 0.0) + rq.cpu
        if sl.index is not None:
            self.su_eff_sm[sid] = self.su_eff_sm.get(sid, 0.0) + self._job_eff_sm(t.kind, rq.sm, t.family or t.id)
        for hc in (self.hu[h], self.hf[h]):
            hc[0] += rq.cpu; hc[1] += rq.ram
        if sl.index is None:
            self.hcpu[h] = self.hcpu.get(h, 0) + rq.cpu
            self.hram[h] = self.hram.get(h, 0) + rq.ram
        lv = self.lv.setdefault(t.line, [0.0, 0.0])
        lv[0] += rq.vram; lv[1] += rq.cpu
        self.shares.pop(t.line, None)
        if t.fairness_group:
            self.group_tier.setdefault(t.fairness_group, sl.tier)
        self.used_now.add(sid)
        if sl.index is not None and was >= self.room[h]:
            self.host_room(h)

    def weight(self, t, r):
        P = self.P
        if r.filler and not t.filler:
            return P['w_cap']
        if t.priority < r.priority:
            return min(P['w_cap'], 1.0 + r.priority - t.priority)
        if (r.line != t.line and t.priority <= r.priority and self.norm(t.line, t.req.vram, t.req.cpu) <= 1.0
                and self.norm(r.line, -r.D.vram, -r.D.cpu) >= 1.0):
            return 1.0                    # 借出的份额收回：所有者不超份额、借用方收回后仍不低于份额
        return 0.0

    def try_preempt(self, t, pools):
        """收益 > PreemptCost 才抢占；已有 drain/kill 在途能腾出位置时只预留不再抢。返回是否已处理。"""
        P, now, best = self.P, self.now, None
        lock = self.group_tier.get(t.fairness_group) if t.fairness_group else None
        for hname in sorted(self.s.hosts):
            h = self.s.hosts[hname]
            if self.host_filter(t, h, pools) or stage_plan(self.s, t, h, P) is None:
                continue
            for sid in self.candidates(t, hname):
                sl = self.slots[sid]
                if sid in self.reserved or sl.state not in ('up', 'booting') or (lock and sl.tier != lock) or t.req.vram > sl.vram:
                    continue
                in_flight = (self.fu[sid][2] < self.su[sid][2]
                             or self.hf[hname][0] < self.hu[hname][0] - 1e-9
                             or self.hf[hname][1] < self.hu[hname][1] - 1e-9)
                if in_flight and _fits(self.fu[sid], _sv(sl, t), t.req, t.exclusive, P['pack']) and _host_fits(self.hf[hname], h, t.req):
                    self.reserved[sid] = t.id     # 在途 drain/kill 结束后由它接手
                    return True
                # CPU 作业只能抢 CPU 槽上的作业：为腾几个核把整张 GPU 停掉会让卡空着（11-18 02:4x 4v orth 训练被 gintake CPU 作业连抢 3 次）
                pool_r = self.by_slot.get(sid, []) if sl.index is not None else [r for r in self.by_host.get(hname, []) if r.slot == sid]
                vics = sorted((preempt_cost(r, now), r.id, r) for r in pool_r
                              if not (r.draining or r.stopping or r.id in self.stopped)
                              and (r.array or r.resumable or P['kill_nonresumable'])
                              and (r.array or r.filler or not P['preempt_only_filler']))
                u, hc, chosen, cost = list(self.fu[sid]), list(self.hf[hname]), [], 0.0
                ok = False
                for c, _, r in vics:
                    w = self.weight(t, r)
                    rem = max(P['min_rem_s'], r.est_s - (now - r.started_ts))
                    if w <= 0 or w * rem <= c:
                        continue
                    chosen.append(r); cost += c
                    if r.slot == sid:
                        u[0] -= r.D.vram; u[1] -= r.D.sm; u[2] -= 1
                        u[3] = any(x.exclusive for x in self.by_slot.get(sid, []) if x not in chosen and not (x.draining or x.stopping))
                    hc[0] -= r.D.cpu; hc[1] -= r.D.ram
                    if _fits(u, _sv(sl, t), t.req, t.exclusive, P['pack']) and _host_fits(hc, h, t.req):
                        ok = True
                        break
                if ok and (best is None or (cost, sid) < (best[0], best[1])):
                    best = (cost, sid, chosen)
        if best is None:
            return False
        cost, sid, chosen = best
        for r in chosen:
            self.stopped.add(r.id)
            why = f'preempt for {t.id}: cost {preempt_cost(r, now):.0f}s < benefit'
            self.out.append(Decision('drain' if r.array else 'kill', task=r.task, slot=r.slot, attempt=r.id, reason=why))
            for u in ((self.fu[r.slot],) if r.slot in self.fu else ()):
                u[0] -= r.D.vram; u[1] -= r.D.sm; u[2] -= 1
            self.hf[r.host][0] -= r.D.cpu; self.hf[r.host][1] -= r.D.ram
        self.fu[sid][3] = any(x.exclusive for x in self.by_slot.get(sid, []) if x.id not in self.stopped and not (x.draining or x.stopping))
        self.reserved[sid] = t.id
        return True


def _replace_state(sl, state):
    from dataclasses import replace
    return replace(sl, state=state)


def _instances(t):
    if not t.array:
        return 1 if t.todo > 0 and t.workers == 0 else 0
    want = max(0, t.todo - max(0, t.workers - t.leased))
    if t.max_workers:
        want = min(want, max(0, t.max_workers - t.workers))
    return want


LAST_STARVE = {}


def solve(s, now: float) -> list:
    """一轮决策：Run / Stage / Acquire / Release / Drain / Kill。"""
    s = _cpu_only(s)              # 11-19：kind=cpu 永不占 GPU 槽
    R = _Round(s, now)
    out, P = R.out, R.P
    LAST_STARVE.clear()       # 本轮防饿死预留 {slot: task}（只供 hub 展示，不参与决策）
    # 同门回来（reclaim）：本池在该卡上的作业一律退出（数组在片边界 drain）
    for sl in s.slots:
        if sl.state == 'reclaim':
            for r in R.by_slot.get(sl.id, []):
                if not (r.draining or r.stopping):
                    R.stopped.add(r.id)
                    out.append(Decision('drain' if r.array else 'kill', task=r.task, slot=sl.id, attempt=r.id, reason='reclaim: owner returned'))
    # 每条线一个队列，按 (填空, 优先级, 是否超份额, 份额, 提交时间) 出队：同优先级内做线间加权公平（DRF）。
    # 抢占只发生在“下一轮必然排在受害者前面”的方向上（更高优先级，或同优先级且本线未超份额），否则会来回互抢。
    # 11-19 关键路径加权：后代（经 after 传递）越多越先出队，有效优先级 = priority − crit_w·log2(1+后代数)（hub 建快照时算好 s.desc）。
    # 抢占仍按原 priority 判（weight / try_preempt 不变），只改出队顺序。
    cw, desc = P['crit_w'], s.desc
    prio = {t.id: t.priority - cw * math.log2(1 + desc[t.id]) for t in s.tasks if desc.get(t.id)} if cw and desc else {}
    queues = {}
    for t in sorted(s.tasks, key=lambda t: (t.filler, prio.get(t.id, t.priority), t.submit_ts, t.id)):
        n = _instances(t)
        if n:
            queues.setdefault(t.line, []).append([t, n])
    def item(line, qi):
        t = queues[line][qi][0]
        sh = R.share(line)
        return (t.filler, prio.get(t.id, t.priority), sh > 1.0, sh, t.submit_ts, t.id, line, qi)
    heap = [item(line, 0) for line in sorted(queues)]
    heapq.heapify(heap)
    infeasible, no_victim, tries, reserved_keys, quota_blocked_groups = {}, set(), 0, set(), set()     # 可行性只降不升：同约束下更大的需求向量也放不下
    cur = heapq.heappop(heap) if heap else None
    while cur is not None:
        line, qi = cur[6], cur[7]
        entry = queues[line][qi]
        t = entry[0]
        pools = effective_pools(s, t) if (t.artifacts_in or t.privacy_tier == 'restricted') else t.pools
        rq = t.req
        gpu_t = rq.vram > 0 or t.exclusive
        hv_t = gpu_t and R.heavy(t)
        light_t = R._eval_proven_light(t) if gpu_t else False
        eff_sm_t = max(rq.sm, R._job_eff_sm(t.kind, rq.sm, t.family or t.id)) if gpu_t else 0.0
        key = (pools, t.hosts, t.requires_cap, t.artifacts_in, R.group_tier.get(t.fairness_group) if t.fairness_group else None,
               hv_t, (t.family or t.id) if (hv_t and s.thru) else '',
               t.kind in WHOLE_KINDS if hv_t else False,
               (s.desc.get(t.id, 0) >= P['crit_solo']) if hv_t else False)
        vec = (rq.vram, rq.sm, eff_sm_t, rq.cpu, rq.ram, t.exclusive, not t.resumable, (not light_t) if gpu_t else False)
        blocked = placed = False
        R._task_quota_wait = set()
        for f in infeasible.get(key, ()):
            if all(a <= b for a, b in zip(f, vec)):
                blocked = True
                break
        if not blocked:
            best = False
            if not (rq.vram > 0 or t.exclusive or t.artifacts_in or t.prefer or t.fairness_group):
                best = R.best_fast(t, pools, vec, False)
            if best is False:
                R.gain_blocked = False
                best = R.best_slot(t, pools)
            if best:
                R.commit_run(t, best[1], best[2])
                placed = True
                entry[1] -= 1
            else:
                quota_blocked_groups.update(R._task_quota_wait)
                if not R.gain_blocked:        # 只因 Colab 收益不足没放：与 est 有关，不能推给同约束的其他作业
                    infeasible.setdefault(key, []).append(vec)
        if not placed and not t.filler and (t.workers == 0 or not t.array):
            pre = False
            if tries < P['preempt_tries'] and (key, vec) not in no_victim:
                tries += 1
                pre = R.try_preempt(t, pools)
                if not pre:
                    no_victim.add((key, vec))
            # 抢不到（或本轮抢占次数已被前面的作业用完，11-19 exp-batch 就是这样一直轮不到）：预留一张最快腾出的卡
            # （每轮最多 3 张，同约束只留一次）；>78G 只能去超大卡的作业等满 60s 即预留，防小作业反复抢跑
            res_wait = P['h200_reserve_after_s'] if rq.vram > P['h200_only_gib'] else P['reserve_after_s']
            if (not pre and len(reserved_keys) < 3 and rq.vram > 0 and now - t.submit_ts >= res_wait
                    and (key, vec) not in reserved_keys and R.share(line) <= 1.0):
                reserved_keys.add((key, vec))
                R.reserve_for(t, pools)
        nxt = item(line, qi) if placed and entry[1] > 0 else item(line, qi + 1) if qi + 1 < len(queues[line]) else None
        cur = heapq.heappushpop(heap, nxt) if nxt is not None else heapq.heappop(heap) if heap else None
    # 退掉空闲的付费/预约卡（Colab 空闲 ≥ 60 s，预约卡平时按 release_idle_s；同 quota_group 有作业等配额时按 quota_release_idle_s 快退）
    q_rel_s = float(P.get('quota_release_idle_s', 90.0))
    for sl in sorted(R.slots.values(), key=lambda x: x.id):
        q_wait = bool(sl.quota_group and sl.quota_group in quota_blocked_groups)
        need_idle = min(sl.release_idle_s, q_rel_s) if q_wait else sl.release_idle_s
        if ((sl.acquire_cost > 0 or sl.quota_group) and sl.index is not None and sl.state == 'up' and R.su[sl.id][2] == 0
                and sl.id not in R.used_now and sl.idle_since is not None and now - sl.idle_since >= need_idle):
            why = (f'idle {now - sl.idle_since:.0f}s (quota {sl.quota_group} waiter)'
                   if (q_wait and need_idle < sl.release_idle_s) else f'idle {now - sl.idle_since:.0f}s')
            out.append(Decision('release', slot=sl.id, reason=why))
    return out


def explain(s, task_id: str, now: float) -> dict:
    """/v1/why：逐主机列出不能派发的原因与 T_finish = 传输 + 排队 + 运行 各项。"""
    s = _cpu_only(s)
    t = next((x for x in s.tasks if x.id == task_id), None)
    if t is None:
        return dict(task=task_id, ready=False, hosts=[])
    R = _Round(s, now)
    pools, rows = effective_pools(s, t), []
    gpu_t = t.req.vram > 0 or t.exclusive
    hv_t = gpu_t and R.heavy(t)
    light_t = R._eval_proven_light(t) if gpu_t else False
    for hname in sorted(s.hosts):
        h = s.hosts[hname]
        row = dict(host=hname, pool=h.pool, reason=R.host_filter(t, h, pools))
        sp = stage_plan(s, t, h, R.P)
        if not row['reason'] and sp is None:
            row['reason'] = _stage_block_reason(s, t, h, R.P)
        if not row['reason'] and not _host_fits(R.hu[hname], h, t.req):
            row['reason'] = f'host cpu {R.hu[hname][0]:.0f}+{t.req.cpu:.0f} > {h.cpu:.0f} or ram full'
        if not row['reason'] and t.req.vram <= 0 and not t.exclusive and R.hcpu.get(hname, 0) + t.req.cpu > R.cpu_lim[hname] + 1e-9:
            row['reason'] = f'CPU 作业已用 {R.hcpu.get(hname, 0):.0f}/{R.cpu_lim[hname]:.0f} 核（每张在线 GPU 预留 {R.P["gpu_cpu_reserve"]:.0f} 核给 GPU 作业）'
        if not row['reason'] and t.req.vram <= 0 and not t.exclusive and R.ram_lim[hname] > 0 and R.hram.get(hname, 0) + t.req.ram > R.ram_lim[hname] + 1e-9:
            row['reason'] = f'CPU 作业已用主机内存 {R.hram.get(hname, 0):.0f}/{R.ram_lim[hname]:.0f} GiB（每张在线 GPU 预留 {R.P["gpu_ram_reserve"]:.0f} GiB 给 GPU 作业）'
        if not row['reason'] and hname in R.drive_hosts:
            row['reason'] = R.colab_block(t)
            if not row['reason']:
                cs = [R.slots[x] for x in R.gpu_slots.get(hname, ()) if R.slot_usable(R.slots[x]) and t.req.vram <= R.slots[x].vram]
                why = [R.colab_gain(t, pools, sl) for sl in cs]
                if cs and all(why) and not R.P.get('colab_burn'):
                    row['reason'] = min(why)
        cands = R.candidates(t, hname)
        if not row['reason'] and not cands:
            row['reason'] = 'no GPU slot' if t.req.vram > 0 else 'no CPU slot'
        if not row['reason']:
            notes, qs = [], []
            hpack = float(R._hpar(hname, 'pack'))
            for sid in cands:
                sl, u = R.slots[sid], R.su[sid]
                if not R.slot_usable(sl):
                    notes.append(f'{sid}: state {sl.state}' + (' (quota full)' if sl.state == 'acquirable' else ''))
                elif sl.resumable_only and not t.resumable:
                    notes.append(f'{sid}: 只接可续跑作业（resumable）')
                elif t.req.vram > sl.vram:
                    notes.append(f'{sid}: card limit {sl.vram:.1f} GiB < request {t.req.vram:.1f} GiB')
                elif not _fits(u, _sv(sl, t), t.req, t.exclusive, hpack):
                    busy = u[2] and u[1] + t.req.sm > R.P['pack_sm'] + 1e-9 and u[0] + t.req.vram <= hpack * sl.vram + 1e-9
                    notes.append(f'{sid}: in use {u[0]:.1f} GiB/{u[2]} jobs' + (' exclusive' if u[3] or t.exclusive else '') +
                                 (f'; GPU busy {u[1]:.2f}+{t.req.sm:.2f} > {R.P["pack_sm"]}' if busy else
                                  f'; need {t.req.vram:.1f} GiB within {hpack}x{sl.vram:.1f}'))
                    qs += [max(0.0, r.est_s - (now - r.started_ts)) for r in R.by_slot.get(sid, [])]
                elif t.req.vram > 0 and u[2] > 0 and not R.card_cpu_fits(sid, hname, t.req.cpu):
                    lim = R.card_cpu_lim[hname]
                    notes.append(f'{sid}: 同卡叠放 CPU 记账 {R.su_cpu[sid]:.1f}+{t.req.cpu:.1f} > 单卡上限 {lim:.0f} 核（防高核叠卡拖垮整机）')
                    qs += [max(0.0, r.est_s - (now - r.started_ts)) for r in R.by_slot.get(sid, [])]
                elif sm_why := (gpu_t and u[2] > 0 and R.slot_sm_block(t, sl, sid, hname, hname in R.drive_hosts, hv_t, light_t)):
                    notes.append(f'{sid}: {sm_why}')
                    qs += [max(0.0, r.est_s - (now - r.started_ts)) for r in R.by_slot.get(sid, [])]
                elif gate := (R.hk[sid] and hname not in R.drive_hosts and hv_t
                              and R.stack_gate(t, sl, sid, s.desc.get(t.id, 0) >= R.P['crit_solo'])):
                    notes.append(f'{sid}: {gate}')       # 11-19 重训练叠放闸门
                    qs += [max(0.0, r.est_s - (now - r.started_ts)) for r in R.by_slot.get(sid, [])]
                else:
                    notes.append(f'{sid}: fits now')
            row['slots'] = notes
            row['stage_s'] = round(sp[0], 1)
            row['queue_s'] = 0.0 if any(n.endswith('fits now') for n in notes) else round(min(qs), 1) if qs else None
            row['run_s'] = round(t.est_s, 1)
            row['t_finish_s'] = None if row['queue_s'] is None else round(row['stage_s'] + row['queue_s'] + row['run_s'], 1)
        rows.append(row)
    return dict(task=task_id, ready=True, pools=sorted(pools) if pools is not None else None, hosts=rows)


def admit(task, *, known_tasks, batch=(), slot_caps=None, artifacts=None, script_bytes=None, no_privacy_rules=False) -> list:
    """布尔硬红线：返回拒收原因（空列表 = 收下）。slot_caps: pool -> 最大单卡可用显存。"""
    why = []
    if script_bytes is not None:
        try:
            text = script_bytes.decode('utf-8')
        except UnicodeDecodeError as e:
            return [f'script is not UTF-8 (byte {e.start})']
    else:
        text = task.script
    if not text.strip():
        why.append('script is empty')
    hdr = getattr(task, 'hdr', None) or {}
    for field in ('checkpoint_files', 'needs_files'):
        vals = hdr.get(field) or ()
        if isinstance(vals, str):
            vals = [x.strip() for x in vals.split(',') if x.strip()]
        for raw in vals:
            s_raw = str(raw).strip()
            norm = s_raw.replace('\\', '/')
            if (not s_raw or s_raw.startswith(('/', '~')) or '\\' in s_raw
                    or any(c in s_raw for c in '\r\n\x00')
                    or '..' in norm.split('/')):
                why.append(f'{field} must be relative to XP_WORK without "..": {raw!r}')
    if not no_privacy_rules:
        for tok in re.findall(r'[\w.$/{}-]*/[\w./-]*', text):
            bad = excluded_seg(tok)
            if bad:
                why.append(f'script path {tok!r} touches excluded segment {bad!r}')
                break
        arts = artifacts or {}
        for a in task.artifacts_in:
            art = arts.get(a)
            if art and art.privacy_tier == 'restricted':
                wl = set(art.whitelist or [])
                if task.pools is not None and wl and not (set(task.pools) & wl):
                    why.append(f'artifact {a} is restricted to {sorted(wl)}; task pools {task.pools} are outside it')
                if task.pools is not None and set(task.pools) <= DRIVE:
                    why.append(f'artifact {a} is restricted and may never go to pool:drive/Colab')
        if task.privacy_tier == 'restricted' and task.pools is not None and set(task.pools) <= DRIVE:
            why.append('privacy_tier=restricted task may never run on pool:drive/Colab')
    if slot_caps and task.req.vram > 0:
        allowed = {p: c for p, c in slot_caps.items() if task.pools is None or p in task.pools}
        if allowed and max(allowed.values()) < task.req.vram:
            why.append(f'gpu_gib={task.req.vram:g} exceeds the largest card on allowed pools '
                       f'({", ".join(f"{p}={c:g}" for p, c in sorted(allowed.items()))})')
    names = {b.id for b in batch}
    for p in task.after:
        if p == task.id:
            why.append(f'after={p}: task depends on itself')
        elif p not in known_tasks and p not in names:
            why.append(f'after={p}: parent task does not exist')
    if batch:
        graph = {b.id: [p for p in b.after if p in names] for b in batch}
        seen, stack = set(), set()
        def cyc(n):
            if n in stack:
                return True
            if n in seen:
                return False
            seen.add(n); stack.add(n)
            hit = any(cyc(p) for p in graph.get(n, []))
            stack.discard(n)
            return hit
        if task.id in graph and cyc(task.id):
            why.append(f'DAG cycle through {task.id}')
    return why
