"""算力效率口径（2026-11-20 调度总指挥；用户 11-19 批准“效率永远第一”）。纯标准库、无副作用。

xkernel hub、xcluster hub、面板与周报（waste_report.py）共用这一份口径，避免各算各的：

1. goodput 效率 = 作业实测速率 ÷ 同族在最佳卡型上实测的 n=1（独占一卡）速率。
   速率 = agent 按作业进度文件 done 计数算的近 10 分钟斜率（receipt.rate_per_s，作业自己的条/步每秒）。
   n=1 参照来自：hub 吞吐表 thru_stats 的 by_n['1']（近 6 h、≥2 个样本的中位数）+ 尝试记录里整段独占一卡的作业
   （每个 (族, 卡型) ≥2 个样本取中位数）+ hub 持久化的近 7 天参照；同一 (族, 卡型) 取最大。没有参照就不算（显示 —）。
2. MFU = flops_per_step × 步/秒 ÷ 该卡 BF16 稠密峰值。只在作业脚本头声明 `# flops_per_step=<数>`（或收据里有
   flops_per_step）时计算；flops_per_step 指进度文件 done 每 +1 对应的浮点运算数。没声明显示 —，不编数。
3. 浪费卡时（按族、按时间窗）：
   a) 失败/丢失：state ∈ {failed, lost}，不含内存熔断让出（reason 含 HOST_OOM）与抢占（preempted）；
   b) 取消/淘汰：reason 以 “逐轮淘汰” / “halving” / “cancel” 开头，或作业 hdr 有 halving_elim（逐轮淘汰、手动取消、别的 agent 同时在建而撤掉）；
   c) 叠放争用损失 = 实际卡时 × (1 − 实际速率 / 同族同卡型 n=1 速率)，只在有该参照、且作业确实与别的作业同卡时算；
   d) 空闲卡：面板已有“今日空闲卡时”，这里不重算。
   “实际卡时”= 作业占卡的时间按同卡同时在跑的作业数均分（同卡 n 个就各记 1/n），所以各族卡时相加 = 真实的卡忙碌时间，不重复计。
"""
from __future__ import annotations

import re
import time

# BF16 稠密峰值（Tensor Core、FP32 累加、不计 2:4 稀疏），每卡 TFLOPS。与 compute_dashboard.html 的 GPU_PEAK 同一张表。
# 来源：NVIDIA 数据手册/架构白皮书——A100/A800 312；H100/H200 SXM 989.5；H200 NVL 835.5（官方 1671 为稀疏值）；
# L40S 362.05；L40 181.05；L4 121（官方 242 为稀疏值）；Ada 白皮书 RTX 4090 165.2；
# RTX 4090 D 147.1（估计：按 114/128 SM 同频折算）；Blackwell 白皮书 RTX 5090 209.5（FP32 累加；FP16 累加为 419）；
# RTX 5090 Laptop 约 114（估计：随 TGP 变化，取最高功耗档）。
PEAKS = [
    (r'H200.*NVL|NVL.*H200', 835.5, 'H200 NVL', ''), (r'H200', 989.5, 'H200 SXM', ''),
    (r'H800.*PCIE', 756.0, 'H800 PCIe', ''), (r'H800', 989.5, 'H800 SXM', ''),
    (r'H100.*PCIE', 756.0, 'H100 PCIe', ''), (r'H100.*NVL', 835.5, 'H100 NVL', ''), (r'H100', 989.5, 'H100 SXM', ''),
    (r'A800', 312.0, 'A800', ''), (r'A100', 312.0, 'A100', ''),
    (r'L40S', 362.05, 'L40S', ''), (r'L40\b', 181.05, 'L40', ''), (r'\bL4\b', 121.0, 'L4', ''),
    (r'4090\s*D\b', 147.1, 'RTX 4090 D', '估计'), (r'4090.*LAPTOP', None, 'RTX 4090 Laptop', ''), (r'4090', 165.2, 'RTX 4090', ''),
    (r'5090.*LAPTOP', 114.0, 'RTX 5090 Laptop', '估计'), (r'5090', 209.5, 'RTX 5090', ''),
]
TIER_NAME = {'a100': 'A100', 'l4': 'L4', '141g': 'H200 NVL', '80g': 'A800', '32g': 'L40S'}   # 无遥测卡名时（Colab 等）按卡型兜底
_FLOPS = re.compile(r'^\s*#\s*flops_per_step\s*=\s*([0-9][0-9.eE+-]*)', re.M)
WINDOW_STACK_MIN = 1.05     # 时间平均同卡作业数 > 1.05 才算“叠放”
SOLO_MAX = 1.02             # ≤ 1.02 算整段独占（可作 n=1 样本）
SOLO_MIN_RUN_S = 1800.0     # n=1 样本至少跑满 30 分钟
EFF_MAX = 1.5               # 速率超过参照 1.5 倍：参照与该作业不可比（进度单位/阶段不同，或参照不在最佳卡型），不出效率


def peak_tflops(name='', total_gib=None, tier=''):
    """(TFLOPS, 型号, 备注) 或 None。"""
    n = str(name or '').upper().strip()
    if not n or n in ('GPU', 'NVIDIA', 'UNKNOWN'):
        n = TIER_NAME.get(str(tier or '').lower(), '').upper()
    if '5090' in n and 'LAPTOP' not in n and total_gib and 0 < total_gib < 28:
        n += ' LAPTOP'
    for pat, tf, model, note in PEAKS:
        if re.search(pat, n):
            return (tf, model, note) if tf else None
    return None


def flops_per_step(script='', receipt=None):
    v = (receipt or {}).get('flops_per_step')
    if not isinstance(v, (int, float)):
        m = _FLOPS.search(script or '')
        try:
            v = float(m.group(1)) if m else None
        except ValueError:
            v = None
    return float(v) if isinstance(v, (int, float)) and v > 0 else None


def kind(row):
    """fail | cancel | preempt | done | running —— 浪费分类用。"""
    st, why = row.get('state'), str(row.get('reason') or '')
    tw = str(row.get('task_reason') or '')
    if why.startswith(('逐轮淘汰', 'halving', 'cancel')) or tw.startswith('逐轮淘汰'):
        return 'cancel'
    if st in ('failed', 'lost'):
        return 'preempt' if 'HOST_OOM' in why else 'fail'
    if st == 'preempted':
        return 'preempt'
    return 'running' if st in ('starting', 'running') else 'done'


def share(rows, t0, t1):
    """按卡扫描：给每行补 gpu_h（[t0,t1] 内按同卡在跑数均分的卡时）、n_avg（整段运行的时间平均同卡作业数）、
    mixed（是否与别的族同卡过）。行需要 id、slot、start、end（None = 仍在跑，按 t1 截止）、family。"""
    by = {}
    for r in rows:
        r.update(gpu_h=0.0, n_avg=None, mixed=False, _t=0.0, _n=0.0)
        if r.get('start') and r.get('slot'):
            by.setdefault(r['slot'], []).append(r)
    for rs in by.values():
        ev = sorted({x for r in rs for x in (r['start'], r['end'] if r.get('end') else t1)})
        for a, b in zip(ev, ev[1:]):
            if b <= a:
                continue
            on = [r for r in rs if r['start'] <= a and (r['end'] if r.get('end') else t1) >= b]
            if not on:
                continue
            k, fams = len(on), {r.get('family') for r in on}
            lo, hi = max(a, t0), min(b, t1)
            for r in on:
                r['_t'] += b - a
                r['_n'] += (b - a) * k
                if len(fams) > 1:
                    r['mixed'] = True
                if hi > lo:
                    r['gpu_h'] += (hi - lo) / k / 3600
    for r in rows:
        t, n = r.pop('_t', 0.0), r.pop('_n', 0.0)
        r['n_avg'] = round(n / t, 3) if t > 0 else None
        r['run_s'] = t
    return rows


def refs(rows, extra=None):
    """(族, 卡型) -> n=1 单作业速率。rows 需已过 share()；extra = {(族, 卡型): 速率}（hub 吞吐表 / 持久化参照），同键取最大。
    尝试记录里的速率是结束前最后 10 分钟的斜率：续跑的尾段、收尾评估阶段会低一两个数量级（11-19 实测 0.004 对 0.37），
    所以只收整段独占、跑满 30 分钟、且不低于同族同卡型全部样本中位数 1/4 的样本。"""
    g, allr = {}, {}
    for r in rows:
        if r.get('rate') and r['rate'] > 0 and r.get('tier'):
            allr.setdefault((r['family'], r['tier']), []).append(float(r['rate']))
    for r in rows:
        k = (r.get('family'), r.get('tier'))
        if (r.get('rate') and r['rate'] > 0 and r.get('n_avg') is not None and r['n_avg'] <= SOLO_MAX and r.get('tier')
                and (r.get('run_s') or 0) >= SOLO_MIN_RUN_S and r['rate'] >= 0.25 * sorted(allr[k])[len(allr[k]) // 2]):
            g.setdefault(k, []).append(float(r['rate']))
    out = {k: sorted(v)[len(v) // 2] for k, v in g.items() if len(v) >= 2}
    for k, v in (extra or {}).items():
        if isinstance(v, (int, float)) and v > 0:
            out[k] = max(out.get(k, 0.0), float(v))
    return out


def best(ref):
    """族 -> (最佳 n=1 速率, 卡型)。"""
    out = {}
    for (fam, tier), v in ref.items():
        if v > out.get(fam, (0.0, ''))[0]:
            out[fam] = (v, tier)
    return out


def metrics(row, ref, bst=None):
    """单个尝试：eff（相对本族最佳 n=1）、ref/ref_tier、stack_eff（相对同卡型 n=1）、mfu。缺参照的字段为 None。"""
    bst = bst if bst is not None else best(ref)
    rate, fam = row.get('rate'), row.get('family')
    out = dict(eff=None, ref=None, ref_tier=None, stack_eff=None, mfu=None, n=row.get('n_avg'))
    if isinstance(rate, (int, float)) and rate > 0:
        if fam in bst and rate / bst[fam][0] <= EFF_MAX:
            out.update(eff=round(rate / bst[fam][0], 4), ref=round(bst[fam][0], 6), ref_tier=bst[fam][1])
        same = ref.get((fam, row.get('tier')))
        if same and rate / same <= EFF_MAX:
            out['stack_eff'] = round(rate / same, 4)
        pk = peak_tflops(row.get('gpu_name'), row.get('total_gib'), row.get('tier'))
        if row.get('flops') and pk:
            out['mfu'] = round(row['flops'] * rate / (pk[0] * 1e12), 4)
    return out


def waste(rows, ref, t0, t1):
    """按族汇总 [t0,t1] 的卡时与浪费（单位：卡时）。rows 需已过 share(rows, t0, t1)。"""
    bst = best(ref)
    fams = {}
    for r in rows:
        h = r.get('gpu_h') or 0.0
        if h <= 0:
            continue
        f = fams.setdefault(r.get('family') or r.get('id'), dict(gpu_h=0.0, fail_h=0.0, cancel_h=0.0, stack_h=0.0, stack_cov_h=0.0,
                                                                stacked_h=0.0, eff_w=0.0, eff_h=0.0, mfu_w=0.0, mfu_h=0.0, n=0, line=r.get('line', '')))
        f['gpu_h'] += h
        f['n'] += 1
        k = kind(r)
        if k == 'fail':
            f['fail_h'] += h
        elif k == 'cancel':
            f['cancel_h'] += h
        m = metrics(r, ref, bst)
        if k in ('done', 'running'):
            if (r.get('n_avg') or 1) > WINDOW_STACK_MIN:
                f['stacked_h'] += h
                if m['stack_eff'] is not None:
                    f['stack_h'] += h * max(0.0, 1 - min(1.0, m['stack_eff']))
                    f['stack_cov_h'] += h
            if m['eff'] is not None:
                f['eff_w'] += h * m['eff']
                f['eff_h'] += h
            if m['mfu'] is not None:
                f['mfu_w'] += h * m['mfu']
                f['mfu_h'] += h
    out = []
    for fam, f in fams.items():
        out.append(dict(family=fam, line=f['line'], attempts=f['n'], gpu_h=round(f['gpu_h'], 3), fail_h=round(f['fail_h'], 3),
                        cancel_h=round(f['cancel_h'], 3), stack_h=round(f['stack_h'], 3), stacked_h=round(f['stacked_h'], 3),
                        stack_cov_h=round(f['stack_cov_h'], 3),
                        waste_h=round(f['fail_h'] + f['cancel_h'] + f['stack_h'], 3),
                        eff=round(f['eff_w'] / f['eff_h'], 4) if f['eff_h'] else None, eff_cov_h=round(f['eff_h'], 3),
                        mfu=round(f['mfu_w'] / f['mfu_h'], 4) if f['mfu_h'] else None))
    out.sort(key=lambda x: (-x['waste_h'], -x['gpu_h']))
    tot = {k: round(sum(x[k] for x in out), 3) for k in ('gpu_h', 'fail_h', 'cancel_h', 'stack_h', 'waste_h', 'stacked_h', 'stack_cov_h')}
    return dict(t0=t0, t1=t1, families=out, total=tot, refs=len(ref))


def midnight(now=None):
    now = time.time() if now is None else now
    return time.mktime(time.localtime(now)[:3] + (0, 0, 0, 0, 0, -1))


def task_reason(t):
    h = (t.get('hdr') if isinstance(t, dict) else getattr(t, 'hdr', None)) or {}
    el = h.get('halving_elim')
    return ('逐轮淘汰 ' + str(el.get('reason', '') if isinstance(el, dict) else el)) if el else h.get('cancel_reason', '')


def annotate(view, attempts, tasks, now, st):
    """xcluster hub 用（core 行数预算只够调一行）：在已发布的 view 上补 attempts[*].goodput、waste、n1_ref。
    attempts = Attempt 对象（id/task/slot/started_ts/finished_ts/state/reason/receipt）；tasks = {id: Task}；
    卡型/卡名取 view['slots']；st = 调用方保存的缓存 dict（每 60 s 重算一次参照与浪费）。出错只丢这些附加字段。"""
    try:
        slots = view.get('slots') or {}
        if now - st.get('ts', 0) > 60:
            rows = []
            for a in attempts:
                sl, t = slots.get(a.slot) or {}, tasks.get(a.task)
                if sl.get('index') is None or not a.started_ts:
                    continue
                rows.append(dict(id=a.id, slot=a.slot, start=a.started_ts, end=None if a.state in ('starting', 'running') else a.finished_ts,
                                 state=a.state, reason=a.reason, task_reason=task_reason(t),
                                 family=getattr(t, 'family', '') or a.task, line=getattr(t, 'line', ''), tier=sl.get('tier'),
                                 rate=(a.receipt or {}).get('rate_per_s'), gpu_name=sl.get('name'), total_gib=sl.get('vram'),
                                 flops=flops_per_step(getattr(t, 'script', ''), a.receipt)))
            share(rows, midnight(now), now)
            ref = refs(rows, st.get('extra'))
            st.update(ts=now, ref=ref, best=best(ref), rows={r['id']: r for r in rows}, waste=waste(rows, ref, midnight(now), now))
        live_metrics(view.get('attempts') or {}, st['rows'], st['ref'], st['best'])
        view['waste'] = st['waste']
        view['n1_ref'] = [dict(family=f, tier=tr, rate=round(r, 6)) for (f, tr), r in sorted(st['ref'].items())]
    except Exception:  # noqa: BLE001
        pass
    return view


def live_metrics(atts, rows, ref, bst):
    """在跑尝试补 goodput = {eff, ref, ref_tier, stack_eff, mfu, n（同卡在跑数）, card_eff（同卡 n 个全是本族时的合计）}。"""
    live, card, cnt = {}, {}, {}
    alive = [(aid, v) for aid, v in atts.items() if v.get('state') in ('starting', 'running')]
    for aid, v in alive:
        if aid in rows:
            m = metrics(dict(rows[aid], rate=(v.get('receipt') or {}).get('rate_per_s')), ref, bst)
            live[aid] = m
            if m['eff'] is not None:
                k = (v.get('slot'), rows[aid]['family'])
                card[k] = card.get(k, 0.0) + m['eff']
                cnt[k] = cnt.get(k, 0) + 1
    for aid, m in live.items():
        v = atts[aid]
        n = sum(1 for _, x in alive if x.get('slot') == v.get('slot'))
        k = (v.get('slot'), rows[aid]['family'])
        # 同卡 n 个全是本族且都有效率时才给整卡合计（混族时各族速率单位不同，不能相加）
        v['goodput'] = dict(m, n=n, card_eff=round(card[k], 4) if m['eff'] is not None and n > 1 and cnt.get(k) == n else None)
    return atts
