#!/usr/bin/env python3
"""逐轮淘汰（successive halving，ASHA 式 rung 淘汰）：现网 xkernel hub 与 xcluster core hub 共用的唯一实现
（2026-11-20 调度总指挥；用户 11-19 批准：“效率永远是第一位”）。规则见 executor-rules §1.9a。

声明（同组成员必须一字不差）：
  作业头   # halving=<group>:<metric>:<min|max>:<rungs>:<keep>[:<min_members>[:<timeout_x>]]
           例 # halving=lr-sweep:val_mae:min:0.2,0.5:0.5:4:2
  计划顶层 "halving": {"group": "lr-sweep", "metric": "val_mae", "mode": "min", "rungs": [0.2, 0.5], "keep": 0.5,
                       "min_members": 4, "timeout_x": 2}（单个作业写 "halving": false 退出，如汇总作业）
  submit   --halving lr-sweep:val_mae:min:0.2,0.5:0.5
作业侧上报（复用进度文件 $JOB_PROGRESS，不另开通道；agent 随心跳回执带给 hub）：
  from job_progress import update
  update(step, total, stage="train", halving={"frac": step / total, "metric": val_mae, "split": "val"})
  shell：python3 tools/scripts/job_progress.py <done> <total> <stage> halving=<frac>:<metric>:val
  每个 rung 处（frac ≥ 0.2、≥ 0.5 …）至少报一次；frac 跨过某个 rung 时第一次上报的 metric 就是该 rung 的成绩。

判定（hub 每轮调用 Engine.step）：
  * rung r 的保留线：已报成员 ≥ min_members（后续 rung 为 min(min_members, 仍在组内的成员数)）且已开跑的成员都报了或已超时，
    或者距首个上报已过 timeout_x × 该 rung 中位到达用时（成员不足时也按此在已报者里定）；至少 2 个成员报了才定。
  * 定线时按 metric 排名，保留前 ceil(keep × n) 名（与保留线打平的保留），其余在跑/排队的取消；之后迟报的成员按已定阈值判。
  * 红线：split 不是 val/dev（或含 test/sealed/holdout）→ 本组停止淘汰并告警；声明的 metric 名含 test/sealed 直接拒收。
  * 被淘汰的作业是取消（cancelled），不计重试、冷却、熔断；只依赖它的下游连带取消，汇总多个成员的下游（还有同组血缘的
    父作业活着）跳过已淘汰的父作业继续等其余父作业。
"""
from __future__ import annotations
import math, re

TERMINAL = ('done', 'failed', 'cancelled')
LIVE = ('pending', 'running')
MODES = ('min', 'max')
OK_SPLITS = ('val', 'dev')
_RED = re.compile(r'test|sealed|holdout|held-?out', re.I)
_GROUP = re.compile(r'[\w.+-]{1,80}')
_METRIC = re.compile(r'[\w.@/+-]{1,80}')
KEYS = ('group', 'metric', 'mode', 'rungs', 'keep', 'min_members', 'timeout_x')


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def parse(spec) -> dict:
    """声明（字符串或 dict）→ 规范 dict；不合法抛 ValueError（原因写全）。"""
    if isinstance(spec, str):
        p = spec.strip().split(':')
        if not 5 <= len(p) <= 7:
            raise ValueError(f'halving={spec!r}：应为 group:metric:min|max:rungs:keep[:min_members[:timeout_x]]')
        d = dict(zip(KEYS, p[:5] + [x for x in p[5:] if x]))
        d['rungs'] = [x for x in d['rungs'].split(',') if x]
    elif isinstance(spec, dict):
        d = {k: v for k, v in spec.items() if v is not None}
        if set(d) - set(KEYS):
            raise ValueError(f'halving 未知字段 {sorted(set(d) - set(KEYS))}（只认 {list(KEYS)}）')
    else:
        raise ValueError('halving 声明须是字符串或对象')
    g, m, mode = str(d.get('group', '')), str(d.get('metric', '')), str(d.get('mode', '')).lower()
    if not _GROUP.fullmatch(g):
        raise ValueError(f'halving group={g!r} 不合法（字母数字 . _ + -，≤80 字符）')
    if not _METRIC.fullmatch(m):
        raise ValueError(f'halving metric={m!r} 不合法')
    if _RED.search(m):
        raise ValueError(f'halving metric={m!r} 像测试集指标：逐轮淘汰只能用验证集指标（红线）')
    if mode not in MODES:
        raise ValueError(f'halving mode={mode!r} 只能是 min 或 max')
    try:
        rungs = sorted({float(x) for x in (d.get('rungs') or [])})
        keep = float(d.get('keep'))
        mm = int(d.get('min_members', 4))
        tx = float(d.get('timeout_x', 2))
    except (TypeError, ValueError):
        raise ValueError(f'halving rungs/keep/min_members/timeout_x 须是数字：{spec!r}')
    if not 1 <= len(rungs) <= 6 or any(not 0 < r < 1 for r in rungs):
        raise ValueError(f'halving rungs={rungs} 须是 1–6 个 (0,1) 之间的训练进度比例')
    if not 0 < keep < 1:
        raise ValueError(f'halving keep={keep} 须在 (0,1)')
    if mm < 2:
        raise ValueError(f'halving min_members={mm} 至少 2')
    if not 1 <= tx <= 20:
        raise ValueError(f'halving timeout_x={tx} 须在 [1,20]')
    return dict(group=g, metric=m, mode=mode, rungs=rungs, keep=keep, min_members=mm, timeout_x=tx)


def canon(d: dict) -> str:
    return f"{d['group']}:{d['metric']}:{d['mode']}:{','.join(f'{r:g}' for r in d['rungs'])}:{d['keep']:g}:{d['min_members']}:{d['timeout_x']:g}"


def rkey(r: float) -> str:
    return f'{r:g}'


def check(rep):
    """作业上报 → (规范 dict | None, 错误 | None, 是否红线)。split 不是 val/dev 一律按红线处理（拒绝淘汰并告警）。"""
    if not isinstance(rep, dict):
        return None, f'上报不是对象：{str(rep)[:60]}', False
    split = str(rep.get('split') or '').strip()
    if _RED.search(split) or split.lower() not in OK_SPLITS:
        return None, f'split={split!r}（只认 val/dev）', True
    frac, metric = rep.get('frac'), rep.get('metric')
    if not _num(frac) or not -1e-9 <= frac <= 1 + 1e-6:
        return None, f'frac={frac!r} 须是 0–1 的数', False
    if not _num(metric):
        return None, f'metric={metric!r} 不是有限数', False
    return dict(frac=float(frac), metric=float(metric), split=split.lower()), None, False


class Engine:
    """组状态 state：{"<line>/<group>": {spec, rungs: {"0.2": {threshold, n, keep_n, ts, by, ranked, late}}, blocked, wait}}，
    由 hub 持久化（xkernel 写 JSON 文件，xcluster 写 kv 表）。成员自己的上报与淘汰结论记在作业 hdr：
    hdr['halving_rep'] = {"0.2": [metric, ts, 到达用时 s, frac]}，hdr['halving_elim'] = {group, rung, metric, rank, n, reason, …}。
    作业对象只需有 id / line / state / hdr / after / items 属性（两个 hub 的 Task 都满足）。"""

    def __init__(self, state=None, save=None, alert=None, persist=None):
        """save(t)：成员 hdr 改了要落库；alert(group, msg)：红线告警；persist(state)：组状态落盘。都可省（xkernel 用返回值自己处理）。"""
        self.state = state if isinstance(state, dict) else {}
        self.dirty, self.last = True, 0.0
        self.on_save, self.on_alert, self.on_persist = save, alert, persist

    @staticmethod
    def key(t):
        txt = (t.hdr or {}).get('halving')
        return f"{t.line}/{txt.split(':', 1)[0]}" if txt else None

    def group(self, gk, txt):
        g = self.state.setdefault(gk, dict(spec=txt, rungs={}))
        g.setdefault('rungs', {})
        return g

    def admit(self, t, known) -> list:
        """提交时：校验声明、写回规范串；同组已有不同声明且仍有未结束成员 → 拒收。返回拒收原因列表。"""
        txt = (t.hdr or {}).get('halving')
        if not txt:
            return []
        try:
            d = parse(txt)
        except ValueError as e:
            return [str(e)]
        if getattr(t, 'items', None):
            return ['TaskArray 不支持 halving（逐片作业没有可比的中间指标）']
        c = t.hdr['halving'] = canon(d)
        gk = f'{t.line}/{d["group"]}'
        g = self.state.get(gk)
        if g and g.get('spec') == c and not g.get('blocked'):
            self.dirty = True
            return []                         # 快路径：同组已有同一声明（大批提交不逐个扫全部作业）
        peers = [x for x in known if x is not t and x.id != t.id and self.key(x) == gk]
        alive = [x for x in peers if x.state not in TERMINAL]
        old = (g or {}).get('spec') or next((x.hdr['halving'] for x in peers), None)
        if old and old != c and any(x.hdr.get('halving') == old for x in alive):
            return [f'halving 组 {gk} 已有不同声明 {old}（同组成员必须完全一致）']
        if g and (g.get('spec') != c or (g.get('blocked') and not alive)):
            self.state.pop(gk)                # 旧成员都已结束（或红线封禁后改好重提）：按新声明重开一组
        self.group(gk, c)
        self.dirty = True
        return []

    def report(self, t, rep, started_ts, now):
        """记一次上报（t / rep 为 None 时什么都不做）。返回 (作业 hdr 是否改了, 红线告警文本 | None)，并调用构造时给的回调。"""
        changed, red = self._report(t, rep, started_ts, now) if t is not None else (False, None)
        if changed and self.on_save:
            self.on_save(t)
        if red and self.on_alert:
            self.on_alert(self.key(t), red)
        if red and self.on_persist:
            self.on_persist(self.state)
        return changed, red

    def tick(self, tasks, started, now, cancel, every=30.0):
        """有新上报/提交时或每 every 秒（超时判定）跑一次 step；对每个被淘汰成员调用 cancel(动作 dict)，再落盘组状态。"""
        if not (self.dirty or now - self.last >= every):
            return []
        self.last = now
        acts = self.step(tasks, started, now)
        for e in acts:
            cancel(e)
        if self.on_persist:
            self.on_persist(self.state)
        return acts

    def _report(self, t, rep, started_ts, now):
        txt = (t.hdr or {}).get('halving')
        if not txt or rep is None or t.hdr.get('halving_elim'):
            return False, None
        d, gk = parse(txt), self.key(t)
        g = self.group(gk, txt)
        norm, err, red = check(rep)
        if err:
            if red and not g.get('blocked'):
                g['blocked'] = (f'halving 组 {gk} 拒绝淘汰（红线）：{t.id} 上报 {err}，逐轮淘汰只认验证集指标；'
                                f'本组停止淘汰、成员照常跑完。改作业只报验证集后重新提交本组')
                self.dirty = True
                return False, g['blocked']
            if not red and t.hdr.get('halving_bad') != err:
                t.hdr['halving_bad'] = err
                return True, None
            return False, None
        reps, changed = t.hdr.setdefault('halving_rep', {}), False
        for r in d['rungs']:
            k = rkey(r)
            if norm['frac'] + 1e-9 >= r and k not in reps:
                reps[k] = [norm['metric'], round(now, 3), round(now - started_ts, 1) if started_ts else None, round(norm['frac'], 4)]
                changed = True
        if changed:
            t.hdr.pop('halving_bad', None)
            self.dirty = True
        return changed, None

    def step(self, tasks, started, now) -> list:
        """每轮：对每个组按 rung 顺序定线/判迟报。started：task -> 在跑尝试的开跑时间。返回本轮要取消的成员
        [{task, group, rung, metric, rank, n, threshold, keep_n, late, reason}]，并已写进成员 hdr['halving_elim']。"""
        groups = {}
        for t in tasks:
            gk = self.key(t)
            if gk:
                groups.setdefault(gk, []).append(t)
        acts = []
        for gk in [k for k, g in self.state.items() if k not in groups and now - g.get('seen', now) > 7 * 86400]:
            self.state.pop(gk)                # 成员都已归档 7 天：组状态清掉
        for gk, ms in groups.items():
            txt = next((t.hdr['halving'] for t in ms if t.state not in TERMINAL), ms[0].hdr['halving'])
            g = self.group(gk, txt)
            g['seen'] = round(now)
            if g.get('blocked') or all(t.state in TERMINAL for t in ms):
                continue
            members = {t.id: t for t in ms if t.hdr['halving'] == g['spec']}
            acts += self._decide(gk, g, parse(g['spec']), members, started, now)
        self.dirty = False
        return acts

    def _decide(self, gk, g, spec, members, started, now):
        mode, metric = spec['mode'], spec['metric']
        better = (lambda a, b: a < b) if mode == 'min' else (lambda a, b: a > b)
        live = lambda i: members[i].state in LIVE
        elim = {i for i, t in members.items() if t.hdr.get('halving_elim')}
        acts = []
        for idx, r in enumerate(spec['rungs']):
            k = rkey(r)
            R = g['rungs'].get(k)
            reps = {i: t.hdr['halving_rep'][k] for i, t in members.items() if i not in elim and k in (t.hdr.get('halving_rep') or {})}
            if R is None:
                elig = [i for i in members if i not in elim and (i in reps or live(i))]
                need = spec['min_members'] if idx == 0 else min(spec['min_members'], len(elig))
                reach = sorted(v[2] for v in reps.values() if _num(v[2]) and v[2] > 0)
                tmo = spec['timeout_x'] * reach[len(reach) // 2] if reach else None
                first = min((v[1] for v in reps.values()), default=None)
                late = lambda i: tmo is not None and now - started[i] > tmo
                inflight = [i for i in elig if i not in reps and started.get(i) and not late(i)]
                quorum = len(reps) >= need and not inflight
                timed_out = tmo is not None and first is not None and now - first >= tmo
                if len(reps) < 2 or not (quorum or timed_out):
                    g.setdefault('wait', {})[k] = dict(reported=len(reps), need=need, inflight=len(inflight),
                                                       deadline=round(first + tmo) if tmo is not None and first is not None else None)
                    break
                ranked = sorted(reps.items(), key=lambda kv: (kv[1][0] if mode == 'min' else -kv[1][0], kv[0]))
                n = len(ranked)
                kn = max(1, math.ceil(spec['keep'] * n - 1e-9))
                thr = ranked[kn - 1][1][0]
                R = g['rungs'][k] = dict(threshold=thr, n=n, keep_n=kn, ts=round(now), by='quorum' if quorum else 'timeout',
                                         ranked=[[i, v[0]] for i, v in ranked], late=[])
                (g.get('wait') or {}).pop(k, None)
                for pos, (i, v) in enumerate(ranked):
                    if pos >= kn and better(thr, v[0]) and live(i):
                        acts.append(self._mark(members[i], gk, r, metric, v[0], pos + 1, n, thr, kn, False, now))
            else:
                seen = {i for i, _ in R['ranked']} | set(R.get('late') or [])
                for i, v in sorted(reps.items()):
                    if i in seen:
                        continue
                    R.setdefault('late', []).append(i)
                    vals = [m for _, m in R['ranked']]
                    if better(R['threshold'], v[0]) and live(i):
                        rank = 1 + sum(better(m, v[0]) for m in vals)
                        acts.append(self._mark(members[i], gk, r, metric, v[0], rank, len(vals) + 1, R['threshold'], R['keep_n'], True, now))
            elim |= {a['task'] for a in acts}
        return acts

    @staticmethod
    def _mark(t, gk, r, metric, v, rank, n, thr, kn, late, now):
        reason = (f"逐轮淘汰{'（迟报）' if late else ''}：rung {r:g} 处 {metric}={v:.6g} 排名 {rank}/{n}，低于保留线"
                  f"（保留前 {kn} 名，阈值 {metric}={thr:.6g}，组 {gk}）")
        e = dict(group=gk, rung=r, metric=v, rank=rank, n=n, threshold=thr, keep_n=kn, late=late, reason=reason, ts=round(now, 3))
        t.hdr['halving_elim'] = e
        return dict(e, task=t.id)

    def lineage(self, t, by_id, memo=None, depth=0):
        """作业及其祖先声明过的 halving 组（汇总作业判定用）。"""
        memo = {} if memo is None else memo
        if t.id in memo:
            return memo[t.id]
        memo[t.id] = out = {self.key(t)} - {None}
        for p in (t.after if depth < 50 else ()):
            if p in by_id:
                out |= self.lineage(by_id[p], by_id, memo, depth + 1)
        return out

    def parent_gate(self, t, parents, by_id):
        """有父作业被淘汰时：返回 (连带取消原因 | None, 用来判就绪的父作业)。父作业里还有同组血缘的活作业 → 汇总作业，
        跳过已淘汰的父作业；否则连带取消（并在 hdr 记下 halving_elim，孙作业据此继续连带）。"""
        E = [p for p in parents if p is not None and (p.hdr or {}).get('halving_elim')]
        if not E:
            return None, parents
        groups = {p.hdr['halving_elim'].get('group') for p in E}
        alive = [p for p in parents if p is not None and not (p.hdr or {}).get('halving_elim')]
        memo = {}
        if any(self.lineage(p, by_id, memo) & groups for p in alive):
            return None, alive
        e = E[0].hdr['halving_elim']
        reason = f"逐轮淘汰连带：上游 {E[0].id} 已淘汰（{e.get('reason', '')[:100]}）"
        t.hdr['halving_elim'] = dict(group=e.get('group'), cascade_of=E[0].id, reason=reason)
        return reason, parents

    def why(self, t) -> dict | None:
        txt = (t.hdr or {}).get('halving')
        if not txt:
            return None
        g = self.state.get(self.key(t)) or {}
        out = dict(group=self.key(t), spec=txt, reports=t.hdr.get('halving_rep') or {},
                   rungs={k: {x: R[x] for x in ('threshold', 'n', 'keep_n', 'by')} for k, R in (g.get('rungs') or {}).items()})
        for k, src in (('eliminated', (t.hdr.get('halving_elim') or {}).get('reason')), ('blocked', g.get('blocked')),
                       ('waiting', g.get('wait')), ('bad_report', t.hdr.get('halving_bad'))):
            if src:
                out[k] = src
        return out


# ---------------------------------------------------------------- xcluster core 的胶水（放 core 外，守住 core ≤2,450 行预算）
def for_xcluster(hub, state):
    """xcluster hub 用的 Engine：成员 hdr 改了就落库，红线进 hub 告警（crit），组状态写 kv 表。"""
    return Engine(state, save=lambda t: hub.save('task', t),
                  alert=lambda g, m: hub.alert(f'halving_refused:{g}', 'crit', m),
                  persist=lambda st: hub.db.put('kv', 'halving', st))


def xc_round(hub, now):
    """xcluster 每轮调用：从尝试回执收上报（measure 把心跳里的 halving 存进 a.receipt，exit 回执同样带）→ 判定 →
    被淘汰的成员 op_cancel（排队的直接取消，在跑的 kill；退出记 preempted，不计重试、冷却、熔断）。"""
    seen = hub.__dict__.setdefault('_hv_seen', {})
    for a in list(hub.attempts.values()):
        rep = (a.receipt or {}).get('halving')
        if rep and seen.get(a.id) != rep and (a.state in ('starting', 'running') or now - (a.finished_ts or 0) < 600):
            seen[a.id] = rep
            hub.hv.report(hub.tasks.get(a.task), rep, a.started_ts or None, now)
    for k in [k for k in seen if k not in hub.attempts]:
        del seen[k]
    started = {a.task: a.started_ts for a in hub.attempts.values() if a.state == 'running' and a.started_ts}

    def cancel(e):
        hub.op_cancel(e['task'], now, e['reason'])
        hub.log('halving_elim', **{k: e[k] for k in ('task', 'group', 'rung', 'metric', 'rank', 'n', 'threshold', 'late', 'reason')})
    return hub.hv.tick(hub.tasks.values(), started, now, cancel)
