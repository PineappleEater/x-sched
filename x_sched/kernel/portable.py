"""xkernel 可移植作业（11-20 用户：“数据+代码+环境作为一个整体”，任何空卡都能跑任何作业）——hub 侧逻辑。

Hub 继承 PortableHub；本模块只读写 hub 的内存状态（tasks/artifacts/replicas/staging），全部在 hub 单写线程里执行。
  * 产物登记：作业 done → 在它跑的那台机器上测 # outputs=（旧作业按 --out*/--output-dir "$XP_WORK/…" 推断）的 sha256/字节，
    登记 work:<task>，副本 = 那个池；线配了 home（hub.json line_home）而作业不在 home 跑 → 中转回 home 并核 sha，记 hdr['sync']。
  * 输入解析：可移植作业（声明 # env=，或经 portable_rollout 解钉的旧作业）读的 $XP_WORK 路径 → 按路径前缀找上游 work:<作业>；
    找不到上游的 → work-static:<线>:<路径>，第一次用到时在 home 池测量登记。环境 env:<tag>：副本 = 登记过的 env 副本 ∪ 同名数据标签。
    输入都解析好之前，作业只能去数据所在的池；声明的环境一份副本都没有 → 不派（advice：env <tag> not built yet），绝不回落主机默认 XP_PY。
  * 搬运：求解器 stage 决策 → relay.py 在 hub-host 上中转（不再给目标机发 stage 指令）；副本到位前 hub 不下发 run。
  * 解钉迁移：pin_reason 以 data_local_only 开头的待放作业，按 portable_rollout（作业名前缀列表或 "all"）逐批转成软偏好，
    原值记 hdr['pin_auto_dropped']；dep_local=1 变成“优先父作业所在池”。不动在跑作业。"""
from __future__ import annotations
import json, os, re, time

from . import relay as R

try:
    from .runstats import DETERMINISTIC_ERRS, err_kind
except Exception:  # noqa: BLE001
    DETERMINISTIC_ERRS = ('dst_conflict', 'arg_too_long', 'src_missing')
    
    
    def err_kind(err: str) -> str:
        e = (err or '').lower()
        if 'add-only' in e or '内容不同' in (err or ''):
            return 'dst_conflict'
        if 'argument list too long' in e or 'e2big' in e:
            return 'arg_too_long'
        if 'missing' in e or 'no such file' in e or 'paths missing' in e or 'cannot stat' in e or 'does not exist' in e:
            return 'src_missing'
        if 'sha256 mismatch' in e:
            return 'checksum'
        if any(k in e for k in ('timed out', 'timeout', 'broken pipe', 'connection closed', 'connection reset', 'banner')):
            return 'network'
        if 'token' in e or 'drive' in e:
            return 'drive'
        return 'other' if e else 'unknown'


DETERMINISTIC_ACTIONS = {
    'dst_conflict': '目标池已有同名且内容不同的文件（add-only 保护不覆盖）：请将新作业输出路径改名保留，或人工核验后执行 xctl portable sync 裁决',
    'src_missing': '源池产物文件缺失或已被清理：不再自动重试；若仍需该产物请重跑上游作业或补齐源目录',
    'arg_too_long': '单次打包路径参数超长（E2BIG）：请改为按父目录声明 # outputs= 而非逐文件枚举',
}

LEGACY_RETIRED = 'data_local_only'
HW_TOKENS = ('hw_timing_fairness', 'vram_physical_min', 'vllm_whole_card', 'debug_single_host', 'checkpoint_resume',
             'sealed_data', 'huge_data')
_RED = re.compile(r'(^|/)(tests?|test[-_][^/]*|[^/]*[-_]tests?|holdout|held-?out|private|sealed[^/]*|keys?|secrets?)(/|$)', re.I)
_ABS = re.compile(r'(?<![\w$}.~-])/(data|storage|home|root|mnt|nfs|opt|srv|scratch|Users|media|public|share|workspace)(/|\b)')
MIGRATE_EVERY_S = 60.0
RETRY_S = 600.0
NF_GATE_MAX_S = 3600.0
BACKFILL_EVERY_S = 60.0
BACKFILL_MAX = 40
DRIVE = frozenset({'pool:drive'})


class PortableHub:
    # -------------------------------------------------------------- 初始化与持久状态
    def portable_init(self, p):
        self.relay = R.Relay(self.cfg, deliver=self.relay_deliver, xk_dir=os.path.dirname(os.path.abspath(__file__)))
        self.port_path = p(self.cfg.get('portable_state', os.path.join(os.path.dirname(p(self.cfg.get('db', 'xkernel.db'))), 'portable.json')))
        try:
            with open(self.port_path) as f:
                self.port = json.load(f)
        except (OSError, ValueError):
            self.port = {}
        self.port.setdefault('rollout', self.cfg.get('portable_rollout', []))
        self.port_ts, self.port_block, self.port_cool, self.port_err, self.port_det_fail, self._outs = 0.0, {}, {}, {}, {}, {}
        self.port_measure_err = {}            # artifact -> {pool, rc, missing, err, ts}
        self.port_inputs = {}                 # task -> 本轮解析出的输入（why 用）
        self.port_wait = {}                   # task -> 不能派的原因（环境没建、输入分散）：why / advice 用

    def save_port(self):
        tmp = self.port_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.port, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.port_path)

    def relay_deliver(self, job):
        """relay 线程结束一项：排进 hub 单写线程处理（测试 inline 模式直接处理）。"""
        if self.relay.inline:
            return self.on_relay(job)
        import threading
        self.q.put((self.on_relay, (job,), {}, threading.Event()))

    def line_home(self, line):
        lh = self.cfg.get('line_home') or {}
        if not line:
            return self.cfg.get('default_line_home') or lh.get('*')
        if line in lh:
            return lh[line]
        if '-' in line:
            pfx = line.split('-', 1)[0]
            if pfx in lh:
                return lh[pfx]
        return self.cfg.get('default_line_home') or lh.get('*')

    def output_paths_on(self, pool, rels):
        base = ''
        if pool and getattr(self, 'relay', None):
            try:
                base = self.relay.base(pool, 'work') or ''
            except Exception:  # noqa: BLE001
                base = ''
        clean = [r for r in (rels or ()) if r]
        paths = [os.path.join(base, r) for r in clean] if base else list(clean)
        return base, paths

    def output_locations(self, t):
        """Return resolved landing pool, work_dir, concrete output paths and drive_archive info for xctl show."""
        hdr = t.hdr or {}
        sy = hdr.get('sync') or {}
        art = self.artifacts.get('work:' + t.id)
        rels = list((art.rels if art else None) or self.task_outputs(t) or [])
        done_host = getattr(self, 'done_host', {}).get(t.id)
        pool = sy.get('pool') or (self.out_pool(done_host) if done_host else None) or self.task_home(t)
        wdir = sy.get('work_dir') or ''
        paths = list(sy.get('paths') or [])
        if not paths and rels:
            wdir2, paths = self.output_paths_on(pool, rels)
            wdir = wdir or wdir2
        out = dict(state=sy.get('state') or ('none' if hdr.get('outputs_none') else ('done' if t.state == 'done' else t.state)),
                   pool=pool, host=done_host, work_dir=wdir, paths=paths)
        if hdr.get('drive_archive'):
            out['drive_archive'] = hdr['drive_archive']
        if hdr.get('partial_sync'):
            out['partial_sync'] = hdr['partial_sync']
        return out

    def task_home(self, t):
        """11-21（vision）：作业头 # home=<池> 按作业覆盖 line_home（大扫描产出回 gpu-node-c、不回 vol）。
        写 gpu-cluster 或 pool:gpu-cluster 都行；gpu-node-c（共享数据池、没有 work 目录）按别名换成 pool:gpu-cluster（hub.json relay.home_alias 可加）。
        池名不在中转配置里或没有 work 目录就忽略、退回 line_home（并记一次日志）。"""
        if t is None:
            return None
        h = str(((t.hdr or {}).get('home')) or '').strip()
        if h:
            try:
                from . import cluster as _cl
                base_alias = _cl.home_aliases()
            except ImportError:
                base_alias = {}
            pool = h if h.startswith('pool:') else 'pool:' + h
            alias = dict({'pool:gpu-node-c': 'pool:gpu-cluster'}, **base_alias, **((self.cfg.get('relay') or {}).get('home_alias') or {}))
            pool = alias.get(pool, pool)          # 共享数据池没有 work 目录：gpu-node-c → gpu-cluster（work 在同一块 NAS 上）
            pools = getattr(getattr(self, 'relay', None), 'pools', None) or {}
            if not pools or (pool in pools and (pools[pool] or {}).get('work')):
                return pool
            if not getattr(self, '_bad_home_logged', None):
                self._bad_home_logged = set()
            if t.id not in self._bad_home_logged:
                self._bad_home_logged.add(t.id)
                try:
                    self.log('bad_home', task=t.id, home=h)
                except Exception:                       # noqa: BLE001
                    pass
        return self.line_home(t.line)

    # -------------------------------------------------------------- 产物与输入
    def task_outputs(self, t):
        if (t.hdr or {}).get('outputs_none'):
            return []
        k = (t.id, len(t.script or ''))
        if k not in self._outs:
            decl = (t.hdr or {}).get('outputs')
            if decl is None:                  # 11-20 前提交的作业：hdr 里没存，从脚本头重读 # outputs=
                try:
                    from .schema import header
                    decl = header(t.script or '').get('outputs') or []
                except ValueError:
                    decl = []
            self._outs[k] = R.outputs_of(t.script, decl)
        return self._outs[k]

    def is_portable(self, t):
        h = t.hdr or {}
        return bool(h.get('env') or h.get('portable'))

    def producer_of(self, t, rel):
        """rel 落在哪个作业的产物下：先找父作业，再找全局（未失败/取消的）。"""
        for pid in list(t.after):
            p = self.tasks.get(pid)
            if p and R.under(rel, self.task_outputs(p)):
                return pid
        idx = getattr(self, '_prod_idx', None)
        if idx is None or self._prod_n != len(self.tasks):
            idx = {}
            for x in self.tasks.values():
                if x.state not in ('failed', 'cancelled'):
                    for o in self.task_outputs(x):
                        idx.setdefault(o, x.id)
            self._prod_idx, self._prod_n = idx, len(self.tasks)
        parts = rel.split('/')
        for i in range(len(parts), 0, -1):
            pid = idx.get('/'.join(parts[:i]))
            if pid and pid != t.id:
                return pid
        return None

    def env_tag(self, t):
        h = t.hdr or {}
        return h.get('env') or ''

    def env_reps(self, tag):
        """env:<tag> 的副本：登记过的 env 副本 + 同名数据标签（如 vision-stack-t280-cu128-cudnn91002 在 xpool_machines.json）。"""
        reps = dict(self.replicas.get('env:' + tag) or {})
        for pool, path in (self.replicas.get(tag) or {}).items():
            reps.setdefault(pool, path)
        return reps

    def unbundled_needs_files(self, t):
        """筛出未随代码快照（code_sha / git_commit）分发的 needs_files（不含作业运行期写出的 checkpoint_files）。"""
        h = t.hdr or {}
        if h.get('nf_gate_expired'):
            return []
        raw_list = list(h.get('needs_files') or [])
        if not raw_list:
            return []
        outs = self.task_outputs(t)
        csha = str(h.get('code_sha') or '').strip()
        gc = str(h.get('git_commit') or '').strip()
        has_blob = bool(csha and hasattr(self, 'code_bytes') and self.code_bytes(csha) > 0)
        members = self.code_members(csha) if has_blob and hasattr(self, 'code_members') else frozenset()
        code_dirs = [c.rstrip('/') for c in (h.get('code') or []) if c]
        out = []
        for raw in raw_list:
            r = R.norm(raw)
            if not r or R.under(r, outs) or r in out:
                continue
            if has_blob:
                if r in members:
                    continue
                if gc and r.startswith('tools/') and not R.BLOB.search(r):
                    continue
            elif csha:
                if not R.BLOB.search(r) and (r.startswith('tools/') or any(r == c or r.startswith(c + '/') for c in code_dirs)):
                    continue
            elif gc and r.startswith('tools/') and not R.BLOB.search(r):
                continue
            out.append(r)
        return out

    def work_inputs(self, t):
        """[(artifact id, kind, rels, producer)]：产物来自上游的 work:<p>，没有上游的 work-static:<线>:<rel>。"""
        h = t.hdr or {}
        outs = self.task_outputs(t)
        _all, refs = R.inputs_of(t.script, outs, h.get('code') or [])
        refs = [r for r in refs if not r.endswith(('.py', '.sh'))]            # 代码走代码快照/needs_files，不当数据搬
        for r in self.unbundled_needs_files(t):
            if r not in refs:
                refs.append(r)
        for pre, extra in (self.cfg.get('portable_extra_inputs') or {}).items():
            if t.id.startswith(pre):
                refs += [r for r in (R.norm(x) for x in extra) if r and r not in refs]
        out, seen = [], set()
        dep = h.get('dep_prefer') == '1' or (h.get('pin_auto_dropped') or {}).get('dep_local') == '1'
        if dep:                                       # 旧 dep_local：上游产物都算输入（脚本里不一定写 $XP_WORK）
            for pid in t.after:
                p = self.tasks.get(pid)
                if p and self.task_outputs(p) and ('work:' + pid) not in seen:
                    seen.add('work:' + pid)
                    out.append(('work:' + pid, 'work', self.task_outputs(p), pid))
        if self._inherits_after_outputs(t):           # Principle A (artifact-locality): auto-inherit declared parent # outputs=
            for pid in t.after:
                p = self.tasks.get(pid)
                pouts = self.declared_parent_outputs(p)
                if pouts and ('work:' + pid) not in seen:
                    seen.add('work:' + pid)
                    out.append(('work:' + pid, 'work', pouts, pid))
        skip_static = str(h.get('pin_reason') or '').strip().lower().startswith('checkpoint_resume')
        for r in refs:
            pid = self.producer_of(t, r)
            if pid:
                if 'work:' + pid not in seen:
                    seen.add('work:' + pid)
                    out.append(('work:' + pid, 'work', self.task_outputs(self.tasks[pid]), pid))
            elif not skip_static:
                aid = f'work-static:{t.line}:{r}'
                if aid not in seen:
                    seen.add(aid)
                    out.append((aid, 'work-static', [r], None))
        return out

    def resolve_inputs(self, t, now):
        """(额外 artifact id, 池限制 set|None, 阻塞原因)。顺带为缺登记的输入排队测量。"""
        ids, restrict, notes = [], None, []
        tag = self.env_tag(t)
        if tag:
            reps = self.env_reps(tag)
            if not reps:
                return ids, None, f'env {tag} not built yet（没有任何池有这个环境；tools/envs/{tag} 建好后 xctl portable env-build {tag} --pool <池>）'
            self.ensure_env_artifact(tag, reps)
            ids.append('env:' + tag)
            unsup = self.relay.env_unsupported_pools(tag, self.pool_of) if self.relay.enabled else set()
            if unsup:
                allowed = (set(self.pool_of.values()) | DRIVE) - unsup
                restrict = allowed if restrict is None else restrict & allowed
        unb_set = set(self.unbundled_needs_files(t))
        orig_pools = list(t.pools or ((t.hdr or {}).get('pin_softened') or {}).get('orig') or [])
        for aid, kind, rels, pid in self.work_inputs(t):
            if aid in self.artifacts and self.replicas.get(aid):
                ids.append(aid)
                continue
            from_nf = any(r in unb_set for r in rels)
            if kind == 'work':
                p = self.tasks.get(pid)
                if p is None or p.state != 'done':
                    pool = self.task_home(p) if p is not None else self.line_home(t.line)   # 上游不在热库/没完成：数据只可能在上游的 home
                else:
                    pool = self.out_pool(self.done_host.get(pid)) or self.task_home(p)
                if pool and p is not None and p.state == 'done':
                    self.request_measure(aid, pool, rels, kind='work', task=pid, now=now)
            else:
                pool = (orig_pools[0] if (from_nf and len(orig_pools) == 1) else self.task_home(t)) or (orig_pools[0] if orig_pools else None)
                if pool:
                    self.request_measure(aid, pool, rels, kind='work-static', now=now)
            if not pool:
                return ids, None, f'输入 {aid} 无法定位（线 {t.line} 没配 line_home）'
            if from_nf and self.relay.enabled:
                me = self.port_measure_err.get(aid)
                if me:
                    miss = ', '.join((me.get('missing') or rels)[:4])
                    return ids, None, f"needs_files missing on {me.get('pool') or pool}: {miss} (measure rc={me.get('rc')}; {me.get('err') or 'file not found'})"
                return ids, None, f'needs_files 输入 {aid} 未在 hub replicas 登记，已在 {pool} 触发测量预热'
            notes.append(f'{aid} 登记中 → 先限定 {pool}')
            restrict = {pool} if restrict is None else restrict & {pool}
        self.port_inputs[t.id] = dict(ids=list(ids), pending=notes)
        if restrict is not None and not restrict:
            return ids, None, '输入分散在不同池且尚未登记：' + '；'.join(notes)
        return ids, restrict, ''

    def nf_gate_expired(self, t, now, why):
        h = t.hdr
        since = h.get('nf_gate_since')
        if not since:
            h['nf_gate_since'] = round(now)
            self.db.put_task(t)
            return False
        if now - float(since) < NF_GATE_MAX_S:
            return False
        if not h.get('nf_gate_expired'):
            h['nf_gate_expired'] = round(now)
            self.db.put_task(t)
            waited = round(now - float(since))
            self.log('needs_files_gate_timeout', task=t.id, waited_s=waited, why=str(why)[:200])
            self.alert(f"{t.id} needs_files 就绪门已挡 {waited // 60} 分钟仍未登记副本（{str(why)[:120]}），按旧做法放行派发",
                       self.cfg.get('control_host', 'hub'))
        return True

    def nf_gate_clear(self, t):
        if (t.hdr or {}).get('nf_gate_since') and not t.hdr.get('nf_gate_expired'):
            t.hdr.pop('nf_gate_since', None)
            self.db.put_task(t)

    def code_gate_hold(self, t, csha, now):
        h = t.hdr
        since = h.get('code_gate_since')
        max_s = float(self.cfg.get('code_gate_max_s', NF_GATE_MAX_S))
        ctrl = self.cfg.get('control_host', 'hub')
        if not since:
            h['code_gate_since'] = round(now)
            self.db.put_task(t)
            return f'代码快照 {csha[:12]} 未在 hub 就绪'
        waited = round(now - float(since))
        if waited >= max_s and not h.get('code_gate_alerted'):
            h['code_gate_alerted'] = round(now)
            self.db.put_task(t)
            self.log('code_snapshot_gate_timeout', task=t.id, line=t.line, code_sha=csha[:16], waited_s=waited)
            msg = (f"{t.id} 代码快照 {csha[:12]} 在 hub 及全池均缺失已超 {max(1, waited // 60)} 分钟，保持拦截不放行"
                   f"（放行亦无法启动）；请重提作业重新上传代码快照或取消该作业")
            if hasattr(self, 'alert_line'):
                self.alert_line(t.line, msg, where=ctrl, dedup=f'code-gate-{t.id}')
            else:
                self.alert(f'[{t.line}] {msg}', ctrl)
        return f'代码快照 {csha[:12]} 未在 hub 就绪（已等待 {waited // 60}m）'

    def code_gate_clear(self, t):
        h = t.hdr or {}
        if h.get('code_gate_since') or h.get('code_gate_alerted'):
            h.pop('code_gate_since', None)
            h.pop('code_gate_alerted', None)
            self.db.put_task(t)

    def _inherits_after_outputs(self, t):
        h = t.hdr or {}
        if h.get('after_outputs_exempt'):
            return False
        v = str(h.get('inherit_after_outputs') or '').strip().lower()
        return v not in ('0', 'false', 'no', 'off')

    def declared_parent_outputs(self, p):
        """Return explicitly declared `# outputs=` or registered `work:<id>` artifact rels for a finished parent."""
        if p is None or (p.hdr or {}).get('outputs_none'):
            return []
        decl = (p.hdr or {}).get('outputs')
        if decl:
            rels = [r for r in (R.norm(x) for x in decl) if r]
            if rels:
                return rels
        aid = 'work:' + p.id
        art = self.artifacts.get(aid)
        if art is not None and art.rels and self.replicas.get(aid):
            return list(art.rels)
        return []

    def inherit_after_outputs(self, t, parents, now):
        """Principle A (artifact-locality): when `--after` parents declare `# outputs=`,
        automatically inherit their output artifacts (relay-stageable `work:<p>`) or output pool locality."""
        if not parents or not self._inherits_after_outputs(t):
            return (), None, set()
        extra_ids, local_pools, prefer_pools, seen = [], set(), set(), set()
        for p in parents:
            if p is None or p.state != 'done':
                continue
            outs = self.declared_parent_outputs(p)
            if not outs:
                continue
            aid = 'work:' + p.id
            if aid in seen:
                continue
            seen.add(aid)
            if self.relay.enabled:
                reps = self.replicas.get(aid) or {}
                if aid in self.artifacts and reps:
                    extra_ids.append(aid)
                    prefer_pools.update(pl for pl in reps if pl not in DRIVE)
                    continue
                pool = self.out_pool(self.done_host.get(p.id)) or self.task_home(p)
                if pool:
                    self.request_measure(aid, pool, outs, kind='work', task=p.id, now=now)
                    local_pools.add(pool)
                    prefer_pools.add(pool)
            else:
                pool = self.out_pool(self.done_host.get(p.id)) or self.task_home(p)
                if pool:
                    local_pools.add(pool)
                    prefer_pools.add(pool)
        return tuple(extra_ids), (frozenset(local_pools) if local_pools else None), prefer_pools

    def resolve_needs_files(self, t, now):
        """非 portable 作业在放置前校验未随包分发的 needs_files 在 hub.replicas 已就绪。"""
        unb = self.unbundled_needs_files(t)
        if not unb or not self.relay.enabled:
            return (), None, ''
        ids, seen = [], set()
        orig_pools = list(t.pools or ((t.hdr or {}).get('pin_softened') or {}).get('orig') or [])
        for r in unb:
            pid = self.producer_of(t, r)
            if pid:
                aid, kind, rels = 'work:' + pid, 'work', self.task_outputs(self.tasks[pid])
            else:
                aid, kind, rels = f'work-static:{t.line}:{r}', 'work-static', [r]
            if aid in seen:
                continue
            seen.add(aid)
            if aid in self.artifacts and self.replicas.get(aid):
                ids.append(aid)
                continue
            if kind == 'work':
                p = self.tasks.get(pid)
                pool = (self.out_pool(self.done_host.get(pid)) or self.task_home(p)) if (p and p.state == 'done') else (self.task_home(p) if p else self.line_home(t.line))
                if pool and p is not None and p.state == 'done':
                    self.request_measure(aid, pool, rels, kind='work', task=pid, now=now)
            else:
                pool = (orig_pools[0] if len(orig_pools) == 1 else self.task_home(t)) or (orig_pools[0] if orig_pools else None)
                if pool:
                    self.request_measure(aid, pool, rels, kind='work-static', now=now)
            if not pool:
                return tuple(ids), None, f'needs_files {r} 未登记副本且无法定位源池'
            me = self.port_measure_err.get(aid)
            if me:
                miss = ', '.join((me.get('missing') or rels)[:4])
                return tuple(ids), None, f"needs_files missing on {me.get('pool') or pool}: {miss} (measure rc={me.get('rc')}; {me.get('err') or 'file not found'})"
            return tuple(ids), None, f'needs_files {r} 未登记副本，已在 {pool} 触发测量预热'
        return tuple(ids), None, ''

    def env_path(self, t, s):
        """run 指令里的环境目录：该卡所在主机能读的池里的 env 副本路径（agent 用 <路径>/bin/python 作 XP_PY）；'' = agent 用 $XP_DATA/<tag>。"""
        tag = self.env_tag(t)
        if not tag:
            return ''
        reps = self.env_reps(tag)
        return next((reps[p] for p in [s.pool] + list(self.pools_of.get(s.host, [])) if p in reps), '')

    def ensure_env_artifact(self, tag, reps):
        from .schema import Artifact
        aid = 'env:' + tag
        a = self.artifacts.get(aid)
        if a is None:
            a = self.artifacts[aid] = Artifact(aid, kind='env', bytes=int(self.relay.env_bytes), root='env')
            self.db.put_artifact(a)
        cur = self.replicas.setdefault(aid, {})
        for pool, path in reps.items():
            if pool not in cur:
                cur[pool] = path                      # 数据标签镜像（只在内存，与 import_machines 一样每次重建）

    def request_measure(self, aid, pool, rels, kind, now, task=None, allow_partial=False, min_mtime=0,
                        strict_after=0, verify_mtime=True):
        if now < self.port_cool.get(aid, 0) or not self.relay.reachable(pool) or (hasattr(self, 'pool_standby_off') and self.pool_standby_off(pool, now)):
            return False
        item = dict(aid=aid, rels=list(rels), root='work', kind=kind, task=task, allow_partial=bool(allow_partial))
        if min_mtime and int(min_mtime) > 0:
            item['min_mtime'] = int(min_mtime)
        if strict_after:
            item['strict_after'] = strict_after
            item['verify_mtime'] = verify_mtime
        return self.relay.submit(dict(kind='measure', pool=pool, items=[item]))

    def stageable(self, aid, a):
        """求解器能否计划搬运它（Snapshot.artifacts 第 4 项）。"""
        if not self.relay.enabled:
            return True                       # 没配 relay：旧行为（allow_stage 决定，目标机 agent 自己拉）
        hard_ex = bool(hasattr(self, 'is_hard_excluded_artifact') and self.is_hard_excluded_artifact(aid, a))
        no_priv = bool(hasattr(self, 'no_privacy_rules') and self.no_privacy_rules()) and not hard_ex
        if hard_ex or (not no_priv and a.privacy_tier == 'restricted'):        # 硬排除或受限输入：只在其白名单池内搬，永不上 drive
            wl = set(a.whitelist or [])
            return bool(wl) and not (wl <= DRIVE)
        if a.kind in ('work', 'work-static'):
            return bool(a.rels)
        if a.kind == 'env':                   # 求解器自动建环境要 relay.env_auto_build 打开
            return bool(self.relay.rc.get('env_auto_build')) and self.relay.env_buildable(aid[4:])
        if not self.relay.rc.get('stage_datasets'):
            return False
        has_drive = any(p in DRIVE for p in (self.replicas.get(aid) or {}))
        cap = self.relay.max_dataset_bytes
        return (a.bytes > 0 or has_drive) and (cap <= 0 or a.bytes <= cap)

    # -------------------------------------------------------------- 作业完成 → 登记产物 / 回 home
    def out_pool(self, host):
        """作业产物落在哪个池：Colab（pool:drive）的产物由 colab.py 解回 hub-host 的 XP_WORK → 记 hub-host 副本（11-20）。"""
        p = self.pool_of.get(host) if host else None
        return self.cfg.get('colab_relay_pool', 'pool:hub') if p in DRIVE else p

    def colab_outputs(self, tid):
        """colab.py 取回产物后写的清单（没写 # outputs= 时 VM 自动收集的顶层新目录/文件）：~/.xkernel/colab/outputs/<task>.json。"""
        d = os.path.expanduser(self.cfg.get('colab_state', '~/.xkernel/colab'))
        try:
            with open(os.path.join(d, 'outputs', tid + '.json')) as f:
                outs = json.load(f).get('outputs') or []
        except (OSError, ValueError):
            return []
        return [r for r in (R.norm(x) for x in outs) if r]

    def array_output_host(self, t):
        # A worker can report a successful item and then disconnect before reporting its own exit.
        workers = {row.get('worker') for row in self.items.get(t.id, ()) if row['state'] == 'done'}
        attempts = [self.attempts.get(worker) for worker in workers]
        if not attempts or any(a is None for a in attempts):
            return None
        hosts = {a.host for a in attempts}
        return min(hosts) if len({self.out_pool(host) for host in hosts}) == 1 else None

    def on_task_done(self, t, host, now, started_ts=None):
        outs = self.task_outputs(t)
        if not outs and self.pool_of.get(host) in DRIVE:      # 11-20：Colab 自动收集的产物
            outs = self.colab_outputs(t.id)
            if outs:
                t.hdr['outputs'] = outs
                self._outs = {k: v for k, v in self._outs.items() if k[0] != t.id}
                self.db.put_task(t)
        gated = t.state == 'verifying_outputs'
        if not gated and (not outs or not (self.is_portable(t) or self.task_home(t))):
            return
        pool = self.out_pool(host) if host else self.task_home(t)
        if gated and (not outs or not pool or not self.relay.reachable(pool)):
            self.fail_output_verification(t, now, pool, 'missing paths or no reachable output pool')
            return
        if not pool or not self.relay.reachable(pool):
            t.hdr['sync'] = dict(state='unreachable', pool=pool)
            self.db.put_task(t)
            return
        starts = [x.started_ts for x in self.attempts.values() if x.task == t.id and x.started_ts]
        if started_ts:
            starts.append(started_ts)
        started_ts = min(starts) if starts else 0
        min_mtime = max(0, int(started_ts) - 5) if (started_ts and started_ts > 0 and self.pool_of.get(host) not in DRIVE) else 0
        t.hdr['sync'] = dict(state='measuring', pool=pool, ts=round(now))
        if gated:
            if not started_ts:
                self.fail_output_verification(t, now, pool, 'missing first attempt start time')
                return
            t.hdr['sync']['strict_after'] = started_ts
            t.hdr['sync']['verify_since'] = round(now)
        self.db.put_task(t)
        kw = dict(strict_after=started_ts) if gated else (dict(min_mtime=min_mtime) if min_mtime else {})
        self.request_measure('work:' + t.id, pool, outs, kind='work', task=t.id, now=now, **kw)

    def _annotate_done_attempt_reason(self, task_id, note, resolve_only=False):
        """Record pre-work_registered / post-rc0 verification failures onto the latest done attempt.reason."""
        a = max((x for x in self.attempts.values() if x.task == task_id and x.state == 'done'),
                key=lambda x: x.finished_ts or 0, default=None)
        if a is None:
            return
        if resolve_only:
            cur = str(a.reason or '')
            if cur.startswith(('pre_register_measure_retry(', 'post_register_sync_failed(')) and not cur.endswith(' -> ok'):
                a.reason = (cur + ' -> ok')[:240]
                self.db.put_attempt(a)
            return
        a.reason = str(note or '')[:240]
        self.db.put_attempt(a)

    def fail_output_verification(self, t, now, pool, detail, missing=None, stale=None):
        stale, missing = stale or [], missing or []
        reason = 'outputs_stale_only' if stale else 'outputs_missing'
        t.hdr['sync'] = dict(state='outputs_missing', reason=reason, pool=pool, detail=detail,
                             missing=missing, stale=stale, ts=round(now))
        self._annotate_done_attempt_reason(t.id, f'pre_register_failed({reason}): {detail}')
        self.finish_task(t, 'outputs_missing', now)
        self.log('outputs_missing', task=t.id, line=t.line, pool=pool, reason=reason, detail=detail)
        base = re.sub(r'-r\d+$', '', t.id)
        hint = (
            f'（核对旧基名 {base}）'
            if base != t.id and any(
                t.id not in p and re.search(r'(?:^|/)' + re.escape(base) + r'(?:/|$)', p)
                for p in self.task_outputs(t)
            )
            else ''
        )
        self.alert_line(t.line, f'【产出核验失败 · {t.id}】{detail}{hint}。'
                        f'补齐后执行 xctl portable sync {t.id}，或执行 xctl retry {t.id} 重跑。',
                        where=pool or '', dedup=f'outputs_missing:{t.id}')

    def output_measure_passed(self, t, r, pool, now, expected_sha=None):
        expected = t.hdr.get('expect_files', 0)
        files = r.get('files', 0)
        if r.get('rc', 5) not in (0, 3, 4, 6) and not r.get('ok'):
            self._annotate_done_attempt_reason(t.id, f'pre_register_measure_retry(rc={r.get("rc")}): {r.get("err") or pool}')
            self.log('output_verification_retry', task=t.id, pool=pool, rc=r.get('rc'), err=r.get('err'))
            return False
        if r.get('ok') and files and (not expected or files == expected) and (not expected_sha or r['sha'] == expected_sha):
            return True
        stale = list(r.get('stale') or r.get('rels') or []) if r.get('rc') == 6 else []
        missing = list(r.get('rels') or []) if r.get('rc') in (3, 4) else []
        detail = f'{pool}: measured {files} files, expected {expected or "at least one"}, rc={r.get("rc")}'
        if expected_sha and r.get('ok') and r['sha'] != expected_sha:
            detail += '; home content fingerprint differs'
        self.fail_output_verification(t, now, pool, detail, missing=missing, stale=stale)
        return False

    def on_task_failed_partial(self, t, host, now):
        """Salvage partial thin outputs from non-home pool on terminal failure via add-only copy without registering work:<task>."""
        outs = list(self.task_outputs(t))
        sp = str((t.hdr or {}).get('stream_predictions') or '').strip()
        if sp:
            for pre in ('$XP_WORK/', '${XP_WORK}/'):
                if sp.startswith(pre):
                    sp = sp[len(pre):]
                    break
            nr = R.norm(sp)
            if nr and nr not in outs:
                outs.append(nr)
        home = self.task_home(t)
        pool = self.out_pool(host)
        if not outs or not home or not pool or pool == home or not self.relay.reachable(pool):
            return
        aid = 'work-partial:' + t.id
        if self.request_measure(aid, pool, outs, kind='work-partial', task=t.id, now=now, allow_partial=True):
            t.hdr['partial_sync'] = dict(state='measuring', pool=pool, home=home, ts=round(now))
            self.db.put_task(t)

    def on_relay(self, job):
        from .schema import Artifact
        now, res = time.time(), job.get('result') or {}
        if job['kind'] == 'measure':
            for it in job['items'].values():
                r = (res.get('items') or {}).get(it['aid']) or dict(ok=False, err=res.get('err', 'no result'))
                aid, pool = it['aid'], job['pool']
                t = self.tasks.get(it.get('task') or '')
                if it['kind'] == 'work-home-verify':
                    sync = t.hdr.get('sync') or {} if t is not None else {}
                    if (t is not None and t.state == 'verifying_outputs' and sync.get('state') == 'verifying_home'
                            and sync.get('pool') == pool and sync.get('strict_after') == it.get('strict_after')
                            and self.output_measure_passed(t, r, pool, now, expected_sha=sync.get('sha'))):
                        self.complete_output_sync(t, pool, r['sha'], now, src=sync.get('src'))
                    continue
                if t is not None and it['kind'] == 'work' and it.get('strict_after'):
                    sync = t.hdr.get('sync') or {}
                    if (t.state != 'verifying_outputs' or sync.get('state') != 'measuring'
                            or sync.get('pool') != pool or sync.get('strict_after') != it['strict_after']
                            or not self.output_measure_passed(t, r, pool, now)):
                        continue
                if not r.get('ok'):
                    self.port_cool[aid] = now + RETRY_S
                    self.port_measure_err[aid] = dict(
                        pool=pool,
                        rc=r.get('rc'),
                        missing=list(r.get('rels') or []),
                        err=str(r.get('err') or res.get('err') or '')[:200],
                        ts=round(now),
                    )
                    self.log('relay_measure_failed', artifact=aid, pool=pool, rc=r.get('rc'), missing=r.get('rels'), err=res.get('err'))
                    if t is not None and it.get('kind') == 'work-partial':
                        t.hdr['partial_sync'] = dict(state='none', pool=pool, ts=round(now))
                        self.db.put_task(t)
                    elif t is not None and t.hdr.get('sync', {}).get('state') == 'measuring':
                        is_stale = r.get('rc') == 6
                        miss_rels = [] if is_stale else list(r.get('rels') or [])
                        stale_rels = list(r.get('stale') or r.get('rels') or []) if is_stale else []
                        reason = 'outputs_stale_only' if is_stale else 'outputs_missing'
                        t.hdr['sync'] = dict(state='outputs_missing', reason=reason, pool=pool,
                                             missing=miss_rels, stale=stale_rels, ts=round(now))
                        self.db.put_task(t)
                        self._annotate_done_attempt_reason(
                            t.id,
                            f'pre_register_failed({reason}): {pool} {(stale_rels if is_stale else miss_rels)[:4]}',
                        )
                        self.log('outputs_missing', task=t.id, line=t.line, pool=pool, reason=reason, missing=miss_rels, stale=stale_rels)
                        if hasattr(self, 'alert_line'):
                            base_id = re.sub(r'-r\d+$', '', t.id)
                            r_hint = ''
                            if base_id != t.id and any(base_id in p and t.id not in p for p in self.task_outputs(t)):
                                r_hint = f' (suspected -rN resubmit mismatch: # outputs= references {base_id} while script uses $XP_JOB={t.id})'
                            detail = f'only stale pre-start files found in {stale_rels[:4]}' if is_stale else f'missing declared outputs {miss_rels[:4]}'
                            self.alert_line(
                                t.line,
                                f'[OUTPUTS_MISSING · {t.id}] task exited rc=0 on {pool} but {detail}{r_hint}; not synced to home.',
                                where=pool, dedup=f'outputs_missing:{t.id}',
                            )
                    continue
                if it['kind'] == 'work-static' and 0 < self.relay.max_static_bytes < r['bytes']:
                    self.port_cool[aid] = now + 6 * 3600
                    self.log('relay_static_too_big', artifact=aid, bytes=r['bytes'])
                    continue
                if it['kind'] == 'work-partial':
                    cap_b = int(self.relay.rc.get('max_partial_salvage_bytes', 512 * 1024 * 1024))
                    if r['bytes'] <= 0 or (cap_b > 0 and r['bytes'] > cap_b):
                        if t is not None:
                            t.hdr['partial_sync'] = dict(state='too_big' if r['bytes'] > 0 else 'none', bytes=r['bytes'], pool=pool, ts=round(now))
                            self.db.put_task(t)
                        continue
                old = self.artifacts.get(aid)
                hard_ex = (
                    (t is not None and hasattr(self, 'is_hard_excluded_task') and self.is_hard_excluded_task(t))
                    or (hasattr(self, 'is_hard_excluded_text') and (
                        self.is_hard_excluded_text(aid) or any(self.is_hard_excluded_text(x) for x in r['rels'])
                    ))
                )
                no_priv = bool(hasattr(self, 'no_privacy_rules') and self.no_privacy_rules()) and not hard_ex
                priv = 'restricted' if hard_ex else ('normal' if no_priv else ('restricted' if (t and t.privacy_tier != 'normal') or any(_RED.search(x) for x in r['rels']) else 'normal'))
                art = Artifact(aid, r['sha'], int(r['bytes']), priv, it['kind'], [pool] if priv != 'normal' else None,
                               rels=r['rels'], root='work', ts=now, rep_sha=dict((old.rep_sha if old else {}) or {}))
                art.rep_sha[pool] = r['sha']
                reps = self.replicas.setdefault(aid, {})
                for p in [p for p, s in art.rep_sha.items() if s != r['sha']]:      # 内容变了：旧副本作废（数据不删）
                    art.rep_sha.pop(p, None)
                    reps.pop(p, None)
                    self.db.del_replica(aid, p)
                self.artifacts[aid] = art
                self.db.put_artifact(art)
                for k_df in [k for k, v in list(self.port_det_fail.items()) if k[0] == aid and v.get('sha') != r['sha']]:
                    self.port_det_fail.pop(k_df, None)
                reps[pool] = '$XP_WORK'
                self.db.put_replica(aid, pool, '$XP_WORK', now)
                self.port_measure_err.pop(aid, None)
                self.log('work_registered', artifact=aid, pool=pool, sha=r['sha'][:16], bytes=r['bytes'], files=r['files'])
                if t is not None and it['kind'] == 'work':
                    self.after_register(t, art, pool, now)
                elif t is not None and it['kind'] == 'work-partial':
                    home = self.task_home(t)
                    if home and home != pool and (no_priv or not (art.privacy_tier == 'restricted' and art.whitelist and home not in art.whitelist)):
                        t.hdr['partial_sync'] = dict(state='syncing', pool=home, src=pool, sha=art.sha256, bytes=art.bytes, files=r['files'], ts=round(now))
                        self.db.put_task(t)
                        self.relay_copy(art.id, pool, home, now, purpose='partial_sync', task=t.id)
        elif job['kind'] in ('copy', 'env', 'drive', 'drive_push'):
            aid, dst = job['aid'], job['dst']
            self.staging.pop((aid, dst), None)
            art, t = self.artifacts.get(aid), self.tasks.get(job.get('task') or '')
            if res.get('ok'):
                self.port_err.pop((aid, dst), None)
                self.port_det_fail.pop((aid, dst), None)
                path = '$XP_WORK' if job['kind'] == 'copy' and job.get('root') == 'work' else res.get('path') or res.get('base') or ''
                if job['kind'] == 'copy' and job.get('root') == 'data':
                    path = os.path.join(res.get('base') or '', job['rels'][0])
                self.replicas.setdefault(aid, {})[dst] = path
                self.db.put_replica(aid, dst, path, now)
                if art is not None and res.get('resealed'):
                    rs = res['resealed']
                    for p in [p for p, s in art.rep_sha.items() if s != res['sha'] and p not in (job.get('src'), dst)]:
                        art.rep_sha.pop(p, None)
                        self.replicas.get(aid, {}).pop(p, None)
                        self.db.del_replica(aid, p)
                    art.sha256, art.bytes = res['sha'], rs.get('bytes') or art.bytes
                    if job.get('src'):
                        art.rep_sha[job['src']] = res['sha']
                    self.log('work_resealed', artifact=aid, src=job.get('src'), dst=dst, old=(rs.get('old') or '')[:16],
                             sha=res['sha'][:16], bytes=art.bytes)
                if art is not None:
                    art.rep_sha[dst] = res.get('sha', '')
                    if job['kind'] == 'env' and not art.sha256:
                        art.sha256 = res.get('sha', '')
                    self.db.put_artifact(art)
                if job['kind'] != 'env' and res.get('secs') and (res.get('data_bytes') or (art and art.bytes)):
                    self.relay.observe_bw(job['src'], dst, res.get('data_bytes') or art.bytes, res['secs'] + 1e-3, route=res.get('route'))
                self.log('relay_done', artifact=aid, src=job.get('src'), dst=dst, purpose=job.get('purpose'),
                         sha=(res.get('sha') or '')[:16], skipped=res.get('skipped', False), secs=round(res.get('secs') or 0, 1),
                         route=res.get('route') or 'hub', fallback=(job.get('direct_fallback') or '')[:160])
                if t is not None and job.get('purpose') == 'sync':
                    if not t.hdr.get('_verify_outputs') or t.state != 'verifying_outputs':
                        if t.state == 'done':
                            self.complete_output_sync(t, dst, res.get('sha'), now, src=job['src'])
                    else:
                        sync = t.hdr.get('sync') or {}
                        if sync.get('state') == 'syncing' and sync.get('pool') == dst and sync.get('src') == job['src']:
                            # A copy matching the original source manifest inherits its freshness check.
                            verify_mtime = bool(res.get('skipped') or res.get('shared_same_dir') or res.get('resealed'))
                            t.hdr['sync'] = dict(sync, state='verifying_home', sha=res.get('sha'),
                                                 verify_mtime=verify_mtime, ts=round(now))
                            self.db.put_task(t)
                            self.request_measure('verify-work:' + t.id, dst, self.task_outputs(t),
                                                 kind='work-home-verify', task=t.id, now=now,
                                                 strict_after=sync['strict_after'], verify_mtime=verify_mtime)
                elif t is not None and job.get('purpose') == 'partial_sync':
                    t.hdr['partial_sync'] = dict(state='salvaged', pool=dst, src=job['src'], sha=res.get('sha'), ts=round(now))
                    self.db.put_task(t)
                elif t is not None and job.get('purpose') == 'drive_archive':
                    t.hdr['drive_archive'] = dict(state='archived', path=path, sha=res.get('sha'), ts=round(now))
                    self.db.put_task(t)
            else:
                err_s = res.get('err') or ''
                ek = err_kind(err_s)
                if ek in DETERMINISTIC_ERRS:
                    act = DETERMINISTIC_ACTIONS.get(ek, '确定性传输错误，需人工裁决，不再自动重试')
                    self.port_det_fail[(aid, dst)] = dict(
                        err_kind=ek, err=err_s[:200], action=act,
                        sha=art.sha256 if art is not None else '', ts=round(now),
                    )
                    self.port_cool.pop(('fail', aid, dst), None)
                    self.port_cool.pop((aid, dst), None)
                    self.port_err[(aid, dst)] = f'[{ek}] {err_s[:140]}'
                    self.log('relay_failed', artifact=aid, src=job.get('src'), dst=dst, purpose=job.get('purpose'),
                             err=err_s[:300], err_kind=ek, deterministic=True, n=1)
                    self.alert(f"中转 {aid} {job.get('src')}→{dst} 确定性失败[{ek}]，已停止重试：{act}；原错误：{err_s[:120]}",
                               self.cfg.get('control_host', 'hub'))
                    if t is not None and job.get('purpose') == 'sync':
                        if t.state == 'verifying_outputs':
                            self.fail_output_verification(t, now, dst, f'{ek}: {err_s[:220]}；{act}')
                        else:
                            t.hdr['sync'] = dict(state='sync_failed', deterministic=True, err_kind=ek, action=act,
                                                 pool=dst, src=job.get('src'), err=err_s[:200], n=1, ts=round(now))
                            self._annotate_done_attempt_reason(t.id, f'post_register_sync_failed({ek}): {err_s[:140]}')
                            self.db.put_task(t)
                    elif t is not None and job.get('purpose') == 'partial_sync':
                        t.hdr['partial_sync'] = dict(state='salvage_failed', deterministic=True, err_kind=ek, action=act,
                                                     pool=dst, src=job.get('src'), err=err_s[:200], n=1, ts=round(now))
                        self.db.put_task(t)
                    elif t is not None and job.get('purpose') == 'drive_archive':
                        t.hdr['drive_archive'] = dict(state='archive_failed', deterministic=True, err_kind=ek, action=act,
                                                      err=err_s[:200], n=1, ts=round(now))
                        self.db.put_task(t)
                else:
                    n = self.port_cool.get(('fail', aid, dst), 0) + 1
                    self.port_cool[('fail', aid, dst)] = n
                    self.port_cool[(aid, dst)] = now + min(RETRY_S * n, 6 * 3600)
                    self.port_err[(aid, dst)] = err_s[:160]
                    self.log('relay_failed', artifact=aid, src=job.get('src'), dst=dst, purpose=job.get('purpose'),
                             err=err_s[:300], err_kind=ek, deterministic=False, n=n)
                    if t is not None and job.get('purpose') == 'sync':
                        t.hdr['sync'] = dict(t.hdr.get('sync') or {}, state='sync_failed', deterministic=False, err_kind=ek,
                                             pool=dst, err=err_s[:200], n=n, ts=round(now))
                        self._annotate_done_attempt_reason(t.id, f'post_register_sync_failed({ek}): {err_s[:140]}')
                        self.db.put_task(t)
                    elif t is not None and job.get('purpose') == 'partial_sync':
                        t.hdr['partial_sync'] = dict(state='salvage_failed', deterministic=False, err_kind=ek,
                                                     pool=dst, err=err_s[:200], n=n, ts=round(now))
                        self.db.put_task(t)
                    elif t is not None and job.get('purpose') == 'drive_archive':
                        t.hdr['drive_archive'] = dict(state='archive_failed', deterministic=False, err_kind=ek,
                                                      err=err_s[:200], n=n, ts=round(now))
                        self.db.put_task(t)
                    if n == 3:
                        self.alert(f"中转 {aid} {job.get('src')}→{dst} 连续 3 次失败：{err_s[:160]}", self.cfg.get('control_host', 'hub'))
        self.dirty = True

    def queue_drive_archive(self, t, art, pool, now):
        if not self.relay.enabled or not self.relay.rc.get('drive_auto_archive_runs') or not art.rels:
            return False
        ln = re.sub(r'[^a-z0-9_-]+', '-', (t.line or 'other').lower()).strip('-') or 'other'
        hard_ex = (
            (hasattr(self, 'is_hard_excluded_artifact') and self.is_hard_excluded_artifact(art.id, art))
            or (hasattr(self, 'is_hard_excluded_task') and self.is_hard_excluded_task(t))
        )
        if hard_ex:
            return False
        no_priv = bool(hasattr(self, 'no_privacy_rules') and self.no_privacy_rules())
        excl = {str(x).lower() for x in (self.relay.rc.get('drive_exclude_restricted_lines') or ())}
        if not no_priv and art.privacy_tier == 'restricted' and ln in excl:
            return False
        prefix = (self.relay.rc.get('drive_prefix') or 'phd-data').strip('/')
        sub = 'runs' if (no_priv or art.privacy_tier != 'restricted') else 'sealed/runs'
        day = time.strftime('%Y-%m-%d', time.localtime(now))
        drive_dir = f'{prefix}/{ln}/{sub}/{day}/{t.id}'
        job = dict(kind='drive_push', key=('drive_push', art.id), aid=art.id, src=pool, dst='pool:drive',
                   root='work', rels=list(art.rels), sha=art.sha256, bytes=int(art.bytes or 0),
                   drive_dir=drive_dir, name=t.id, purpose='drive_archive', task=t.id,
                   meta=dict(task=t.id, line=ln, sha256=art.sha256, bytes=int(art.bytes or 0),
                             rels=list(art.rels), git_commit=(t.hdr or {}).get('git_commit', ''),
                             env=(t.hdr or {}).get('env', ''), ts=round(now)))
        if self.relay.submit(job):
            t.hdr['drive_archive'] = dict(state='archiving', src=pool, dest=drive_dir, ts=round(now))
            self.db.put_task(t)
            self.log('drive_archive_queued', task=t.id, src=pool, dest=drive_dir, bytes=art.bytes)
            return True
        return False

    def complete_output_sync(self, t, pool, sha, now, src=None):
        art = self.artifacts.get('work:' + t.id)
        wdir, opaths = self.output_paths_on(pool, (art.rels if art else None) or self.task_outputs(t))
        sync = dict(state='synced' if src else 'home', pool=pool, sha=sha, ts=round(now))
        if src:
            sync['src'] = src
        if wdir:
            sync['work_dir'] = wdir
        if opaths:
            sync['paths'] = opaths
        t.hdr['sync'] = sync
        self._annotate_done_attempt_reason(t.id, '', resolve_only=True)
        if t.state == 'verifying_outputs':
            self.finish_task(t, 'done', now)
            if art:
                self.queue_drive_archive(t, art, pool, now)
        else:
            self.db.put_task(t)

    def after_register(self, t, art, pool, now):
        gated = t.state == 'verifying_outputs'
        if not gated:
            self.queue_drive_archive(t, art, pool, now)
        home = self.task_home(t)
        if not home or home == pool:
            self.complete_output_sync(t, pool, art.sha256, now)
            return
        if gated and not self.relay.reachable(home):
            self.fail_output_verification(t, now, home, 'home output pool is unreachable')
            return
        hard_ex = (
            (hasattr(self, 'is_hard_excluded_artifact') and self.is_hard_excluded_artifact(art.id, art))
            or (hasattr(self, 'is_hard_excluded_task') and self.is_hard_excluded_task(t))
        )
        no_priv = bool(hasattr(self, 'no_privacy_rules') and self.no_privacy_rules()) and not hard_ex
        if not no_priv and (hard_ex or art.privacy_tier == 'restricted') and art.whitelist and home not in art.whitelist:
            if gated:
                self.fail_output_verification(t, now, home, 'output privacy policy prohibits transfer to home')
                return
            t.hdr['sync'] = dict(state='restricted', pool=pool)
            self.db.put_task(t)
            return
        sync_cap = float(self.relay.rc.get('max_sync_bytes', 5e9))
        if sync_cap > 0 and art.bytes > sync_cap:      # 0 or negative = uncapped
            if gated:
                self.fail_output_verification(t, now, home, f'output {art.bytes} bytes exceeds sync limit {sync_cap:g}')
                return
            t.hdr['sync'] = dict(state='too_big', pool=pool, bytes=art.bytes, ts=round(now))
            self.db.put_task(t)
            self.log('sync_too_big', task=t.id, bytes=art.bytes, pool=pool)
            return
        prev_sync = t.hdr.get('sync') or {}
        strict_after = prev_sync.get('strict_after') if gated else None
        verify_since = prev_sync.get('verify_since') if gated else None
        t.hdr['sync'] = dict(state='syncing', pool=home, src=pool, sha=art.sha256, ts=round(now))
        if strict_after:
            t.hdr['sync']['strict_after'] = strict_after
        if verify_since:
            t.hdr['sync']['verify_since'] = verify_since
        self.db.put_task(t)
        self.relay_copy(art.id, pool, home, now, purpose='sync', task=t.id)

    def _measure_in_flight(self, aid, pool):
        key = ('measure', pool)
        for d in (self.relay.pending, self.relay.running):
            j = d.get(key)
            if j and aid in (j.get('items') or {}):
                return True
        return False

    def sync_recover(self, now, stale_s=300.0, limit=20):
        """11-20 08:3x：中转队列只在内存里，hub 重启后排队/在跑的测量与回 home 全丢，作业停在 measuring/syncing（当时 175 个 syncing），
        下游打分因此读不到 npz（M7 s2、M11 s1 两次）。状态停留超过 stale_s 且队列里没有对应任务的，重新排队；每轮最多 limit 个。"""
        n = 0
        # 11-20 13:5x：先补测量（便宜，且挡着下游开跑），再补回 home 的复制；否则 127 个 syncing 每轮占满 limit，测量 10 分钟排不上
        order = sorted(self.tasks.values(), key=lambda t: (((t.hdr or {}).get('sync') or {}).get('state') != 'measuring'))
        for t in order:
            s = (t.hdr or {}).get('sync') or {}
            st, aid = s.get('state'), 'work:' + t.id
            if st not in ('measuring', 'syncing', 'verifying_home') or now - float(s.get('ts') or 0) < stale_s:
                continue
            if st == 'syncing':
                if self.relay.busy(('copy', aid, s.get('pool'))):
                    continue
                reps = self.replicas.get(aid) or {}
                src = s.get('src') if s.get('src') in reps else next(iter(sorted(p for p in reps if p != s.get('pool'))), None)
                if self.artifacts.get(aid) is None or not src:
                    continue
                t.hdr['sync'] = dict(s, ts=round(now))
                self.relay_copy(aid, src, s['pool'], now, purpose='sync', task=t.id)
            else:
                kind = 'work'
                if st == 'verifying_home':
                    aid, kind = 'verify-work:' + t.id, 'work-home-verify'
                if self._measure_in_flight(aid, s.get('pool')):
                    continue
                outs = self.task_outputs(t)
                kw = dict(strict_after=s['strict_after'], verify_mtime=s.get('verify_mtime', True)) if s.get('strict_after') else {}
                if not outs or not self.request_measure(aid, s.get('pool'), outs, kind=kind, task=t.id, now=now, **kw):
                    continue
                t.hdr['sync'] = dict(s, ts=round(now))
            self.db.put_task(t)
            n += 1
            if n >= limit:
                break
        if n:
            self.log('sync_recover', n=n)
        return n

    def sync_tick(self, now):
        """回 home 失败的、冷却到期的重试一次（最多每轮一次扫描）；另每 60 s 补排重启后丢掉的测量/回 home（sync_recover）。"""
        if now - getattr(self, '_sync_recover_ts', 0.0) >= 60:
            self._sync_recover_ts = now
            try:
                self.sync_recover(now)
            except Exception:  # noqa: BLE001 — 补排出错不能拖垮派发
                import traceback; traceback.print_exc()
        v_tmo = float(self.relay.rc.get('verify_timeout_s', 1200.0)) if getattr(self, 'relay', None) else 1200.0
        for t in self.tasks.values():
            s = (t.hdr or {}).get('sync') or {}
            if t.state == 'verifying_outputs' and v_tmo > 0:
                since = float(s.get('verify_since') or s.get('ts') or 0)
                if since > 0 and now - since >= v_tmo:
                    aid = 'work:' + t.id
                    in_flight = (
                        self.relay.busy(('copy', aid, s.get('pool')))
                        or self._measure_in_flight(aid, s.get('pool'))
                        or self._measure_in_flight('verify-work:' + t.id, s.get('pool'))
                    ) if getattr(self, 'relay', None) else False
                    if not in_flight or (now - since >= v_tmo * 2):
                        self.fail_output_verification(
                            t, now, s.get('pool') or self.task_home(t),
                            f"verifying_outputs timed out after {int(now - since)}s (last_state={s.get('state')}, err={str(s.get('err') or '')[:160]})",
                        )
                        continue
            if s.get('state') == 'sync_failed':
                if s.get('deterministic') or err_kind(s.get('err') or '') in DETERMINISTIC_ERRS:
                    if not s.get('deterministic'):
                        ek = err_kind(s.get('err') or '')
                        t.hdr['sync'] = dict(s, deterministic=True, err_kind=ek, action=DETERMINISTIC_ACTIONS.get(ek, ''))
                        self.db.put_task(t)
                    continue
                if now >= self.port_cool.get(('work:' + t.id, s.get('pool')), 0):
                    art = self.artifacts.get('work:' + t.id)
                    src = next(iter(sorted(p for p in self.replicas.get('work:' + t.id, {}) if p != s.get('pool'))), None)
                    if art and src:
                        t.hdr['sync'] = dict(s, state='syncing')
                        self.relay_copy(art.id, src, s['pool'], now, purpose='sync', task=t.id)

    # -------------------------------------------------------------- 搬运入口（替代 send_stage）
    def relay_copy(self, aid, src, dst, now, purpose='stage', task=None, src_base=None, dst_base=None, delta=False, force=False):
        a = self.artifacts.get(aid)
        if a is None or (not force and now < self.port_cool.get((aid, dst), 0)):
            return False
        det = getattr(self, 'port_det_fail', {}).get((aid, dst))
        if det and not force and (not det.get('sha') or det.get('sha') == (a.sha256 or '')):
            return False
        if hasattr(self, 'pool_standby_off') and (self.pool_standby_off(src, now) or self.pool_standby_off(dst, now)):
            return False
        wl = set(a.whitelist or [])
        hard_ex = bool(hasattr(self, 'is_hard_excluded_artifact') and self.is_hard_excluded_artifact(aid, a))
        no_priv = bool(hasattr(self, 'no_privacy_rules') and self.no_privacy_rules()) and not hard_ex
        if hard_ex and (dst == 'pool:drive' or (wl and dst not in wl)):
            self.log('relay_refused', artifact=aid, dst=dst, why='hard_excluded')
            return False
        if not no_priv and (dst == 'pool:drive' or (a.privacy_tier == 'restricted' and wl and dst not in wl)):
            self.log('relay_refused', artifact=aid, dst=dst, why='restricted or drive')
            return False
        reps = self.replicas.get(aid) or {}
        if a.kind == 'env':
            host = next((h for h, p in sorted(self.pool_of.items()) if p == dst), '')
            job = dict(kind='env', key=('env', aid, dst), aid=aid, tag=aid[4:], dst=dst, src=self.cfg.get('colab_relay_pool', 'pool:hub'), host=host, purpose=purpose, task=task)
        elif src == 'pool:drive':
            path = reps.get(src, '')
            job = dict(kind='drive', key=('copy', aid, dst), aid=aid, src=src, dst=dst, path=path,
                       root=a.root or 'data', rels=list(a.rels or []),
                       name=path.partition('@')[2] or aid, purpose=purpose, task=task)
        elif a.kind in ('work', 'work-static', 'work-partial'):
            job = dict(kind='copy', key=('copy', aid, dst), aid=aid, src=src, dst=dst, root='work', rels=list(a.rels or []),
                       sha=a.sha256 if a.ts else '', purpose=purpose, task=task)
            if purpose in ('sync', 'partial_sync'):
                job['add_only'] = True
            if src_base:
                job['src_base'] = src_base
            if delta:
                job['delta'] = True
        else:                                          # 小数据集：副本路径的目录名原样落到 DST 的 $XP_DATA（或显式 dst_base 如 /dev/shm）
            sp = (reps.get(src) or '').replace('$XP_DATA', self.relay.base(src, 'data') or '$XP_DATA')
            if not sp.startswith('/'):
                return False
            job = dict(kind='copy', key=('copy', aid, dst), aid=aid, src=src, dst=dst, root='data', rels=[os.path.basename(sp)],
                       src_base=os.path.dirname(sp), sha='', purpose=purpose, task=task)
            if dst_base and isinstance(dst_base, str) and dst_base.startswith('/') and '..' not in dst_base.split('/'):
                job['dst_base'] = os.path.normpath(dst_base)
            if delta:
                job['delta'] = True
        job['bytes'] = int(a.bytes or 0)               # 11-20 08:2x：给中转排序用（小件、急用的先走）
        if job['kind'] == 'copy':
            job['no_drive'] = hard_ex or (not no_priv and a.privacy_tier == 'restricted')
            if purpose == 'sync':
                sync_task = self.tasks.get(task or '')
                if sync_task:
                    job['generation'] = (sync_task.hdr.get('sync') or {}).get('strict_after')
        if self.relay.submit(job):
            self.staging[(aid, dst)] = now
            self.log('relay_queued', artifact=aid, src=job.get('src'), dst=dst, purpose=purpose, kind=job['kind'])
            return True
        return False

    def deps_ready(self, deps, pool, host):
        near = set(self.pools_of.get(host, [pool])) | {pool}
        if pool in DRIVE:                 # 11-20：Colab 的 work:/work-static: 输入从 hub-host 随包带上
            near.add(self.cfg.get('colab_relay_pool', 'pool:hub'))
        return all(near & set(self.replicas.get(x) or {}) for x in deps)

    # -------------------------------------------------------------- 解钉迁移
    def rollout_match(self, tid):
        r = self.port.get('rollout') or []
        return r == 'all' or (isinstance(r, list) and any(tid.startswith(p) for p in r))

    def legacy_env(self, t):
        for pre, tag in self.cfg.get('portable_legacy_env') or []:
            if t.id.startswith(pre) or pre in ((t.hdr or {}).get('pin_reason') or ''):
                return tag
        return ''

    def portable_check(self, t, now):
        """'' = 可以解钉，否则返回挡住的原因。"""
        h = t.hdr or {}
        reason = str(h.get('pin_reason') or '')
        toks = [x.strip() for x in re.split(r'[,+:]', reason.split(':')[0]) if x.strip()]
        hard_ex = bool(hasattr(self, 'is_hard_excluded_task') and self.is_hard_excluded_task(t))
        no_priv = bool(hasattr(self, 'no_privacy_rules') and self.no_privacy_rules()) and not hard_ex
        if hard_ex:
            return '硬排除原件（privacy_hard_exclude）'
        if not no_priv and (t.privacy_tier != 'normal' or re.search(r'sealed|test', reason, re.I)):
            return '封存/test 数据（privacy）'
        if any(x in HW_TOKENS for x in toks) or 'hw_timing_fairness' in reason:
            return '有硬件/计时要求'
        if set(t.requires_cap or []) - {'colab'}:
            return f'需要能力 {sorted(t.requires_cap)}'
        if t.fairness_group:
            return f'fairness_group={t.fairness_group}'
        m = _ABS.search(R.body(t.script))
        if m:
            return f'脚本引用主机绝对路径 {m.group(0)}'
        if not self.task_home(t):
            return f'线 {t.line} 没配 line_home、作业也没写 # home=（产物没有回收地）'
        for x in t.artifacts_in:
            if x not in self.artifacts or not self.replicas.get(x):
                return f'needs 标签 {x} 未登记或没有副本'
        tag = h.get('env') or self.legacy_env(t)
        if tag and not self.env_reps(tag):
            return f'env {tag} not built yet'
        for aid, kind, rels, pid in self.work_inputs(t):
            if kind == 'work':
                p = self.tasks.get(pid)
                if p is None or p.state in ('failed', 'cancelled'):
                    return f'上游 {pid} 不在或已失败'
            elif aid not in self.artifacts:
                self.request_measure(aid, self.task_home(t), rels, kind='work-static', now=now)
                return f'{aid} 登记中'
        return ''

    def portable_migrate(self, now, force=False):
        if not force and now - self.port_ts < MIGRATE_EVERY_S:
            return
        self.port_ts = now
        if not self.port.get('rollout'):
            return
        busy = {a.task for a in self.attempts.values() if a.state in ('starting', 'running')}
        n = 0
        for t in self.tasks.values():
            h = t.hdr or {}
            if (t.state != 'pending' or t.id in busy or h.get('pin_auto_dropped') or not t.pools
                    or not str(h.get('pin_reason') or '').strip().lower().startswith(LEGACY_RETIRED) or not self.rollout_match(t.id)):
                continue
            why = self.portable_check(t, now)
            if why:
                if self.port_block.get(t.id) != why:
                    self.port_block[t.id] = why
                continue
            self.port_block.pop(t.id, None)
            h['pin_auto_dropped'] = dict(pools=list(t.pools), pin_reason=h.get('pin_reason'), dep_local=h.get('dep_local', ''),
                                         prefer=list(t.prefer or []), ts=round(now))
            t.prefer = sorted(set(t.prefer or []) | set(t.pools))
            t.pools = None
            if h.get('dep_local') == '1':
                h['dep_local'], h['dep_prefer'] = '0', '1'
            h['portable'] = '1'
            h['pin_reason'] = ''
            if not h.get('env') and self.legacy_env(t):
                h['env'] = self.legacy_env(t)
            self.db.put_task(t)
            self.log('portable_unpin', task=t.id, pools=h['pin_auto_dropped']['pools'], env=h.get('env', ''))
            n += 1
        if n:
            self.dirty = True
        return n

    def portable_revert(self, prefix):
        out = []
        for t in self.tasks.values():
            d = (t.hdr or {}).get('pin_auto_dropped')
            if t.state == 'pending' and d and t.id.startswith(prefix):
                t.pools, t.prefer = d['pools'], d.get('prefer', [])
                t.hdr['pin_reason'], t.hdr['dep_local'] = d.get('pin_reason', ''), d.get('dep_local', '')
                for k in ('pin_auto_dropped', 'dep_prefer', 'portable'):
                    t.hdr.pop(k, None)
                self.db.put_task(t)
                out.append(t.id)
        self.log('portable_revert', prefix=prefix, n=len(out))
        self.dirty = True
        return out

    def portable_round(self, now):
        self.portable_migrate(now)
        self.sync_tick(now)
        try:
            self.backfill(now)                         # 11-20：历史 done 作业的产物回 home（节流在 backfill 内）
        except Exception:  # noqa: BLE001 — 回填出错不能拖垮派发
            import traceback; traceback.print_exc()
        self.relay.pump()

    # -------------------------------------------------------------- 操作入口 / 只读视图
    def op_portable(self, body, now):
        from .schema import Artifact
        if 'rollout' in body:
            r = body['rollout']
            self.port['rollout'] = 'all' if r == 'all' else [x for x in (r or []) if x]
            self.save_port()
            self.log('portable_rollout', rollout=self.port['rollout'])
            n = self.portable_migrate(now, force=True)
            return dict(rollout=self.port['rollout'], unpinned_now=n, blocked=len(self.port_block))
        if body.get('revert'):
            return dict(reverted=self.portable_revert(body['revert']))
        if body.get('env_register'):
            e = body['env_register']
            aid = 'env:' + e['tag']
            a = self.artifacts.get(aid) or Artifact(aid, kind='env', bytes=int(self.relay.env_bytes), root='env')
            a.sha256 = e.get('sha') or a.sha256
            self.artifacts[aid] = a
            self.db.put_artifact(a)
            self.replicas.setdefault(aid, {})[e['pool']] = e['path']
            self.db.put_replica(aid, e['pool'], e['path'], now)
            self.log('env_registered', env=e['tag'], pool=e['pool'], path=e['path'])
            self.dirty = True
            return dict(env=aid, replicas=self.replicas[aid])
        if body.get('env_build'):
            e = body['env_build']
            aid = 'env:' + e['tag']
            self.ensure_env_artifact(e['tag'], self.env_reps(e['tag']))
            ok = self.relay_copy(aid, self.cfg.get('colab_relay_pool', 'pool:hub'), e['pool'], now, purpose='env_build')
            return dict(env=aid, pool=e['pool'], queued=ok, buildable=self.relay.env_buildable(e['tag']))
        if body.get('register_work'):
            return dict(registered=self.register_work(body['register_work'], now))
        if 'backfill' in body:
            ps = body.get('backfill') or ''
            n = self.backfill(now, ps, force=True)
            return dict(backfill=n, relay=self.relay_view())
        if body.get('relay_copy'):
            r = body['relay_copy']
            ok = self.relay_copy(r['aid'], r.get('src') or next(iter(sorted(self.replicas.get(r['aid'], {}))), self.cfg.get('colab_relay_pool', 'pool:hub')),
                                 r['dst'], now, purpose=r.get('purpose', 'manual'), src_base=r.get('src_base'))
            return dict(queued=ok)
        if body.get('sync'):                           # 手动补回 home：xctl portable sync <作业>
            t = self.tasks[body['sync']]
            gated_array = bool(t.hdr.get('_verify_outputs') and self.items.get(t.id))
            a = max((x for x in self.attempts.values() if x.task == t.id and x.state == 'done'),
                    key=lambda x: x.finished_ts or 0, default=None)
            if t.state not in ('done', 'outputs_missing') or (not gated_array and a is None):
                raise ValueError(f'{t.id} is {t.state}')
            if t.state == 'outputs_missing':
                t.state, t.finished_ts = 'verifying_outputs', None
            for k_df in [k for k in list(self.port_det_fail) if k[0] == 'work:' + t.id]:
                self.port_det_fail.pop(k_df, None)
            self.on_task_done(t, self.array_output_host(t) if gated_array else a.host, now)
            return dict(task=t.id, sync=t.hdr.get('sync'))
        return self.portable_status()

    def register_work(self, entries, now):
        """批量登记 work / work-static 工件（含预计算的 sha/bytes/rels）。sealed 的（含 dataset-a 保留 7 人 test 参照）
        记 restricted + 白名单=全部计算池（不含 pool:drive），永不解包上 Drive；仅在各计算池之间中转。"""
        from .schema import Artifact
        WLC = ['pool:vol', 'pool:4v', 'pool:qian', 'pool:gpu-cluster', 'pool:gpu-node-c', self.cfg.get('colab_relay_pool', 'pool:hub')]
        ok = []
        for e in entries:
            aid = e['aid']
            rels = [r for r in (e.get('rels') or []) if r]
            sealed = bool(e.get('sealed'))
            priv = 'restricted' if sealed else 'normal'
            old = self.artifacts.get(aid)
            art = Artifact(aid, e.get('sha256') or '', int(e.get('bytes') or 0), priv, e.get('kind', 'work'),
                           WLC if sealed else None, rels=rels, root='work', ts=now,     # ts=now：sha 是预计算/已核对的，搬运时据此核验
                           rep_sha=dict((old.rep_sha if old else {}) or {}))
            self.artifacts[aid] = art
            self.db.put_artifact(art)
            for r in (e.get('replicas') or []):
                pool, path = r['pool'], r.get('path', '$XP_WORK')
                art.rep_sha[pool] = art.sha256
                self.replicas.setdefault(aid, {})[pool] = path
                self.db.put_replica(aid, pool, path, now)
            self.log('work_registered', artifact=aid, sha=art.sha256[:16], bytes=art.bytes, sealed=sealed, via='register_work')
            ok.append(aid)
        self.dirty = True
        return ok

    def backfill(self, now, prefix='', force=False):
        """历史回填：部署前就 done 的作业，其 work:<task> 在 home 池没有副本 → 在 done_host 测量 → 回 home。
        prefix 可为单个前缀或前缀列表（xctl portable adopt 传多个）。force=True（显式 adopt）跳过节流与单轮上限。"""
        if not force:
            if now - getattr(self, 'backfill_ts', 0.0) < BACKFILL_EVERY_S:
                return 0
            self.backfill_ts = now
        n = 0
        for t in self.tasks.values():
            if not force and n >= BACKFILL_MAX:
                break
            if t.state != 'done':
                continue
            if prefix:
                ps = [prefix] if isinstance(prefix, str) else prefix
                if not any(t.id.startswith(p) for p in ps):
                    continue
            outs = self.task_outputs(t)
            if not outs:
                continue
            aid = 'work:' + t.id
            home = self.task_home(t)
            if not home or home in (self.replicas.get(aid) or {}):
                continue
            sync_meta = (t.hdr or {}).get('sync') or {}
            sync_st = sync_meta.get('state') or ''
            if sync_st in ('measuring', 'syncing'):
                continue
            if not force and sync_st in ('restricted', 'too_big', 'outputs_missing', 'synced_preserved_existing'):
                continue
            if sync_st == 'sync_failed' and (not force or sync_meta.get('deterministic') or err_kind(sync_meta.get('err') or '') in DETERMINISTIC_ERRS):
                continue
            host = self.done_host.get(t.id)
            pool = self.out_pool(host)
            if not pool or not self.relay.reachable(pool):
                continue
            art = self.artifacts.get(aid)
            if art and (self.replicas.get(aid) or {}):
                self.after_register(t, art, pool, now)          # 已登记但没回 home：补一次同步
            elif now >= self.port_cool.get(aid, 0):
                self.on_task_done(t, host, now)                 # 没登记：在 done_host 测量 → 回 home（11-20 修：原来误传池名当主机名，永远 unreachable）
            n += 1
        return n

    def portable_status(self):
        c = {}
        for t in self.tasks.values():
            s = ((t.hdr or {}).get('sync') or {}).get('state')
            if s:
                c[s] = c.get(s, 0) + 1
        blocked = {}
        for tid, why in self.port_block.items():
            k = re.sub(r'\d+', '#', why)[:80]
            blocked[k] = blocked.get(k, 0) + 1
        return dict(rollout=self.port.get('rollout'), relay=self.relay_view(), sync=c,
                    unpinned=sum(1 for t in self.tasks.values() if (t.hdr or {}).get('pin_auto_dropped')),
                    still_pinned_data_local=sum(1 for t in self.tasks.values() if t.state == 'pending' and t.pools and
                                                str((t.hdr or {}).get('pin_reason') or '').startswith(LEGACY_RETIRED)),
                    blocked=blocked, bw=self.relay.bw, direct=self.relay.direct_status())

    def relay_view(self):
        fmt = lambda j: dict(kind=j['kind'], artifact=j.get('aid') or f"{len(j.get('items') or {})} items", src=j.get('src') or j.get('pool'),
                             dst=j.get('dst') or j.get('pool'), purpose=j.get('purpose', ''), route=j.get('_route_kind') or 'hub')
        with self.relay.lock:
            return dict(running=[fmt(j) for j in self.relay.running.values()], pending=[fmt(j) for j in self.relay.pending.values()])

    def portable_why(self, t):
        h = t.hdr or {}
        out = {}
        if h.get('pin_auto_dropped'):
            out['unpinned'] = f"原钉在 {','.join(h['pin_auto_dropped']['pools'])}（{(h['pin_auto_dropped'].get('pin_reason') or '')[:60]}），已转为软偏好"
        if t.id in self.port_block:
            out['unpin_blocked'] = self.port_block[t.id]
        aids = set(t.artifacts_in or ())
        if self.is_portable(t):
            out['env'] = self.env_tag(t) or '(主机默认 XP_PY)'
            wis = self.work_inputs(t)
            out['inputs'] = {aid: sorted(self.replicas.get(aid) or {}) for aid, *_ in wis}
            if t.id in self.port_inputs and self.port_inputs[t.id].get('pending'):
                out['inputs_pending'] = self.port_inputs[t.id]['pending']
            aids |= {aid for aid, *_ in wis}
        else:
            for r in self.unbundled_needs_files(t):
                pid = self.producer_of(t, r)
                aids.add('work:' + pid if pid else f'work-static:{t.line}:{r}')
        dh = getattr(self, 'dispatch_hold', {}).get(t.id)
        if dh and dh.get('missing'):
            aids |= set(dh['missing'])
        now_ = time.time()
        cool = {f'{k[0]}->{k[1]}': dict(rem_s=round(ts - now_), err=self.port_err.get(k, ''))
                for k, ts in self.port_cool.items()
                if isinstance(k, tuple) and len(k) == 2 and k[0] in aids and ts > now_}
        if cool:
            out['stage_cooling'] = cool
        det = {f'{k[0]}->{k[1]}': dict(v)
               for k, v in self.port_det_fail.items()
               if isinstance(k, tuple) and len(k) == 2 and k[0] in aids}
        if det:
            out['stage_det_fail'] = det
        merr = {aid: dict(self.port_measure_err[aid]) for aid in sorted(aids) if aid in self.port_measure_err}
        if merr:
            out['measure_failed'] = merr
        if h.get('sync'):
            out['sync'] = h['sync']
        return out

    def portable_advice(self):
        out = []
        for tid, why in list(self.port_wait.items()) + list(self.port_block.items()):
            t = self.tasks.get(tid)
            if t is None or t.state != 'pending':
                continue
            kind = 'env_not_built' if why.startswith('env ') else 'portable_wait' if tid in self.port_wait else 'unpin_blocked'
            out.append(dict(task=tid, kind=kind, msg=why))
        return out
