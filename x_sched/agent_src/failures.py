"""Why a job failed, as far as its log says."""
from __future__ import annotations

import os
import re
import signal
import time

from .gpus import _job_gpu_list


GPU_OOM_RE = re.compile(r'CUDA out of memory|torch\.OutOfMemoryError|OutOfMemoryError: CUDA|CUBLAS_STATUS_ALLOC_FAILED|cudaErrorMemoryAllocation'
                        r'|No available memory for the cache blocks|larger than the available KV cache memory|CUDA error: out of memory', re.I)
# Missing module errors (incomplete code snapshot or missing package) never recover on retry; match final traceback line in log tail.
IMPORT_ERR_RE = re.compile(r'^\s*(ModuleNotFoundError|ImportError): ')
# Workspace-relative FileNotFoundError at log tail marks CODE_MISSING_FILE to avoid misattributing missing files to storage I/O.
FILE_NOT_FOUND_RE = re.compile(r'^\s*(FileNotFoundError|IsADirectoryError|NotADirectoryError): ')
_FNF_PATH_RE = re.compile(r"No such file or directory:\s*['\"]([^'\"]+)['\"]")
_CODE_MISSING_BLOB_RE = re.compile(r'\.(pt|pth|ckpt|safetensors|bin|npy|npz|h5|parquet|mp4|mov|avi|mkv|wav|tar|zst|zip|gz|db|sqlite|sqlite3|pkl)$', re.I)


class FailureMixin:
    RUN_LOG_RE = re.compile(r'Review (\S+)/run\.json and stdout-stderr\.log')

    def run_log_tail(self, tail, nbytes=65536):
        """Follow 'Review <run_dir>/run.json and stdout-stderr.log' pointers in wrapper logs to read the underlying traceback tail."""
        for m in reversed(list(self.RUN_LOG_RE.finditer(tail))):
            try:
                with open(os.path.join(m.group(1), 'stdout-stderr.log'), 'rb') as f:
                    f.seek(0, 2); f.seek(max(0, f.tell() - nbytes))
                    return f.read().decode(errors='replace')
            except OSError:
                continue
        return ''

    def job_log_tail(self, j, nbytes=65536):
        """The end of what this run has written to its log."""
        try:
            with open(self.path('logs', j['name'] + '.log'), 'rb') as f:
                size, begin = f.seek(0, 2), j.get('log_at') or 0
                f.seek(max(0, size - nbytes, begin if begin <= size else 0))
                tail = f.read().decode(errors='replace')
        except (OSError, KeyError):
            return ''
        return tail + '\n' + self.run_log_tail(tail, nbytes)

    def gpu_oom_line(self, j, nbytes=65536):
        """On non-zero exit, scan job and referenced run log tails for GPU OOM patterns (CUDA OOM / KV cache) and return the matching line."""
        tail = self.job_log_tail(j, nbytes)
        for ln in reversed(tail.splitlines()):
            if GPU_OOM_RE.search(ln):
                return ln.strip()[:160]
        return ''

    def import_err_line(self, j, nbytes=65536, last=40):
        """On non-zero exit, return the last ModuleNotFoundError/ImportError line within the final `last` non-empty log lines, else ''."""
        tail = self.job_log_tail(j, nbytes)
        for ln in reversed([x for x in tail.splitlines() if x.strip()][-last:]):
            if IMPORT_ERR_RE.search(ln):
                return ln.strip()[:160]
        return ''

    def missing_file_err_line(self, j, nbytes=65536, last=40):
        """On non-zero exit, detect workspace-relative FileNotFoundError lines in the log tail (excluding data blobs) and return '<relpath> | <line>'."""
        tail = self.job_log_tail(j, nbytes)
        work_abs = os.path.abspath(getattr(self, 'work', '') or '')
        work_real = os.path.realpath(work_abs) if work_abs else ''
        for ln in reversed([x for x in tail.splitlines() if x.strip()][-last:]):
            if not FILE_NOT_FOUND_RE.search(ln):
                continue
            m = _FNF_PATH_RE.search(ln)
            if not m:
                continue
            raw_p = m.group(1).strip()
            if not raw_p:
                continue
            rel = ''
            if not os.path.isabs(raw_p):
                norm = os.path.normpath(raw_p).replace('\\', '/').lstrip('./')
                if norm and not norm.startswith('../'):
                    rel = norm
            else:
                for base in (work_abs, work_real):
                    if base and raw_p.startswith(base.rstrip('/') + '/'):
                        rel = raw_p[len(base.rstrip('/')) + 1:].lstrip('/')
                        break
                if not rel:
                    m_ws = re.search(r'(?:^|/)((?:topics|projects|experiments|src|proposal|configs)/[^\s\'"]+)', raw_p)
                    if m_ws:
                        rel = m_ws.group(1)
            if not rel or _CODE_MISSING_BLOB_RE.search(rel):
                continue
            return f'{rel} | {ln.strip()[:120]}'[:180]
        return ''

    OOM_ALLOWED_RE = re.compile(r'([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+(?:is\s+)?allowed', re.I)
    OOM_FREE_RE = re.compile(r'of which\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+is\s+free', re.I)
    OOM_TOTAL_RE = re.compile(r'total capacity of\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)', re.I)
    OOM_SELF_INUSE_RE = re.compile(r'(?:this process has\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)|([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+allocated\s+by\s+PyTorch)', re.I)
    OOM_OTHER_PROC_RE = re.compile(r'Process\s+(\d+)\s+has\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+memory\s+in\s+use', re.I)
    OOM_INUSE_RE = re.compile(r'([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+(?:memory\s+in\s+use|allocated\s+by\s+PyTorch)', re.I)

    @staticmethod
    def _to_gib(val_s, unit):
        v = float(val_s)
        return v / 1024.0 if str(unit).lower() == 'mib' else v

    def classify_gpu_oom(self, j, ln, peak_gib=0.0):
        """Distinguish CO_LOCATION_OOM (shared card contention), OOM_QUOTA (memory fraction cap), and OOM_PHYSICAL."""
        cap = float(j.get('gpu_gib') or 0.0)
        gpus = getattr(self, 'gpus', None) or {}
        total = float((gpus.get(str(j.get('gpu'))) or {}).get('total_gib') or 0.0)
        m_allow = self.OOM_ALLOWED_RE.search(ln or '')
        m_free = self.OOM_FREE_RE.search(ln or '')
        m_total = self.OOM_TOTAL_RE.search(ln or '')
        m_self = self.OOM_SELF_INUSE_RE.search(ln or '')
        allowed_gib = self._to_gib(*m_allow.groups()) if m_allow else 0.0
        free_gib = self._to_gib(*m_free.groups()) if m_free else 0.0
        parsed_total = self._to_gib(*m_total.groups()) if m_total else 0.0
        card_total = total or parsed_total
        my_pid = int(j.get('pid') or -1)
        other_proc_gib = 0.0
        for m_op in self.OOM_OTHER_PROC_RE.finditer(ln or ''):
            if int(m_op.group(1)) != my_pid:
                other_proc_gib += self._to_gib(m_op.group(2), m_op.group(3))
        used_gib = float(peak_gib or 0.0)
        if used_gib <= 0 and m_self:
            used_gib = self._to_gib(m_self.group(1) or m_self.group(3), m_self.group(2) or m_self.group(4))
        elif used_gib <= 0 and other_proc_gib <= 0:
            m_inuse = self.OOM_INUSE_RE.search(ln or '')
            if m_inuse:
                used_gib = self._to_gib(*m_inuse.groups())
        if not m_allow and cap > 0 and used_gib < 0.85 * cap:
            my_gids = set(_job_gpu_list(j))
            aid = j.get('attempt')
            peer_jobs = [
                oid for oid, oj in (getattr(self, 'jobs', None) or {}).items()
                if oid != aid and (my_gids & set(_job_gpu_list(oj))) and not oj.get('term_at')
            ]
            other_gib = max(other_proc_gib, max(0.0, card_total - used_gib - free_gib) if (card_total > 0 and m_free) else 0.0)
            card_crammed = bool(m_free) and free_gib < 4.0 and (
                (card_total > 0 and other_gib >= max(4.0, 0.20 * card_total)) or other_proc_gib >= 4.0
            )
            if peer_jobs or card_crammed:
                if other_gib >= 1.0:
                    return f'CO_LOCATION_OOM({used_gib:.1f}G/{cap:g}G,other={other_gib:.1f}G)'
                return f'CO_LOCATION_OOM({used_gib:.1f}G/{cap:g}G)'
        is_quota = False
        if m_allow and (card_total <= 0 or allowed_gib < 0.95 * card_total):
            is_quota = True
        elif 0 < cap < 0.95 * card_total and (free_gib >= 1.0 or (0 < used_gib < 0.90 * card_total)):
            is_quota = True
        is_weights_cap = bool(re.search(r'No available memory for the cache blocks|larger than the available KV cache memory', ln or '', re.I))
        w_sfx = ',weights_exceed_cap' if is_weights_cap else ''
        if is_quota or (is_weights_cap and cap > 0 and (card_total <= 0 or cap < 0.95 * card_total)):
            lim = allowed_gib or cap
            if used_gib > 0 and lim > 0:
                return f'OOM_QUOTA({used_gib:.1f}G/{lim:g}G{w_sfx})'
            if lim > 0:
                return f'OOM_QUOTA(cap={lim:g}G{w_sfx})'
            return f'OOM_QUOTA({w_sfx.lstrip(",")})' if w_sfx else 'OOM_QUOTA'
        phys = card_total or cap
        if used_gib > 0 and phys > 0:
            return f'OOM_PHYSICAL({used_gib:.1f}G/{phys:g}G{w_sfx})'
        if phys > 0:
            return f'OOM_PHYSICAL(phys={phys:g}G{w_sfx})'
        return f'OOM_PHYSICAL({w_sfx.lstrip(",")})' if w_sfx else 'OOM_PHYSICAL'

    @staticmethod
    def _signal_label(rc):
        if not isinstance(rc, int) or rc <= 128 or rc > 192:
            return ''
        sig_num = rc - 128
        try:
            return f' ({signal.Signals(sig_num).name})'
        except ValueError:
            return f' (SIG{sig_num})'

    def retain_failure_log(self, j, rc, reason=''):
        """Persist a compact failure summary (rc, signal, last 50 log lines) on every non-zero exit."""
        aid = str(j.get('attempt') or 'unknown')
        name = str(j.get('name') or aid)
        sig_s = self._signal_label(rc)
        tail = ''
        try:
            tail = self.job_log_tail(j, nbytes=16384)
        except Exception:  # noqa: BLE001
            tail = ''
        non_empty = [ln.rstrip() for ln in tail.splitlines() if ln.strip()]
        last_50 = non_empty[-50:]
        own = [ln for ln in last_50 if not ln.startswith('[x-sched] ')]      # what x-sched says about the start is not why the job failed
        meaningful = [
            ln for ln in own
            if not re.match(r'\[colab\] \S+ \{"', ln.lstrip())  # bridge timing record: "[colab] <label> {json}"
        ] or own
        last_line = re.sub(r'^\S+/scripts/\S+: line \d+: ', '', meaningful[-1].strip()) if meaningful else ''      # bash puts the path of our script first
        tail_excerpt = '\n'.join(meaningful[-12:])[-1200:]
        elapsed = round(max(0.0, time.time() - float(j.get('t0') or time.time())), 1)
        src_log = ''
        try:
            src_log = self.path('logs', name + '.log')
        except Exception:  # noqa: BLE001
            src_log = ''
        body = (
            f"attempt: {aid}\n"
            f"task: {name}\n"
            f"host: {getattr(self, 'host', '')}\n"
            f"rc: {rc}{sig_s}\n"
            f"elapsed_s: {elapsed}\n"
            f"reason: {reason}\n"
            f"source_log: {src_log}\n"
            f"--- last {len(last_50)} lines ---\n"
            + '\n'.join(last_50) + '\n'
        )
        safe_aid = re.sub(r'[^A-Za-z0-9._~-]+', '_', aid)
        saved_path = ''
        targets = []
        try:
            targets.append(self.path('failed_logs', safe_aid + '.txt'))
        except Exception:  # noqa: BLE001
            pass
        work = getattr(self, 'work', '') or ''
        if work and os.path.isdir(work) and j.get('cwd', work) == work:      # keep other project directories clean
            targets.append(os.path.join(work, '.xk_failed_logs', safe_aid + '.txt'))
        for tp in targets:
            try:
                os.makedirs(os.path.dirname(tp), exist_ok=True)
                with open(tp, 'w', encoding='utf-8') as fh:
                    fh.write(body[:4096])
                if not saved_path:
                    saved_path = tp
            except OSError:
                continue
        return saved_path, tail_excerpt, last_line, sig_s
