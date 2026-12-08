#!/usr/bin/env python3
"""提交端性能闸门（用户 11-19“必须写死，以后效率永远是第一位”；11-19 23:2x“一个进程打包训练 8–16 个 run 必须用”；
11-21 03:4x“所有 gpu 任务派发的时候就明确要求做性能测试和对应的 cuda 等算力优化”；规则见 task-cards/executor-rules.md §1.9）。
11-21 起：凡 GPU 作业都要 `# perf_receipt=`（ALL_KEYS + OPT_KEYS，模板 task-cards/perf-receipt-template.md），性能探针
（`# perf_probe=1` / 名字带 smoke，≤0.5 GPU·h、同卡同族根当天 ≤2 个）除外；运行中被判空转的族根（gpu_idle_guard.py）再提交要改后收据。xkernel 与 xcluster 的 xctl 共用本文件；card_lint 也读这里的 KIND_RULES。

每个作业必须写 `# kind=`（KINDS 之一），按 KIND_RULES 逐类检查（打包、多检查点、workers、并发）；
一次提交（一次 submit / 一份 plan）的 GPU 作业预计卡时合计 ≥15 h（每个作业 est_s×max(1,items)/3600，没报 est 按 1 h；
xkernel 还加上同卡 11-20 后已在池的）时，作业头要 `# perf_receipt=<路径>`，收据字段按 kind 取 KIND_RULES[kind]['receipt']。
逃生口 `# <规则>_exempt=<理由 ≥4 字>`（kind / pack / ckpt / concurrency / perf）：放行，但写调度日志（log_op）并告警
“跳过性能闸门”，不能静默。通过后 spec['kind'] = kind（hub/调度器读）。

收据文件格式（每行 `key: value`，# 开头为注释；模板见 task-cards/card-template.md「放量前性能收据」）：
    n1_step_s: 2.49 @ <机器>/A800-80G, bf16=on, compile=on, vram=18/80GB, micro_batch=32
    top_ops: aten::mm 41%, triton_scan_fwd 22%, cudnn_conv 12%; cpu_gap 6%
    fusion: no — cuBLAS/cuDNN 78%、CPU 空隙 6%（C 停止线）
    equiv_test: tests/test_scan_equiv.py max_diff=3e-5 PASS
"""
import ast
import json
import math
import time
import os
import re
import subprocess
import sys

GATE_GPU_H = 15.0
# 2026-11-21 03:4x 用户：“所有 gpu 任务派发的时候就明确要求做性能测试和对应的 cuda 等算力优化”。
# 凡 GPU 作业（gpu_gib>0）都要 `# perf_receipt=`（同族可共用一份），收据必须含 ALL_KEYS + OPT_KEYS（见 receipt 模板
# tools/skills/task-cards/perf-receipt-template.md）；例外只有性能探针本身（`# perf_probe=1` 或作业名带 smoke 段）：
# 单作业 ≤ PROBE_MAX_GPU_H、同卡同族根当天 ≤ PROBE_MAX_PER_FAMILY 个。ALL_GPU_SINCE 之前缺收据只警告（打印 + 每日汇总）。
ALL_GPU_SINCE = 1795219200.0       # 2026-11-21 08:00 HKT
GRACE_DIGEST = True                # 缓冲期警告写进每日汇总（_alerts/digest/）；单测关掉
PROBE_MAX_GPU_H, PROBE_MAX_PER_FAMILY, PROBE_WINDOW_S = 0.5, 2, 86400.0
BUSY_MIN = 0.5                     # 收据实测 GPU 忙碌下限；达不到要 `# perf_exempt=<理由>`（记日志、告警）
ALL_KEYS = ('gpu_busy', 'vram_peak', 'step_s')
# 2026-11-21 用户（经 vision）：“最理想的情况是第一轮就把分配的核数全部用上，不需要改这么多轮”。收据另报 cpu_util
# （= 探针实测平均用核 / $XP_CPU，取 xkernel 运行回执 cpu_cores_avg / cpu_granted）。cpu_util < CPU_UTIL_MIN 且
# gpu_busy < BUSY_MIN（核没用满、GPU 也没吃满）→ 拒收整批，只有收据写 `serial_reason: <不可再并行的理由>` 才放行
# （仍要 `# perf_exempt=`，记日志告警）。CPU_UTIL_SINCE 之前收据缺 cpu_util / 不达标只警告。
CPU_UTIL_SINCE = 1795247400.0      # 2026-11-21 15:50 HKT（用户 15:4x：“现在生效”，原定 20:00）
CPU_UTIL_MIN = 0.7
CPU_KEYS = ('cpu_util',)
# 2026-11-21 用户批准：堵住“高 CPU + 低 GPU”大批量作业的廉价 perf_exempt（噪声邻居风险：如在线 PNG 解码、LLM+沙箱串行）
CPU_BOUND_BUSY_MAX = 0.30
CPU_BOUND_EXEMPT_GPU_H = 5.0
DECOUPLE_OK = re.compile(r'.{8,}')
OPT_KEYS = ('amp', 'tf32', 'num_workers', 'pin_memory', 'prefetch', 'batch_fill', 'compile', 'no_thread_pin',
            'preprocess_parallel', 'request_concurrency')
WS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
KIND_ENFORCE_SINCE = 1795147200.0  # 2026-11-20 12:00 HKT：此前缺 `# kind=` 只警告（总指挥 00:2x 通知各线后生效），之后拒收
GATE_SINCE = 1795104000.0          # 2026-11-20 00:00 HKT：同卡累计只算这之后提交的作业（在跑的旧网格不追溯）
KEYS = ('n1_step_s', 'top_ops', 'fusion', 'equiv_test')
PACK_MIN, PACK_MAX = 8, 16
ELASTIC_PACK_BUSY = 0.70          # 2026-11-30（SF-20261130-0147-8aaf）：探针实测 gpu_busy≥70% 或 vram_peak≥12GiB，或空闲卡数≥分片数时放行 packed=1..7
ELASTIC_PACK_VRAM_GIB = 12.0
PACK_RNG = ('per-run', 'init-only')
# 作业类型与各类规则（单一来源：xctl 闸门与 card_lint 都从这里读）。receipt = ≥15 GPU·h 时收据必须填的字段。
KIND_RULES = {
    'train-small': dict(gpu=True, pack=True, receipt=KEYS,
                        desc=f'小模型训练：# packed=K（{PACK_MIN}≤K≤{PACK_MAX}）+ # pack_rng=per-run|init-only，或 # pack_exempt=；≥15 GPU·h 要收据'),
    'train-large': dict(gpu=True, receipt=KEYS + ('bf16', 'compile'),
                        desc='大模型训练：≥15 GPU·h 要收据，且收据含 bf16 / compile / fusion'),
    'eval': dict(gpu=True, ckpts=4, receipt=KEYS,
                 desc='评测：# ckpts=N（父批次 ≥4 个检查点时 N≥4，一个进程评多个检查点），或 # ckpt_exempt=；<15 GPU·h 不要收据'),
    'llm-serve': dict(gpu=True, receipt=('n1_step_s', 'concurrency', 'prefix_cache', 'tp_instances'),
                      desc='LLM 推理服务：≥15 GPU·h 要收据，含 concurrency / prefix_cache / tp_instances'),
    'cpu': dict(gpu=False, workers=True, receipt=(),
                desc='CPU 作业：# workers= 与申请核数（--cpu）一致，或写 $XP_CPU'),
    'api': dict(gpu=False, concurrency=8, receipt=(),
                desc='API 调用：# concurrency=N（N≥8），或 # concurrency_exempt='),
}
KINDS = tuple(KIND_RULES)
GATE_KEYS = ('kind', 'kind_exempt', 'packed', 'pack_rng', 'pack_exempt', 'ckpts', 'parent_ckpts', 'ckpt_exempt', 'workers',
             'concurrency', 'concurrency_exempt', 'perf_receipt', 'perf_exempt', 'perf_probe', 'vram_exempt', 'probe_exempt',
             'perf_lint_exempt', 'stream_predictions')
_SCRIPT_GATE_KEYS = GATE_KEYS + ('cpu_phase_ok', 'serial_ok')
# 2026-11-21 用户批准：收据 vram_peak 反虚报/反跨档硬门禁（配合 hub.gpu_oom_escalate 自动升档，消除“怕 OOM 多报 50%”）
VRAM_TIERS = (22.0, 40.0, 78.0, 130.0)
VRAM_OVER_X = 1.35
VRAM_CROSS_X = 1.25
VRAM_OVER_DIFF = 6.0
HOWTO = ('按 tools/skills/task-cards/executor-rules.md §1.9 做 n=1 独占冒烟 + torch.profiler ≥20 步 + A/B/C 阶梯，'
         '把结果写成收据文件（每行 key: value）：\n'
         '    n1_step_s: <step/s> @ <机器/卡型>, bf16=on, compile=on, vram=<用量/总量>GB\n'
         '    top_ops: <算子 占比%>, <算子 占比%>, <算子 占比%>; cpu_gap <占比%>\n'
         '    fusion: no — <理由，如 cuBLAS/cuDNN ≥75% 且 CPU 空隙 <10%> | yes — <前> → <后> step/s, ×<加速比>\n'
         '    equiv_test: <单测路径> max_diff=<值> PASS（未用 compile/Triton/CUDA 写：不适用 — <理由>）\n'
         '    （train-large 另加 bf16: on|off、compile: on|off；llm-serve 写 n1_step_s、concurrency、prefix_cache: on|off、tp_instances）\n'
         '  再在作业脚本头加一行 `# perf_receipt=<收据路径>`（plan 可写在顶层 "perf_receipt"，submit 可用 --perf-receipt）。\n'
         '  确属无需优化的一次性作业：`# perf_exempt=<理由，≥4 字>`，会记调度日志并告警“跳过性能闸门”。')
PLACEHOLDER = re.compile(r'<[^>]*>|\bTODO\b|\bTBD\b|待填|待测|\?\?|^[-–—.…?]*$', re.I)
DIRECTIVE = re.compile(r'^\s*#\s*(' + '|'.join(_SCRIPT_GATE_KEYS) + r')\s*=\s*(.*?)\s*$', re.M)


def job_directives(script, extra=None):
    """一个作业的闸门字段：脚本头 `# key=value`（同名取第一个），提交级 extra（plan 顶层 / xctl 参数）补缺。"""
    d = {}
    for k, v in DIRECTIVE.findall(script or ''):
        d.setdefault(k, v)
    for k, v in (extra or {}).items():
        if k in GATE_KEYS and v not in (None, '') and k not in d:
            d[k] = str(v)
    return d


def directives(specs, extra=None):
    """整份提交的 perf_receipt / perf_exempt → ({收据路径}, [豁免理由])。"""
    ds = [job_directives(sp.get('script'), extra) for sp in specs]
    rec = {d['perf_receipt'].split()[0] for d in ds if d.get('perf_receipt', '').strip()}
    ex = [d['perf_exempt'] for d in ds if d.get('perf_exempt', '').strip()]
    return rec, ex


def exempt_ok(v):
    return len((v or '').strip()) >= 4


EVAL_HINT_MAX_EST_H = 0.5
EVAL_HINT_CKPTS = 10
EVAL_HINT_RATIO = 3.0
_CKPT_TOKEN = re.compile(r'[\w./${}\-]+\.(?:pt|pth|ckpt|safetensors|bin)\b')


def _family_measurements(name, stats=None, *, exact=False):
    """Read the closest available family measurements from the local runstats cache."""
    try:
        try:
            from x_sched.kernel import runstats
        except ImportError:
            xk = os.path.join(WS, 'tools', 'xkernel')
            if xk not in sys.path:
                sys.path.insert(0, xk)
            import runstats
        if stats is None:
            stats = runstats.load_stats(remote='none')
        if exact:
            families = stats.get('families') or {}
            return families.get(name) or families.get(runstats.task_family(name)) or {}
        for lv, key in runstats.match_family(stats, name)[:1]:
            return runstats.family_entry(stats, lv, key)
    except Exception:  # noqa: BLE001  提示是软信息，统计库不可用不影响提交
        pass
    return {}


def _family_run_h(name, stats=None):
    """同族实测时长 P50（小时）：只读本机 runstats.json（不 ssh）；取不到返回 None。"""
    rec = _family_measurements(name, stats).get('recommend') or {}
    return _as_pos_float(rec.get('run_h_p50')) or None


def eval_exempt_hint(name, script, h=None, d=None, est_h=None, stats=None):
    """SF-20261203-0703-b476：perf_exempt 的 eval 作业 est_h<0.5 时的**非阻断**复核提示（只返回文本，不拒收）。
    条件：kind=eval 且带 perf_exempt 且 est_h<0.5，并且（同族实测 P50 ≥ 3×est_h，或 ckpt 数 ≥10）。无需提示返回 None。"""
    d = d or job_directives(script)
    h = h or {}
    kind = str(h.get('kind') or d.get('kind') or '').strip()
    if kind != 'eval' or not exempt_ok(h.get('perf_exempt') or d.get('perf_exempt')):
        return None
    try:
        est = float(est_h if est_h is not None else (h.get('est_h') or (float(h.get('est_s') or 0) / 3600.0)))
    except (TypeError, ValueError):
        return None
    if not 0 < est < EVAL_HINT_MAX_EST_H:
        return None
    n_ck = as_int(h.get('ckpts') or d.get('ckpts')) or 0
    n_ck = max(n_ck, len(set(_CKPT_TOKEN.findall(script or ''))))
    fam_h = _family_run_h(name, stats)
    reasons = []
    if fam_h and fam_h >= EVAL_HINT_RATIO * est:
        reasons.append(f'同族实测 P50 {fam_h:.2f} h')
    if n_ck >= EVAL_HINT_CKPTS:
        reasons.append(f'ckpt 数 {n_ck}')
    if not reasons:
        return None
    return (f'eval 作业 {name} est_h={est:g} 可能低估：{"、".join(reasons)}'
            f'（带 perf_exempt 免过性能闸门，est_h 不会被收据交叉核对），请复核 est_h')


def as_int(v):
    try:
        return int(float(str(v).strip()))
    except (TypeError, ValueError):
        return None


def suggest_kind(name, script, h):
    """旧启发式只用来在报错里建议 kind（不再据此判定规则）。"""
    text = f'{name}\n{script or ""}'.lower()
    gpu = float(h.get('gpu_gib') or 0)
    if re.search(r'vllm|sglang|serve', text):
        return 'llm-serve'
    if re.search(r'train', text):
        return 'train-small' if 0 < gpu <= 8 else 'train-large'
    if re.search(r'eval|infer|predict|export', text):
        return 'eval'
    if re.search(r'openai|deepseek|anthropic|\bapi\b', text):
        return 'api'
    return 'cpu' if gpu <= 0 else 'train-large'


def job_gpu_h(h):
    """单个作业的预计 GPU 卡时；非 GPU 作业为 0。h 是合并后的作业头（gpu_gib, est_s, est_h, items）。"""
    if float(h.get('gpu_gib') or 0) <= 0:
        return 0.0
    est = float(h.get('est_s') or 0) or float(h.get('est_h') or 0) * 3600 or 3600.0
    return est * max(1, int(h.get('items') or 0)) / 3600


def parse_receipt(text):
    out = {}
    for line in text.splitlines():
        s = line.strip()
        if s.startswith('#') or ':' not in s and '：' not in s:
            continue
        k, _, v = s.replace('：', ':', 1).partition(':')
        out[k.strip().lower().replace('/', '_')] = v.strip()      # tp/instances → tp_instances
    return out


ONOFF = r'\s*(on|off|yes|no|true|false|开|关|是|否)\b'
RECEIPT_CHECKS = {
    'n1_step_s': (lambda v: re.search(r'\d', v), '要写实测数字（step/s @ 机器/卡型）'),
    'top_ops': (lambda v: '%' in v, '要写算子占比（%）与 cpu_gap'),
    'fusion': (lambda v: re.match(r'\s*(no|yes|否|是)', v, re.I), '以 no/yes（否/是）开头：no 写理由，yes 写前后 step/s 与加速比'),
    'equiv_test': (lambda v: not re.search(r'FAIL', v, re.I) and re.search(r'\bPASS\b|不适用|\bn/?a\b', v, re.I),
                   '要写单测路径、max_diff 与 PASS（未用 compile/Triton/CUDA 写“不适用 — 理由”）'),
    'bf16': (lambda v: re.match(ONOFF, v, re.I), '写 on|off（off 写理由）'),
    'compile': (lambda v: re.match(ONOFF, v, re.I), '写 on|off（off 写理由）'),
    'concurrency': (lambda v: re.search(r'\d', v), '写实测最佳并发数'),
    'prefix_cache': (lambda v: re.match(ONOFF, v, re.I), '写 on|off'),
    'tp_instances': (lambda v: re.search(r'\d', v), '写 tp 与实例数，如 tp=1 instances=4'),
    'gpu_busy': (lambda v: _busy_val(v) is not None, '写实测 GPU 忙碌比例（0–1 或百分数，如 0.83 @ xkernel 运行回执 <作业名>）。长作业取 ≥10 分钟窗口；短作业（<10 分钟）用作业内 1 秒采样，注明 `1s 采样/短作业` 即可'),
    'vram_peak': (lambda v: re.search(r'\d', v), '写实测峰值显存（GiB / 卡总量）'),
    'step_s': (lambda v: re.search(r'\d', v), '写实测每步（或每样本 / 每题）耗时，带单位'),
    'cpu_util': (lambda v: _ratio_val(v) is not None, '写探针实测 平均用核/$XP_CPU（0–1、百分数或 13.1/16，取 xkernel 回执 cpu_cores_avg / cpu_granted）'),
}
_OPT_OK = re.compile(r'\s*(on|yes|done|是|已做|已开|✓|✔)\b|\s*(on|yes|是|已做|已开)$', re.I)
_OPT_NA = re.compile(r'\s*(off|no|n/?a|不适用|否|未做)\s*[—–:：\-,，]+\s*\S.{2,}', re.I)
for _k in OPT_KEYS:
    RECEIPT_CHECKS[_k] = (lambda v: _OPT_OK.match(v) or _OPT_NA.match(v),
                          '写 on/yes（已做）或 “off/n/a — <不适用理由>”（理由至少 3 个字）')


def _busy_val(v):
    m = re.search(r'(\d+(?:\.\d+)?)\s*(%)?', v or '')
    if not m:
        return None
    x = float(m.group(1)) / (100.0 if m.group(2) or float(m.group(1)) > 1 else 1.0)
    return x if 0 <= x <= 1 else None


def _ratio_val(v):
    """cpu_util：'0.82' / '82%' / '13.1/16'（用核/分到核）→ 0–1。"""
    m = re.search(r'(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)', v or '')
    if m and float(m.group(2)) > 0:
        return min(1.0, float(m.group(1)) / float(m.group(2)))
    return _busy_val(v)


def receipt_field(path, root, key):
    try:
        with open(_resolve(path, root), encoding='utf-8', errors='replace') as f:
            return parse_receipt(f.read()).get(key, '')
    except OSError:
        return ''


SERIAL_OK = re.compile(r'\S.{7,}')        # serial_reason 至少 8 个字


def _resolve(path, root):
    return path if os.path.isabs(path) else os.path.join(root, path)


def receipt_busy(path, root):
    try:
        with open(_resolve(path, root), encoding='utf-8', errors='replace') as f:
            return _busy_val(parse_receipt(f.read()).get('gpu_busy', ''))
    except OSError:
        return None


def _vram_peak_gib(v):
    """解析收据里的 vram_peak（如 '29.11/40 GiB'、'18.2 GiB'、'14500 MiB'、'14.5G'）→ GiB 浮点；异常返回 None。"""
    m = re.search(r'(\d+(?:\.\d+)?)\s*(GiB|GB|MiB|MB|[GM])?\b', v or '', re.I)
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or '').lower()
    if unit in ('mib', 'mb', 'm'):
        val /= 1024.0
    return val if 0 < val <= 256.0 else None


def receipt_vram_peak(path, root):
    raw = receipt_field(path, root, 'vram_peak')
    return _vram_peak_gib(raw) if raw and not PLACEHOLDER.search(raw) else None


_DTYPE_GROUPS = (
    ('bf16', re.compile(r'\b(?:bf16|bfloat16)\b', re.I)),
    ('fp16', re.compile(r'\b(?:fp16|float16)\b', re.I)),
    ('fp8', re.compile(r'\b(?:fp8|float8)\b', re.I)),
    ('quant', re.compile(r'\b(?:awq|gptq|int4|int8|nf4|bnb|4bit|8bit|gguf|marlin)\b', re.I)),
)
_PROFILE_KEY_RE = re.compile(r'^(vram_peak|weights_gib|vram_weights)\[([^\]]+)\]$')
_HOST_ABS_JSON_RE = re.compile(r'/(?:storage|mnt/nas|data|home|opt|srv|scratch)/[^\s"\'`,;)]+')


def _detect_dtype_group(text):
    for grp, rx in _DTYPE_GROUPS:
        if rx.search(text or ''):
            return grp
    return ''


def receipt_vram_profile_for(path, root, *, name='', script='', h=None):
    """Resolve (peak_gib, weights_gib, matched_profile, mismatch_note) for a job against a receipt.

    Supports multi-config receipts keyed by (model x max_len x dtype), e.g.:
      vram_peak[phi4/bf16/8192]: 33.1/80 GiB
      weights_gib[phi4/bf16/8192]: 27.31 GiB
    and detects precision/model mismatches when a shared scalar receipt does not match the job.
    """
    try:
        with open(_resolve(path, root), encoding='utf-8', errors='replace') as f:
            parsed = parse_receipt(f.read())
    except OSError:
        return None, None, '', ''

    h = h or {}
    needs_s = ' '.join(h.get('needs') or ()) if isinstance(h.get('needs'), (list, tuple)) else str(h.get('needs') or '')
    ctx = f'{name}\n{needs_s}\n{script or ""}'.lower()
    ctx_norm = re.sub(r'[^a-z0-9]+', ' ', ctx)
    ctx_toks = set(ctx_norm.split())

    def _match_profile(prefix_set):
        best = None
        for k, v in parsed.items():
            m = _PROFILE_KEY_RE.match(k)
            if not m or m.group(1) not in prefix_set or not v or PLACEHOLDER.search(v):
                continue
            gib = _vram_peak_gib(v)
            if gib is None:
                continue
            prof = m.group(2).strip()
            toks = [t for t in re.split(r'[^a-z0-9]+', prof.lower()) if t]
            if not toks:
                continue
            if all((t in ctx_toks or t in ctx) for t in toks):
                cand = (len(toks), len(prof), gib, prof)
                if best is None or cand > best:
                    best = cand
        return (best[2], best[3]) if best else (None, '')

    pk, matched_prof = _match_profile({'vram_peak'})
    wt, _ = _match_profile({'weights_gib', 'vram_weights'})
    if wt is None:
        raw_wt = parsed.get('weights_gib') or parsed.get('vram_weights') or ''
        if raw_wt and not PLACEHOLDER.search(raw_wt):
            wt = _vram_peak_gib(raw_wt)
    if pk is not None:
        return pk, wt, matched_prof, ''

    raw_pk = parsed.get('vram_peak') or ''
    pk = _vram_peak_gib(raw_pk) if raw_pk and not PLACEHOLDER.search(raw_pk) else None
    notes = []
    rec_dtype = _detect_dtype_group(parsed.get('dtype') or parsed.get('precision') or parsed.get('quant') or '')
    job_dtype = _detect_dtype_group(f'{name}\n{needs_s}\n{h.get("vram_exempt") or ""}\n{script or ""}')
    if rec_dtype and job_dtype and rec_dtype != job_dtype:
        notes.append(f'精度不符（收据 {rec_dtype} vs 作业 {job_dtype}）')
    rec_model = (parsed.get('model') or '').strip().lower()
    if rec_model:
        mtoks = [t for t in re.split(r'[^a-z0-9]+', rec_model) if len(t) >= 2]
        if mtoks and not any(t in ctx_toks or t in ctx for t in mtoks):
            notes.append(f'模型不符（收据 model={parsed.get("model")}）')
    return pk, wt, '', '；'.join(notes)


_UNIT_ALIASES = {
    'step': 'step', 'steps': 'step', 'it': 'step', 'iter': 'step', 'iters': 'step', '步': 'step',
    'clip': 'clip', 'clips': 'clip', 'sample': 'clip', 'samples': 'clip', 'item': 'clip', 'items': 'clip',
    'video': 'clip', 'videos': 'clip', 'q': 'clip', '题': 'clip', '段': 'clip', '样本': 'clip',
    'epoch': 'epoch', 'epochs': 'epoch', '轮': 'epoch',
    'run': 'run', 'runs': 'run',
    'trial': 'trial', 'trials': 'trial',
}
_TIME_SEC = {
    'ms': 1e-3, 'msec': 1e-3,
    's': 1.0, 'sec': 1.0, 'secs': 1.0, 'second': 1.0, 'seconds': 1.0,
    'm': 60.0, 'min': 60.0, 'mins': 60.0, 'minute': 60.0, 'minutes': 60.0,
    'h': 3600.0, 'hr': 3600.0, 'hrs': 3600.0, 'hour': 3600.0, 'hours': 3600.0,
}
_RATE_RE = re.compile(
    r'(\d+(?:\.\d+)?)\s*(steps?|its?|iters?|clips?|samples?|items?|epochs?|runs?|trials?)\s*/\s*'
    r'(ms|msec|s|sec|secs|seconds?|min|mins|m|h|hr|hrs|hours?)\b',
    re.I,
)
_DUR_PER_RE = re.compile(
    r'(\d+(?:\.\d+)?)\s*(ms|msec|s|sec|secs|seconds?|min|mins|m|h|hr|hrs|hours?)\s*/\s*'
    r'(?:(steps?|its?|iters?|clips?|samples?|items?|epochs?|runs?|trials?|videos?|q)\b|(步|轮|段|样本|题))',
    re.I,
)
_PLAIN_DUR_RE = re.compile(
    r'^\s*(\d+(?:\.\d+)?)\s*(?:(ms|msec|s|sec|secs|seconds?|min|mins|m|h|hr|hrs|hours?)\b)?'
    r'(?=\s*(?:$|[@（(;,，]))',
    re.I,
)
_REC_PACKED_RE = re.compile(
    r'(?:(?<![A-Za-z0-9_])(?:packed|k)\s*[:=]\s*(\d+)\b|(\d+)\s*(?:模型单进程|臂单进程|模型融合|臂打包|个?独立\s*run))',
    re.I,
)
_STEP_KEYS = ('steps', 'max_steps', 'total_steps', 'train_steps', 'num_steps', 'n_steps')
_HDR_STEPS_RE = re.compile(r'^\s*#\s*(?:max_|total_|train_|num_|n_)?steps\s*=\s*(\d+)\b', re.M | re.I)
_CLI_STEPS_RE = re.compile(
    r'(?<![A-Za-z0-9_-])--(?:(?:max|total|train|num|n)[-_])?(?:steps|iters)(?:=|\s+)(\d+)\b',
    re.I,
)
_WHY_STEPS_RE = re.compile(
    r'(?<!\w)(\d{2,8})\s*(?:steps?\b|步)(?!\s*/\s*(?:epoch|epochs|s|sec|min|m|h|hr|轮)\b)',
    re.I,
)
_WHY_STEPS_IGNORE_PREFIX = re.compile(
    r'(?:every|eval|val|save|log|warmup|warm-up|ckpt|checkpoint|interval|per|每|前)\s*$',
    re.I,
)
_WHY_PACKED_RE = re.compile(r'(?:(?<![A-Za-z0-9_])k\s*=\s*(\d+)\s*packed\b|(?<![A-Za-z0-9_])packed\s*[:=]\s*(\d+)\b)', re.I)


def _as_pos_float(v):
    try:
        x = float(str(v).strip())
        return x if math.isfinite(x) and x > 0 else None
    except (TypeError, ValueError):
        return None


def _parse_timing_line(raw, default_rate=False):
    if not raw or PLACEHOLDER.search(raw):
        return None
    m_dur = _DUR_PER_RE.search(raw)
    m_rate = _RATE_RE.search(raw)
    pick = None
    if m_dur and (not m_rate or m_dur.start() <= m_rate.start()):
        val = float(m_dur.group(1))
        t_sec = _TIME_SEC.get(m_dur.group(2).lower())
        unit = _UNIT_ALIASES.get((m_dur.group(3) or m_dur.group(4) or '').lower())
        if val > 0 and t_sec and unit:
            pick = (val * t_sec, unit)
    elif m_rate:
        val = float(m_rate.group(1))
        unit = _UNIT_ALIASES.get(m_rate.group(2).lower())
        t_sec = _TIME_SEC.get(m_rate.group(3).lower())
        if val > 0 and t_sec and unit:
            pick = (t_sec / val, unit)
    if pick is None:
        m_plain = _PLAIN_DUR_RE.match(raw)
        if m_plain:
            val = float(m_plain.group(1))
            u = (m_plain.group(2) or '').lower()
            if val > 0:
                if u:
                    pick = (val * _TIME_SEC[u], 'step')
                elif default_rate:
                    pick = (1.0 / val, 'step')
                else:
                    pick = (val, 'step')
    if pick is None:
        return None
    pk = None
    m_pk = _REC_PACKED_RE.search(raw)
    if m_pk:
        g = m_pk.group(1) or m_pk.group(2)
        if g and int(g) > 0:
            pk = int(g)
    return dict(sec_per_unit=pick[0], unit=pick[1], receipt_packed=pk, raw=raw)


def parse_receipt_timing(text):
    """解析性能收据里的实测步/样本/轮耗时及收据打包数 K（优先 step_s，缺省回退 n1_step_s）。"""
    r = parse_receipt(text or '')
    pk_top = as_int(r.get('packed'))
    t = _parse_timing_line(r.get('step_s', ''), default_rate=False)
    if t:
        if t['receipt_packed'] is None and pk_top and pk_top > 0:
            t['receipt_packed'] = pk_top
        t['source'] = 'step_s'
        return t
    t = _parse_timing_line(r.get('n1_step_s', ''), default_rate=True)
    if t:
        if t['receipt_packed'] is None:
            t['receipt_packed'] = pk_top if (pk_top and pk_top > 0) else 1
        t['source'] = 'n1_step_s'
        return t
    return None


def extract_job_steps(script, h=None, raw_job=None):
    """提取作业计划总步数：显式字段 > 脚本头 # steps= > CLI --steps/--max-steps > why 文本。"""
    for src in (raw_job, h):
        if isinstance(src, dict):
            for k in _STEP_KEYS:
                v = as_int(src.get(k))
                if v and v > 0:
                    return v
    if script:
        m = _HDR_STEPS_RE.search(script)
        if m and int(m.group(1)) > 0:
            return int(m.group(1))
        code_only = re.sub(r'(?m)^\s*#.*$', '', script)
        m = _CLI_STEPS_RE.search(code_only)
        if m and int(m.group(1)) > 0:
            return int(m.group(1))
    why = ((raw_job or {}).get('why') if isinstance(raw_job, dict) else None) or ((h or {}).get('why') if isinstance(h, dict) else None) or ''
    if why:
        for m in _WHY_STEPS_RE.finditer(str(why)):
            prefix = str(why)[max(0, m.start() - 24):m.start()]
            if _WHY_STEPS_IGNORE_PREFIX.search(prefix):
                continue
            v = int(m.group(1))
            if v > 0:
                return v
    return None


def extract_job_packed(script, h=None, raw_job=None, d=None):
    """提取作业打包模型数 K：显式字段 > 闸门指令 # packed= > why 文本中的 K=N packed。"""
    for src in (raw_job, h, d):
        if isinstance(src, dict):
            v = as_int(src.get('packed'))
            if v and v > 0:
                return v
    if script:
        dd = job_directives(script)
        v = as_int(dd.get('packed'))
        if v and v > 0:
            return v
    why = ((raw_job or {}).get('why') if isinstance(raw_job, dict) else None) or ((h or {}).get('why') if isinstance(h, dict) else None) or ''
    if why:
        m = _WHY_PACKED_RE.search(str(why))
        if m:
            g = m.group(1) or m.group(2)
            if g and int(g) > 0:
                return int(g)
    return None


def estimate_receipt_eta_h(rec_path, root, *, packed=None, steps=None, epochs=None, clips=None, base_packed=None):
    """用收据 step_s × 总步数/片段/轮数（按 packed 折算）推算单作业预计小时数；信息不足返回 None。"""
    if not rec_path:
        return None
    p = _resolve(str(rec_path), root) if root else os.path.expanduser(str(rec_path))
    try:
        with open(p, encoding='utf-8', errors='replace') as f:
            timing = parse_receipt_timing(f.read(16384))
    except OSError:
        return None
    if not timing:
        return None
    unit = timing['unit']
    sec_u = float(timing['sec_per_unit'])
    rec_pk = _as_pos_float(timing.get('receipt_packed')) or _as_pos_float(base_packed)
    job_pk = _as_pos_float(packed)
    pack_factor = 1.0
    pack_note = ''
    if job_pk and rec_pk and abs(job_pk - rec_pk) > 1e-6:
        pack_factor = job_pk / rec_pk
        pack_note = f' × packed {job_pk:g}/{rec_pk:g}'
    if unit == 'step':
        cnt = _as_pos_float(steps)
        if not cnt:
            return None
        expected_h = (sec_u * pack_factor * cnt) / 3600.0
        basis = f"收据 {timing['source']}={sec_u:g} s/step{pack_note} × {cnt:g} steps = {expected_h:.2f}h"
    elif unit == 'clip':
        cnt = _as_pos_float(clips)
        if not cnt:
            return None
        expected_h = (sec_u * pack_factor * cnt) / 3600.0
        basis = f"收据 {timing['source']}={sec_u:g} s/clip{pack_note} × {cnt:g} clips = {expected_h:.2f}h"
    elif unit == 'epoch':
        cnt = _as_pos_float(epochs)
        if not cnt:
            return None
        expected_h = (sec_u * pack_factor * cnt) / 3600.0
        basis = f"收据 {timing['source']}={sec_u:g} s/epoch{pack_note} × {cnt:g} epochs = {expected_h:.2f}h"
    elif unit == 'run':
        expected_h = (sec_u * pack_factor) / 3600.0
        basis = f"收据 {timing['source']}={sec_u:g} s/run{pack_note} = {expected_h:.2f}h"
    else:
        return None
    if expected_h <= 0:
        return None
    return dict(
        expected_h=expected_h,
        unit=unit,
        sec_per_unit=sec_u,
        receipt_packed=rec_pk,
        job_packed=job_pk,
        pack_factor=pack_factor,
        source=timing['source'],
        basis=basis,
    )


def receipt_eta_mismatch(name, est_h, rec_path, root, *, packed=None, steps=None, epochs=None, clips=None,
                         base_packed=None, ratio_thresh=2.0, allow_run_both_sides=False):
    """核对申报 est_h 与收据推算时长是否相差 > ratio_thresh（默认 2×）；一致或信息不足返回 None。"""
    est_f = _as_pos_float(est_h)
    if not est_f or not rec_path:
        return None
    est = estimate_receipt_eta_h(
        rec_path, root, packed=packed, steps=steps, epochs=epochs, clips=clips, base_packed=base_packed,
    )
    if not est:
        return None
    expected_h = est['expected_h']
    up_ratio = expected_h / est_f
    dn_ratio = est_f / expected_h
    if expected_h > est_f:
        if expected_h < 0.10 or up_ratio <= ratio_thresh:
            return None
        direction = '低估'
        ratio = up_ratio
    else:
        if est['unit'] == 'run' and not allow_run_both_sides:
            return None
        if est_f <= 0.25 or dn_ratio <= ratio_thresh:
            return None
        direction = '高估'
        ratio = dn_ratio
    return dict(
        job=name,
        kind='receipt_eta_mismatch',
        direction=direction,
        declared_est_h=round(est_f, 3),
        receipt_est_h=round(expected_h, 3),
        recommended_est_h=round(expected_h, 2),
        ratio=round(ratio, 2),
        scale_factor=round(expected_h / est_f, 2),
        receipt=str(rec_path),
        basis=est['basis'],
        hint=(
            f"{name} [ETA_RECEIPT_MISMATCH]：申报 est_h={est_f:g}h 与收据 {rec_path} 推算 {expected_h:.2f}h "
            f"相差 {ratio:.1f}×（{direction}；{est['basis']}）；请核对并修正 est_h 或先跑 compute_eta.py"
        ),
    )


def _vram_tier(gib):
    for t in VRAM_TIERS:
        if gib <= t + 1e-9:
            return t
    return float('inf')


def _tier_label(gib):
    t = _vram_tier(gib)
    return f'{int(t)}G' if t != float('inf') else '>130G'


def recommend_vram_gib(peak_gib):
    """建议显存 = ceil(peak × 1.15)；若 peak × 1.08 仍在当前卡档内而 ×1.15 刚跨档，则贴紧当前卡档上限不跨档。"""
    sug = max(1.0, float(math.ceil(peak_gib * 1.15)))
    pt = _vram_tier(peak_gib)
    if pt != float('inf') and sug > pt and peak_gib * 1.08 <= pt + 1e-9:
        return pt
    return sug


_VER_TAIL = re.compile(r'(?:-(?:v|r|c)\d+[a-z]?)+$')   # 11-21：带字母的重交后缀（-r30b、-v3a）也归一，防换后缀绕开空转族拦截
_SMOKE = re.compile(r'(^|[-_.])smoke($|[-_.])', re.I)


def fam_root(name):
    """族根：去掉末尾版本后缀（-v14、-r2、-c4-v4…）后按 hub family 规则归一（gpu_idle_guard 用同一个定义）。"""
    return _family(_VER_TAIL.sub('', name or ''))


def is_probe(name, d):
    return str(d.get('perf_probe') or '').strip().lower() in ('1', 'yes', 'true', 'on') or bool(_SMOKE.search(name or ''))


def idle_families(ws=None):
    try:
        with open(os.path.join(ws or WS, '_xpool', 'perf', 'idle_families.json')) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def receipt_problems(path, root, keys=KEYS):
    p = path if os.path.isabs(path) else os.path.join(root, path)
    if not os.path.isfile(p):
        return [f'收据文件 {path} 在提交机上不存在（相对路径按 {root} 解析）']
    with open(p, encoding='utf-8', errors='replace') as f:
        r = parse_receipt(f.read())
    bad = {k: '未填或仍是占位符' for k in keys if not r.get(k) or PLACEHOLDER.search(r[k])}
    for k in keys:
        ok, msg = RECEIPT_CHECKS.get(k, (lambda v: True, ''))
        if k not in bad and not ok(r[k]):
            bad[k] = msg
    return [f'{path}：{k} {msg}' for k, msg in bad.items()]


def _elastic_pack_allowed(name, d, root, free_cards=None, n_train_small=0):
    """2026-11-30（SF-20261130-0147-8aaf）：小参数时空帧模型单卡塞 K≥8 会逼出梯度重算慢 4-6× 或闲置空卡。
    满足任一客观实测条件时自动放行 packed=1..7（不触发 pack_exempt 告警）：
    1) 本身是性能探针（perf_probe=1 / -smoke），允许探针实测 K=1..7 吞吐；
    2) 收据实测 gpu_busy ≥ 0.70 或 vram_peak ≥ 12.0 GiB（单进程算力/显存已饱和）；
    3) 当前全池可用完全空闲卡数 free_cards ≥ 本批 train-small 分片数，且收据实测 gpu_busy ≥ BUSY_MIN（0.50）。"""
    if is_probe(name, d):
        return True
    rec = (d.get('perf_receipt') or '').split()[0] if (d.get('perf_receipt') or '').strip() else ''
    if not rec or not root:
        return False
    b = receipt_busy(rec, root)
    pk = receipt_vram_peak(rec, root)
    if (b is not None and b >= ELASTIC_PACK_BUSY) or (pk is not None and pk >= ELASTIC_PACK_VRAM_GIB):
        return True
    if free_cards is not None and n_train_small >= 1 and int(free_cards) >= int(n_train_small) and b is not None and b >= BUSY_MIN:
        return True
    return False


def kind_problems(name, h, d, n_eval, root=None, free_cards=None, n_train_small=0):
    """一个作业按 kind 的规则检查 → (problems, exempts[(规则, 理由)], warnings, kind|None)。"""
    probs, ex, warn = [], [], []
    kind = (d.get('kind') or '').strip().lower()
    if not kind:
        if exempt_ok(d.get('kind_exempt')):
            return probs, [('kind_exempt', d['kind_exempt'])], warn, None
        sug = suggest_kind(name, h.get('_script', ''), h)
        if time.time() < KIND_ENFORCE_SINCE:
            return probs, ex, [f'{name}：缺 `# kind=`（建议 `# kind={sug}`）；11-20 12:00 起缺 kind 拒收'], None
        return [f'{name}：缺 `# kind=`（{" | ".join(KINDS)}；按作业名/显存看像 `# kind={sug}`：{KIND_RULES[sug]["desc"]}）。'
                f'确属过渡期写 `# kind_exempt=<理由>`（记日志并告警）'], ex, warn, None
    if kind not in KIND_RULES:
        return [f'{name}：kind={kind} 无效，只能是 {" | ".join(KINDS)}'], ex, warn, None
    rule, gpu = KIND_RULES[kind], float(h.get('gpu_gib') or 0)
    if not rule['gpu'] and gpu > 0:
        probs.append(f'{name}：kind={kind} 却申请了 GPU（--gpu-gib {gpu:g}）：改 kind 或把 GPU 去掉')
    if rule.get('pack'):
        k, rng = as_int(d.get('packed')), (d.get('pack_rng') or '').strip().lower()
        if k is not None and k >= PACK_MIN:
            if rng not in PACK_RNG:
                probs.append(f'{name}：packed={k} 要同时写 `# pack_rng=per-run`（每个 run 自己的采样顺序/增强/dropout 随机流）'
                             f'或 `# pack_rng=init-only`（只差初始化种子，报告写明与独立 run 的设计差异）')
            if k > PACK_MAX:
                warn.append(f'{name}：packed={k} > {PACK_MAX}，确认显存与单 run 速度没有被拖垮')
        elif k is not None and 1 <= k < PACK_MIN and _elastic_pack_allowed(name, d, root, free_cards, n_train_small):
            if k >= 2 and rng not in PACK_RNG:
                probs.append(f'{name}：packed={k} 要同时写 `# pack_rng=per-run` 或 `# pack_rng=init-only`')
        elif exempt_ok(d.get('pack_exempt')):
            ex.append(('pack_exempt', d['pack_exempt']))
        else:
            probs.append(f'{name}：kind=train-small 必须一个进程打包 {PACK_MIN}–{PACK_MAX} 个 run：写 `# packed=K` + `# pack_rng=per-run|init-only`'
                         f'（torch.func.vmap 或分组实现，K=2 对单 run ≥50 步前向/梯度等价单测通过后上线；'
                         f'当收据实测 gpu_busy≥{ELASTIC_PACK_BUSY:.2f} / vram_peak≥{ELASTIC_PACK_VRAM_GIB:g} GiB，或当前空闲卡数≥分片数且 gpu_busy≥{BUSY_MIN:.2f} 时，'
                         f'写 `# packed=1..{PACK_MIN - 1}` 自动免豁免放行）；'
                         f'确实不能打包写 `# pack_exempt=<理由：run 不独立 / 动态形状 / 模型已占满卡>`')
    if rule.get('ckpts'):
        n, parent = as_int(d.get('ckpts')), max(as_int(d.get('parent_ckpts')) or 0, n_eval)
        if exempt_ok(d.get('ckpt_exempt')):
            ex.append(('ckpt_exempt', d['ckpt_exempt']))
        elif n is None:
            probs.append(f'{name}：kind=eval 要写 `# ckpts=N`（本作业一个进程评几个检查点），或 `# ckpt_exempt=<理由>`')
        elif parent >= rule['ckpts'] and n < rule['ckpts']:
            probs.append(f'{name}：父批次有 {parent} 个检查点，本作业只评 {n} 个：一个进程至少评 {rule["ckpts"]} 个'
                         f'（模型/数据只加载一次），或 `# ckpt_exempt=<理由>`')
    if rule.get('workers'):
        w, cpu = (d.get('workers') or '').strip(), as_int(h.get('cpu')) or 1
        if not w:
            probs.append(f'{name}：kind=cpu 要写 `# workers=`（= --cpu {cpu}，或 $XP_CPU）')
        elif not re.fullmatch(r'\$?\{?XP_CPU\}?|auto', w, re.I):
            if as_int(w) != cpu:
                probs.append(f'{name}：# workers={w} 与申请核数 --cpu {cpu} 不一致：改成一致，或写 $XP_CPU')
            elif cpu == 1:
                warn.append(f'{name}：workers=1 单进程：能并行就加 --cpu 并按 $XP_CPU 开多进程')
    if rule.get('concurrency'):
        c = as_int(d.get('concurrency'))
        if c is not None and c >= rule['concurrency']:
            pass
        elif exempt_ok(d.get('concurrency_exempt')):
            ex.append(('concurrency_exempt', d['concurrency_exempt']))
        else:
            probs.append(f'{name}：kind=api 要 `# concurrency=N`（N≥{rule["concurrency"]}，异步/线程池并发），'
                         f'或 `# concurrency_exempt=<理由：限流/串行依赖>`')
    # 2026-11-27（付费 API 推理中断防丢结果）：逐条实时落盘，见 executor-rules §1.12a
    if 'api' in re.split(r'[,\s]+', kind) and not d.get('stream_predictions'):
        warn.append(f'{name}：kind=api 请在作业头写 `# stream_predictions=<predictions.jsonl 路径>`，'
                    f'并保证每条回复即时追加 + flush + fsync、启动时跳过已答题号（executor-rules §1.12a）；'
                    f'跑完才一次性写盘会在预算闸门或中断时丢掉已付费结果')
    return probs, ex, warn, kind


def merged_headers(specs, header_fn):
    """脚本头（header_fn 解析）叠上提交参数里的字段，与 hub 收到的一致。"""
    out = []
    for sp in specs:
        h = dict(header_fn(sp.get('script') or ''))
        h.update({k: v for k, v in (sp.get('header') or {}).items() if v is not None})
        out.append(h)
    return out


RECEIPT_HOWTO = ('收据按模板 tools/skills/task-cards/perf-receipt-template.md 写（每行 key: value）：实测 gpu_busy（≥0.5）、'
                 'cpu_util（用核/$XP_CPU；<0.7 且 gpu_busy <0.5 拒收）、vram_peak、step_s，以及算力优化清单 ' + ' / '.join(OPT_KEYS) + ' 逐项写 on 或 “n/a — 理由”；作业头加 `# perf_receipt=<收据路径>`'
                 '（同族作业共用一份即可）。先做性能探针：`# perf_probe=1`（单作业 ≤0.5 GPU·h，同卡同族根当天 ≤2 个），量完写收据再放量。')


def _probe_count(tasks, card, root, now):
    n = 0
    for name, t in (tasks or {}).items():
        if (t.get('card') or '') == card and fam_root(name) == root and now - float(t.get('submit_ts') or 0) <= PROBE_WINDOW_S \
                and (str(t.get('perf_probe') or '') in ('1', 'True', 'true') or _SMOKE.search(name)):
            # 11-23（sm：sm700-3w 探针族被误拦）：取消且一次都没起来的探针不计额——它没量到任何东西，
            # 占掉上限会让修好的版本要等满 24 h。失败但真的跑过的仍要计（能量坏说明卡/配置有问题）。
            if t.get('state') == 'cancelled' and not t.get('tries'):
                continue
            n += 1
    return n


def all_gpu_problems(specs, hs, ds, root, tasks=None, now=None, ws=None, batch_gpu_h=None):
    """11-21 所有 GPU 作业的性能收据 + 空转族再提交检查 → (problems, grace_warnings, exempts)。
    grace_warnings：ALL_GPU_SINCE 之前本应拒收的缺收据/收据不合格（只警告）。空转族与探针上限不设缓冲期。"""
    now = now or time.time()
    tot_gpu_h = float(batch_gpu_h) if batch_gpu_h is not None else sum(job_gpu_h(h) for h in hs)
    probs, grace, ex = [], [], []
    idle = idle_families(ws)
    cache, probes, missing = {}, {}, []
    for sp, h, d in zip(specs, hs, ds):
        name = sp.get('name', '?')
        if float(h.get('gpu_gib') or 0) <= 0:
            continue
        froot, card = fam_root(name), (h.get('card') or '')
        rec = (d.get('perf_receipt') or '').split()
        rec = rec[0] if rec else ''
        mark = idle.get(froot)
        if is_probe(name, d):
            gh = job_gpu_h(h)
            if gh > PROBE_MAX_GPU_H + 1e-9:
                probs.append(f'{name}：性能探针预计 {gh:.2f} GPU·h > {PROBE_MAX_GPU_H}：探针只用来量性能，缩短（少步数 / 少样本），'
                             f'正式作业带 `# perf_receipt=`')
            k = (card, froot)
            if k not in probes:
                probes[k] = _probe_count(tasks, card, froot, now)
            probes[k] += 1
            if probes[k] > PROBE_MAX_PER_FAMILY:
                # 11-23（sm：sm700-3w 两个名额都花在没采到数据的失败上）：允许 `# probe_exempt=<理由>` 放行一次，
                # 与其它逃生口一样记调度日志并告警。
                px = str(d.get('probe_exempt') or '').strip()
                if exempt_ok(px):
                    ex.append(('probe_exempt', px))
                else:
                    probs.append(f'{name}：同卡同族根 {froot} 当天已有 {probes[k] - 1} 个性能探针（上限 {PROBE_MAX_PER_FAMILY}）：'
                                 f'探针量完就写收据，正式作业带 `# perf_receipt=`；确属探针本身失败没采到数据，写 `# probe_exempt=<理由 ≥4 字>`')
            continue
        if mark:                                   # 运行中被判空转的族：必须带改后实测、晚于标记的收据
            first = float(mark.get('first_ts') or 0)
            ev = (mark.get('evidence') or [{}])[-1]
            why = (f'族根 {froot} 在 {time.strftime("%m-%d %H:%M", time.localtime(first))} 被判 GPU 空转'
                   f'（{ev.get("task", "?")}：GPU 忙碌 {ev.get("gpu_busy")}、{ev.get("cores")} 核/分到 {ev.get("granted")}）')
            p = _resolve(rec, root) if rec else ''
            if not rec:
                probs.append(f'{name}：{why}，同族再提交要先修：作业头带 `# perf_receipt=<改后实测收据>`，收据写 `gpu_busy: ≥{BUSY_MIN}`。'
                             f'先用 `# perf_probe=1` 的短探针量改后的速度。')
                continue
            if not os.path.isfile(p) or os.path.getmtime(p) < first:
                probs.append(f'{name}：{why}；收据 {rec} {"不存在" if not os.path.isfile(p) else "早于空转标记，不是改后的实测"}，'
                             f'请修好后重新实测并更新收据（gpu_busy ≥{BUSY_MIN}）')
                continue
            b = receipt_busy(rec, root)
            if b is None or b < BUSY_MIN:
                probs.append(f'{name}：{why}；收据 {rec} 的 gpu_busy={b} < {BUSY_MIN}，还没修好：并行读帧/解码、预处理挪到 GPU 或缓存、'
                             f'DataLoader num_workers≈$XP_CPU、推理请求并发，量到 ≥{BUSY_MIN} 再提')
                continue
        bad = []
        if not rec:
            missing.append(name)
        else:
            if rec not in cache:
                cache[rec] = receipt_problems(rec, root, ALL_KEYS + OPT_KEYS)
            bad = list(cache[rec])
            b = receipt_busy(rec, root)
            cu = None
            cpu_bad = []
            if not bad:
                cu_raw = receipt_field(rec, root, 'cpu_util')
                cu = _ratio_val(cu_raw) if cu_raw and not PLACEHOLDER.search(cu_raw) else None
                serial = receipt_field(rec, root, 'serial_reason')
                if cu is None:
                    cpu_bad = [f'{name}：收据 {rec} 缺 cpu_util（探针实测 平均用核/$XP_CPU，如 `cpu_util: 13.1/16`，'
                               f'取 xkernel 回执 cpu_cores_avg / cpu_granted）：第一次提交就要满核（executor-rules §1.9）']
                elif cu < CPU_UTIL_MIN and (b is None or b < BUSY_MIN) and not (serial and SERIAL_OK.match(serial)):
                    cpu_bad = [f'{name}：收据 {rec} 实测 cpu_util={cu:.2f} < {CPU_UTIL_MIN} 且 gpu_busy={b} < {BUSY_MIN}：核没用满、GPU 也闲，'
                               f'整批拒收。先按卡模板「满核默认项」改（按记录 ProcessPool(max_workers=$XP_CPU) + 预取、'
                               f'DataLoader num_workers=$XP_CPU、OMP/MKL=$XP_CPU 子进程设 1、整段向量化、GPU 按批推理）再用探针量；'
                               f'确实不可再并行的，收据写 `serial_reason: <理由>` 并带 `# perf_exempt=`']
                if cpu_bad and now < CPU_UTIL_SINCE:
                    cw = time.strftime('%m-%d %H:%M', time.localtime(CPU_UTIL_SINCE))
                    grace.extend(f'[cpu_util {cw} 起拒收] ' + x for x in cpu_bad if f'[cpu_util {cw} 起拒收] ' + x not in grace)
                    cpu_bad = []
            if not bad and b is not None and b < BUSY_MIN:
                cpu_bound_big = (now >= CPU_UTIL_SINCE and b < CPU_BOUND_BUSY_MAX
                                 and cu is not None and cu >= CPU_UTIL_MIN and tot_gpu_h >= CPU_BOUND_EXEMPT_GPU_H)
                if cpu_bound_big:
                    dec = receipt_field(rec, root, 'decouple_reason')
                    dec_ok = bool(dec and not PLACEHOLDER.search(dec) and DECOUPLE_OK.match(dec.strip()))
                    if exempt_ok(d.get('perf_exempt')) and dec_ok:
                        if ('perf_exempt', d['perf_exempt']) not in ex:
                            ex.append(('perf_exempt', d['perf_exempt']))
                    else:
                        bad = [f'{name}：收据 {rec} 实测 gpu_busy={b} < {CPU_BOUND_BUSY_MAX} 且 cpu_util={cu:.2f} ≥ {CPU_UTIL_MIN}（高 CPU 绑死 GPU，'
                               f'噪声邻居风险），且本批预计 {tot_gpu_h:.1f} GPU·h ≥ {CPU_BOUND_EXEMPT_GPU_H:g}：先用 tools/perf_kit/gpu_handoff.py'
                               f'（两阶段 build_two_stage_eval_plan + run_gpu_npz_stage1/run_cpu_npz_stage2 仅 GPU 前向落盘 npz 即刻释卡、串联 --gpu-gib 0 纯 CPU 满核后处理，'
                               f'或三段式 build_three_stage_plan + codec_worker_env 剥离重编解码），或将 LLM 推理与 CPU 沙箱解耦/提高并发；'
                               f'确属物理不可拆分，请在收据补写 `decouple_reason: <≥8字具体理由>` 并保留 `# perf_exempt=`']
                elif exempt_ok(d.get('perf_exempt')):
                    if ('perf_exempt', d['perf_exempt']) not in ex:
                        ex.append(('perf_exempt', d['perf_exempt']))
                else:
                    bad = [f'{name}：收据 {rec} 实测 gpu_busy={b} < {BUSY_MIN}：先按清单优化；确属 I/O 受限等达不到的，'
                           f'作业头写 `# perf_exempt=<理由>`（记日志、告警）']
            vram_bad = []
            if not bad:
                req_gib = float(h.get('gpu_gib') or 0)
                pk, wt_gib, matched_prof, mismatch_note = receipt_vram_profile_for(
                    rec, root, name=name, script=sp.get('script', ''), h=h,
                )
                if wt_gib is not None and req_gib > 0 and req_gib <= wt_gib + 1e-6:
                    min_req = max(recommend_vram_gib(pk) if pk is not None else 0.0, float(math.ceil(wt_gib * 1.15)))
                    if exempt_ok(d.get('vram_exempt')):
                        if ('vram_exempt', d['vram_exempt']) not in ex:
                            ex.append(('vram_exempt', d['vram_exempt']))
                    else:
                        vram_bad = [
                            f'{name}：权重本身超限——申请 --gpu-gib {req_gib:g} ≤ 收据 {rec} 记录的模型权重实测 {wt_gib:g} GiB，'
                            f'加载权重即耗尽显存无 KV 余量；请提高 --gpu-gib 至 ≥{min_req:g} GiB（不要压到更低档位）'
                        ]
                elif pk is not None and req_gib > 0:
                    sug = recommend_vram_gib(pk)
                    if wt_gib is not None and sug <= wt_gib + 1e-6:
                        sug = float(math.ceil(wt_gib * 1.15))
                    big_over = (req_gib > max(pk * VRAM_OVER_X, pk + VRAM_OVER_DIFF)) and (req_gib - sug >= VRAM_OVER_DIFF)
                    cross_tier = (_vram_tier(sug) < _vram_tier(req_gib)) and (req_gib > pk * VRAM_CROSS_X)
                    if big_over or cross_tier:
                        if exempt_ok(d.get('vram_exempt')):
                            if ('vram_exempt', d['vram_exempt']) not in ex:
                                ex.append(('vram_exempt', d['vram_exempt']))
                        elif mismatch_note:
                            warn_m = (
                                f'{name} [VRAM_RECEIPT_MISMATCH]：收据 {rec}（vram_peak={pk:g} GiB）与本作业配置不符'
                                f'（{mismatch_note}），已跳过按旧标量压档到 {sug:g} GiB；'
                                f'请按 (模型×最大长度×精度) 在收据中分列 `vram_peak[<配置>]: ...` 或重测本配置收据'
                            )
                            if warn_m not in grace:
                                grace.append(warn_m)
                        else:
                            why_tag = '跨卡档虚报' if cross_tier else '显著虚报'
                            prof_s = f'（匹配配置 {matched_prof}）' if matched_prof else ''
                            vram_bad = [
                                f'{name}：显存{why_tag}——申请 --gpu-gib {req_gib:g}（{_tier_label(req_gib)} 档），'
                                f'但收据 {rec}{prof_s} 实测 vram_peak={pk:g} GiB，建议改用 {sug:g} GiB（留在 {_tier_label(sug)} 档）。'
                                f'调度器已内置 GPU OOM 自动升档重试（hub.gpu_oom_escalate，不耗重试次数），无需提前多报保险量；'
                                f'若多模型/精度共用收据请在收据分列 `vram_peak[<模型>/<精度>/<max_len>]: ...`，'
                                f'确因全量 batch/seq 高于探针请写 `# vram_exempt=<理由>`（≥4 字）'
                            ]
                    elif req_gib + 1e-6 < pk and not exempt_ok(d.get('vram_exempt')):
                        warn_u = (f'{name}：申请 --gpu-gib {req_gib:g} 低于收据 {rec} 自身记录的 vram_peak={pk:g} GiB'
                                  f'（建议 ≥{sug:g} GiB），拼卡时硬上限可能触发 OOM_QUOTA 重跑')
                        if warn_u not in grace:
                            grace.append(warn_u)
            bad = bad + cpu_bad + vram_bad
        if bad:
            (grace if now < ALL_GPU_SINCE else probs).extend(x for x in bad if x not in grace and x not in probs)
    if missing:
        msg = (f'{len(missing)} 个 GPU 作业（{"、".join(missing[:4])}{"…" if len(missing) > 4 else ""}）缺 `# perf_receipt=<收据路径>`。'
               + RECEIPT_HOWTO)
        (grace if now < ALL_GPU_SINCE else probs).append(msg)
    return probs, grace, ex


def _nas_cp_regex():
    extra = []
    try:
        import importlib
        try:
            cl = importlib.import_module('x_sched.kernel.cluster')
        except ImportError:
            kdir = os.path.join(WS, 'tools', 'xkernel')
            if os.path.isdir(kdir) and kdir not in sys.path:
                sys.path.insert(0, kdir)
            cl = importlib.import_module('cluster')
        for r in (cl.load_cluster_profile().get('extra_abs_roots') or ()):
            s = str(r).strip('/')
            if s and '\\' not in s:
                extra.append(f'/{re.escape(s)}/')
    except Exception:  # noqa: BLE001
        pass
    parts = ['/storage/', '/mnt/nas/', *extra, 'site-packages', 'toolbox', r'\.envpack', r'\.venv\b']
    return re.compile(r'\bcp\s+-[a-zA-Z]*[arR][a-zA-Z]*\s+[^\n]*(?:' + '|'.join(parts) + r')')


# 2026-11-27 用户拍板（调度治理 9）：<50ms 静态源码反模式拦截——把已经踩过的慢盘冷启动 / 视频解码线程自旋 / 整帧 rgb48 白算 挡在提交处。
_PY_REF_RE = re.compile(r'(?:^|[\s"\'])([A-Za-z0-9_./-]+\.py)\b')
_ANTIPATTERNS = (
    (
        'no_bytecode',
        re.compile(r'\bPYTHONDONTWRITEBYTECODE\s*=\s*["\']?1\b'),
        '禁止设 PYTHONDONTWRITEBYTECODE=1（共享慢盘冷启动会卡 STAT=Dl 数分钟；agent 已自动重定向 .pyc 到本机 /tmp）',
    ),
    (
        'video_auto_threads',
        re.compile(r'thread_type\s*=\s*["\'](?:AUTO|FRAME)["\']'),
        '视频解码设了 thread_type="AUTO" 或 "FRAME"（AUTO 引发多进程核间自旋，FRAME 在 Python 3.12 提前 break/close 时会与 FFmpeg av_log 回调抢 GIL 死锁）；改用单线程解码、perf_kit.video_roi.iter_nvdec_roi_frames 或 run_dynamic_pool',
    ),
    (
        'fullframe_rgb48_rot90',
        re.compile(r'rgb48le.{0,1200}rot90|rot90.{0,1200}rgb48le', re.S),
        '检测到整帧 rgb48le 色彩转换与 np.rot90 混用（90%+ 背景像素白算）；改用 perf_kit.video_roi.yuv420_roi_to_rgb8 先裁 ROI 再转色旋转',
    ),
    (
        'nas_cp_tree',
        _nas_cp_regex(),
        '禁止在运行期对共享盘/虚拟环境数万小文件目录执行递归 cp -a/-r（跨机 NFS 元数据风暴会卡死 5–10 分钟）；请预先用 pack_dir_tar_zst 打成单文件 .tar.zst 并改用 perf_kit.shared_vllm.stage_bundle_to_local_tmp 单流解压到本机 /tmp',
    ),
)


_VLLM_INVOKE_RE = re.compile(r'\bvllm\s+serve\b|\bvllm\.entrypoints\b|\bvllm\.LLM\s*\(')
_VLLM_EXPLICIT_KV_RE = re.compile(r'--kv-cache-memory-bytes\b|\bkv_cache_memory_bytes\b|\bnum_gpu_blocks_override\b|\bbuild_vllm_cmd\b')
_PYAV_DECODE_RE = re.compile(r'\b(?:import\s+av\b|from\s+av\s+import\b|av\.open\s*\()')
_NVDEC_ROI_RE = re.compile(r'\b(?:video_roi|iter_nvdec_roi_frames|nvdec)\b', re.I)
_STAGE_ENV_RE = re.compile(r'\b(?:XK_STAGE_[A-Za-z0-9_]*|XK_STAGE_PATHS|XP_DATA)\b')


def _collect_script_sources(script, root):
    sources = [('job_script', script or '')]
    if root and script:
        seen = set()
        for m in _PY_REF_RE.finditer(script):
            rel = m.group(1)
            if rel in seen or rel.startswith('-'):
                continue
            seen.add(rel)
            cand = rel if os.path.isabs(rel) else os.path.join(root, rel)
            if os.path.isfile(cand):
                try:
                    if os.path.getsize(cand) <= 262144:
                        with open(cand, encoding='utf-8', errors='replace') as fh:
                            sources.append((rel, fh.read()))
                except OSError:
                    pass
    return sources


_CPU_PHASE_RE = re.compile(
    r'\b(?:av\.open|cv2\.VideoCapture|ProcessPoolExecutor|'
    r'(?:\w+\.)?(?:cluster_)?(?:bootstrap|permutation_test)\w*)\s*\('
    r'|\bfor\s+[^\n]+\s+in\s+(?:tqdm\()?range\([^\n]*(?:boot|resampl|permut)'
    r'|\b(?:libx264|libx265)\b', re.I)


def _cpu_phase_submission(name, code_map, d, h):
    if float(h.get('gpu_gib') or 0) <= 0:
        return [], [], []
    src = next((src for src, code in code_map.items() if _CPU_PHASE_RE.search(code)), None)
    if src is None:
        return [], [], []
    waiver = (d.get('cpu_phase_ok') or d.get('perf_lint_exempt') or '').strip()
    if exempt_ok(waiver):
        return [], [], [('cpu_phase_ok', waiver)]
    busy = (_family_measurements(name, exact=True).get('gpu_busy') or {}).get('p50')
    if isinstance(busy, (int, float)) and busy >= BUSY_MIN:
        return [], [], []
    evidence = f'同族实测 GPU 忙率 P50 {busy:.0%}。' if isinstance(busy, (int, float)) else '没有同族 GPU 忙率实测。'
    message = (f'{name}（{src}）[LINT_GPU_CPU_PHASE]：发现可能长时间占卡的 CPU 解码、编码或统计阶段。'
               f'{evidence}把 CPU 阶段拆成 `--gpu-gib 0` 作业并用 `--after` 串联，'
               '可用 tools/perf_kit/gpu_handoff.py。必须保留时加 `# cpu_phase_ok=<理由>`。')
    return ([message], [], []) if isinstance(busy, (int, float)) and busy < BUSY_MIN else ([], [message], [])


def _loop_antipatterns(node, in_loop=False):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
        in_loop = False
    if in_loop and isinstance(node, ast.Call):
        fn = ast.unparse(node.func)
        if fn.rsplit('.', 1)[-1] in ('argsort', 'roc_auc_score', 'spearmanr'):
            yield node.lineno, fn, 'tools/perf_kit/paired_stats.py'
        elif fn.startswith(('requests.', 'httpx.')) or fn.endswith(('.completions.create', '.responses.create')):
            yield node.lineno, fn, 'api_eval_runner（有界并发）'
        elif re.search(r'(?:^|\.)(?:model|net|predict|forward)\w*$', fn) and any(
            (isinstance(arg, ast.Subscript) and isinstance(arg.slice, ast.Constant) and arg.slice.value is None)
            or (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute) and arg.func.attr == 'unsqueeze'
                and arg.args and isinstance(arg.args[0], ast.Constant) and arg.args[0].value == 0)
            for arg in node.args
        ):
            yield node.lineno, fn, 'tools/perf_kit/torch_fast.py（按批推理）'
    if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
        for statement in node.body:
            yield from _loop_antipatterns(statement, True)
        for statement in node.orelse:
            yield from _loop_antipatterns(statement, in_loop)
        return
    if isinstance(node, ast.Await):
        return  # Concurrent async workers are checked separately by the API concurrency gate.
    for child in ast.iter_child_nodes(node):
        yield from _loop_antipatterns(child, in_loop)


def _serial_batch_submission(name, sources, d, h):
    if not (float(h.get('gpu_gib') or 0) > 0 or (d.get('kind') or h.get('kind')) in ('eval', 'cpu', 'api')):
        return [], [], []
    warnings = []
    for src, code in sources:
        if not re.search(r'argsort|roc_auc_score|spearmanr|requests\.|httpx\.|\.create|\[None\]|\.unsqueeze\(', code):
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError:  # Shell entry points are scanned through their referenced Python files.
            continue
        for line, fn, fix in _loop_antipatterns(tree):
            warnings.append(f'{name}（{src}:{line}）[LINT_SERIAL_BATCH]：循环内串行调用 {fn}；'
                            f'可用 {fix}。确需保留请加 `# serial_ok=<理由>`。')
            if len(warnings) == 4:
                break
        if len(warnings) == 4:
            break
    waiver = (d.get('serial_ok') or d.get('perf_lint_exempt') or '').strip()
    if warnings and exempt_ok(waiver):
        return [], [], [('serial_ok', waiver)]
    if warnings and float(h.get('gpu_gib') or 0) > 0:
        tail = (_family_measurements(name, exact=True).get('gpu_zero_tail_s') or {}).get('p50')
        if isinstance(tail, (int, float)) and tail > 300:
            return [f'{message} 同族 GPU 尾段连续 0% 的实测中位数为 {tail:g} 秒。' for message in warnings], [], []
    return [], warnings, []


def submission_lint_warnings(name, script, d, root, h=None, batch_by_name=None, tasks=None):
    """12-02（SF-0254-cd70, SF-1019-8d70）：非阻断前置 Lint 提示（不拒收，写进 warnings 打印到 stderr）。"""
    ex = (d.get('perf_lint_exempt') or '').strip()
    if exempt_ok(ex):
        return []
    h = h or {}
    sources = _collect_script_sources(script, root)
    code_map = {src: re.sub(r'(?m)^\s*#.*$', '', txt or '') for src, txt in sources if txt}
    joined = '\n'.join(code_map.values())
    warns = []

    # 1) SF-0254-cd70 ①：声明了 # needs= 但脚本与引用的 .py 均未读 XK_STAGE_* / XK_STAGE_PATHS / XP_DATA
    raw_needs = h.get('needs') or ()
    needs = [x.strip() for x in (raw_needs.split(',') if isinstance(raw_needs, str) else raw_needs) if str(x).strip()]
    if needs and not _STAGE_ENV_RE.search(joined):
        warns.append(
            f"{name} [LINT_NEEDS_STAGE_ENV]：声明了 # needs={','.join(needs)}，但脚本及引用的 .py 未读取 "
            f"XK_STAGE_<TAG> / XK_STAGE_PATHS / XP_DATA，跨池派发时硬编码路径将缺失（建议优先读 ${{XK_STAGE_<TAG>:-默认路径}}）"
        )
        if root:
            raw_code = h.get('code') or ()
            code_items = [x.strip() for x in (raw_code.split(',') if isinstance(raw_code, str) else raw_code) if str(x).strip()]
            json_refs = [c for c in code_items if c.endswith(('.json', '.yaml', '.yml'))]
            json_refs += [m.group(1) for m in re.finditer(r'(?:^|[\s"\'=])([A-Za-z0-9_./-]+\.(?:json|ya?ml))\b', script or '')]
            seen_j = set()
            for jf in json_refs:
                if jf in seen_j:
                    continue
                seen_j.add(jf)
                cand = jf if os.path.isabs(jf) else os.path.join(root, jf)
                if not os.path.isfile(cand):
                    continue
                try:
                    if os.path.getsize(cand) > 65536:
                        continue
                    jtxt = open(cand, encoding='utf-8', errors='replace').read()
                except OSError:
                    continue
                m_abs = _HOST_ABS_JSON_RE.search(jtxt)
                if m_abs:
                    warns.append(
                        f"{name} [LINT_NEEDS_HARDCODED_PATH]：随包配置 {jf} 含宿主机绝对路径 {m_abs.group(0)}，"
                        f"跨池派发到其他拥有 # needs={','.join(needs)} 的节点时将找不到该路径；请改读 XK_STAGE_<TAG> 或按池路径解析"
                    )
                    break

    # 2) SF-0254-cd70 ②：--after 上游有 outputs 且钉单池，下游未写 # needs= 且未限池
    raw_after = h.get('after') or ()
    after_ids = [x.strip() for x in (raw_after.split(',') if isinstance(raw_after, str) else raw_after) if str(x).strip()]
    has_own_pin = bool(h.get('pools')) or (
        bool(h.get('machines')) and str(h.get('anywhere') or '').strip().lower() not in ('1', 'true', 'yes')
    )
    if after_ids and not needs and not has_own_pin:
        for pid in after_ids:
            par = (batch_by_name or {}).get(pid) or (tasks or {}).get(pid) or {}
            p_outs = par.get('outputs') or ()
            if isinstance(p_outs, str):
                p_outs = [x.strip() for x in p_outs.split(',') if x.strip()]
            p_pins = par.get('pools') or par.get('pins') or par.get('machines') or ()
            if isinstance(p_pins, str):
                p_pins = [x.strip() for x in p_pins.split(',') if x.strip()]
            if p_outs and p_pins:
                warns.append(
                    f"{name} [LINT_AFTER_POOL_OR_NEEDS]：上游 {pid} 限池 {list(p_pins)} 且声明了 outputs={list(p_outs)[:2]}，"
                    f"下游未写 # needs= 且未继承池约束，若未开启 portable 可能被派到无上游产物的异池节点"
                )
                break

    # 3) SF-1019-8d70：kind=eval 的 GPU 作业使用 PyAV CPU 软解视频而未接入 NVDEC video_roi
    kind = str(d.get('kind') or h.get('kind') or '').strip().lower()
    gpu_gib = float(h.get('gpu_gib') or 0.0)
    if kind == 'eval' and gpu_gib > 0 and not _NVDEC_ROI_RE.search(joined):
        pyav_src = next((src for src, c in code_map.items() if _PYAV_DECODE_RE.search(c)), None)
        if pyav_src is not None:
            warns.append(
                f"{name}（{pyav_src}）[LINT_EVAL_PYAV_DECODE]：GPU 评测作业（kind=eval）使用 PyAV CPU 软解视频，易使 GPU 利用率跌至 ~20%；"
                f"建议接入 tools/perf_kit/video_roi.py（NVDEC 硬解 + ROI 裁剪）或先由纯 CPU 作业预解码为 .npz"
            )
    return warns


def static_antipattern_problems(name, script, d, root, h=None):
    """<50ms 静态源码反模式拦截（可经 `# perf_lint_exempt=<理由≥4字>` 豁免并留痕）。"""
    ex = (d.get('perf_lint_exempt') or '').strip()
    sources = _collect_script_sources(script, root)
    probs, exempts = [], []
    all_code = []
    vllm_src = None
    for src_name, text in sources:
        if not text:
            continue
        code_only = re.sub(r'(?m)^\s*#.*$', '', text)
        all_code.append(code_only)
        if vllm_src is None and _VLLM_INVOKE_RE.search(code_only):
            vllm_src = src_name
        for rule_id, rx, advice in _ANTIPATTERNS:
            if rx.search(code_only):
                if exempt_ok(ex):
                    exempts.append((f'perf_lint_exempt({rule_id})', ex))
                else:
                    probs.append(f'{name}（{src_name}）命中静态性能反模式 [{rule_id}]：{advice}；确需保留请加 `# perf_lint_exempt=<理由>`')
    # 2026-11-30（SF-20261129-2102-d032, SF-20261130-0411-237b）：共享卡（非 exclusive_gpu=1）启动 vLLM 必须显式指定 --kv-cache-memory-bytes
    excl = str((h or {}).get('exclusive_gpu') or '0').strip().lower() in ('1', 'true', 'yes')
    gpu_gib = float((h or {}).get('gpu_gib') or 0.0)
    if vllm_src is not None and gpu_gib > 0 and not excl:
        joined_code = '\n'.join(all_code)
        if not _VLLM_EXPLICIT_KV_RE.search(joined_code):
            rule_id = 'vllm_shared_no_kv_bytes'
            advice = (
                '共享卡（非 exclusive_gpu=1）启动 vLLM 未显式指定 --kv-cache-memory-bytes：'
                '多实例合租 H200/A800 时仅靠 --gpu-memory-utilization 会把同卡邻租户显存算入扣减导致 Available KV cache memory < 0 秒退；'
                '请改用 tools.perf_kit.shared_vllm.build_vllm_cmd / recommend_kv_cache_gib 显式传 --kv-cache-memory-bytes，'
                '或确需整卡独占时写 # exclusive_gpu=1'
            )
            if exempt_ok(ex):
                exempts.append((f'perf_lint_exempt({rule_id})', ex))
            else:
                probs.append(f'{name}（{vllm_src}）命中静态性能反模式 [{rule_id}]：{advice}；确需保留请加 `# perf_lint_exempt=<理由>`')
    return probs, exempts


def check(specs, header_fn, root, extra=None, prior_gpu_h=0.0, tasks=None, now=None, ws=None, free_cards=None):
    """整份提交的闸门结果 dict(problems, exempts[(规则, 理由)], warnings, grace, kinds{name: kind}, gpu_h)。只读文件，无其他副作用。"""
    hs = merged_headers(specs, header_fn)
    ds = [job_directives(sp.get('script'), extra) for sp in specs]
    n_eval = sum((d.get('kind') or '').strip().lower() == 'eval' for d in ds)
    n_train_small = sum((d.get('kind') or '').strip().lower() == 'train-small' for d in ds)
    out = dict(problems=[], exempts=[], warnings=[], grace=[], kinds={}, gpu_h=sum(job_gpu_h(h) for h in hs))
    p, g, e = all_gpu_problems(specs, hs, ds, root, tasks, now, ws, batch_gpu_h=out['gpu_h'] + prior_gpu_h)
    out['problems'] += p
    out['grace'] += g
    out['exempts'] += e
    # 2026-12-02（SF-20261202-0008-90d6）：防止正式分片沿用探针脚本的 # pools=... + # pin_reason=debug_single_host
    # 在上线时被 hub.soften_pin 静默清空 pools 扩池误派（如正式多折分片被误派异池节点）。
    dbg_pin_specs = []
    for sp, h, d in zip(specs, hs, ds):
        has_pin = bool(h.get('pools')) or (
            bool(h.get('machines')) and str(h.get('anywhere') or '').strip().lower() not in ('1', 'true', 'yes')
        )
        r_str = str(h.get('pin_reason') or '').strip()
        toks = {x.strip() for x in re.split(r'[,+:]', r_str.split(':', 1)[0]) if x.strip()}
        if has_pin and 'debug_single_host' in toks and not (toks & {'sealed_data', 'checkpoint_resume', 'vllm_whole_card', 'huge_data'}):
            dbg_pin_specs.append((sp, h, d))
        elif has_pin and 'vram_physical_min' in toks and float(h.get('gpu_gib') or 0.0) <= 22.0:
            out['warnings'].append(
                f"{sp.get('name', '?')} 写了硬钉 pools/machines + vram_physical_min，但 gpu_gib={float(h.get('gpu_gib') or 0):g}<=22G："
                f"上线后会被 hub.soften_pin 降为软偏好 prefer 并跨池派发"
            )
    for sp, h, d in dbg_pin_specs:
        nm = sp.get('name', '?')
        est_s = float(h.get('est_s') or 0) or (float(h.get('est_h') or 0) * 3600.0) or 3600.0
        probe_like = is_probe(nm, d) or bool(re.search(r'(?:^|[-_])(smoke|probe|preflight|dbg|debug|repro|canary)(?:[-_]|$)', nm, re.I))
        why_bits = []
        if not probe_like:
            why_bits.append('非探针作业（未标 # perf_probe=1 且名字不含 smoke/probe/debug）')
        if est_s > 3600.0:
            why_bits.append(f'预计时长 {est_s / 3600.0:.2g}h > 1h 上限')
        if len(dbg_pin_specs) > 2:
            why_bits.append(f'同批提交 {len(dbg_pin_specs)} 个 > 2 个上限')
        if why_bits:
            out['problems'].append(
                f"{nm} 声明了硬钉（pools/machines）+ pin_reason=debug_single_host，但{'、'.join(why_bits)}："
                f"hub.soften_pin 会自动清空 pools 导致静默扩池误派！"
                f"请按实情改写：① 跨分片同硬件延迟/吞吐公平对照改用 hw_timing_fairness（自动绑 fairness_group 同池同硬件，不受 2/2 探针配额限制）；"
                f"② 若封存数据/>22G 显存/独占 vLLM/≥300G 数据/续训，改为真实枚举 sealed_data / vram_physical_min / vllm_whole_card / huge_data / checkpoint_resume；"
                f"③ 若可跨池运行，去掉 # pools= / # machines= 并务必写全 # needs=<数据标签> / # env= / # outputs=（严禁靠 debug_single_host 代替 # needs= 防溢出到缺数据节点）"
            )
    batch_by_name = {sp.get('name', '?'): h for sp, h in zip(specs, hs)}
    for sp, h, d in zip(specs, hs, ds):
        p, e, w, kind = kind_problems(sp.get('name', '?'), dict(h, _script=sp.get('script') or ''), d, n_eval,
                                      root=root, free_cards=free_cards, n_train_small=n_train_small)
        out['problems'] += p
        out['exempts'] += [x for x in e if x not in out['exempts']]
        out['warnings'] += w
        out['kinds'][sp.get('name', '?')] = kind
        lp, le = static_antipattern_problems(sp.get('name', '?'), sp.get('script') or '', d, root, h=h)
        out['problems'] += lp
        out['exempts'] += [x for x in le if x not in out['exempts']]
        out['warnings'] += submission_lint_warnings(
            sp.get('name', '?'), sp.get('script') or '', d, root,
            h=dict(h, kind=kind or d.get('kind') or h.get('kind')),
            batch_by_name=batch_by_name, tasks=tasks,
        )
        sources = _collect_script_sources(sp.get('script') or '', root)
        code_map = {src: re.sub(r'(?m)^\s*#.*$', '', code) for src, code in sources}
        p, w, e = _cpu_phase_submission(sp.get('name', '?'), code_map, d, h)
        out['problems'] += p
        out['warnings'] += w
        out['exempts'] += e
        p, w, e = _serial_batch_submission(sp.get('name', '?'), sources, d, h)
        out['problems'] += p
        out['warnings'] += w
        out['exempts'] += e
        # 2026-12-03（SF-20261203-1420-af31 / measured-estimates）：带 perf_receipt 且声明了 est_h 时，核对 step_s×总步数（按 packed 折算）
        rec_p = (d.get('perf_receipt') or '').split()[0] if (d.get('perf_receipt') or '').strip() else ''
        decl_h = _as_pos_float(h.get('est_h')) or ((_as_pos_float(h.get('est_s')) or 0.0) / 3600.0)
        if rec_p and decl_h > 0 and not is_probe(sp.get('name', '?'), d):
            eta_mm = receipt_eta_mismatch(
                sp.get('name', '?'),
                decl_h,
                rec_p,
                root,
                packed=extract_job_packed(sp.get('script'), h=h, d=d),
                steps=extract_job_steps(sp.get('script'), h=h),
                epochs=h.get('epochs'),
                clips=h.get('manifest_clips') or h.get('clips'),
            )
            if eta_mm:
                out['warnings'].append(eta_mm['hint'])
    gpu_h = out['gpu_h']
    if gpu_h > 0 and gpu_h + prior_gpu_h >= GATE_GPU_H:
        keys = []
        for h, d in zip(hs, ds):
            kind = (d.get('kind') or '').strip().lower()
            if job_gpu_h(h) > 0:
                keys += [k for k in KIND_RULES.get(kind, {}).get('receipt', KEYS) if k not in keys]
        rec, ex = directives(specs, extra)
        probs = [p for path in sorted(rec) for p in receipt_problems(path, root, tuple(keys or KEYS))]
        if rec and not probs:
            pass
        elif any(exempt_ok(x) for x in ex):
            out['exempts'].append(('perf_exempt', next(x for x in ex if exempt_ok(x))))
        else:
            tot = f'{gpu_h:.1f}' + (f' + 本卡已在池 {prior_gpu_h:.1f}' if prior_gpu_h else '')
            head = f'本次提交 GPU 作业预计 {tot} GPU·h ≥ {GATE_GPU_H:.0f}，'
            head += ('收据不合格：\n  ' + '\n  '.join(probs)) if rec else f'作业头缺 `# perf_receipt=<收据路径>`（字段：{", ".join(keys or KEYS)}）。'
            out['problems'].append(head + '\n  ' + HOWTO)
    return out


def evaluate(specs, header_fn, root, extra=None, prior_gpu_h=0.0, tasks=None, free_cards=None):
    """→ (verdict, gpu_h, detail)。verdict: reject（detail=中文说明）| exempt（detail=豁免摘要）| ok。"""
    r = check(specs, header_fn, root, extra, prior_gpu_h, tasks, free_cards=free_cards)
    if r['problems']:
        return 'reject', r['gpu_h'], '性能闸门拒收：\n  ' + '\n  '.join(r['problems'])
    if r['exempts']:
        return 'exempt', r['gpu_h'], '；'.join(f'{k}={v}' for k, v in r['exempts'])
    return 'ok', r['gpu_h'], ''


def prior_card_gpu_h(tasks, cards, since=GATE_SINCE):
    """hub 快照里同卡、本闸门上线后提交、未结束的 GPU 作业卡时（防拆分绕过）。"""
    tot = 0.0
    for t in (tasks or {}).values():
        if t.get('card') in cards and t.get('state') not in ('done', 'failed', 'cancelled') and (t.get('submit_ts') or 0) >= since:
            tot += job_gpu_h(dict(gpu_gib=t.get('gpu_gib'), est_s=t.get('est_s'), items=t.get('items')))
    return tot


_CELL_SUFFIX = re.compile(r'(?:-c\d+)?(?:-v\d+)?$')


def _push_cfg(ws):
    try:
        with open(os.path.join(ws, 'experiments/plans/alert_routing.json')) as f:
            return (json.load(f).get('kinds', {}).get('perf_exempt') or {}).get('push') or {}
    except Exception:                            # noqa: BLE001
        return {}


def _day_ledger(ws, card_key, names, gpu_h):
    """2026-11-21 告警路由：按天记每张卡（没卡按理由组）的豁免卡时、每个格子（去掉 -cN/-vN 后缀）的提交次数。
    gpu_h=None 时只读。返回 (当天累计 GPU·h, 最多重提的格子, 次数)。"""
    import fcntl
    p = os.path.join(ws, '_alerts', 'perf_exempt_day.json')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    day = time.strftime('%Y-%m-%d')
    with open(p + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            with open(p) as f:
                st = json.load(f)
        except (OSError, ValueError):
            st = {}
        st = {day: st.get(day, {})}               # 只留当天
        e = st[day].setdefault(card_key, {'gpu_h': 0.0, 'cells': {}})
        if gpu_h is not None:
            e['gpu_h'] = round(e['gpu_h'] + gpu_h, 2)
            for n in names:
                b = _CELL_SUFFIX.sub('', n)
                e['cells'][b] = e['cells'].get(b, 0) + 1
            with open(p + '.tmp', 'w') as f:
                json.dump(st, f, ensure_ascii=False)
            os.replace(p + '.tmp', p)
    top = max(e['cells'].items(), key=lambda kv: kv[1], default=('', 0))
    return e['gpu_h'], top[0], top[1]


def push_reason(ws, card_key, single_gpu_h=0.0):
    """过推送门槛返回理由（中文），否则空串。门槛在 alert_routing.json kinds.perf_exempt.push（某项设 0 表示关闭该门槛）。"""
    c = _push_cfg(ws)
    day_h, cell, cnt = _day_ledger(ws, card_key, [], None)
    single_lim = c.get('single_gpu_h', 15)
    if single_lim and float(single_lim) > 0 and single_gpu_h >= float(single_lim):
        return f'单次 {single_gpu_h:.1f} GPU·h ≥ {single_lim}'
    day_lim = c.get('card_day_gpu_h', 5)
    if day_lim and float(day_lim) > 0 and day_h >= float(day_lim):
        return f'本卡今天豁免累计 {day_h:.1f} GPU·h ≥ {day_lim}'
    cell_lim = c.get('cell_day_resubmits', 3)
    if cell_lim and int(cell_lim) > 0 and cnt >= int(cell_lim):
        return f'格子 {cell} 今天已提交 {cnt} 次'
    return ''


def record_exempt(specs, hs, gpu_h, reason, actor=None, ws=WS):
    """逃生口留痕：调度日志（面板“调度日志”）；过推送门槛才进告警发件箱（只发该线总指挥），否则记每日汇总。失败只打印，不挡提交。"""
    names = [sp.get('name', '?') for sp in specs]
    card, line = (hs[0].get('card') or '', hs[0].get('line') or '') if hs else ('', '')
    text = (f'跳过性能闸门：{len(names)} 个作业（{names[0]}{"…" if len(names) > 1 else ""}，卡 {card or "-"}，'
            f'预计 {gpu_h:.1f} GPU·h）{reason}')
    who = actor or os.environ.get('XP_ACTOR') or 'xctl'
    try:
        subprocess.run([os.path.join(ws, 'tools/scripts/log_op.sh'), who, text, '', '', names[0]],
                       cwd=ws, timeout=30, capture_output=True)
    except Exception as e:                       # noqa: BLE001
        print(f'perf_gate: 写调度日志失败：{e}', file=sys.stderr)
    try:
        sys.path.insert(0, os.path.join(ws, 'tools/scripts'))
        from alert_outbox import post
        # 11-20 21:1x 用户“合并”：同一线 + 同卡（没写卡时按同一豁免理由，rerun 批次各作业族名不同但理由相同）10 分钟内
        # 只立即发第一条，后续累计，窗口到期由 flush_exempt_agg 发一条摘要
        grp = card or ('同理由:' + _family(names[0]).split('-')[0] + ':' + reason[:60])
        # 2026-11-21 用户批准的告警路由：豁免只发该线（不再抄送 scheduler）；不过门槛（单次 <15 GPU·h、本卡当天累计 <5、
        # 同一格子当天 <3 次）只记日志 + 每日汇总（_alerts/digest/），不推送。
        _day_ledger(ws, line + '|' + grp, names, gpu_h)
        why = push_reason(ws, line + '|' + grp, gpu_h)
        if not why:
            from alert_outbox import digest
            digest(line, f'[{who}] {text}', 'perf_exempt', ws=ws)
        elif _agg_add(ws, line, grp, names, gpu_h, reason, who) and line:
            post(line, f'[{who}] {text}（推送原因：{why}；同{"卡" if card else "线同理由"} 10 分钟内后续跳过闸门的作业合并成一条摘要）',
                 dedup=f'perf_exempt:{line}:{grp}:{int(time.time())}', cooldown_min=0, ws=ws, kind='perf_exempt')
    except Exception as e:                       # noqa: BLE001
        print(f'perf_gate: 写告警失败：{e}', file=sys.stderr)


AGG_WINDOW_S = 600


def _family(name):
    try:
        sys.path.insert(0, os.path.join(WS, 'tools/xkernel'))
        from schema import family
        return family(name)
    except Exception:                            # noqa: BLE001
        return re.sub(r'-(f|s|p|v|r|seed|fold|rep|rerun)\d+$', '', name)


def _agg_path(ws):
    return os.path.join(ws, '_alerts', 'perf_exempt_agg.json')


def _agg_add(ws, line, grp, names, gpu_h, reason, who, now=None):
    """登记一次逃生口；返回 True = 本组窗口内第一条（调用方立即发告警），False = 已并入窗口待摘要。"""
    import fcntl, json
    now = now or time.time()
    p = _agg_path(ws)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            st = json.load(open(p))
        except (OSError, ValueError):
            st = {}
        k = f'{line}|{grp}'
        e = st.get(k)
        first = not e or now - e['since'] >= AGG_WINDOW_S
        if first:
            st[k] = dict(line=line, grp=grp, since=now, more=[], gpu_h=0.0, reasons=[], who=who)
        else:
            e['more'] += list(names)
            e['gpu_h'] = round(e['gpu_h'] + gpu_h, 2)
            for part in [x.strip() for x in re.split(r'；(?=\w+_exempt=)', reason) if x.strip()]:     # 按“规则=理由”去重（理由内部的；不拆）
                if part not in e['reasons']:
                    e['reasons'].append(part)
        json.dump(st, open(p + '.tmp', 'w'), ensure_ascii=False)
        os.replace(p + '.tmp', p)
    return first


def flush_exempt_agg(ws=WS, now=None, post=None):
    """窗口到期的组：有后续作业就发一条摘要（个数、名字、合计 GPU·h、理由集合），然后清掉。compute_watch 每轮调用。"""
    import fcntl, json
    now = now or time.time()
    p = _agg_path(ws)
    if not os.path.exists(p):
        return []
    if post is None:
        sys.path.insert(0, os.path.join(ws, 'tools/scripts'))
        from alert_outbox import post
    sent = []
    with open(p + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            st = json.load(open(p))
        except (OSError, ValueError):
            return []
        for k, e in list(st.items()):
            if now - e['since'] < AGG_WINDOW_S:
                continue
            st.pop(k)
            if not e['more']:
                continue
            n = len(e['more'])
            txt = (f"[{e['who']}] 跳过性能闸门（合并）：{e['grp'].split(':')[0] if e['grp'].startswith('同理由') else '卡 ' + e['grp']} 10 分钟内又有 {n} 个作业"
                   f"（{'、'.join(e['more'][:4])}{'…' if n > 4 else ''}），合计约 {e['gpu_h']:.1f} GPU·h；理由：{'；'.join(sorted({(r.split('=', 1)[0] + '=' + r.split('=', 1)[1][:120]) if '=' in r else r[:120] for r in e['reasons']}))[:600]}")
            if e['line']:
                post(e['line'], txt, dedup=f"perf_exempt_agg:{k}:{int(e['since'])}", cooldown_min=0, ws=ws, kind='perf_exempt')
            sent.append(txt)
        json.dump(st, open(p + '.tmp', 'w'), ensure_ascii=False)
        os.replace(p + '.tmp', p)
    return sent
    print('注意：' + text, file=sys.stderr)


def enforce(specs, header_fn, root, extra=None, prior_gpu_h=0.0, actor=None, dry=False, tasks=None, free_cards=None):
    """xctl 提交前调用：reject → SystemExit（中文说明缺什么、怎么补）；exempt → 留痕后放行（dry=True 只校验不留痕）。
    通过后给每个 spec 写 spec['kind']（hub/调度器读）。返回 verdict：ok | exempt。"""
    r = check(specs, header_fn, root, extra, prior_gpu_h, tasks, free_cards=free_cards)
    if r['problems']:
        if not dry and GRACE_DIGEST:                 # 11-21：拒收也进每日汇总（kind=perf_reject），否则只能事后 grep 接力日志
            try:
                sys.path.insert(0, os.path.join(WS, 'tools/scripts'))
                from alert_outbox import digest
                hs0 = merged_headers(specs, header_fn)
                names = [sp.get('name', '?') for sp in specs]
                digest((hs0[0].get('line') if hs0 else '') or '', f'性能闸门拒收 {len(names)} 个作业：' + '；'.join(r['problems'])[:1500],
                       'perf_reject', extra=dict(tasks=names[:50], card=(hs0[0].get('card') if hs0 else '') or ''))
            except Exception as e:                   # noqa: BLE001
                print(f'perf_gate: 写每日汇总失败：{e}', file=sys.stderr)
        raise SystemExit('性能闸门拒收：\n  ' + '\n  '.join(r['problems']))
    for w in r['warnings']:
        print('注意：' + w, file=sys.stderr)
    if r['grace']:
        when = time.strftime('%m-%d %H:%M', time.localtime(ALL_GPU_SINCE))
        for w in r['grace']:
            print(f'注意（{when} 起拒收）：' + w, file=sys.stderr)
        if not dry and GRACE_DIGEST:
            try:
                sys.path.insert(0, os.path.join(WS, 'tools/scripts'))
                from alert_outbox import digest
                hs0 = merged_headers(specs, header_fn)
                digest((hs0[0].get('line') if hs0 else '') or '', f'缺 GPU 性能收据（{when} 起拒收）：' + '；'.join(r['grace'])[:1500],
                       'perf_receipt_grace')
            except Exception as e:                   # noqa: BLE001
                print(f'perf_gate: 写每日汇总失败：{e}', file=sys.stderr)
    for sp in specs:                          # 交给 hub：spec['kind'] 与 header（kind / perf_receipt / packed 落进 t.hdr，调度器与收据-实测告警用）
        d, hdr = job_directives(sp.get('script'), extra), sp.setdefault('header', {})
        if r['kinds'].get(sp.get('name', '?')):
            sp['kind'] = hdr['kind'] = r['kinds'][sp.get('name', '?')]
        rec_raw = (d.get('perf_receipt') or str(hdr.get('perf_receipt') or '')).strip()
        if rec_raw:
            rec_p = rec_raw.split()[0]
            hdr['perf_receipt'] = rec_p
            if 'receipt_gpu_busy' not in hdr:
                rb = receipt_busy(rec_p, root)
                if isinstance(rb, (int, float)) and 0.0 < rb <= 1.0:
                    hdr['receipt_gpu_busy'] = round(float(rb), 3)
        if as_int(d.get('packed')) and 'packed' not in hdr:
            hdr['packed'] = as_int(d['packed'])
        if is_probe(sp.get('name', ''), d):
            hdr['perf_probe'] = 1                  # hub 快照带出，下次提交按同卡同族根计探针数
    if not r['exempts']:
        return 'ok'
    if not dry:
        record_exempt(specs, merged_headers(specs, header_fn), r['gpu_h'], '；'.join(f'{k}={v}' for k, v in r['exempts']), actor)
    return 'exempt'
