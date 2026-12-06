"""2026-11-15 默认放开：硬限定机器或独占整卡必须给出枚举理由（波次 1+4）。

纯函数，无 I/O。只作用于新提交（submission.prepare）；已在队列中的作业不重新校验。
pin_reason 写成 `<枚举>[,<枚举>...][: 说明]`，例如
`vllm_whole_card: vLLM gpu_memory_utilization=0.9 起服务` 或
`hw_timing_fairness,data_local_only: 计时对比 + 帧缓存只在 4v`。
"""
from __future__ import annotations

import re

PIN_REASONS = {
    'hw_timing_fairness': '计时/吞吐对比要求同一型号硬件',
    'vram_physical_min': '单卡物理显存下限，小卡放不下且不能分片',
    'vllm_whole_card': 'vLLM/SGLang 按整卡 gpu_memory_utilization 起服务，必须独占整卡',
    'debug_single_host': '调试/复现只在一台机器上做',
    'checkpoint_resume': '接着某台机器上的断点续跑',
    'data_local_only': '数据或上游产物只在这些机器上，且不能登记标签/预热',
    # 11-20 可移植作业（调度总指挥）：data_local_only 退役（只为已在队列里的旧作业保留解析），新增两类
    'huge_data': '输入数据合计 ≥300 GB，搬运不划算（按 needs 标签登记的大小核对）',
    'sealed_data': '封存/冻结 test 或临床原件，必须留在所在主机，永不搬运',
    'eval_holdout': '封存评测集（防泄漏到训练/公网 Colab，允许在全校内私有池间自由调度）',
    'shared_fs_pool': '作业读写同存储池共享文件系统路径（须留在所在共享存储池内，允许池内多节点自由调度，不软化到池外或 Colab）',
    'host_credentials': '作业依赖所在主机独有的 API 凭据/密钥文件或本地账本（不跨机分发，不因 no_privacy_rules 软化）',
}
# 11-20：已退役的枚举——新提交（xctl submit / plan validate / hub 准入）一律拒收；已在队列里的作业不受影响。
RETIRED = {
    'data_local_only': 'data_local_only 已退役：改为声明 # needs=<数据标签> / # outputs=<产物相对路径> / # env=<环境标签>，'
                       '调度器会自动搬运检查点、数据和环境（见 tools/xkernel/DESIGN.md「可移植作业：代码+数据+环境」）',
}
HUGE_DATA_MIN_BYTES = 300 * 10**9      # huge_data 门槛：引用的数据标签合计 ≥300 GB
# 硬钉（xkernel：显式 pools= 或 pin=hard，或 machines= 带了理由）可用的理由
HARD_PIN_REASONS = frozenset(k for k in PIN_REASONS if k not in RETIRED)
# 独占整卡只认这四类：断点和数据位置是“去哪台”的理由，不是“要整卡”的理由。
EXCLUSIVE_REASONS = frozenset(('vllm_whole_card', 'hw_timing_fairness', 'vram_physical_min',
                               'debug_single_host'))
MACHINE_REASONS = frozenset(PIN_REASONS)
CLASS_REASONS = frozenset(('hw_timing_fairness', 'vram_physical_min', 'vllm_whole_card',
                           'debug_single_host'))
CHECKPOINT_FIELDS = ('resume_from', 'checkpoint_path', 'checkpoint_dir', 'resume_machine')
_HEAD = re.compile(r'^\s*([a-z_]+(?:\s*[,+]\s*[a-z_]+)*)\s*(?::|$|\s)')


def parse(text):
    """Return the enum tokens at the start of pin_reason; free text yields ()."""
    m = _HEAD.match(str(text or '').lower())
    if not m:
        return ()
    tokens = tuple(t.strip() for t in re.split(r'[,+]', m.group(1)) if t.strip())
    return tokens if tokens and all(t in PIN_REASONS for t in tokens) else ()


def _choices(allowed):
    return '|'.join(k for k in PIN_REASONS if k in allowed)


def admit(pin_reason, *, hard, label_bytes=None):
    """11-20 xkernel 准入（xctl submit / plan validate 与 hub op_submit 共用，唯一真相源）。返回拒收原因列表（空 = 收下）。
    hard：作业是否硬钉（显式 pools= / pin=hard / machines= 带理由）；label_bytes：needs 标签合计字节（hub 才知道；None = 不核对）。
    规则：写了 pin_reason 就必须以枚举开头且不能含退役枚举；硬钉必须有枚举理由；huge_data 只在标签合计 ≥300 GB 时成立。"""
    text = str(pin_reason or '').strip()
    toks = parse(text)
    head = re.match(r'^\s*([a-z_]+)', text.lower())
    why = []
    retired = [t for t in toks if t in RETIRED] or ([head.group(1)] if head and head.group(1) in RETIRED else [])
    if retired:
        return [f'PIN_REASON_RETIRED: pin_reason={text[:80]!r}。' + RETIRED[retired[0]]]
    if text and not toks:
        why.append(f'PIN_REASON_ENUM: pin_reason={text[:80]!r} 不以枚举开头；写成 <枚举>[: 说明]，枚举 ∈ {{{_choices(HARD_PIN_REASONS)}}}')
    elif hard and not text:
        why.append(f'PIN_REASON_REQUIRED: 硬钉（pools= / pin=hard）需要 pin_reason ∈ {{{_choices(HARD_PIN_REASONS)}}}；'
                   '只是数据/检查点/环境在那台机器上的，改为声明 # needs= / # outputs= / # env=，调度器会自动搬运')
    if 'huge_data' in toks and label_bytes is not None and label_bytes < HUGE_DATA_MIN_BYTES:
        why.append(f'PIN_REASON_HUGE_DATA: huge_data 要求引用的 needs 标签合计 ≥300 GB，实际登记 {label_bytes / 1e9:.1f} GB；'
                   '小于门槛的数据由调度器搬运，去掉钉子')
    return why


def requirements(*, exclusive, hard_machines, gpu_class):
    """List (what, allowed-set) a submission needs a reason for."""
    needs = []
    if exclusive:
        needs.append(('exclusive_gpu=1', EXCLUSIVE_REASONS))
    if hard_machines:
        needs.append(('硬限定机器 ' + ','.join(sorted(hard_machines)), MACHINE_REASONS))
    if gpu_class:
        needs.append(('gpu_class=' + gpu_class, CLASS_REASONS))
    return needs


def check(name, combined, *, exclusive, hard_machines, gpu_class, checkpoint):
    """Raise StateConflict with an actionable message, or return the enum tokens.

    A checkpoint binding is itself the reason (checkpoint_resume) and is
    filled in automatically; it is still a hard restriction, never dropped.
    """
    tokens = parse(combined.get('pin_reason'))
    if checkpoint and not tokens:
        tokens = ('checkpoint_resume',)
        note = str(combined.get('pin_reason') or '').strip()
        combined['pin_reason'] = 'checkpoint_resume' + (': ' + note if note else '')
    missing = []
    for what, allowed in requirements(exclusive=exclusive, hard_machines=hard_machines, gpu_class=gpu_class):
        if not set(tokens) & allowed:
            missing.append((what, allowed))
    if missing:
        given = str(combined.get('pin_reason') or '').strip()
        parts = ['；'.join(what + ' 需要 pin_reason ∈ {' + _choices(allowed) + '}' for what, allowed in missing)]
        parts.append('当前 pin_reason=' + (repr(given[:80]) if given else '空'))
        parts.append('写法：# pin_reason=<枚举>[: 说明]（plan 里是 pin_reason 字段，CLI 用 --pin-reason）')
        hints = []
        if any(w.startswith('exclusive_gpu') for w, _ in missing):
            hints.append('不需要整卡就去掉 exclusive_gpu，调度器按实测峰值自动同卡拼跑；'
                         'vLLM 按整卡 gpu_memory_utilization 起服务的必须写 vllm_whole_card，不能去掉独占')
        if any(w.startswith('硬限定') for w, _ in missing):
            hints.append('只是偏好就别写 pin=hard，只写 machines= 即软偏好（空等 5 分钟放宽）；'
                         '数据位置用 needs=<标签>，调度器只放到有这份数据的机器')
        if any(w.startswith('gpu_class') for w, _ in missing):
            hints.append('不要求型号就去掉 gpu_class，显存需求用 gpu_gib/tiers 表达')
        from .store import StateConflict
        raise StateConflict('PIN_REASON_REQUIRED: ' + name + ': ' + '。'.join(parts + hints))
    return tokens
