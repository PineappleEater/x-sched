"""Mistakes in the code of a job that waste a GPU. This reads the script and the Python files that it names, and runs nothing."""
import ast
import contextlib
import os
import re

from ..cluster import cluster_json
from ..kernel import runstats
from .directives import exempt_ok
from .receipts import BUSY_MIN
from .training_step import slow_training_steps

_PYTHON_FILE = re.compile(r'(?:^|[\s"\'])([A-Za-z0-9_./-]+\.py)\b')
_PATTERNS = (
    (
        'no_bytecode',
        re.compile(r'\bPYTHONDONTWRITEBYTECODE\s*=\s*["\']?1\b'),
        'Do not set PYTHONDONTWRITEBYTECODE=1 (causes slow cold starts on shared filesystems; the agent already redirects .pyc to local /tmp)',
    ),
    (
        'video_auto_threads',
        re.compile(r'thread_type\s*=\s*["\'](?:AUTO|FRAME)["\']'),
        'Avoid thread_type="AUTO" or "FRAME" in video decode (causes CPU spin or FFmpeg av_log GIL deadlocks on early close); use single-threaded decode, x_sched.perf_kit.video_roi.iter_nvdec_roi_frames, or run_dynamic_pool',
    ),
    (
        'fullframe_rgb48_rot90',
        re.compile(r'rgb48le.{0,1200}rot90|rot90.{0,1200}rgb48le', re.S),
        'Full-frame rgb48le conversion combined with np.rot90 wastes >90% background pixel work; crop ROI first with x_sched.perf_kit.video_roi.yuv420_roi_to_rgb8',
    ),
)
_STARTS_VLLM = re.compile(r'\bvllm\s+serve\b|\bvllm\.entrypoints\b|\bvllm\.LLM\s*\(')
_SAYS_CACHE_SIZE = re.compile(r'--kv-cache-memory-bytes\b|\bkv_cache_memory_bytes\b|\bnum_gpu_blocks_override\b|\bbuild_vllm_cmd\b')
_DECODES_ON_CPU = re.compile(r'\b(?:import\s+av\b|from\s+av\s+import\b|av\.open\s*\()')
_DECODES_ON_GPU = re.compile(r'\b(?:video_roi|iter_nvdec_roi_frames|nvdec)\b', re.I)
_READS_STAGE = re.compile(r'\b(?:XK_STAGE_[A-Za-z0-9_]*|XK_STAGE_PATHS|XP_DATA)\b')
_PATH_OF_A_NODE = re.compile(r'/(?:storage|mnt/nas|data|home|opt|srv|scratch)/[^\s"\'`,;)]+')
_CPU_PHASE = re.compile(
    r'\b(?:av\.open|cv2\.VideoCapture|ProcessPoolExecutor|'
    r'(?:\w+\.)?(?:cluster_)?(?:bootstrap|permutation_test)\w*)\s*\('
    r'|\bfor\s+[^\n]+\s+in\s+(?:tqdm\()?range\([^\n]*(?:boot|resampl|permut)'
    r'|\b(?:libx264|libx265)\b', re.I)


def check(job, found, others):
    """Add to `found` what is wrong with the code of a job. `others` has the headers of the jobs that it may wait for, by name."""
    sources = _read_sources(job)
    code = {name: re.sub(r'(?m)^\s*#.*$', '', text) for name, text in sources.items()}
    _wasteful_patterns(job, sources, code, found)
    if not exempt_ok(job.d.get('perf_lint_exempt')):
        _inputs_not_used(job, code, found)
        _outputs_out_of_reach(job, others, found)
        _video_on_the_cpu(job, code, found)
    _cpu_work_in_a_gpu_job(job, code, found)
    _one_at_a_time(job, sources, found)


def _read_sources(job):
    """{name: text} of the script, and of the Python files that it names, unless they are huge."""
    sources = {'job_script': job.script}
    for name in dict.fromkeys(_PYTHON_FILE.findall(job.script)):
        path = os.path.join(job.root, name)
        with contextlib.suppress(OSError):
            if os.path.getsize(path) <= 262144:
                with open(path, encoding='utf-8', errors='replace') as fh:
                    sources[name] = fh.read()
    return sources


def _copies_a_tree():
    """cp -a or cp -r of an environment or from shared storage. `extra_abs_roots` in cluster.json has more such directories."""
    roots = [re.escape(f"/{str(r).strip('/')}/") for r in cluster_json.load_cluster_profile().get('extra_abs_roots') or () if str(r).strip('/')]
    places = '|'.join(['/storage/', '/mnt/nas/', *roots, 'site-packages', 'toolbox', r'\.envpack', r'\.venv\b'])
    return re.compile(rf'\bcp\s+-[a-zA-Z]*[arR][a-zA-Z]*\s+[^\n]*(?:{places})')


def _wasteful_patterns(job, sources, code, found):
    def add(place, rule, advice):
        reason = (job.d.get('perf_lint_exempt') or '').strip()
        if exempt_ok(reason):
            found.skip(f'perf_lint_exempt({rule})', reason)
        else:
            found.problems.append(f'{job.name} ({place}) matched static anti-pattern [{rule}]: {advice}; add `# perf_lint_exempt=<reason>` if required')

    patterns = (*_PATTERNS, (
        'nas_cp_tree', _copies_a_tree(),
        'Do not run recursive cp -a/-r over shared storage or virtualenv trees at runtime (NFS metadata storm); pre-pack as .tar.zst and stream-extract via x_sched.perf_kit.shared_vllm.stage_bundle_to_local_tmp',
    ))
    on_gpu = job.gpu_gib > 0 or job.kind in ('train-small', 'train-large', 'eval', 'llm-serve')
    may_sync = job.receipt is not None and job.receipt.has_zero_sync_guard
    for name, text in sources.items():
        for rule, pattern, advice in patterns:
            if pattern.search(code[name]):
                add(name, rule, advice)
        for rule, line, advice in slow_training_steps(text, may_sync=may_sync) if on_gpu else ():
            add(f'{name}:{line}', rule, advice)
    vllm = next((name for name, text in code.items() if _STARTS_VLLM.search(text)), None)
    alone = str(job.h.get('exclusive_gpu') or '0').strip().lower() in ('1', 'true', 'yes')
    if vllm and job.gpu_gib > 0 and not alone and not any(map(_SAYS_CACHE_SIZE.search, code.values())):
        add(vllm, 'vllm_shared_no_kv_bytes',
            'Launching vLLM on a shared GPU (not exclusive_gpu=1) without --kv-cache-memory-bytes: '
            'relying only on --gpu-memory-utilization subtracts neighbor VRAM and crashes with Available KV cache memory < 0. '
            'Use x_sched.perf_kit.shared_vllm.build_vllm_cmd / recommend_kv_cache_gib to pass --kv-cache-memory-bytes, '
            'or set # exclusive_gpu=1 if whole-card access is required')


def _words(value):
    """A header that is a list, or one text with commas."""
    return [x.strip() for x in (value.split(',') if isinstance(value, str) else value or ()) if str(x).strip()]


def _inputs_not_used(job, code, found):
    """`# needs=` brings data to a node, but the job looks for it elsewhere: in no variable of x-sched, or at a path of one node."""
    needs = ','.join(_words(job.h.get('needs')))
    if not needs or any(map(_READS_STAGE.search, code.values())):
        return
    found.warnings.append(
        f'{job.name} [LINT_NEEDS_STAGE_ENV]: declared # needs={needs}, but script and referenced .py files do not read '
        f'XK_STAGE_<TAG> / XK_STAGE_PATHS / XP_DATA; hardcoded paths will break on cross-pool dispatch (prefer ${{XK_STAGE_<TAG>:-default}})')
    settings = [name for name in _words(job.h.get('code')) if name.endswith(('.json', '.yaml', '.yml'))]
    settings += re.findall(r'(?:^|[\s"\'=])([A-Za-z0-9_./-]+\.(?:json|ya?ml))\b', job.script)
    for name in dict.fromkeys(settings):
        path = os.path.join(job.root, name)
        try:
            if os.path.getsize(path) > 65536:
                continue
            with open(path, encoding='utf-8', errors='replace') as fh:
                there = _PATH_OF_A_NODE.search(fh.read())
        except OSError:
            continue
        if there:
            found.warnings.append(
                f'{job.name} [LINT_NEEDS_HARDCODED_PATH]: bundled config {name} contains host absolute path {there.group(0)}, '
                f'which will be missing when dispatched to another node holding # needs={needs}; read XK_STAGE_<TAG> instead')
            return


def _outputs_out_of_reach(job, others, found):
    """The job waits for one that leaves its outputs on some nodes, and may itself run elsewhere."""
    if _words(job.h.get('needs')) or job.pinned:
        return
    for name in _words(job.h.get('after')):
        first = others.get(name) or {}
        outputs, pins = _words(first.get('outputs')), _words(first.get('pools') or first.get('pins') or first.get('machines'))
        if outputs and pins:
            found.warnings.append(
                f'{job.name} [LINT_AFTER_POOL_OR_NEEDS]: upstream {name} is pinned to {pins} with outputs={outputs[:2]}, '
                f'but downstream declares neither # needs= nor a pool pin; without portable staging it may dispatch to a node lacking upstream outputs')
            return


def _video_on_the_cpu(job, code, found):
    if job.kind != 'eval' or job.gpu_gib <= 0 or any(map(_DECODES_ON_GPU.search, code.values())):
        return
    place = next((name for name, text in code.items() if _DECODES_ON_CPU.search(text)), None)
    if place:
        found.warnings.append(
            f'{job.name} ({place}) [LINT_EVAL_PYAV_DECODE]: GPU eval job uses PyAV CPU video decoding, which often stalls GPU utilization near ~20%; '
            f'consider x_sched/perf_kit/video_roi.py (NVDEC + ROI crop) or pre-decoding to .npz in a CPU job')


def _cpu_work_in_a_gpu_job(job, code, found):
    """The GPU waits while videos are read or statistics are computed. It is a problem only if earlier jobs kept their GPU idle."""
    place = next((name for name, text in code.items() if _CPU_PHASE.search(text)), None) if job.gpu_gib > 0 else None
    if place is None:
        return
    reason = (job.d.get('cpu_phase_ok') or job.d.get('perf_lint_exempt') or '').strip()
    if exempt_ok(reason):
        found.skip('cpu_phase_ok', reason)
        return
    busy = (runstats.measured_before(job.name, exact=True).get('gpu_busy') or {}).get('p50')
    known = isinstance(busy, (int, float))
    if known and busy >= BUSY_MIN:
        return
    evidence = f'Family measured GPU busy P50 is {busy:.0%}.' if known else 'No family GPU busy measurement yet.'
    (found.problems if known else found.warnings).append(
        f'{job.name} ({place}) [LINT_GPU_CPU_PHASE]: detected CPU decode/encode/bootstrap phase inside a GPU job. '
        f'{evidence} Split CPU work into a `--gpu-gib 0` stage chained with `--after` '
        f'(see x_sched/perf_kit/gpu_handoff.py), or add `# cpu_phase_ok=<reason>` if inseparable.')


def _one_at_a_time(job, sources, found):
    """Calls in a loop that could be one call for everything. It is a problem only if the GPU was idle for long at the end of earlier jobs."""
    if job.gpu_gib <= 0 and job.kind not in ('eval', 'cpu', 'api'):
        return
    messages = []
    for name, text in sources.items():
        try:
            tree = ast.parse(text)
        except SyntaxError:                                  # a shell script
            continue
        messages += [f'{job.name} ({name}:{line}) [LINT_SERIAL_BATCH]: serial call to {call} inside loop; '
                     f'consider {instead}, or add `# serial_ok=<reason>` if required.' for line, call, instead in _calls_in_loops(tree)]
    messages = messages[:4]
    reason = (job.d.get('serial_ok') or job.d.get('perf_lint_exempt') or '').strip()
    if messages and exempt_ok(reason):
        found.skip('serial_ok', reason)
        return
    idle_s = (runstats.measured_before(job.name, exact=True).get('gpu_zero_tail_s') or {}).get('p50') if messages and job.gpu_gib > 0 else None
    if isinstance(idle_s, (int, float)) and idle_s > 300:
        found.problems += [f'{message} Family measured median GPU 0%-busy tail is {idle_s:g}s.' for message in messages]
    else:
        found.warnings += messages


def _calls_in_loops(node, in_loop=False):
    """(line, what is called, what to use instead)"""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
        in_loop = False
    if in_loop and isinstance(node, ast.Call):
        call = ast.unparse(node.func)
        if call.rsplit('.', 1)[-1] in ('argsort', 'roc_auc_score', 'spearmanr'):
            yield node.lineno, call, 'x_sched/perf_kit/paired_stats.py'
        elif call.startswith(('requests.', 'httpx.')) or call.endswith(('.completions.create', '.responses.create')):
            yield node.lineno, call, 'x_sched/perf_kit/api_eval_runner.py (bounded concurrency)'
        elif re.search(r'(?:^|\.)(?:model|net|predict|forward)\w*$', call) and any(map(_adds_batch_dimension, node.args)):
            yield node.lineno, call, 'x_sched/perf_kit/torch_fast.py (batched inference)'
    if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
        for statement in node.body:
            yield from _calls_in_loops(statement, True)
        for statement in node.orelse:
            yield from _calls_in_loops(statement, in_loop)
        return
    if isinstance(node, ast.Await):
        return                                               # many at once: the rule for `# concurrency=` looks at these
    for child in ast.iter_child_nodes(node):
        yield from _calls_in_loops(child, in_loop)


def _adds_batch_dimension(arg):
    """x[None] or x.unsqueeze(0)"""
    if isinstance(arg, ast.Subscript):
        return isinstance(arg.slice, ast.Constant) and arg.slice.value is None
    return (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute) and arg.func.attr == 'unsqueeze'
            and bool(arg.args) and isinstance(arg.args[0], ast.Constant) and arg.args[0].value == 0)
