"""Training steps that leave the GPU waiting, found in the syntax tree of the code."""
import ast
import re
from typing import NamedTuple

_LOOPS = (ast.For, ast.AsyncFor, ast.While)
_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_TRANSFORMS = frozenset({
    'fft', 'ifft', 'rfft', 'irfft', 'hfft', 'ihfft',
    'fft2', 'ifft2', 'rfft2', 'irfft2', 'fftn', 'ifftn', 'rfftn', 'irfftn',
    'fftshift', 'ifftshift',
})
_MODEL = re.compile(
    r'(?:^|_)(?:bridge|encoder|enc|decoder|dec|model|net|backbone|head|proj|mlp|cnn|conv|attn|layer|block|module|stem|neck|tower|embed|embedder)$',
    re.I,
)
_NO_MODEL = frozenset({                # methods of `self` that are not a layer of it
    'get', 'set', 'items', 'keys', 'values', 'append', 'extend', 'update', 'pop', 'clear',
    'log', 'info', 'warning', 'error', 'debug', 'print', 'write', 'format',
    'parameters', 'named_parameters', 'buffers', 'named_buffers', 'modules', 'named_modules', 'children', 'named_children',
    'state_dict', 'load_state_dict', 'train', 'eval', 'zero_grad', 'to', 'cuda', 'cpu', 'float', 'half', 'bfloat16',
    'requires_grad_', 'register_buffer', 'register_parameter', 'add_module', 'apply', 'type', 'extra_repr',
})
_LOGS = ('print', 'log', 'info', 'debug', 'warning', 'report', 'add_scalar', 'add_scalars')
_PERIOD = r'% (?:[2-9]|\d{2,}|[\w.]*(?:log|interval|every|print)[\w.]*)'
_NOW_AND_THEN = re.compile(rf'{_PERIOD} == 0(?![\w.])|\b0 == [^=<>]*{_PERIOD}(?![\w.])|\b(?:is_log_step|should_log|log_step)\b', re.I)        # step % 50 == 0


def _name(node):
    """`torch.fft.rfft` of a part of the tree, or as much of it as is names."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return '.'.join(reversed(parts + [node.id] if isinstance(node, ast.Name) else parts))


def _calls_method(node, *names):
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in names


def _calls_transform(call):
    return bool(re.search(r'(?:^|\.)fft\.(\w+)$', name := _name(call.func))) and name.rsplit('.', 1)[-1] in _TRANSFORMS


def _calls_model(call, methods):
    """Whether this looks like a call of a model or of a layer. `methods` are those of the class around it."""
    func = call.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == 'self':
        return not (func.attr.startswith('_') or func.attr in _NO_MODEL or func.attr in methods)
    return bool(_MODEL.search(func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ''))


def _names(target):
    """The variables that a loop sets."""
    return frozenset(n.id for n in ast.walk(target) if isinstance(n, ast.Name))


def _takes_one_item(call, variables):
    parts = [n for arg in (*call.args, *(kw.value for kw in call.keywords)) for n in ast.walk(arg)]
    return not variables or any(isinstance(n, ast.Subscript) or isinstance(n, ast.Name) and n.id in variables for n in parts)


def _updates(body):
    """Whether a loop itself calls the optimizer, and not just a loop inside it."""
    pending = list(body)
    while pending:
        node = pending.pop()
        if isinstance(node, _LOOPS + _DEFINITIONS):
            continue
        if _calls_method(node, 'step'):
            owner = _name(node.func.value).lower()
            if re.search(r'opt|scaler|adam|sgd|lion|sched', owner) and not re.search(r'lr_sched|scheduler', owner):
                return True
        pending.extend(ast.iter_child_nodes(node))
    return False


def _learns(body):
    return any(_calls_method(n, 'backward') for st in body for n in ast.walk(st))


def _backwards(body):
    """How often a step calls `.backward()`, apart from loops inside it. Of two branches, the one with more calls counts."""
    total = 0
    for st in body:
        if isinstance(st, _LOOPS + _DEFINITIONS):
            continue
        if isinstance(st, ast.If):
            total += max(_backwards(st.body), _backwards(st.orelse))
        elif isinstance(st, (ast.With, ast.AsyncWith)):
            total += _backwards(st.body)
        elif isinstance(st, ast.Try):
            total += max(_backwards(st.body + st.orelse), *(_backwards(handler.body) for handler in st.handlers), 0) + _backwards(st.finalbody)
        else:
            total += sum(_calls_method(n, 'backward') for n in ast.walk(st))
    return total


def _waits(node, in_inner_loop=False):
    """(line, name) of each `.item()` and `.tolist()` in a step, unless it is only there to log something now and then."""
    if isinstance(node, _DEFINITIONS):
        return
    if _calls_method(node, 'item', 'tolist') and not node.args and not node.keywords:
        yield node.lineno, node.func.attr
    parts = ast.iter_child_nodes(node)
    if isinstance(node, ast.If) and not in_inner_loop and _NOW_AND_THEN.search(ast.unparse(node.test)) and _only_logs(node.body):
        parts = [node.test, *node.orelse]
    for part in parts:
        yield from _waits(part, in_inner_loop or isinstance(node, _LOOPS))


def _only_logs(body):
    calls = [_name(n.func).rsplit('.', 1)[-1] for st in body for n in ast.walk(st) if isinstance(n, ast.Call)]
    return any(name in _LOGS for name in calls) and not _learns(body) and not _updates(body)


class _Place(NamedTuple):
    """Where in the code we are."""
    loops: int = 0                         # around it, in the same function
    variables: frozenset = frozenset()     # of these loops
    in_forward: bool = False
    methods: frozenset = frozenset()       # of the class around it


class _Walk:
    def __init__(self, may_sync):
        self.may_sync, self.found = may_sync, {}

    def add(self, rule, line, advice):
        self.found.setdefault(rule, (rule, line, advice))

    def look_at(self, nodes, at):
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                methods = frozenset(n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
                self.look_at(node.body, at._replace(in_forward=False, methods=methods))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.look_at(node.body, _Place(in_forward=node.name == 'forward', methods=at.methods))
            elif isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)):
                items = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
                self.one_by_one('comprehension', items, frozenset().union(*(_names(g.target) for g in node.generators)), at)
            elif isinstance(node, _LOOPS):
                self.loop(node, at)
            else:
                self.look_at(ast.iter_child_nodes(node), at)

    def one_by_one(self, what, nodes, variables, at):
        """Models and Fourier transforms that are called for one item after the other."""
        for call in (n for node in nodes for n in ast.walk(node) if isinstance(n, ast.Call)):
            if _calls_transform(call):
                self.add('per_item_module_or_fft_loop', call.lineno, f'{what} executes per-item torch.fft.* calls causing GPU valleys; '
                         'pad/stack inputs and run batched torch.fft.* instead')
            elif _calls_model(call, at.methods) and _takes_one_item(call, variables):
                self.add('per_item_module_or_fft_loop', call.lineno, f'{what} executes per-item nn.Module forward calls causing GPU valleys; '
                         'batch inputs through a vectorized forward_batch() call instead')

    def loop(self, node, at):
        inside = at._replace(loops=at.loops + 1, variables=at.variables if isinstance(node, ast.While) else at.variables | _names(node.target))
        updates, backwards = _updates(node.body), _backwards(node.body)
        if updates and backwards >= 2:
            self.add('unfused_multi_backbone_backward', node.lineno,
                     f'training step executes {backwards} standalone .backward() passes outside a micro-batch loop; '
                     'fuse auxiliary/KL losses into a single forward+backward pass or unify inside the micro-batch accumulation loop')
        if (updates or backwards) and not self.may_sync and (wait := next((w for st in node.body for w in _waits(st)), None)):
            self.add('inner_step_gpu_sync', wait[0],
                     f'inner training step calls .{wait[1]}() which forces a CUDA host sync and creates GPU utilization valleys; '
                     'accumulate on GPU and read scalars only on periodic log steps, or verify steady steps with '
                     'torch.cuda.set_sync_debug_mode(2) and record ZERO_SYNC_GUARD_OK in perf_receipt')
        if at.in_forward or inside.loops >= 2 and not updates and not _learns(node.body):
            self.one_by_one('loop', [st for st in node.body if not isinstance(st, _DEFINITIONS)], inside.variables, at)
        self.look_at(node.body, inside)
        self.look_at(node.orelse, at)


def slow_training_steps(code, *, may_sync=False):
    """[(rule, line, advice)] for what makes a GPU wait during training. Each rule is there once at most:

    - per_item_module_or_fft_loop: a model or torch.fft is called for one item after the other, in a comprehension, in `forward` or in an inner loop.
    - unfused_multi_backbone_backward: a step calls `.backward()` several times, and not in a loop over parts of the batch.
    - inner_step_gpu_sync: each step waits for the GPU in `.item()` or `.tolist()`. `may_sync` is for code that has shown that this does no harm.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    walk = _Walk(may_sync)
    walk.look_at([tree], _Place())
    return list(walk.found.values())
