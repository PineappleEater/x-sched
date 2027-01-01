"""Which files a job reads and writes below `$XP_WORK`, judging by its script."""
from __future__ import annotations

import re

_REL = r'[\w.*/-]+'
WORK_REF = re.compile(r'\$\{?XP_WORK\}?/(' + _REL + ')')
_ENV_PATH_ASSIGN = re.compile(r'\b(?:PYTHONPATH|PATH|LD_LIBRARY_PATH)\s*=\s*(?:"[^"]*"|\'[^\']*\'|[^\s;]+)')
OUT_ARG = re.compile(r'--out[\w-]*(?:=|\s+)["\']?\$\{?XP_WORK\}?/(' + _REL + ')')
WRITE = re.compile(r'>\s*["\']?([^\s<>]+)["\']?')   # Redirected outputs written by the script itself (not inputs)
BLOB = re.compile(r'\.(pt|pth|ckpt|safetensors|bin|npy|npz|h5|parquet|tar|zst|zip|gz|pkl|joblib|onnx)$', re.I)
SAFE = re.compile(r'^[\w.*/-]+$')
OUTPUTS_NONE_TOKENS = frozenset({'none', 'null', 'nil', '-', 'n/a', 'na'})      # `# outputs=none`: the job writes nothing


def body(text):
    """Return script body with comment/header lines stripped."""
    return '\n'.join(x for x in (text or '').splitlines() if not x.lstrip().startswith('#'))


def norm(rel):
    """Normalize a relative path; return None if unsafe (absolute, '..', or disallowed chars)."""
    rel = str(rel or '').strip().strip('"\'')
    while rel.endswith('/') or rel.endswith('/.'):
        rel = rel[:-2] if rel.endswith('/.') else rel[:-1]
    if rel.startswith('./'):
        rel = rel[2:]
    if not rel or rel == '.' or rel.startswith('/') or '..' in rel.split('/') or not SAFE.match(rel):
        return None
    return rel


def under(rel, roots):
    return any(rel == r or rel.startswith(r.rstrip('/') + '/') for r in roots if r)


def written_paths(script):
    """Return relative paths written via shell redirection (excluded from inferred inputs)."""
    out = set()
    for m in WRITE.finditer(body(script)):
        p = m.group(1)
        r = re.sub(r'^\$\{?XP_WORK\}?/', '', p)
        r = norm(r)
        if r:
            out.add(r)
    return out


def outputs_of(script, declared=()):
    """Infer task outputs relative to $XP_WORK (`# outputs=` takes precedence; none/null/- returns []; else infer from --out* args)."""
    raw = [str(x).strip() for x in (declared or ()) if str(x).strip()]
    if raw and all(x.lower() in OUTPUTS_NONE_TOKENS for x in raw):
        return []
    outs = [r for r in (norm(x) for x in raw if x.lower() not in OUTPUTS_NONE_TOKENS) if r]
    if outs:
        return sorted(dict.fromkeys(outs))
    return sorted(dict.fromkeys(r for r in (norm(x) for x in OUT_ARG.findall(body(script))) if r))


def work_refs(script):
    """Return deduplicated $XP_WORK/<rel> references in script body, ignoring PYTHONPATH/PATH/LD_LIBRARY_PATH assignments."""
    cleaned = _ENV_PATH_ASSIGN.sub(' ', body(script))
    return list(dict.fromkeys(r for r in (norm(x) for x in WORK_REF.findall(cleaned)) if r))


def inputs_of(script, outputs, code=()):
    """Infer $XP_WORK paths read by the task (excluding own outputs, redirected writes,
    and parent directory arguments that contain other referenced paths).
    Paths under `# code=` are kept because host-generated files may not exist in code snapshots.
    Returns (all_non_output_refs, inputs)."""
    refs = work_refs(script)
    written = written_paths(script)
    out = [r for r in refs if not under(r, outputs)]
    roots = refs + list(outputs)
    return out, [r for r in out if not under(r, written) and not any(x != r and x.startswith(r.rstrip('/') + '/') for x in roots)]
