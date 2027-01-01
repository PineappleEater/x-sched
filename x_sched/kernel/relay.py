"""Hub-side relay engine for portable tasks (code, data, and environments).

Because worker hosts generally cannot SSH directly to one another, transfers are
streamed through the hub host by default:
  ssh SRC "cd <base> && tar -chf - <rel>... | zstd -1" | (rate-limited pump) | ssh DST "zstd -d | tar -xf -"
After transfer, the destination re-runs the same manifest script and only registers
the replica when its SHA-256 matches the source. Supported artifact classes:
  work:<task>               Task outputs relative to $XP_WORK (# outputs= or inferred --out* args)
  work-static:<line>:<rel>  Read-only $XP_WORK paths without an upstream producer (measured on line home)
  env:<tag>                 Python environment rebuilt on DST via envs/build_env.sh <tag> <XP_DATA>
Datasets (`needs` tags) are staged when sized within `max_dataset_bytes`; `pool:drive`
sources use rclone (directly on DST if configured, otherwise via the hub host).
Restricted artifacts are never transferred to Drive.

Optional bypass routes (see `_load_routes`): `relay.direct` runs pull/push directly
between configured host pairs, and `relay.shared_fs` copies locally on a host sharing
the filesystem prefix; in both cases bytes bypass the hub host while the hub controls
progress and SHA verification.

This module does not mutate hub state directly: `Relay.submit(job)` enqueues work,
`pump()` dispatches threads within concurrency limits, and finished jobs are passed
to `deliver(job)`. Pure stdlib; `runner` is injectable for tests.
"""
from __future__ import annotations
import glob, hashlib, json, math, os, re, shlex, signal, socket, subprocess, threading, time, unicodedata

from . import resumable_transfer as _transfer
from .cluster import _DENIED, _OWN, _shared

# ------------------------------------------------------------------ Script inference (pure functions)
_REL = r'[\w.*/-]+'
WORK_REF = re.compile(r'\$\{?XP_WORK\}?/(' + _REL + ')')
_ENV_PATH_ASSIGN = re.compile(r'\b(?:PYTHONPATH|PATH|LD_LIBRARY_PATH)\s*=\s*(?:"[^"]*"|\'[^\']*\'|[^\s;]+)')
OUT_ARG = re.compile(r'--out[\w-]*(?:=|\s+)["\']?\$\{?XP_WORK\}?/(' + _REL + ')')
WRITE = re.compile(r'>\s*["\']?([^\s<>]+)["\']?')   # Redirected outputs written by the script itself (not inputs)
BLOB = re.compile(r'\.(pt|pth|ckpt|safetensors|bin|npy|npz|h5|parquet|tar|zst|zip|gz|pkl|joblib|onnx)$', re.I)
SAFE = re.compile(r'^[\w.*/-]+$')
DRIVE_SEGMENT_BYTES = 32 * 2**20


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


_OUTPUTS_NONE = frozenset({'none', 'null', 'nil', '-', 'n/a', 'na'})


def outputs_of(script, declared=()):
    """Infer task outputs relative to $XP_WORK (`# outputs=` takes precedence; none/null/- returns []; else infer from --out* args)."""
    raw = [str(x).strip() for x in (declared or ()) if str(x).strip()]
    if raw and all(x.lower() in _OUTPUTS_NONE for x in raw):
        return []
    outs = [r for r in (norm(x) for x in raw if x.lower() not in _OUTPUTS_NONE) if r]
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


# ------------------------------------------------------------------ Remote commands (fed via bash -s stdin)
OUTPUT_MTIME_SLOP_S = 5

SHA256 = 'H=sha256sum; command -v $H > /dev/null 2>&1 || H="shasum -a 256"'      # macOS up to 14 has only shasum
WRITTEN = 'written = lambda s: max(s.st_mtime, s.st_ctime)'                      # `cp -p`, `rsync -a` and `tar x` keep an old mtime


def manifest_script(items):
    """Build a remote manifest script for items: (key, base, rels[, allow_partial[, min_mtime[, strict_after[, every_file]]]]).
    rc=0 ok, 3=missing, 4=base missing, 6=failed the output freshness check. With strict_after, each path needs a file that is newer
    (every_file: all files have to be), and only those are counted."""
    import time as _time
    out = ['set -u', 'export LC_ALL=C', SHA256]
    for row in items:
        key, base, rels = row[0], row[1], row[2]
        allow_partial = bool(row[3]) if len(row) > 3 else False
        min_mtime = int(row[4]) if len(row) > 4 and row[4] else 0
        strict_after = float(row[5] or 0) if len(row) > 5 else 0
        every_file = bool(row[6]) if len(row) > 6 else False
        pats = ' '.join(rels)             # rels passed SAFE check ([\w.*/-]+); left unquoted so globs expand
        miss_cond = '[ -z "$L" ]' if allow_partial else '[ -n "$MISS" ] || [ -z "$L" ]'
        stale_check = ''
        if strict_after:
            # The hub and filesystem clocks can differ, and tar can truncate fractional seconds.
            oldest = strict_after - OUTPUT_MTIME_SLOP_S
            count = shlex.quote(
                f"import os, sys\n{WRITTEN}\n"
                "paths = set(os.fsdecode(sys.stdin.buffer.read()).split(chr(0))) - {''}\n"
                "new = {p for p in paths if written(os.stat(p)) >= float(sys.argv[1])}\n"
                "has = lambda r, files: any(p == r or p.startswith(r.rstrip('/') + '/') for p in files)\n"
                f"print(len(new), *(r for r in sys.argv[2:] if {'has(r, paths - new)' if every_file else 'not has(r, new)'}))\n"
            )
            stale_check = (
                f'X=$(find -L $L $F -print0 | python3 -c {count} {oldest!r} $L) || {{ echo "ITEM {key} $? - 0 0 -"; exit 0; }}\n'
                f'set -- $X; NEW=$1; shift\n'
                f'if [ $# -gt 0 ]; then echo "ITEM {key} 6 - 0 0 $(echo $* | tr \' \' \'|\')"; exit 0; fi\n'
            )
        elif min_mtime > 0:
            t_stamp = _time.strftime('%Y%m%d%H%M.%S', _time.gmtime(max(1, min_mtime - 1)))
            stale_cond = '[ -z "$FRESH" ]' if allow_partial else '[ -n "$STALE" ]'
            narrow_l = 'L="$FRESH"' if allow_partial else ':'
            tr_pipe = "tr ' ' '|'"
            stale_check = (
                f'TREF=$(mktemp /tmp/xk-mref.XXXXXX 2>/dev/null || mktemp -t xk-mref); '
                f'TZ=UTC0 touch -t {t_stamp} "$TREF" 2>/dev/null || {{ rm -f "$TREF"; TREF=""; }};\n'
                f'if [ -n "$TREF" ]; then\n'
                f'  FRESH=""; STALE=""\n'
                f'  for r in $L; do\n'
                f'    if [ -n "$(find -L "$r" $F -newer "$TREF" -print 2>/dev/null | head -n 1)" ]; then FRESH="$FRESH $r"; else STALE="$STALE $r"; fi\n'
                f'  done\n'
                f'  rm -f "$TREF"\n'
                f'  if {stale_cond}; then echo "ITEM {key} 6 - 0 0 $(echo $STALE | {tr_pipe})"; exit 0; fi\n'
                f'  {narrow_l}\n'
                f'fi\n'
            )
        out.append(f"""(
cd {qpath(base)} 2>/dev/null || {{ echo "ITEM {key} 4 - 0 0 -"; exit 0; }}
L=""; MISS=""
for r in {pats}; do if [ -e "$r" ]; then case " $L " in *" $r "*) ;; *) L="$L $r";; esac; else MISS="$MISS $r"; fi; done
if {miss_cond}; then echo "ITEM {key} 3 - 0 0 $(echo $MISS | tr ' ' '|')"; exit 0; fi
set -f; F="-type f -not -path */__pycache__/* -not -name *.pyc"
{stale_check}S=$(find -L $L $F -print0 | sort -z | xargs -0 -r $H | $H | cut -c1-64)
B=$(find -L $L $F -print0 | xargs -0 cat | wc -c | tr -d ' ')
N=${{NEW:-$(find -L $L $F -print0 | sort -zu | tr -cd '\\000' | wc -c | tr -d ' ')}}
echo "ITEM {key} 0 $S $B $N $(echo $L | tr ' ' '|')"
)""")
    return '\n'.join(out) + '\n'


def parse_manifest(text):
    res = {}
    for line in (text or '').splitlines():
        p = line.split()
        if len(p) >= 7 and p[0] == 'ITEM':
            rels = [] if p[6] == '-' else [x for x in p[6].split('|') if x]
            res[p[1]] = dict(rc=int(p[2]), sha=p[3] if p[3] != '-' else '', bytes=int(p[4]), files=int(p[5]), rels=rels)
    return res


# ------------------------------------------------------------------ Direct / shared-FS bypass commands
DIRECT_SSH_OPTS = ('BatchMode=yes', 'ConnectTimeout=15', 'ServerAliveInterval=15', 'ServerAliveCountMax=4',
                   'StrictHostKeyChecking=accept-new')
# Connection/auth errors: only checked when inner SSH fails (or outer SSH to client fails),
# so tar's "Cannot open: Permission denied" is not misclassified as an SSH auth error.
CONN_ERR = re.compile(r'Permission denied|Connection timed out|Operation timed out|Could not resolve|Connection refused|'
                      r'No route to host|Network is unreachable|Host key verification failed|Connection closed by|'
                      r'Connection reset by|kex_exchange_identification|ssh: connect to host')


def qrels(rels):
    """Format rels for shell commands: leave SAFE globs unquoted, shlex-quote anything else."""
    return ' '.join(r if SAFE.match(r) else shlex.quote(r) for r in rels)


def _needs_tar_list(rels):
    """Use a temporary file list when rels would risk hitting Linux MAX_ARG_STRLEN (E2BIG)."""
    return len(rels) > 150 or sum(len(r) + 1 for r in rels) > 24000


def _tar_c_parts(rels):
    """Return (setup_sh, tar_cmd, cleanup_sh, uses_list); use a temp manifest with `tar -T` for large lists."""
    if not _needs_tar_list(rels):
        return '', f'tar --format=pax -chf - --exclude=__pycache__ --exclude=*.pyc -- {qrels(rels)}', '', False
    eof = '__XK_TAR_' + os.urandom(6).hex() + '__'
    body = '\n'.join(str(r).replace('\n', '') for r in rels) + '\n'
    has_glob = any(any(c in str(r) for c in '*?[') for r in rels)
    if has_glob:
        setup = (f'XK_FL=$(mktemp /tmp/xk-tar-XXXXXX); XK_FR=$(mktemp /tmp/xk-tarr-XXXXXX)\n'
                 f"cat <<'{eof}' > \"$XK_FR\"\n{body}{eof}\n"
                 f'while IFS= read -r _p; do [ -n "$_p" ] || continue; for _m in $_p; do [ -e "$_m" ] && printf "%s\\n" "$_m"; done; done < "$XK_FR" > "$XK_FL"\n'
                 f'rm -f "$XK_FR"\n')
    else:
        setup = f'XK_FL=$(mktemp /tmp/xk-tar-XXXXXX)\ncat <<\'{eof}\' > "$XK_FL"\n{body}{eof}\n'
    return setup, 'tar --format=pax -chf - --exclude=__pycache__ --exclude=*.pyc -T "$XK_FL"', 'rm -f "$XK_FL"', True


def _untar_cmd(rels, keep=''):
    """The command that unpacks `rels` below the current directory.

    macOS tar does not unpack through a symlink. One leads from the workspace to a project on the machine that submits its jobs, so
    this starts behind the last symlink above `rels`."""
    above = [d for d in os.path.commonpath([os.path.dirname(r) for r in rels]).split('/') if d] if rels else []
    links = [shlex.quote('/'.join(above[:n])) for n in range(len(above), 0, -1)]
    if not links:
        return f'tar -xf -{keep}'
    find = ' el'.join(f'if [ -L {d} ]; then cd {d} && N=--strip-components={len(above) - i};' for i, d in enumerate(links))
    return f'(N=; {find} fi && tar -xf - $N{keep})'


def qpath(p):
    """Shell-quote a remote path while preserving ~/ expansion via $HOME."""
    p = str(p)
    return '"$HOME"/' + shlex.quote(p[2:]) if p.startswith('~/') else shlex.quote(p)


def pid_head(tag, role):
    """Record the shell's PGID to /tmp/<tag>.<role>.pid for timeout cleanup when PGID == SID (never kill sshd)."""
    return (f'PF=/tmp/{tag}.{role}.pid; PG=$(ps -o pgid= -p $$ 2>/dev/null | tr -d " "); '
            f'SI=$(ps -o sid= -p $$ 2>/dev/null | tr -d " "); '
            f'if [ -n "$PG" ] && [ "$PG" = "$SI" ]; then echo "$PG" > "$PF"; fi\n')


def counter_cmd(tag, bps=0):
    """Inline stdin->stdout byte counter emitting 'XKP <bytes>' every 2s to stderr (with optional bps rate limit)."""
    code = ('import sys,time\n'
            'i,o,e=sys.stdin.buffer,sys.stdout.buffer,sys.stderr\n'
            'L=float(sys.argv[1]);n=0;t=0.0;t0=time.time()\n'
            'while 1:\n'
            ' b=i.read1(262144)\n'
            ' if not b:break\n'
            ' o.write(b);n+=len(b)\n'
            ' if time.time()-t>=2:o.flush();e.write("XKP %d\\n"%n);e.flush();t=time.time()\n'
            ' if L>0:\n'
            '  g=n/L-(time.time()-t0)\n'
            '  if g>0:time.sleep(min(g,5.0))\n'
            'o.flush();e.write("XKP %d END\\n"%n);e.flush()\n')
    return f'python3 -u -c {shlex.quote(code)} {int(bps or 0)} {tag}'


_DELTA_TAR_CODE = r"""import io,json,math,os,re,struct,sys,tarfile
import numpy as np
M=b"XKTD\x01";DT={"uint8":1,"int8":1,"bool":1,"uint16":2,"int16":2,"float16":2,"bfloat16":2,"uint32":4,"int32":4,"float32":4};mode=sys.argv[1];idx_c={}
def enc_s(raw,items):
 mv=memoryview(raw);L=mv.nbytes;out=bytearray(mv);ops=[]
 for it in sorted(items,key=lambda r:int(r.get("offset",0))):
  o,nb=int(it.get("offset",0)),int(it.get("nbytes",0));esz=DT.get(str(it.get("dtype","")),0);sh=it.get("shape")
  if esz not in (1,2,4) or not isinstance(sh,(list,tuple)) or len(sh)<2:continue
  dm=[int(x) for x in sh]
  if any(x<=0 for x in dm) or max(dm)<8 or math.prod(dm)*esz!=nb or o<0 or o+nb>L:continue
  ud={1:np.uint8,2:np.uint16,4:np.uint32}[esz];ax=int(np.argmax(dm));u=np.frombuffer(mv[o:o+nb],dtype=ud).reshape(dm);d=u.copy()
  sc,sp=[slice(None)]*len(dm),[slice(None)]*len(dm);sc[ax],sp[ax]=slice(1,None),slice(0,-1);d[tuple(sc)]=u[tuple(sc)]-u[tuple(sp)]
  out[o:o+nb]=d.view(np.uint8).reshape(-1,esz).T.tobytes() if esz>1 else d.tobytes();ops.append([o,nb,esz,ax,dm])
 h=json.dumps({"orig_len":L,"ops":ops},separators=(",",":")).encode();return M+struct.pack("<I",len(h))+h+bytes(out)
def dec_s(blob):
 mv=memoryview(blob);hl=struct.unpack("<I",mv[5:9])[0];meta=json.loads(mv[9:9+hl].tobytes().decode());buf=bytearray(mv[9+hl:])
 for o,nb,esz,ax,dm in meta["ops"]:
  ud={1:np.uint8,2:np.uint16,4:np.uint32}[int(esz)];sl=memoryview(buf)[o:o+nb]
  d=np.frombuffer(sl,dtype=np.uint8).reshape(esz,-1).T.copy().view(ud).reshape(dm) if esz>1 else np.frombuffer(sl,dtype=ud).reshape(dm)
  buf[o:o+nb]=np.cumsum(d,axis=int(ax),dtype=ud).tobytes()
 return bytes(buf)
with tarfile.open(fileobj=sys.stdin.buffer,mode="r|") as tin,tarfile.open(fileobj=sys.stdout.buffer,mode="w|") as tout:
 for ti in tin:
  f=tin.extractfile(ti) if ti.isfile() else None
  if f is None:tout.addfile(ti);continue
  raw=f.read()
  if mode=="enc" and re.search(r"(^|/)shard-\d{5}\.bin$",ti.name):
   dn=os.path.dirname(ti.name) or ".";ip=os.path.join(dn,"index.json")
   if ip not in idx_c:
    try:
     doc=json.load(open(ip,"rb"));bs={}
     for x in doc.get("items") or []:bs.setdefault(int(x["shard"]),[]).append(x)
     idx_c[ip]=({s["file"]:i for i,s in enumerate(doc.get("shards") or [])},bs)
    except Exception:idx_c[ip]=({}, {})
   sf,bs=idx_c[ip];bn=os.path.basename(ti.name)
   if bn in sf:
    raw=enc_s(raw,bs.get(sf[bn],[]));ti.name=ti.name+".__xktd__";ti.size=len(raw)
  elif mode=="dec" and ti.name.endswith(".__xktd__") and raw[:5]==M:
   raw=dec_s(raw);ti.name=ti.name[:-9];ti.size=len(raw)
  tout.addfile(ti,io.BytesIO(raw))
"""


def delta_tar_cmd(mode, py='python3'):
    return f'{shlex.quote(py)} -c {shlex.quote(_DELTA_TAR_CODE)} {mode}'


PS_TAIL = ('S=("${PIPESTATUS[@]}"); echo "XKD_PS ${S[*]}" >&2\n'
           'for s in "${S[@]}"; do [ "$s" = 0 ] || exit "$s"; done; exit 0\n')


def direct_kill_script(tag):
    """Kill all processes for a direct transfer tag on a host (PGID TERM -> 2s -> KILL, then pkill -f fallback)."""
    pat = f'[{tag[0]}]{tag[1:]}'
    return (f'for f in /tmp/{tag}.*.pid; do [ -s "$f" ] || continue; p=$(cat "$f"); '
            f'case "$p" in ""|*[!0-9]*|0|1) continue;; esac; kill -TERM -- "-$p" 2>/dev/null; done\n'
            f'sleep 2\n'
            f'for f in /tmp/{tag}.*.pid; do [ -e "$f" ] || continue; p=$(cat "$f" 2>/dev/null); '
            f'case "$p" in ""|*[!0-9]*|0|1) ;; *) kill -KILL -- "-$p" 2>/dev/null;; esac; rm -f "$f"; done\n'
            f'pkill -KILL -f "{pat}" 2>/dev/null; true\n')


def aside_script(base, rels, ts):
    """Move existing differing destination paths aside to <rel>.pre-xk-<ts> without deleting anything."""
    q = ' '.join(shlex.quote(r) for r in rels)
    return (f'set -eu\nmkdir -p {qpath(base)}\ncd {qpath(base)}\n'
            f'for r in {q}; do if [ -e "$r" ] || [ -L "$r" ]; then mv "$r" "$r.pre-xk-{ts}"; echo "ASIDE $r"; fi; done\n')


def remote_wrap_cmd(cmd: str, timeout: float, tag: str) -> str:
    """Wrap remote SSH commands in a bounded timeout process group writing /tmp/<tag>.pgid.
    Preserves stdin/stdout untouched for bash -s and binary tar/zstd streams."""
    t_sec = max(5, int(math.ceil(float(timeout or 600))) + 5)
    inner = (
        'PF="/tmp/$0.pgid"; '
        'PG=$(ps -o pgid= -p $$ </dev/null 2>/dev/null | tr -d " "); '
        'SI=$(ps -o sid= -p $$ </dev/null 2>/dev/null | tr -d " "); '
        'case "$PG" in ""|*[!0-9]*|0|1) ;; *) '
        'if [ "$PG" = "$PPID" ] || [ "$PG" = "$$" ] || [ "$PG" = "$SI" ]; then printf "%s\\n" "$PG" > "$PF"; fi;; esac; '
        'trap \'rm -f "$PF"\' EXIT\n'
        + cmd
    )
    from .remote_exec import bounded_command
    return bounded_command(f'export XK_RTOK={shlex.quote(tag)}\n' + inner, t_sec,
                           tag=tag, kill_after=30)



def remote_reap_script(tag: str) -> str:
    """Reap timed-out or stalled remote commands owned by our UID matching the tag/PGID."""
    pat = f'[{tag[0]}]{tag[1:]}'
    q_pf = shlex.quote(f'/tmp/{tag}.pgid')
    return (
        f'u=$(id -u); pf={q_pf}; pg=""\n'
        'if [ -s "$pf" ]; then pg=$(tr -d " \\n\\r" < "$pf" 2>/dev/null || true); fi\n'
        'case "$pg" in ""|*[!0-9]*|0|1) pg="";; esac\n'
        'if [ -n "$pg" ]; then pkill -TERM -u "$u" -g "$pg" . 2>/dev/null || kill -TERM -"$pg" 2>/dev/null || true; fi\n'
        f'pkill -TERM -u "$u" -f "{pat}" 2>/dev/null || true\n'
        'for _i in 1 2 3 4 5 6; do\n'
        '  alive=0\n'
        '  if [ -n "$pg" ] && kill -0 -"$pg" 2>/dev/null; then alive=1; fi\n'
        f'  if pgrep -u "$u" -f "{pat}" >/dev/null 2>&1; then alive=1; fi\n'
        '  [ "$alive" = 0 ] && break\n'
        '  sleep 0.25\n'
        'done\n'
        'if [ -n "$pg" ]; then pkill -KILL -u "$u" -g "$pg" . 2>/dev/null || kill -KILL -"$pg" 2>/dev/null || true; fi\n'
        f'pkill -KILL -u "$u" -f "{pat}" 2>/dev/null || true\n'
        'rm -f "$pf" 2>/dev/null || true\n'
    )


# ------------------------------------------------------------------ Runner
class Runner:
    """Subprocess/SSH runner (BatchMode) with rate-limited pipe(). It uses a connection that the user's terminals share (ControlMaster) only for
    servers that refuse one of its own, as cluster._ssh does.
    Each child runs in its own session so aborts kill the whole process group (SIGTERM -> 3s -> SIGKILL)."""
    SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', '-o', 'LogLevel=ERROR', '-o', 'ClearAllForwardings=yes',
           '-o', 'ServerAliveInterval=30']

    stall_s = float(os.environ.get('XK_RELAY_STALL_S', '300'))   # Abort stalled pipes with no bytes for this long (0 disables)
    ssh_pace_s = float(os.environ.get('XK_SSH_PACE_S', '0.5'))
    _pace_lock = threading.Lock()
    _pace_last: dict[str, float] = {}
    use_shared: set[str] = set()

    def argv(self, alias, cmd='bash -s'):
        return ['bash', '-c', cmd] if not alias else [*self.SSH, alias, cmd]

    def _pace_ssh(self, argv):
        if not argv or argv[0] != 'ssh' or self.ssh_pace_s <= 0 or len(argv) < 2:
            return
        alias = argv[-2]
        gate = alias.split('-', 1)[0] if re.search(r'-(h200|nas)$', alias) else alias
        with self._pace_lock:
            now = time.monotonic()
            wait = self.ssh_pace_s - (now - self._pace_last.get(gate, 0.0))
            if wait > 0:
                time.sleep(min(wait, 2.0))
            self._pace_last[gate] = time.monotonic()

    def _spawn(self, argv, stdin, env=None):
        self._pace_ssh(argv)
        if not argv or argv[0] != 'ssh':
            run_env = dict(os.environ if env is None else env)
            local_bin = os.path.expanduser('~/.local/bin')
            cur_path = run_env.get('PATH', '')
            if local_bin and local_bin not in cur_path.split(os.pathsep):
                run_env['PATH'] = f'{local_bin}{os.pathsep}{cur_path}' if cur_path else local_bin
            env = run_env
        return subprocess.Popen(argv, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=env, start_new_session=True)

    def _killpg(self, p):
        try:
            pgid = os.getpgid(p.pid)
            os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, OSError):
            return
        for _ in range(30):                       # Wait up to 3s for graceful exit
            if p.poll() is not None:
                return
            time.sleep(0.1)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass

    def _prepare_ssh(self, argv, timeout):
        if argv and argv[0] == 'ssh' and len(argv) >= 3:
            tag = 'xkr-' + os.urandom(6).hex()
            *ssh, alias, cmd = argv
            return [*ssh, *self._own(alias), alias, remote_wrap_cmd(cmd, timeout, tag)], alias, tag
        return argv, '', ''

    def _own(self, alias):
        return () if alias in self.use_shared else _OWN

    @staticmethod
    def _close_pipes(p):
        for f in (p.stdin, p.stdout, p.stderr):
            if f is not None:
                try:
                    f.close()
                except OSError:
                    pass

    def _reap_remote(self, alias, tag):
        """Best-effort remote process-group cleanup after local timeout/stall (scoped to current UID and tag, <=15s)."""
        if not alias or not tag:
            return
        from .remote_exec import bounded_command
        cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', *self._own(alias), alias, bounded_command('bash -s', 12)]
        try:
            p = self._spawn(cmd, subprocess.PIPE)
        except OSError:
            return
        try:
            p.communicate(input=remote_reap_script(tag).encode(), timeout=15)
        except subprocess.TimeoutExpired:
            self._killpg(p)
        except OSError:
            pass
        finally:
            self._close_pipes(p)

    def run(self, argv, input=None, timeout=600, env=None):
        is_ssh = bool(argv and argv[0] == 'ssh')
        max_tries = 3 if is_ssh else 1
        for attempt in range(1, max_tries + 1):
            t0 = time.monotonic()
            w_argv, alias, tag = self._prepare_ssh(argv, timeout)
            try:
                p = self._spawn(w_argv, subprocess.PIPE if input is not None else None, env=env)
            except OSError as e:
                return -1, '', repr(e)[:300]
            try:
                out, err = p.communicate(input=input.encode() if input is not None else None, timeout=timeout)
                rc = p.returncode
                err_s = err.decode(errors='replace')[-800:]
                if rc == 255 and _DENIED.search(err_s):      # again at once would only bring the server closer to locking us out
                    if alias in self.use_shared or _shared('ssh', 'check', alias):
                        return rc, '', err_s
                    self.use_shared.add(alias)
                    return self.run(argv, input, timeout, env)
                if (rc == 255 and attempt < max_tries and (time.monotonic() - t0) < min(30.0, timeout * 0.5)
                        and (CONN_ERR.search(err_s) or '198.18.' in err_s)):
                    time.sleep(0.8 * attempt)
                    continue
                return rc, out.decode(errors='replace'), err_s
            except subprocess.TimeoutExpired:
                self._killpg(p)
                self._close_pipes(p)
                self._reap_remote(alias, tag)
                return -9, '', f'timeout after {timeout}s'

    def pipe(self, src_argv, dst_argv, bps, timeout, src_input=None, dst_input_prefix=None, env=None):
        """Stream src stdout -> dst stdin with optional bps cap; kills both process groups and reaps remotes on abort."""
        t0, n = time.time(), 0
        w_src, s_alias, s_tag = self._prepare_ssh(src_argv, timeout)
        w_dst, d_alias, d_tag = self._prepare_ssh(dst_argv, timeout)
        try:
            src = self._spawn(w_src, subprocess.PIPE if src_input else subprocess.DEVNULL, env=env)
            dst = self._spawn(w_dst, subprocess.PIPE)
        except OSError as e:
            return -1, 0, 0.0, repr(e)[:300]
        if src_input:
            threading.Thread(target=lambda: (src.stdin.write(src_input.encode()), src.stdin.close()), daemon=True).start()
        err = ''
        prog, stalled, fin = [time.time()], [], threading.Event()

        def watchdog():                  # Abort hung SSH pipes that stop making byte progress
            while not fin.wait(min(10.0, max(0.2, self.stall_s / 3 if self.stall_s else 10.0))):
                if self.stall_s and time.time() - prog[0] > self.stall_s:
                    stalled.append(time.time() - prog[0])
                    self._killpg(src); self._killpg(dst)
                    return
        threading.Thread(target=watchdog, daemon=True).start()
        try:
            if dst_input_prefix:
                dst.stdin.write(dst_input_prefix.encode())
            while True:
                if time.time() - t0 > timeout:
                    err = f'timeout after {timeout}s'
                    break
                b = src.stdout.read1(1 << 18) if hasattr(src.stdout, 'read1') else src.stdout.read(1 << 18)
                if not b:
                    break
                dst.stdin.write(b)
                n += len(b)
                prog[0] = time.time()
                if bps and bps > 0:              # Token bucket: keep cumulative bytes <= bps * elapsed
                    lag = n / bps - (time.time() - t0)
                    if lag > 0:
                        time.sleep(min(lag, 5.0))
        except (BrokenPipeError, OSError) as e:
            err = err or repr(e)[:200]
        finally:
            fin.set()
            try:
                dst.stdin.close()
            except OSError:
                pass
        need_remote_reap = bool(stalled) or ('timeout' in (err or ''))
        if stalled:
            err = f'stall: no progress for {stalled[0]:.0f}s ({n} B transferred); aborted for retry'
        if err:
            self._killpg(src); self._killpg(dst)
            try:
                src.wait(timeout=10); dst.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        else:
            try:
                # Source finished; destination unpack/flush should not hang beyond stall_s
                rd = dst.wait(timeout=max(60, min(timeout - (time.time() - t0), self.stall_s or float('inf'))))
                rs = src.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self._killpg(src); self._killpg(dst)
                need_remote_reap = True
                rd = rs = -9
                err = err or 'timeout waiting for ssh to exit'
            if not err and (rs or rd):
                err = f'rc src={rs} dst={rd}: {src.stderr.read().decode(errors="replace")[-300:]} | {dst.stderr.read().decode(errors="replace")[-300:]}'
        if need_remote_reap:
            self._reap_remote(s_alias, s_tag)
            self._reap_remote(d_alias, d_tag)
        for f in (src.stdout, src.stderr, dst.stdout, dst.stderr):
            try:
                f.close()
            except OSError:
                pass
        return (0 if not err else 1), n, time.time() - t0, err

    def direct(self, argv, timeout, input=None):
        """Run a bypass transfer on a client host, monitoring 'XKP <n>' progress on stderr.
        Aborts and reaps on stall_s without progress or total timeout. Returns dict(rc, bytes, secs, err, stalled, timeout, ps)."""
        t0 = time.time()
        w_argv, alias, rtag = self._prepare_ssh(argv, timeout)
        try:
            p = self._spawn(w_argv, subprocess.PIPE if input is not None else subprocess.DEVNULL)
        except OSError as e:
            return dict(rc=-1, bytes=0, secs=0.0, err=repr(e)[:300], stalled=0.0, timeout=False, ps=None)
        if input is not None:
            def _feed():
                try:
                    p.stdin.write(input.encode() if isinstance(input, str) else input)
                    p.stdin.close()
                except OSError:
                    pass
            threading.Thread(target=_feed, daemon=True).start()
        st = dict(n=0, t=time.time(), end=None, ps=None)
        tail = []

        def reader():
            for raw in iter(p.stderr.readline, b''):
                line = raw.decode(errors='replace').rstrip('\r\n')
                if line.startswith('XKP '):
                    parts = line.split()
                    try:
                        v = int(parts[1])
                    except (IndexError, ValueError):
                        continue
                    if v > st['n']:
                        st['n'], st['t'] = v, time.time()
                    if 'END' in parts[2:]:
                        st['end'] = time.time()
                elif line.startswith('XKD_PS '):
                    st['ps'] = [int(x) for x in line.split()[1:] if x.lstrip('-').isdigit()]
                else:
                    tail.append(line)
                    del tail[:-40]
        th = threading.Thread(target=reader, daemon=True)
        th.start()
        threading.Thread(target=lambda: p.stdout.read(), daemon=True).start()   # Drain stdout to prevent blocking
        stalled, tmo = 0.0, False
        step = min(1.0, max(0.05, (self.stall_s or 10.0) / 10))
        while p.poll() is None:
            time.sleep(step)
            now = time.time()
            if now - t0 > timeout:
                tmo = True
                break
            if st['end'] is not None:                # Payload finished; cap remote finalization wait to max(60, stall_s)
                if now - st['end'] > max(60.0, self.stall_s or 0.0):
                    stalled = now - st['t']
                    break
            elif self.stall_s and now - st['t'] > self.stall_s:
                stalled = now - st['t']
                break
        if p.poll() is None:
            self._killpg(p)
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        if stalled or tmo:
            self._reap_remote(alias, rtag)
        th.join(timeout=5)
        for f in (p.stdout, p.stderr):
            try:
                f.close()
            except OSError:
                pass
        err = '\n'.join(tail)[-800:]
        if stalled:
            err = f'stall: no progress for {stalled:.0f}s ({st["n"]} B transferred); aborted | {err[-300:]}'
        elif tmo:
            err = f'timeout after {timeout}s | {err[-300:]}'
        rc = p.returncode if p.returncode is not None else -9
        return dict(rc=rc if not (stalled or tmo) else (rc or -9), bytes=st['n'], secs=time.time() - t0, err=err,
                    stalled=stalled, timeout=tmo, ps=st['ps'])


# ------------------------------------------------------------------ Relay coordinator

SMALL_BYTES = 64 * 2**20
URGENT_PURPOSES = ('stage', 'manual')


def job_order(job):
    if job.get('purpose') in URGENT_PURPOSES or job.get('kind') == 'env':
        urgent = 0
    elif job.get('purpose') == 'drive_archive' or job.get('kind') == 'drive_push':
        urgent = 2
    else:
        urgent = 1
    b = job.get('bytes')
    small = 0 if job.get('kind') == 'measure' or (b is not None and b < SMALL_BYTES) else 1
    return (urgent, small, job.get('t_submit', 0.0))


class Relay:
    direct, shared = {}, {}                                  # Class defaults so partially constructed test instances can still pump()
    eph, via_drive, drive_hub, local_pools = {}, frozenset(), False, frozenset({'pool:hub'})

    def __init__(self, cfg, runner=None, deliver=None, xk_dir=None, clock=time.time):
        rc = dict(cfg.get('relay') or {})
        self.cfg, self.rc, self.clock = cfg, rc, clock
        self.enabled = bool(cfg.get('relay')) and bool(rc.get('enabled', True))     # Disabled if hub.json has no relay section
        self.inline = bool(rc.get('inline', False))          # Synchronous execution in pump() for tests
        self.hub_host = rc.get('hub_host')
        self._link_stats_cache = (float('-inf'), {})
        self.block_reason = ''
        # Fail closed if relay is initialized on a host other than configured hub_host,
        # preventing relay traffic from hairpinning through an unintended caller host.
        if self.hub_host and not self.inline and socket.gethostname() != self.hub_host:
            self.enabled = False
            self.block_reason = f'relay must run on hub host {self.hub_host}; this host is {socket.gethostname()} (disabled)'
        self.runner = runner or Runner()
        self.deliver = deliver or (lambda job: None)
        self.xk_dir = xk_dir or os.path.dirname(os.path.abspath(__file__))
        self.max_link = int(rc.get('max_per_link', 2))
        self.max_total = int(rc.get('max_total', 2))
        self.express_max = int(rc.get('express_max', 2))     # Extra slots for measure/small transfers when full
        self.link_max = dict(rc.get('link_max', {}))         # "pool:X" or "src->dst" -> concurrency cap
        self.link_bps = dict(rc.get('link_bps', {}))         # "pool:X" or "src->dst" -> bytes/s cap
        self.default_bps = float(rc.get('default_bps', 4e6))
        self.max_dataset_bytes = float(rc.get('max_dataset_bytes', 5e9))
        self.max_static_bytes = float(rc.get('max_static_bytes', 2e9))
        self.env_bytes = float(rc.get('env_bytes', 3e9))     # Nominal size used by solver to estimate env build time
        self.timeout_s = float(rc.get('timeout_s', 6 * 3600))
        self.env_timeout_s = float(rc.get('env_timeout_s', 3 * 3600))
        self.envs_src = os.path.expanduser(rc.get('envs_src') or os.path.join(os.path.dirname(self.xk_dir), 'envs'))
        self.drive = dict(remote=rc.get('drive_remote', 'gdrive-own'),
                          rclone=rc.get('rclone', 'rclone'),
                          conf=os.path.expanduser(rc.get('rclone_conf', '~/.config/rclone/rclone.conf')),
                          proxy=rc.get('drive_proxy', 'http://127.0.0.1:18443'),
                          dst=dict(rc.get('rclone_on', {})))  # pool -> {"rclone": bin, "conf": config_path}
        # Ephemeral Drive configs for hosts that should not store long-lived refresh tokens:
        # pool -> {"rclone": bin, "conf": temp_conf_path, "env": {...}, "tmp": drive_tmp_dir}
        self.eph = dict(rc.get('drive_ephemeral', {}))
        self.via_drive = set(rc.get('via_drive', list(self.eph)))
        self._eph_until = {}
        # Drive hub mode: when both ends can run rclone and no direct/shared bypass exists,
        # upload directly from source to Drive and download directly on destination.
        from . import cluster as _cl
        self.drive_hub = bool(rc.get('drive_hub', False))
        self.local_pools = set(rc.get('local_pools') or _cl.local_pools())
        self.pools = self.load_pools(cfg, rc)
        self.bw_path = os.path.expanduser(rc.get('bw_file', '~/.xkernel/relay_bw.json')) if not self.inline else None
        self.bw = {}
        if self.bw_path:
            try:
                with open(self.bw_path) as f:
                    self.bw = {k: float(v) for k, v in json.load(f).items()}
            except (OSError, ValueError):
                self.bw = {}
        self.codec = {}                                      # pool -> 'zstd' | 'gzip'
        self.lock = threading.Lock()
        self.pending, self.running = {}, {}                  # key -> job
        self.degrade_s = float(rc.get('direct_degrade_s', 1800))
        self.direct_default_bps = float(rc.get('direct_default_bps', 50e6))   # Nominal solver rate for unthrottled bypass routes
        self.direct, self.direct_pairs, self.shared, self.route_errors = {}, {}, {}, []
        self.direct_bad = {}                                 # route key -> (degraded_until_ts, reason)
        self._proxy_cache = {}                               # proxy_url -> (ts, usable)
        self.drive_gate = None                               # () -> (allowed, max_slots, ext_used)
        self.on_drive_rate_limit = None                      # (src, err, now) -> None
        self._load_routes(rc)

    # -------------------------------------------------------------- Direct / shared-FS bypass routes
    # Optional keys in hub.json `relay`:
    #   "direct": {
    #     "pool:A->pool:B":  {"client": "src"|"dst"|"pool:X", "target": "-p 2200 user@host",
    #                         "key": "~/.ssh/xk_direct", "bps": 0, "max": 2, "opts": [...]},
    #     "pool:A<->pool:B": {"client": "pool:A", ...}
    #   }
    #   `client` initiates SSH (client==dst pulls; client==src pushes); `max` is separate from max_total/link_max.
    #   "shared_fs": [{"pools": ["pool:gpu-cluster", "pool:gpu-node-c"], "prefix": "/storage/shared/",
    #                  "run_on": "pool:gpu-node-c", "max": 2}]
    #   Shared-FS pools under the same prefix copy locally via tar | tar on `run_on`.
    #   Connection/auth errors degrade the route for `direct_degrade_s` and fall back to hub relay;
    #   SHA mismatches fail normally without fallback.
    def _load_routes(self, rc):
        for k, v in (rc.get('direct') or {}).items():
            if k.startswith('_') or not isinstance(v, dict):
                continue
            both = '<->' in k
            a, _, b = k.partition('<->' if both else '->')
            a, b = a.strip(), b.strip()
            c = v.get('client')
            cp = {'src': a, 'dst': b}.get(c) if not both else None
            cp = cp or (c if c in (a, b) else None)
            if not (a and b and a != b and cp and v.get('target') and v.get('key')):
                self.route_errors.append(f'direct {k}: requires A->B or A<->B, client (src/dst/endpoint pool), target, and key')
                continue
            self.direct[k] = dict(v, client_pool=cp, max=int(v.get('max', 2)), bps=float(v.get('bps') or 0))
            for pair in ([(a, b), (b, a)] if both else [(a, b)]):
                self.direct_pairs[pair] = k
        for i, g in enumerate(rc.get('shared_fs') or []):
            pools, pre, on = list(g.get('pools') or []), str(g.get('prefix') or ''), g.get('run_on')
            if len(pools) < 2 or not pre.startswith('/') or on not in pools:
                self.route_errors.append(f'shared_fs[{i}]: requires >=2 pools, absolute prefix, and run_on in pools')
                continue
            self.shared['shared:' + '+'.join(pools)] = dict(g, pools=pools, prefix=pre.rstrip('/') + '/', run_on=on,
                                                            max=int(g.get('max', 2)), bps=float(g.get('bps') or 0))

    def degraded(self, rkey):
        b = self.direct_bad.get(rkey)
        return bool(b) and b[0] > self.clock()

    def degrade(self, rkey, why):
        self.direct_bad[rkey] = (self.clock() + self.degrade_s, str(why)[:300])

    @staticmethod
    def _under(path, prefix):
        p = os.path.normpath(str(path or '')) + '/'
        return bool(path) and p.startswith(prefix)

    def _bases(self, job):
        return (job.get('src_base') or self.base(job['src'], job.get('root', 'work')),
                job.get('dst_base') or self.base(job['dst'], job.get('root', 'work')))

    def route_for(self, src, dst, sb=None, db=None, active=True):
        """Return bypass route ('shared'|'direct', key, cfg) for src->dst, or None to relay via hub.
        When active=True, skips degraded routes. Both endpoints must be reachable from the hub for control/verification."""
        if not (self.direct or self.shared) or src == dst or not (self.reachable(src) and self.reachable(dst)):
            return None
        sb = sb if sb is not None else self.base(src, 'work')
        db = db if db is not None else self.base(dst, 'work')
        for k, g in self.shared.items():
            if src in g['pools'] and dst in g['pools'] and self._under(sb, g['prefix']) and self._under(db, g['prefix']) \
                    and self.reachable(g['run_on']) and not (active and self.degraded(k)):
                return ('shared', k, g)
        k = self.direct_pairs.get((src, dst))
        if k and not (active and self.degraded(k)):
            return ('direct', k, self.direct[k])
        return None

    def job_route(self, job):
        if not (self.direct or self.shared) or job.get('kind') != 'copy' or job.get('_no_direct') \
                or not job.get('src') or not job.get('dst'):
            return None
        sb, db = self._bases(job)
        route = self.route_for(job['src'], job['dst'], sb, db)
        if route and route[0] == 'direct' and self.hub_drive_job(job):
            link = self._measured_link(job['src'], job['dst'])
            if link['matched'] and link['slow'] and int(job.get('bytes') or 0) >= 2**20:
                return None
        return route

    def _measured_link(self, src, dst):
        now = self.clock()
        read_at, stats = getattr(self, '_link_stats_cache', (float('-inf'), {}))
        if now - read_at >= 60:
            stats = _transfer.load_link_stats(self.rc.get('runstats_file'))
            self._link_stats_cache = (now, stats)
        aliases = [self.pools[p].get('ssh') or self.hub_host or p for p in (src, dst)]
        return _transfer.estimate_link(*aliases, stats, hub_cfg=self.cfg,
                                       fallback_pools=dict(zip(aliases, (src, dst))))

    def direct_status(self):
        """Return bypass route config, active count, degradation state, and observed bandwidth for diagnostics."""
        now, out = self.clock(), {}
        with self.lock:
            run = [j.get('_route') for j in self.running.values() if j.get('_route')]
        for k, r in list(self.direct.items()) + list(self.shared.items()):
            bad = self.direct_bad.get(k)
            kind = 'shared' if k in self.shared else 'direct'
            pairs = ([f'{a}->{b}' for (a, b), kk in self.direct_pairs.items() if kk == k] if kind == 'direct' else
                     [f'{a}->{b}' for a in r['pools'] for b in r['pools'] if a != b])
            out[k] = dict(kind=kind, client=r.get('client_pool') or r.get('run_on'), max=r['max'], bps=r['bps'] or None,
                          running=run.count(k), degraded=bool(bad and bad[0] > now),
                          degraded_until=round(bad[0]) if bad and bad[0] > now else None,
                          reason=bad[1] if bad and bad[0] > now else '',
                          bw={p: self.bw.get(f'{p}@{kind}') for p in pairs if self.bw.get(f'{p}@{kind}')})
        if self.route_errors:
            out['_errors'] = list(self.route_errors)
        return out

    # -------------------------------------------------------------- Pool -> host directories
    def load_pools(self, cfg, rc):
        """Build pool -> {ssh, work, data} from hub.json pools, agent_configs/*.json, and relay.pool_dirs overrides."""
        pools = {}
        acdir = os.path.expanduser(rc.get('agent_configs') or os.path.join(self.xk_dir, 'deploy', 'agent_configs'))
        try:
            names = sorted(os.listdir(acdir))
        except OSError:
            names = []
        local = set(rc.get('local_pools', ['pool:hub']))
        for n in names:
            if not n.endswith('.json'):
                continue
            try:
                with open(os.path.join(acdir, n)) as f:
                    ac = json.load(f)
            except (OSError, ValueError):
                continue
            pool = ac.get('pool')
            if not pool or pool == 'pool:drive' or ac.get('exec_wrapper'):
                continue
            d = pools.setdefault(pool, {})
            d.setdefault('work', ac.get('work'))
            d.setdefault('data', (ac.get('env') or {}).get('XP_DATA'))
            for sp in ac.get('shared_pools') or []:          # Shared pools inherit XP_DATA from the hosting agent config
                pools.setdefault(sp, {}).setdefault('data', (ac.get('env') or {}).get('XP_DATA'))
        for pool, v in (cfg.get('pools') or {}).items():
            d = pools.setdefault(pool, {})
            d['ssh'] = v.get('ssh', '')
            d.update({k: v[k] if d['ssh'] else os.path.expanduser(v[k]) for k in ('work', 'data') if v.get(k)})
        for pool, v in (rc.get('pool_dirs') or {}).items():
            pools.setdefault(pool, {}).update(v)
        for pool, d in pools.items():
            if 'ssh' not in d:
                d['ssh'] = '' if pool in local else None      # None means unreachable
        return pools

    def reachable(self, pool):
        d = self.pools.get(pool) or {}
        return self.enabled and d.get('ssh') is not None and bool(d.get('work') or d.get('data'))

    def base(self, pool, root):
        d = self.pools.get(pool) or {}
        return d.get('work') if root == 'work' else d.get('data')

    # -------------------------------------------------------------- Link limits and bandwidth table
    def _lim(self, table, src, dst, default):
        for k in (f'{src}->{dst}', dst, src):
            if k in table:
                return table[k]
        return default

    def hub_bps_cap(self, src, dst):
        """Return bandwidth cap (bytes/s) when relaying through the hub host."""
        return float(self._lim(self.link_bps, src, dst, self.default_bps))

    def link_bps_cap(self, src, dst):
        """Return effective bandwidth cap for src->dst (bypass route cap if active, else hub relay cap)."""
        r = self.route_for(src, dst) if src != 'pool:drive' else None
        if r:
            return float(r[2]['bps'] or self.direct_default_bps)
        return self.hub_bps_cap(src, dst)

    def bw_table(self):
        """Build "src->dst" -> bytes/s table for the solver (observed EWMA preferred over configured caps).
        Also publishes "src->dst@direct" / "@shared" entries for diagnostics and ETA display."""
        out = {}
        pools = [p for p in self.pools if self.reachable(p)]
        for s in pools + ['pool:drive']:
            for d in pools:
                if s == d:
                    continue
                k = f'{s}->{d}'
                r = self.route_for(s, d, active=False) if s != 'pool:drive' else None
                if r:
                    out[f'{k}@{r[0]}'] = self.bw.get(f'{k}@{r[0]}') or float(r[2]['bps'] or self.direct_default_bps)
                    if not self.degraded(r[1]):
                        out[k] = out[f'{k}@{r[0]}']
                        continue
                out[k] = self.bw.get(k) or self.hub_bps_cap(s, d)
        return out

    def observe_bw(self, src, dst, nbytes, secs, route=None):
        """Record observed transfer bandwidth via EWMA, keeping @direct/@shared bypass stats separate from hub relay."""
        if nbytes <= 0 or secs <= 0:
            return
        k, v = f'{src}->{dst}' + (f'@{route}' if route in ('direct', 'shared') else ''), nbytes / secs
        self.bw[k] = round(v if k not in self.bw else 0.7 * self.bw[k] + 0.3 * v, 1)
        if self.bw_path:
            try:
                tmp = self.bw_path + '.tmp'
                with open(tmp, 'w') as f:
                    json.dump(self.bw, f, indent=1)
                os.replace(tmp, self.bw_path)
            except OSError:
                pass

    # -------------------------------------------------------------- Queue
    def busy(self, key):
        return key in self.pending or key in self.running

    def submit(self, job):
        """Enqueue a relay job (deduplicated by key; measure jobs batch per pool)."""
        if not self.enabled:
            return False
        with self.lock:
            if job['kind'] == 'measure':
                key = ('measure', job['pool'])
                b = self.pending.get(key)
                if b is None:
                    b = self.pending[key] = dict(kind='measure', key=key, pool=job['pool'], items={}, t_submit=self.clock())
                run = (self.running.get(key) or {}).get('items') or {}
                for it in job['items']:
                    if it['aid'] not in run:              # Skip items already being measured
                        b['items'][it['aid']] = it
                return True
            if job['key'] in self.pending or job['key'] in self.running:
                cur = self.pending.get(job['key'])
                if cur is not None and job.get('purpose') in URGENT_PURPOSES and cur.get('purpose') not in URGENT_PURPOSES:
                    cur['purpose'] = job['purpose']   # Promote queued sync to urgent when needed by a pending task
                return False
            job['t_submit'] = self.clock()
            self.pending[job['key']] = job
            return True

    _REMOTE_DRIVE_BAD_RE = re.compile(
        r'198\.18\.|proxyconnect|Connection refused|Connection closed by|Connection reset by|'
        r'TLS handshake|dial tcp 127\.0\.0\.1:|oauth2|token expired|invalid_grant|'
        r'fatal error:|SIGSEGV|SIGABRT|runtime:\s+failed|\brdx\s+0x|\brsp\s+0x|'
        r'automated queries|429\s+too\s+many|http\s+error\s+429|too\s+many\s+requests|unusual\s+traffic',
        re.I,
    )
    _GO_CRASH_RE = re.compile(
        r'fatal error:|panic:|SIGSEGV|SIGABRT|runtime:\s+(?:failed|out of memory|throw)|'
        r'^\s*(?:r(?:ax|bx|cx|dx|di|si|bp|sp|8|9|1[0-5])|rip|eflags)\s+0x[0-9a-f]+',
        re.I | re.M,
    )
    _REG_LINE_RE = re.compile(
        r'^\s*(?:(?:r(?:ax|bx|cx|dx|di|si|bp|sp|8|9|1[0-5])|rip|eflags|cs|fs|gs)\s+0x[0-9a-f]+|0x[0-9a-f]{6,})\s*$',
        re.I,
    )
    _EGRESS_429_RE = re.compile(
        r'automated\s+queries|we.?re\s+sorry.*automated|unusual\s+traffic|'
        r'(?:429|too\s+many\s+requests).*(?:sorry|automated|google|captcha|abuse)|'
        r'http\s+error\s+429|429\s+too\s+many\s+requests',
        re.I | re.S,
    )

    @classmethod
    def summarize_rclone_err(cls, err, max_len=240):
        """Convert raw Go/rclone register dumps into a readable node_fault headline instead of hex registers."""
        txt = str(err or '').strip()
        if not txt:
            return ''
        if cls._GO_CRASH_RE.search(txt):
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            head = [ln for ln in lines if re.search(r'fatal error:|panic:|SIGSEGV|SIGABRT|runtime:|cannot allocate|cannot create|killed', ln, re.I)]
            if not head:
                head = [ln for ln in lines if not cls._REG_LINE_RE.match(ln)]
            summary = ' | '.join(head[:2]) if head else 'Go runtime crash (register dump stripped)'
            return f'rclone_crash(node_fault): {summary}'[:max_len]
        return txt[-max_len:]

    @classmethod
    def is_egress_429_err(cls, err):
        """Return True for Google anti-abuse HTTP 429 ('Sorry... automated queries') tied to a proxy egress IP."""
        return bool(cls._EGRESS_429_RE.search(str(err or '')))

    def _remote_drive_healthy(self, pool):
        bad = getattr(self, '_bad_remote_drive', None) or {}
        return self.clock() >= float(bad.get(pool, 0.0))

    def _note_remote_drive_err(self, pool, err):
        if pool and self._REMOTE_DRIVE_BAD_RE.search(str(err or '')):
            bad = self.__dict__.setdefault('_bad_remote_drive', {})
            rc = getattr(self, 'rc', None) or {}
            bad[pool] = self.clock() + float(rc.get('remote_drive_cooldown_s', 1800.0))
            return True
        return False

    def ssh_gate_of(self, pool):
        local_pools = getattr(self, 'local_pools', None) or ()
        if not pool or pool in local_pools or pool == 'pool:drive':
            return ''
        rc = getattr(self, 'rc', None) or {}
        gates = rc.get('ssh_gates') or {}
        if pool in gates:
            return str(gates[pool])
        pools = getattr(self, 'pools', None) or {}
        alias = str((pools.get(pool) or {}).get('ssh') or '')
        if not alias:
            return ''
        if re.search(r'-(h200|nas)$', alias):
            return alias.split('-', 1)[0]
        return alias

    def _job_gates(self, job):
        gs = set()
        for k in ('src', 'dst', 'pool'):
            g = self.ssh_gate_of(job.get(k))
            if g:
                gs.add(g)
        return gs

    def drive_cfg(self, pool):
        """Return rclone config for `pool`: {'local': True} on local_pools, rclone_on, drive_ephemeral, or None."""
        if pool in self.local_pools:
            return dict(local=True)
        if not self._remote_drive_healthy(pool):
            return None
        on = (getattr(self, 'drive', None) or {}).get('dst', {}).get(pool)
        if on:
            return dict(on, ephemeral=False)
        e = self.eph.get(pool)
        return dict(e, ephemeral=True) if e else None

    def hub_drive_job(self, job):
        """Return True when a copy job can transfer directly via Drive between two rclone-capable pools."""
        return (self.drive_hub and not job.get('no_drive') and job.get('kind') == 'copy' and job.get('src') != job.get('dst')
                and self.drive_cfg(job.get('src')) is not None and self.drive_cfg(job.get('dst')) is not None)

    def dst_pulls(self, job):
        """Return True when a Drive source job can be pulled directly by a healthy rclone-capable destination."""
        dst = job.get('dst')
        return job.get('kind') == 'drive' and self._remote_drive_healthy(dst) and (dst in self.drive.get('dst', {}) or dst in self.eph)

    def src_pushes_drive(self, job):
        src = job.get('src')
        return (job.get('kind') == 'drive_push' and self.drive_cfg(src) is not None
                and self._allow_remote_drive_upload(src, int(job.get('bytes') or 0)))

    def cap_link(self, job):
        """Return the (src, dst) pair used for concurrency accounting (Drive-relayed transfers count against src->pool:drive)."""
        src, dst = self.link_of(job)
        if dst in self.eph and (src == 'pool:drive' or (
                dst in self.via_drive and job.get('kind') == 'copy' and not job.get('no_drive'))):
            return src, 'pool:drive'
        return src, dst

    def link_of(self, job):
        return (job.get('src') or job.get('pool') or 'hub-host', job.get('dst') or job.get('pool'))

    def pump(self):
        """Start queued jobs within concurrency limits (synchronously in inline mode); return number started."""
        started = []
        gate_cap = int((getattr(self, 'rc', None) or {}).get('ssh_gate_max', 3))
        with self.lock:
            for key, job in sorted(self.pending.items(), key=lambda kv: job_order(kv[1])):
                if job['kind'] == 'measure' and not job['items']:
                    continue
                if gate_cap > 0:
                    jgates = self._job_gates(job)
                    if any(sum(1 for rj in self.running.values() if g in self._job_gates(rj)) >= gate_cap for g in jgates):
                        continue
                # Bypass routes (direct / shared_fs) do not traverse the hub and use their own per-route concurrency cap
                r = self.job_route(job)
                if r:
                    if sum(1 for j in self.running.values() if j.get('_route') == r[1]) >= r[2]['max']:
                        continue
                    job['_route'], job['_route_kind'], job['_express'] = r[1], r[0], False
                    self.running[key] = job
                    started.append(key)
                    continue
                job.pop('_route', None); job.pop('_route_kind', None)
                if self.dst_pulls(job):
                    # Direct Drive pulls bypass the hub and only count against per-destination drive_pull_max
                    if sum(1 for j in self.running.values() if j.get('_route') == 'drive-pull:' + job['dst']) >= int(self.rc.get('drive_pull_max', 2)):
                        continue
                    job['_route'], job['_route_kind'], job['_express'] = 'drive-pull:' + job['dst'], 'drive-pull', False
                    self.running[key] = job
                    started.append(key)
                    continue
                if self.src_pushes_drive(job):
                    rk = 'drive-push:' + str(job.get('src') or '')
                    n_src = sum(1 for j in self.running.values() if j.get('_route') == rk)
                    n_all = sum(1 for j in self.running.values() if str(j.get('_route') or '').startswith('drive-push:'))
                    max_src = int(self.rc.get('drive_push_max', 1))
                    max_all = int(self.rc.get('drive_push_total_max', 2))
                    ext_used = 0
                    if self.drive_gate is not None:
                        try:
                            allowed, gate_max, ext_used = self.drive_gate(self.clock())
                            if not allowed:
                                continue
                            max_all = min(max_all, max(1, int(gate_max)))
                        except Exception:
                            ext_used = 0
                    if n_src >= max_src or (n_all + ext_used) >= max_all:
                        continue
                    job['_route'], job['_route_kind'], job['_express'] = rk, 'drive-push', False
                    self.running[key] = job
                    started.append(key)
                    continue
                if self.hub_drive_job(job):
                    rk = f"drive-hub:{job['src']}->{job['dst']}"
                    n_pair = sum(1 for j in self.running.values() if j.get('_route') == rk)
                    n_all = sum(1 for j in self.running.values() if str(j.get('_route') or '').startswith('drive-hub:'))
                    if n_pair >= int(self.rc.get('drive_hub_pair_max', 2)) or n_all >= int(self.rc.get('drive_hub_max', 6)):
                        continue
                    job['_route'], job['_route_kind'], job['_express'] = rk, 'drive-hub', False
                    self.running[key] = job
                    started.append(key)
                    continue
                hub = [j for j in self.running.values() if not j.get('_route')]
                express = job_order(job)[1] == 0          # Express lane for measure / <64 MiB items when hub slots are full
                n_exp = sum(1 for j in hub if j.get('_express'))
                if len(hub) >= self.max_total and not (express and n_exp < self.express_max):
                    continue
                src, dst = self.cap_link(job)
                same = sum(1 for j in hub if self.cap_link(j) == (src, dst))
                touch = lambda p: sum(1 for j in hub if p in self.cap_link(j))
                cap = int(self._lim(self.link_max, src, dst, self.max_link))
                if same >= cap or any(touch(p) >= int(self.link_max[p]) for p in (src, dst) if p in self.link_max):
                    continue
                job['_express'] = len(hub) >= self.max_total
                self.running[key] = job
                started.append(key)
            for key in started:
                del self.pending[key]
        for key in started:
            job = self.running[key]
            if self.inline:
                self._exec(job)
            else:
                threading.Thread(target=self._exec, args=(job,), daemon=True).start()
        return len(started)

    def _exec(self, job):
        job['t_start'] = self.clock()
        try:
            res = getattr(self, 'do_' + job['kind'])(job)
        except Exception as e:  # noqa: BLE001 -- isolate per-job relay failures
            res = dict(ok=False, err=f'{type(e).__name__}: {e}'[:300])
        if res.get('fallback'):
            # Bypass connection/auth failure: re-queue via hub relay (route is already degraded)
            job['_no_direct'], job['direct_fallback'] = True, res.get('err', '')[:300]
            job.pop('_route', None); job.pop('_route_kind', None)
            with self.lock:
                self.running.pop(job['key'], None)
                self.pending[job['key']] = job
            self.pump()
            return
        job['result'], job['t_end'] = res, self.clock()
        with self.lock:
            self.running.pop(job['key'], None)
        self.deliver(job)

    # -------------------------------------------------------------- Measurement (SHA-256 manifest + byte size)
    def measure(self, pool, items, timeout=900):
        """Measure items [(key, root, rels[, ...])] on `pool` in one SSH call; returns {key: {rc, sha, bytes, files, rels}}."""
        alias = (self.pools.get(pool) or {}).get('ssh')
        script = manifest_script([
            (r[0], self.base(pool, r[1]) or '/nonexistent', r[2],
             bool(r[3]) if len(r) > 3 else False,
             int(r[4]) if len(r) > 4 and r[4] else 0, *r[5:7])
            for r in items
        ])
        rc, out, err = self.runner.run(self.runner.argv(alias), input=script, timeout=timeout)
        res = parse_manifest(out)
        if rc and not res:
            raise RuntimeError(f'measure on {pool} rc={rc}: {err[-200:]}')
        return res

    def do_measure(self, job):
        items = list(job['items'].values())
        res = self.measure(job['pool'], [
            (str(i), it.get('root', 'work'), it['rels'], bool(it.get('allow_partial')), int(it.get('min_mtime') or 0),
             it.get('strict_after', 0) if it.get('verify_mtime', True) else 0, bool(it.get('every_file')))
            for i, it in enumerate(items)
        ])
        out = {}
        for i, it in enumerate(items):
            r = res.get(str(i)) or dict(rc=5, sha='', bytes=0, files=0, rels=[])
            extra = dict(stale=list(r.get('rels') or [])) if r['rc'] == 6 else {}
            out[it['aid']] = dict(r, ok=r['rc'] == 0, **extra)
        return dict(ok=True, items=out)

    # -------------------------------------------------------------- Copy work / work-static / small datasets
    def codec_of(self, pool):
        if pool not in self.codec:
            alias = (self.pools.get(pool) or {}).get('ssh')
            rc, out, _ = self.runner.run(self.runner.argv(alias, 'PATH="$HOME/.local/bin:$PATH" command -v zstd || true'), timeout=60)
            self.codec[pool] = 'zstd' if rc == 0 and 'zstd' in (out or '') else 'gzip'
        return self.codec[pool]

    def py_np_of(self, pool):
        cache = getattr(self, '_py_np', None)
        if cache is None:
            cache = self._py_np = {}
        if pool not in cache:
            alias = (self.pools.get(pool) or {}).get('ssh')
            probe = ('for p in python3 "$HOME/miniconda3/bin/python3" "$HOME/anaconda3/bin/python3" /opt/conda/bin/python3 '
                     + shlex.quote(os.sys.executable) +
                     '; do q=$(command -v "$p" 2>/dev/null) || continue; "$q" -c "import numpy" 2>/dev/null && { echo "$q"; break; }; done || true')
            rc, out, _ = self.runner.run(self.runner.argv(alias, probe), timeout=60)
            cache[pool] = out.strip().splitlines()[0].strip() if rc == 0 and out and out.strip() else ''
        return cache[pool]

    def do_copy(self, job):
        """Copy rels from src to dst: skip if destination SHA already matches, move old paths aside unless add_only, then verify SHA.
        With add_only=True, extraction uses --skip-old-files so existing files on dst are never overwritten."""
        src, dst, rels = job['src'], job['dst'], job['rels']
        add_only = bool(job.get('add_only'))
        sb = job.get('src_base') or self.base(src, job['root'])
        db = job.get('dst_base') or self.base(dst, job['root'])
        if not (sb and db) or not self.reachable(src) or not self.reachable(dst):
            return dict(ok=False, err=f'pool not reachable from relay: {src}->{dst}')
        sa, da = self.pools[src]['ssh'], self.pools[dst]['ssh']
        route = None
        if job.get('_route') and not job.get('_no_direct'):
            r = self.route_for(src, dst, sb, db, active=False)
            route = r if r and r[1] == job['_route'] else None
        rkind = route[0] if route else None
        via_drive = not route and not job.get('no_drive') and (
            self.hub_drive_job(job) or (dst in self.via_drive and dst in self.eph)
        )
        exp = job.get('sha') or ''
        pre = self._measure_at(dst, db, rels)
        if exp and pre.get('rc') == 0 and pre.get('sha') == exp:
            return dict(ok=True, sha=exp, skipped=True, bytes=0, secs=0.0, base=db)
        if rkind == 'shared' and os.path.normpath(sb) == os.path.normpath(db):
            # Same directory on shared_fs: source and destination are identical; never move aside or copy
            if pre.get('rc') != 0:
                return dict(ok=False, err=f'shared-fs same dir, paths missing: {pre.get("rels")}', route=rkind)
            if exp and pre.get('sha') != exp and job.get('root') != 'work':
                return dict(ok=False, err=f'sha256 mismatch on {dst} (shared same dir): {pre["sha"][:12]} != {exp[:12]}', route=rkind)
            res = dict(ok=True, sha=pre['sha'], bytes=0, secs=0.0, data_bytes=pre.get('bytes', 0), base=db, route=rkind,
                       shared_same_dir=True)
            if exp and pre['sha'] != exp:
                res['resealed'] = dict(old=exp, bytes=int(pre.get('bytes') or 0))
            return res
        ts = time.strftime('%Y%m%d%H%M%S', time.localtime(self.clock()))
        if not add_only and pre.get('rc') in (0, 3):
            rc, out, err = self.runner.run(self.runner.argv(da), input=aside_script(db, rels, ts), timeout=300)
            if rc:
                return dict(ok=False, err=f'move-aside on {dst} failed: {err[-200:]}')
        if rkind == 'shared':
            cz, enc, dec = 'none', '', ''
        else:
            cz = 'zstd' if self.codec_of(src) == 'zstd' and self.codec_of(dst) == 'zstd' else 'gzip'
            enc, dec = ('PATH="$HOME/.local/bin:$PATH" zstd -1 -q -c -T2', 'PATH="$HOME/.local/bin:$PATH" zstd -d -q -c') if cz == 'zstd' else ('gzip -n -1 -c', 'gzip -d -c')
            if job.get('delta'):
                pys, pyd = self.py_np_of(src), self.py_np_of(dst)
                if pys and pyd:
                    enc = f"{delta_tar_cmd('enc', pys)} | {enc}"
                    dec = f"{dec} | {delta_tar_cmd('dec', pyd)}"
                    cz = cz + '+tdelta'
        tar_setup, tar_c, tar_clean, uses_tar_list = _tar_c_parts(rels)
        # Use --skip-old-files instead of --keep-old-files so partial retries skip existing files without exiting 2;
        # post-transfer SHA verification catches any content discrepancy.
        untar = _untar_cmd(rels, ' $K' if add_only else '')
        probe = ('K=$(tar --skip-old-files -cf /dev/null /dev/null 2>/dev/null && echo --skip-old-files || echo -k); '
                 if add_only else '')                     # GNU tar uses --skip-old-files; bsdtar uses -k
        resumed = None
        if rkind != 'shared' and exp and 2**20 <= int(job.get('bytes') or 0) <= int(self.rc.get('resume_max_bytes', 512 * 2**20)):
            resumed = self._resumable_copy(job, route, via_drive, sa, da, sb, db, tar_setup, tar_c, tar_clean, enc, dec, probe, untar, cz)
        if resumed is not None:
            rc, n, secs, err, fb = resumed
            if fb:
                self.degrade(route[1], err)
                return dict(ok=False, fallback=True, err=f'{rkind} {src}->{dst}: {err}'[:400])
            if rc:
                return dict(ok=False, err=f'transfer {src}->{dst}: {err}', bytes=n, secs=secs, route=rkind or ('drive' if via_drive else 'hub'))
        elif route:
            rc, n, secs, err, fb = self._bypass(route, src, dst, sb, db, tar_c, enc, dec, probe, untar,
                                                tar_setup=tar_setup, tar_clean=tar_clean)
            if fb:
                self.degrade(route[1], err)
                return dict(ok=False, fallback=True, err=f'{rkind} {src}->{dst} connection failed, falling back to hub relay: {err}'[:400])
            if rc:
                return dict(ok=False, err=f'transfer {src}->{dst} ({rkind}): {err}', bytes=n, secs=secs, route=rkind)
        elif via_drive:
            rc, n, secs, err = self._copy_via_drive(src, dst, sa, da, sb, db, tar_c, enc, dec, probe, untar, cz,
                                                    tar_setup=tar_setup, tar_clean=tar_clean,
                                                    size_bytes=int(job.get('bytes') or 0))
            if rc:
                return dict(ok=False, err=f'transfer {src}->{dst} (via drive): {err}', bytes=n, secs=secs, route='drive')
        else:
            d_cmd = f'{probe}mkdir -p {qpath(db)} && cd {qpath(db)} && {dec} | {untar}'
            if uses_tar_list:
                s_script = f'set -o pipefail\ncd {qpath(sb)} || exit 3\n{tar_setup}trap {shlex.quote(tar_clean)} EXIT\n{tar_c} | {enc}\n'
                rc, n, secs, err = self.runner.pipe(self.runner.argv(sa, 'bash -s'), self.runner.argv(da, d_cmd),
                                                    self.hub_bps_cap(src, dst), self.timeout_s, src_input=s_script)
            else:
                s_cmd = f'cd {qpath(sb)} && {tar_c} | {enc}'
                rc, n, secs, err = self.runner.pipe(self.runner.argv(sa, s_cmd), self.runner.argv(da, d_cmd),
                                                    self.hub_bps_cap(src, dst), self.timeout_s)
            if rc:
                return dict(ok=False, err=f'transfer {src}->{dst}: {err}', bytes=n, secs=secs)
        res = self._verify(job, src, dst, sb, db, rels, exp, add_only, n, secs, cz)
        if route:
            res['route'] = rkind
        elif via_drive:
            res['route'] = 'drive'
        return res

    def _resumable_copy(self, job, route, via_drive, sa, da, sb, db, tar_setup, tar_c, tar_clean, enc, dec, probe, untar, cz):
        """Freeze the transport representation separately from the content manifest."""
        q = shlex.quote
        src, dst = job['src'], job['dst']
        identity = (src, dst, sb, db, sorted(job['rels']), job['sha'], job.get('generation'), cz)
        key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        stage = '/tmp/xkernel-relay-$(id -u)'
        packed = f'"{stage}/{key}.packed"'
        part = f'"{stage}/{key}.part"'
        # Use separate source/destination files even when both aliases resolve to one host.
        # A small free-space guard keeps the streamed path available on low-disk nodes.
        min_kb = 1 + (int(job['bytes']) * 2) // 1024
        prep = (f'umask 077; S="{stage}"; mkdir -p "$S" || exit 74; '
                f'[ -d "$S" ] && [ ! -L "$S" ] && [ -O "$S" ] || exit 74; '
                f'[ "$(df -Pk "$S" | awk \'END {{print $4}}\')" -ge {min_kb} ] || exit 74\n')
        rc, _, _ = self.runner.run(self.runner.argv(da, 'bash -s'), input=prep, timeout=120)
        if rc:
            return None
        cleanup = q('rm -f "$TMP"; ' + (tar_clean or ':'))
        freeze = (
            f'set -euo pipefail\n{prep}if [ ! -f {packed} ]; then\n'
            f'TMP=$(mktemp "$S/bundle.XXXXXXXX"); trap {cleanup} EXIT\n'
            f'cd {qpath(sb)}\n{tar_setup}{tar_c} | {enc} > "$TMP"\n'
            f'mv -f "$TMP" {packed}\nfi\n'
            f'wc -c < {packed}\n{_transfer.stream_sha(packed)}\n'
        )
        rc, out, err = self.runner.run(self.runner.argv(sa, 'bash -s'), input=freeze, timeout=self.timeout_s)
        if rc == 74:
            return None
        fields = out.split()
        if rc or len(fields) != 2 or not fields[0].isdigit() or not re.fullmatch('[0-9a-f]{64}', fields[1]):
            return rc or 1, 0, 0, f'prepare resumable archive: {err[-250:]}', False
        size, sha = int(fields[0]), fields[1]
        source_at = lambda offset: self.runner.argv(sa, f'tail -c +{offset + 1} {packed}')
        fallback = False
        if via_drive:
            rc, n, secs, err = self._resume_via_drive(src, dst, sa, da, packed, part, sha, size)
        else:
            direct_transfer = None
            if route:
                def direct_transfer(offset, sink):
                    nonlocal fallback
                    rc, n, secs, err, fallback = self._bypass(
                        route, src, dst, sb, db, f'tail -c +{offset + 1} {packed}', 'cat', '', '', '', sink=sink,
                    )
                    return rc, n, secs, err
            rc, n, secs, err = _transfer.resume_stream(
                self.runner, source_at, da, part, size=size, sha=sha, bps=self.hub_bps_cap(src, dst),
                timeout=self.timeout_s, transfer=direct_transfer,
            )
        if rc:
            return rc, n, secs, err, fallback
        extract = (f'set -o pipefail; {probe}mkdir -p {qpath(db)} && cd {qpath(db)} '
                   f'&& {dec} < {part} | {untar}')
        rc, _, err = self.runner.run(self.runner.argv(da, 'bash -c ' + q(extract)), timeout=self.timeout_s)
        if not rc:
            for alias, path in ((sa, packed), (da, part)):
                self.runner.run(self.runner.argv(alias, f'rm -f {path}'), timeout=60)
        return rc, n, secs, err, False

    def _resume_via_drive(self, src, dst, sa, da, packed, part, sha, size):
        """Use content-addressed 32 MiB segments so either leg can resume."""
        q = shlex.quote
        scfg, dcfg = self.drive_cfg(src) or {}, self.drive_cfg(dst) or {}
        tdir = dcfg.get('tmp') or self.rc.get('drive_tmp') or 'phd-data/_system/xk-relay-tmp'
        route_id = hashlib.sha256(f'{src}->{dst}:{part}'.encode()).hexdigest()[:16]
        remote = f"{self.drive['remote']}:{tdir}/segments-{route_id}-{sha}"
        local = f"{q(self.drive['rclone'])} --config {q(self.drive['conf'])}"
        env = self._local_drive_env()
        chunk = DRIVE_SEGMENT_BYTES
        n_chunks = (size + chunk - 1) // chunk
        start = time.monotonic()

        def rclone_on(cfg):
            return (''.join(f'{k}={q(v)} ' for k, v in (cfg.get('env') or {}).items())
                    + f"{q(cfg.get('rclone', 'rclone'))} --config {q(cfg['conf'])}")

        rc, out, _ = self.runner.run(self.runner.argv('', f'{local} lsf --files-only --format ps --separator " " {q(remote)}'),
                                     timeout=120, env=env)
        existing = dict(line.split() for line in out.splitlines() if len(line.split()) == 2) if rc == 0 else {}
        from_source = (self.drive_hub and scfg and not scfg.get('local')
                       and self._allow_remote_drive_upload(src, size) and self._eph_push(src))
        for index in range(n_chunks):
            length = min(chunk, size - index * chunk)
            name = f'{index:06d}'
            if existing.get(name) == str(length):
                continue
            block = f'dd if={packed} bs={chunk} skip={index} count=1 2>/dev/null'
            obj = q(f'{remote}/{name}')
            if from_source:
                command = f'set -o pipefail; {block} | {rclone_on(scfg)} rcat --size {length} {obj}'
                rc, _, err = self.runner.run(self.runner.argv(sa, 'bash -c ' + q(command)), timeout=self.timeout_s)
                if rc and not self._note_remote_drive_err(src, err):
                    return rc, 0, time.monotonic() - start, f'Drive upload segment {name}: {err[-250:]}'
                if rc:
                    from_source = False
            if not from_source:
                rc, _, _, err = self.runner.pipe(
                    self.runner.argv(sa, block), self.runner.argv('', f'{local} rcat --size {length} {obj}'),
                    self.hub_bps_cap(src, 'pool:drive'), self.timeout_s, env=env,
                )
                if rc:
                    return rc, 0, time.monotonic() - start, f'Drive upload segment {name}: {err[-250:]}'

        def download_command(rclone, offset):
            first, skip = divmod(offset, chunk)
            commands = []
            for index in range(first, n_chunks):
                obj = q(f'{remote}/{index:06d}')
                commands.append(f'{rclone} cat --offset {skip if index == first else 0} {obj} || exit $?')
            return '\n'.join(commands)

        remote_download = None
        retry_through_hub = False
        if dcfg and not dcfg.get('local') and self._eph_push(dst):
            def remote_download(offset, sink):
                nonlocal retry_through_hub
                cmd = f'set -o pipefail; (\n{download_command(rclone_on(dcfg), offset)}\n) | {sink}'
                rc, _, err = self.runner.run(self.runner.argv(da, 'bash -c ' + q(cmd)), timeout=self.timeout_s)
                if rc:
                    retry_through_hub = self._note_remote_drive_err(dst, err)
                return rc, size - offset if not rc else 0, 0, err

        download = lambda offset: self.runner.argv('', download_command(local, offset))
        options = dict(size=size, sha=sha, bps=self.link_bps_cap('pool:drive', dst), timeout=self.timeout_s, env=env)
        rc, n, _, err = _transfer.resume_stream(self.runner, download, da, part, transfer=remote_download, **options)
        if rc and retry_through_hub:
            rc, resumed, _, err = _transfer.resume_stream(self.runner, download, da, part, **options)
            n += resumed
        if not rc or (rc == 5 and err.startswith('partial verification')):
            self.runner.run(self.runner.argv('', f'{local} purge {q(remote)}'), timeout=120, env=env)
        return rc, n, time.monotonic() - start, err

    # -------------------------------------------------------------- Drive relay helpers
    @staticmethod
    def _proxy_alive(url):
        if not url:
            return False
        m = re.match(r'^https?://([^:/]+):(\d+)', str(url))
        if not m:
            return True
        try:
            with socket.create_connection((m.group(1), int(m.group(2))), timeout=1.0):
                return True
        except OSError:
            return False

    @staticmethod
    def _proxy_can_connect(proxy_url, host='www.googleapis.com', port=443, timeout=3.0):
        from urllib.parse import urlparse
        try:
            u = urlparse(proxy_url if '://' in str(proxy_url) else 'http://' + str(proxy_url))
            if not u.hostname or not u.port:
                return False
            with socket.create_connection((u.hostname, u.port), timeout=timeout) as s:
                s.settimeout(timeout)
                req = f'CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n'.encode('ascii')
                s.sendall(req)
                buf = b''
                while b'\r\n' not in buf and len(buf) < 256:
                    chunk = s.recv(128)
                    if not chunk:
                        break
                    buf += chunk
                line = buf.split(b'\r\n', 1)[0]
                return line.startswith((b'HTTP/1.1 200', b'HTTP/1.0 200'))
        except OSError:
            return False

    def _proxy_usable(self, proxy_url, ttl_s=60.0):
        if not proxy_url or self.inline:
            return False
        now = self.clock()
        cache = getattr(self, '_proxy_cache', None)
        if cache is None:
            cache = self._proxy_cache = {}
        hit = cache.get(proxy_url)
        if hit and now - hit[0] < ttl_s:
            return hit[1]
        ok = self._proxy_can_connect(proxy_url)
        cache[proxy_url] = (now, ok)
        return ok

    def _local_drive_env(self):
        env = {k: v for k, v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy', 'no_proxy')}
        if self.drive.get('proxy') and self._proxy_usable(self.drive['proxy']):
            env.update(HTTPS_PROXY=self.drive['proxy'], HTTP_PROXY=self.drive['proxy'])
        return env

    def _drive_token(self):
        """Read the current Drive access token and public client_id from hub rclone config, refreshing if <40m remain."""
        import configparser
        from datetime import datetime
        def read():
            c = configparser.RawConfigParser()
            c.read(self.drive['conf'])
            sec = c[self.drive['remote']]
            t = json.loads(sec['token'])
            cid = str(sec.get('client_id') or '').strip()
            e = re.sub(r'(\.\d{6})\d+', r'\1', str(t.get('expiry', ''))).replace('Z', '+00:00')
            try:
                return t, exp_ts(e), cid
            except ValueError:
                return t, 0.0, cid
        exp_ts = lambda s: datetime.fromisoformat(s).timestamp()
        t, exp, cid = read()
        if exp - self.clock() < 2400:
            q = shlex.quote
            self.runner.run(self.runner.argv('', f"{q(self.drive['rclone'])} --config {q(self.drive['conf'])} about {q(self.drive['remote'] + ':')}"),
                            timeout=120, env=self._local_drive_env())
            t, exp, cid = read()
        return t, exp, cid

    def _eph_push(self, dst):
        """Push a short-lived access-token-only rclone config (no refresh_token/client_secret) to dst."""
        cfg = self.drive_cfg(dst) or {}
        if not cfg.get('ephemeral'):
            return True                                   # Local or permanent rclone config needs no ephemeral token push
        if self._eph_until.get(dst, 0) - self.clock() > 1800:
            return True
        try:
            tok_res = self._drive_token()
            t, exp = tok_res[0], tok_res[1]
            cid = tok_res[2] if len(tok_res) > 2 else ''
        except (OSError, KeyError, ValueError) as e:
            self.route_errors.append(f'drive token: {e!r}'[:200])
            return False
        if exp - self.clock() < 600:
            return False
        eph = dict(access_token=t['access_token'], token_type=t.get('token_type', 'Bearer'), expiry=t['expiry'])
        cid_line = f'client_id = {cid}\n' if cid else ''
        text = f"[{self.drive['remote']}]\ntype = drive\nscope = drive\n{cid_line}token = {json.dumps(eph)}\n"
        conf, q = cfg['conf'], shlex.quote
        cmd = f'umask 077; mkdir -p {q(os.path.dirname(conf))} && cat > {q(conf + ".tmp")} && mv -f {q(conf + ".tmp")} {q(conf)}'
        rc, out, err = self.runner.run(self.runner.argv(self.pools[dst]['ssh'], cmd), input=text, timeout=120)
        if rc:
            return False
        self._eph_until[dst] = exp
        return True

    def _allow_remote_drive_upload(self, pool, size_bytes=0):
        """Return whether source pool allows direct remote upload for size_bytes; falls back to hub pipe when exceeded."""
        scfg = self.drive_cfg(pool) or (self.rc.get('drive_ephemeral') or {}).get(pool) or {}
        if scfg.get('no_direct_upload'):
            return False
        cap = scfg.get('direct_upload_max_bytes')
        if cap is None:
            caps = self.rc.get('drive_direct_upload_max_bytes') or {}
            cap = caps.get(pool)
        if cap is not None and int(cap) > 0 and int(size_bytes or 0) > int(cap):
            return False
        return True

    def _copy_via_drive(self, src, dst, sa, da, sb, db, tar_c, enc, dec, probe, untar, cz, tar_setup='', tar_clean='', size_bytes=0):
        """Transfer via temporary Drive object: upload directly from source (if drive_hub and under size cap) or via hub, then extract on dst.
        Always deletes the temporary object in finally. Returns (rc, bytes, secs, err)."""
        q = shlex.quote
        scfg, dcfg = self.drive_cfg(src), self.drive_cfg(dst) or {}
        ext = 'zst' if cz == 'zstd' else 'gz'
        tdir = dcfg.get('tmp') or self.rc.get('drive_tmp') or 'phd-data/_system/xk-relay-tmp'
        tmp = f"{self.drive['remote']}:{tdir}/{src.split(':')[-1]}-{dst.split(':')[-1]}-{os.urandom(6).hex()}.tar.{ext}"
        rcl = f"{q(self.drive['rclone'])} --config {q(self.drive['conf'])}"
        on = lambda c: ''.join(f'{k}={q(v)} ' for k, v in (c.get('env') or {}).items()) + f"{c.get('rclone', 'rclone')} --config {q(c['conf'])}"
        ld_env = self._local_drive_env()
        t0, n = self.clock(), 0
        def _hub_upload():
            if tar_setup:
                s_script = f'set -o pipefail\ncd {qpath(sb)} || exit 3\n{tar_setup}trap {q(tar_clean)} EXIT\n{tar_c} | {enc}\n'
                return self.runner.pipe(self.runner.argv(sa, 'bash -s'),
                                        self.runner.argv('', f'{rcl} rcat {q(tmp)}'),
                                        self.hub_bps_cap(src, 'pool:drive'), self.timeout_s, src_input=s_script, env=ld_env)
            return self.runner.pipe(self.runner.argv(sa, f'cd {qpath(sb)} && {tar_c} | {enc}'),
                                    self.runner.argv('', f'{rcl} rcat {q(tmp)}'),
                                    self.hub_bps_cap(src, 'pool:drive'), self.timeout_s, env=ld_env)

        if self.drive_hub and scfg and not scfg.get('local') and self._allow_remote_drive_upload(src, size_bytes) and self._eph_push(src):
            if tar_setup:
                up = f'set -o pipefail\ncd {qpath(sb)} || exit 3\n{tar_setup}trap {q(tar_clean)} EXIT\n{tar_c} | {enc} | {on(scfg)} rcat {q(tmp)}\n'
                rc, out, err = self.runner.run(self.runner.argv(sa, 'bash -s'), input=up, timeout=self.timeout_s)
            else:
                up = f'set -o pipefail; cd {qpath(sb)} && {tar_c} | {enc} | {on(scfg)} rcat {q(tmp)}'
                rc, out, err = self.runner.run(self.runner.argv(sa, 'bash -c ' + q(up)), timeout=self.timeout_s)
            if rc and self._note_remote_drive_err(src, err):
                rc, n, _, err = _hub_upload()
        else:
            rc, n, secs, err = _hub_upload()
        try:
            if rc:
                return rc, n, self.clock() - t0, f'upload to drive ({src}): {err[-300:]}'
            if not n:
                r2, out2, _ = self.runner.run(self.runner.argv('', f'{rcl} lsf --format s {q(tmp)}'), timeout=120, env=ld_env)
                n = int(out2.strip().splitlines()[0]) if r2 == 0 and out2.strip().splitlines() and out2.strip().splitlines()[0].isdigit() else 0
            body = lambda r: f'set -o pipefail; {probe}mkdir -p {qpath(db)} && cd {qpath(db)} && {r} cat {q(tmp)} | {dec} | {untar}'
            if dcfg.get('local'):
                rc2, out, err2 = self.runner.run(self.runner.argv('', 'bash -c ' + q(body(rcl))), timeout=self.timeout_s, env=ld_env)
            elif dcfg and self._eph_push(dst):
                rc2, out, err2 = self.runner.run(self.runner.argv(da, 'bash -c ' + q(body(on(dcfg)))), timeout=self.timeout_s)
                if rc2 and self._note_remote_drive_err(dst, err2):
                    d_cmd = f'set -o pipefail; {probe}mkdir -p {qpath(db)} && cd {qpath(db)} && {dec} | {untar}'
                    rc2, _, _, err2 = self.runner.pipe(
                        [self.drive['rclone'], '--config', self.drive['conf'], 'cat', tmp],
                        self.runner.argv(da, 'bash -c ' + q(d_cmd)),
                        self.link_bps_cap('pool:drive', dst), self.timeout_s, env=ld_env,
                    )
            else:
                d_cmd = f'set -o pipefail; {probe}mkdir -p {qpath(db)} && cd {qpath(db)} && {dec} | {untar}'
                rc2, _, _, err2 = self.runner.pipe(
                    [self.drive['rclone'], '--config', self.drive['conf'], 'cat', tmp],
                    self.runner.argv(da, 'bash -c ' + q(d_cmd)),
                    self.link_bps_cap('pool:drive', dst), self.timeout_s, env=ld_env,
                )
            return rc2, n, self.clock() - t0, (f'drive -> {dst}: {err2[-300:]}' if rc2 else '')
        finally:
            self.runner.run(self.runner.argv('', f'{rcl} deletefile {q(tmp)}'), timeout=120, env=ld_env)

    def _bypass(self, route, src, dst, sb, db, tar_c, enc, dec, probe, untar, tar_setup='', tar_clean='', sink=None):
        """Execute a direct pull/push or shared-FS local copy. Returns (rc, bytes, secs, err, should_fallback)."""
        kind, rkey, cfg = route
        tag = 'xkd-' + os.urandom(6).hex()
        bps = cfg.get('bps') or 0
        cnt = counter_cmd(tag, bps)
        q = shlex.quote
        trap_clean = f'rm -f "$PF"; {tar_clean}' if tar_clean else 'rm -f "$PF"'
        if kind == 'shared':
            cpool, far, mode = cfg['run_on'], None, 'shared'
            body = (f'{probe}mkdir -p {qpath(db)} || exit 3\ncd {qpath(sb)} || exit 3\n'
                    f'{tar_setup}{tar_c} | {cnt} | (cd {qpath(db)} && {untar})\n')
            ssh_i = None
        else:
            cpool = cfg['client_pool']
            mode = 'push' if cpool == src else 'pull'
            far = dst if mode == 'push' else src
            opts = cfg.get('opts') or DIRECT_SSH_OPTS
            if cfg.get('opts'):                         # Always keep BatchMode and ConnectTimeout on custom SSH options
                opts = ['BatchMode=yes', 'ConnectTimeout=15'] + [o for o in opts if not o.startswith(('BatchMode', 'ConnectTimeout'))]
            ssh = 'ssh' + (' -n' if mode == 'pull' else '') + f' -i {qpath(cfg["key"])}' + \
                  ''.join(f' -o {q(o)}' for o in opts) + ' ' + ' '.join(q(a) for a in shlex.split(cfg['target']))
            far_tmo = max(5, int(math.ceil(float(self.timeout_s or 600))) + 5)
            from .remote_exec import bounded_command

            def far_wrap(command):
                return bounded_command(command, far_tmo, kill_after=30)
            if sink is not None:
                far_cmd = tar_c if mode == 'pull' else sink
                far_s = pid_head(tag, 'far') + f'trap \'rm -f "$PF"\' EXIT\n{far_cmd}\n'
                peer = f'{ssh} {q(far_wrap("bash -c " + q(far_s)))}'
                body = f'{peer} | {cnt} | {sink}\n' if mode == 'pull' else f'{tar_c} | {cnt} | {peer}\n'
                ssh_i = 0 if mode == 'pull' else -1
            elif mode == 'pull':
                if tar_setup:
                    # Pass long pull scripts via bash -s stdin to avoid inner SSH argv limits
                    fe = '__XK_FAR_' + os.urandom(5).hex() + '__'
                    far_s = (pid_head(tag, 'far') + f'set -o pipefail\ncd {qpath(sb)} || exit 3\n{tar_setup}'
                             f'trap \'rm -f "$PF"; {tar_clean}\' EXIT\n{tar_c} | {enc}\n')
                    ssh_no_n = ssh.replace('ssh -n ', 'ssh ', 1)
                    body = (f'{probe}mkdir -p {qpath(db)} && cd {qpath(db)} || exit 3\n'
                            f'{ssh_no_n} {q(far_wrap("bash -s"))} <<\'{fe}\' | {cnt} | {dec} | {untar}\n{far_s}{fe}\n')
                else:
                    far_s = (pid_head(tag, 'far') + f'set -o pipefail; cd {qpath(sb)} && {tar_c} | {enc}; r=$?; rm -f "$PF"; exit $r')
                    body = (f'{probe}mkdir -p {qpath(db)} && cd {qpath(db)} || exit 3\n'
                            f'{ssh} {q(far_wrap("bash -c " + q(far_s)))} | {cnt} | {dec} | {untar}\n')
                ssh_i = 0
            else:
                far_s = (pid_head(tag, 'far') + f'set -o pipefail; {probe}mkdir -p {qpath(db)} && cd {qpath(db)} && {dec} | {untar}; '
                         f'r=$?; rm -f "$PF"; exit $r')
                body = f'cd {qpath(sb)} || exit 3\n{tar_setup}{tar_c} | {enc} | {cnt} | {ssh} {q(far_wrap("bash -c " + q(far_s)))}\n'
                ssh_i = -1
        script = pid_head(tag, 'client') + f"trap '{trap_clean}' EXIT\n" + body + PS_TAIL
        alias = self.pools[cpool]['ssh']
        if tar_setup or len(script) > 48000:
            r = self.runner.direct(self.runner.argv(alias, 'bash -s'), self.timeout_s, input=script)
        else:
            r = self.runner.direct(self.runner.argv(alias, 'bash -c ' + q(script)), self.timeout_s)
        rc, ps, err = r['rc'], r.get('ps'), r.get('err') or ''
        if rc:
            # On failure (including stall/timeout), reap process groups on both endpoints to avoid orphan tar/ssh
            hosts = [alias] + ([self.pools[far]['ssh']] if far else [])
            for h in dict.fromkeys(hosts):
                try:
                    self.runner.run(self.runner.argv(h), input=direct_kill_script(tag), timeout=60)
                except Exception:  # noqa: BLE001 -- cleanup failures should not hide the transfer result
                    pass
        if rc and (r.get('stalled') or r.get('timeout')):
            self.degrade(rkey, err)                       # Degrade stalled/timed-out route so retries use hub relay
            return rc or 1, r.get('bytes', 0), r.get('secs', 0.0), f'{mode}: {err}', False
        fb = False
        if rc:
            if not ps:                                    # Outer SSH to client failed before pipeline ran
                fb = rc == 255 or bool(CONN_ERR.search(err))
            elif ssh_i is not None:                       # Check inner SSH exit status (first in pull, last in push)
                s = ps[ssh_i]
                fb = s == 255 or (s != 0 and bool(CONN_ERR.search(err)))
        return rc, r.get('bytes', 0), r.get('secs', 0.0), f'{mode}: {err}' if rc else '', fb

    def _verify(self, job, src, dst, sb, db, rels, exp, add_only, n, secs, cz):
        post = self._measure_at(dst, db, rels)
        if post.get('rc') != 0:
            return dict(ok=False, err=f'after transfer, paths missing on {dst}: {post.get("rels")}', bytes=n, secs=secs)
        if exp and post['sha'] != exp and job.get('root') == 'work':
            # If source work outputs were appended after registration, re-measure source;
            # when current source matches destination, reseal instead of failing repeatedly.
            now_src = self._measure_at(src, sb, rels)
            if now_src.get('rc') == 0 and now_src.get('sha') == post['sha']:
                return dict(ok=True, sha=post['sha'], bytes=n, secs=secs, data_bytes=post.get('bytes', 0), base=db, codec=cz,
                            resealed=dict(old=exp, bytes=int(now_src.get('bytes') or post.get('bytes') or 0)))
        if exp and post['sha'] != exp:
            # Without strict_outputs, all that matters is that the files of this job have arrived. Earlier jobs may have left others.
            since = (job.get('generation') or 0) - OUTPUT_MTIME_SLOP_S if job.get('others_stay') else 0
            sent, there = (self._files_at(src, sb, rels, since), self._files_at(dst, db, rels)) if add_only else ({}, {})
            if others := sorted(p for p, sha in sent.items() if there.get(p, sha) != sha):
                more = f' and {len(others) - 3} more' if len(others) > 3 else ''
                return dict(ok=False, err=f'{dst} already has another version of {", ".join(others[:3])}{more}', bytes=n, secs=secs)
            if not (sent and job.get('others_stay') and sent.keys() <= there.keys()):
                kept = f' (add-only: {dst} also has other files there)' if add_only else ''
                return dict(ok=False, err=f'sha256 mismatch on {dst}: {post["sha"][:12]} != {exp[:12]}{kept}', bytes=n, secs=secs)
        return dict(ok=True, sha=post['sha'], bytes=n, secs=secs, data_bytes=post.get('bytes', 0), base=db, codec=cz)

    def _files_at(self, pool, base, rels, since=0):
        """{path: sha256} of the files that manifest_script counts, if they are not older than `since`."""
        newer = (f"import os, sys; {WRITTEN}; paths = sys.stdin.buffer.read().split(bytes(1)); "
                 "sys.stdout.buffer.write(bytes(1).join(p for p in paths if p and written(os.stat(p)) >= float(sys.argv[1])))")
        script = (f'set -o pipefail; export LC_ALL=C; {SHA256}; cd {qpath(base)} && find -L {qrels(rels)} -type f -not -path "*/__pycache__/*" '
                  f'-not -name "*.pyc" -print0 | python3 -c {shlex.quote(newer)} {since} | xargs -0 -r $H\n')
        rc, out, _ = self.runner.run(self.runner.argv((self.pools.get(pool) or {}).get('ssh')), input=script, timeout=900)
        # A Mac may store a letter with an accent as two characters.
        return {unicodedata.normalize('NFC', line[66:]): line[:64] for line in out.splitlines()} if rc == 0 else {}

    def _measure_at(self, pool, base, rels):
        alias = (self.pools.get(pool) or {}).get('ssh')
        rc, out, err = self.runner.run(self.runner.argv(alias), input=manifest_script([('x', base, rels)]), timeout=900)
        return parse_manifest(out).get('x') or dict(rc=rc or 5, err=err)

    # -------------------------------------------------------------- Environments: rebuild on dst from lockfiles
    def env_buildable(self, tag):
        return (os.path.isfile(os.path.join(self.envs_src, 'build_env.sh'))
                and os.path.isdir(os.path.join(self.envs_src, tag)))

    def env_unsupported_pools(self, tag, pool_of=None):
        hp = os.path.join(self.envs_src, tag, 'hosts.json')
        try:
            with open(hp) as f:
                doc = json.load(f)
        except (OSError, ValueError):
            return set()
        pmap = dict(pool_of or {})
        out = set()
        for hname, info in (doc or {}).items():
            if not isinstance(info, dict) or info.get('status') != 'unsupported':
                continue
            for cand in (hname, hname + '-native'):
                if cand in pmap:
                    out.add(pmap[cand])
            for p, d in (self.pools or {}).items():
                if d.get('ssh') == hname or p == 'pool:' + hname:
                    out.add(p)
        return out

    def do_env(self, job):
        """Ship envs/build_env.sh and envs/<tag>/ to destination $XP_DATA/_xk_envsrc and run build_env.sh.
        Contract: exits 0 and prints 'ENV_OK <tag> <sha>'."""
        tag, dst = job['tag'], job['dst']
        data = self.base(dst, 'data')
        if not data or not self.reachable(dst):
            return dict(ok=False, err=f'{dst} not reachable or has no XP_DATA')
        if not self.env_buildable(tag):
            return dict(ok=False, err=f'env recipe {tag} or build_env.sh missing on relay host')
        da = self.pools[dst]['ssh']
        stage = os.path.join(data, '_xk_envsrc')
        repo = os.path.dirname(os.path.dirname(self.envs_src))        # Parent repo root of envs_src
        rel = os.path.relpath(self.envs_src, repo)
        s_cmd = f'cd {shlex.quote(repo)} && tar -cf - -- {shlex.quote(rel + "/build_env.sh")} {shlex.quote(rel + "/" + tag)}'
        d_cmd = f'mkdir -p {shlex.quote(stage)} && cd {shlex.quote(stage)} && tar -xf -'
        rc, n, secs, err = self.runner.pipe(['bash', '-c', s_cmd], self.runner.argv(da, d_cmd), 0, 600)
        if rc:
            return dict(ok=False, err='ship env recipe: ' + err)
        mach = f'XP_MACHINE={shlex.quote(job["host"])} ' if job.get('host') else ''
        cmd = (f'cd {shlex.quote(stage)} && {mach}bash {shlex.quote(rel + "/build_env.sh")} {shlex.quote(tag)} {shlex.quote(data)}')
        rc, out, err = self.runner.run(self.runner.argv(da, cmd), timeout=self.env_timeout_s)
        m = re.search(r'^ENV_OK\s+(\S+)\s+([0-9a-f]{8,64})\s*$', out or '', re.M)
        if rc or not m or m.group(1) != tag:
            return dict(ok=False, err=f'build_env.sh rc={rc}: {(out or "")[-200:]} {err[-200:]}')
        return dict(ok=True, sha=m.group(2), path=os.path.join(data, tag), secs=self.clock() - job.get('t_start', self.clock()))

    def _try_resumable_drive_pull(self, dst, da, remote, on, dec, extract_cmd):
        """Unify Drive packed downloads onto resumable_transfer.resume_drive_download."""
        q = shlex.quote
        local_rcl = f"{q(self.drive['rclone'])} --config {q(self.drive['conf'])}"
        ld_env = self._local_drive_env()
        rc_st, info, _ = self.runner.run(self.runner.argv('', f'{local_rcl} lsjson --stat {q(remote)}'),
                                         timeout=45, env=ld_env)
        try:
            obj = json.loads(info) if rc_st == 0 else None
        except ValueError:
            obj = None
        if not isinstance(obj, dict) or obj.get('IsDir'):
            return None
        size = int(obj.get('Size') or 0)
        max_b = int(self.rc.get('resume_max_bytes', 512 * 2**20))
        if not (2**20 <= size <= max_b):
            return None
        key = hashlib.sha256(f'drive-pull:{dst}:{remote}:{size}'.encode()).hexdigest()[:24]
        stage = '/tmp/xkernel-relay-$(id -u)'
        part = f'"{stage}/drive-{key}.part"'
        min_kb = 1 + (size * 2) // 1024
        prep = (f'umask 077; S="{stage}"; mkdir -p "$S" || exit 74; '
                f'[ -d "$S" ] && [ ! -L "$S" ] && [ -O "$S" ] || exit 74; '
                f'[ "$(df -Pk "$S" | awk \'END {{print $4}}\')" -ge {min_kb} ] || exit 74\n')
        rc_p, _, _ = self.runner.run(self.runner.argv(da, 'bash -s'), input=prep, timeout=60)
        if rc_p != 0:
            return None
        rem_rcl = _transfer.rclone_cmd_prefix(on) if on else None
        rc, _, _, err = _transfer.resume_drive_download(
            self.runner, local_rclone=local_rcl, remote=remote, dst_alias=da, part=part,
            size=size, bps=self.link_bps_cap('pool:drive', dst), timeout=self.timeout_s,
            env=ld_env, remote_rclone=rem_rcl,
            on_remote_err=lambda e: self._note_remote_drive_err(dst, e),
        )
        if rc:
            return rc, err
        ext = f'set -o pipefail; {dec} < {part} | {extract_cmd}' if dec else f'set -o pipefail; {extract_cmd} < {part}'
        rc, _, err = self.runner.run(self.runner.argv(da, 'bash -c ' + q(ext)), timeout=self.timeout_s)
        if not rc:
            self.runner.run(self.runner.argv(da, f'rm -f {part}'), timeout=60)
        return rc, err

    # -------------------------------------------------------------- pool:drive source (rclone)
    def do_drive(self, job):
        """Download a Drive replica to $XP_DATA/<name> (or unpack directly into $XP_WORK when root=='work')."""
        dst, name = job['dst'], job['name']
        path = job['path'].partition('@')[0]
        is_work = job.get('root') == 'work'
        base_dir = self.base(dst, 'work' if is_work else 'data')
        if not base_dir or not self.reachable(dst):
            return dict(ok=False, err=f'{dst} not reachable')
        da, remote = self.pools[dst]['ssh'], f"{self.drive['remote']}:{path}"
        target = base_dir if is_work else os.path.join(base_dir, name)
        packed = path.endswith(('.tar.zst', '.tar.gz', '.tgz', '.tar'))
        dec = 'PATH="$HOME/.local/bin:$PATH" zstd -d -q -c |' if path.endswith('.zst') else ('gzip -dc |' if path.endswith(('.tar.gz', '.tgz')) else '')
        dec_stream = 'PATH="$HOME/.local/bin:$PATH" zstd -d -q -c' if path.endswith('.zst') else ('gzip -dc' if path.endswith(('.tar.gz', '.tgz')) else '')
        on = self.drive['dst'].get(dst) if self._remote_drive_healthy(dst) else None
        if not on and dst in self.local_pools:
            import shutil as _shutil
            rbin, rconf = self.drive.get('rclone') or '', self.drive.get('conf') or ''
            if rbin and rconf and os.path.isfile(rconf) and (os.path.isfile(rbin) or _shutil.which(rbin)):
                loc_env = {}
                if self.drive.get('proxy') and self._proxy_usable(self.drive['proxy']):
                    loc_env = {'HTTPS_PROXY': self.drive['proxy'], 'HTTP_PROXY': self.drive['proxy']}
                on = {'rclone': rbin, 'conf': rconf, 'env': loc_env}
        if not on and dst in self.eph and self._remote_drive_healthy(dst):
            if self._eph_push(dst):
                on = self.eph[dst]
            elif not packed:
                return dict(ok=False, err=f'push drive token to {dst} failed')
        q = shlex.quote
        if is_work:
            if not packed:
                return dict(ok=False, err='work replica on Drive must be packed .tar/.tar.zst/.tar.gz')
            resumed = self._try_resumable_drive_pull(dst, da, remote, on, dec_stream, f'mkdir -p {qpath(base_dir)} && tar -xf - -C {qpath(base_dir)}')
            if resumed is not None:
                rc, err = resumed
                if rc:
                    return dict(ok=False, err=f'resumable drive work -> {dst}: {err[-300:]}')
            else:
                rc, err = 1, ''
                if on:
                    rcl = _transfer.rclone_cmd_prefix(on)
                    cmd = f'set -o pipefail; mkdir -p {qpath(base_dir)} && {rcl} cat {q(remote)} | {dec} tar -xf - -C {qpath(base_dir)}'
                    rc, out, err = self.runner.run(self.runner.argv(da, 'bash -c ' + q(cmd)), timeout=self.timeout_s)
                    if rc and not self._note_remote_drive_err(dst, err):
                        return dict(ok=False, err=f'rclone work on {dst}: {self.summarize_rclone_err(err)}')
                if rc:
                    env = self._local_drive_env()
                    d_cmd = f'set -o pipefail; mkdir -p {qpath(base_dir)} && {dec} tar -xf - -C {qpath(base_dir)}'
                    rc, n, secs, err = self.runner.pipe([self.drive['rclone'], '--config', self.drive['conf'], 'cat', remote],
                                                        self.runner.argv(da, 'bash -c ' + q(d_cmd)), self.link_bps_cap('pool:drive', dst),
                                                        self.timeout_s, env=env)
                    if rc:
                        return dict(ok=False, err=f'drive work relay -> {dst}: {err}')
            rels = list(job.get('rels') or [])
            post = self._measure_at(dst, base_dir, rels) if rels else dict(rc=0, sha='', bytes=0)
            if post.get('rc') != 0:
                return dict(ok=False, err=f'work outputs missing after rclone: {post.get("rels")}')
            return dict(ok=True, sha=post['sha'], path='$XP_WORK', data_bytes=post.get('bytes', 0))

        tmp = f'{target}.xk-part-{os.urandom(4).hex()}'
        ts = time.strftime('%Y%m%d%H%M%S', time.localtime(self.clock()))
        fin = (f'set -e; n=$(ls -A {q(tmp)} | wc -l | tr -d " "); if [ "$n" = 1 ] && [ -d {q(tmp + "/" + name)} ]; then src={q(tmp + "/" + name)}; '
               f'else src={q(tmp)}; fi; if [ -e {q(target)} ]; then mv {q(target)} {q(target + ".pre-xk-" + ts)}; fi; '
               f'mv "$src" {q(target)}; rmdir {q(tmp)} 2>/dev/null || true')
        resumed = (self._try_resumable_drive_pull(
            dst, da, remote, on, dec_stream,
            f'(mkdir -p {q(tmp)} && tar -xf - -C {q(tmp)} && ( {fin} )) || {{ r=$?; rm -rf {q(tmp)}; exit $r; }}',
        ) if packed else None)
        if resumed is not None:
            rc, err = resumed
            if rc:
                return dict(ok=False, err=f'resumable drive -> {dst}: {self.summarize_rclone_err(err)}')
        else:
            rc, err = 1, ''
            if on:
                rcl = _transfer.rclone_cmd_prefix(on)
                cmd = (f'set -o pipefail; mkdir -p {q(tmp)} && ' +
                       (f'{rcl} cat {q(remote)} | {dec} tar -xf - -C {q(tmp)}'
                        if packed else f'{rcl} copy {q(remote)} {q(tmp)} --transfers 4 -q') +
                       f' && ( {fin} ) || {{ r=$?; rm -rf {q(tmp)}; exit $r; }}')
                rc, out, err = self.runner.run(self.runner.argv(da, 'bash -c ' + q(cmd)), timeout=self.timeout_s)
                if rc and not (packed and self._note_remote_drive_err(dst, err)):
                    self._note_remote_drive_err(dst, err)
                    return dict(ok=False, err=f'rclone on {dst}: {self.summarize_rclone_err(err)}')
            if rc:
                if not packed:
                    return dict(ok=False, err=f'directory Drive replica requires rclone on {dst}; configure rclone or register a packed .tar.zst archive')
                env = self._local_drive_env()
                d_cmd = f'set -o pipefail; mkdir -p {q(tmp)} && {dec} tar -xf - -C {q(tmp)} && ( {fin} ) || {{ r=$?; rm -rf {q(tmp)}; exit $r; }}'
                rc, n, secs, err = self.runner.pipe([self.drive['rclone'], '--config', self.drive['conf'], 'cat', remote],
                                                    self.runner.argv(da, 'bash -c ' + q(d_cmd)), self.link_bps_cap('pool:drive', dst),
                                                    self.timeout_s, env=env)
                if rc:
                    return dict(ok=False, err=f'drive relay -> {dst}: {err}')
        post = self._measure_at(dst, base_dir, [name])
        if post.get('rc') != 0:
            return dict(ok=False, err=f'{target} missing after rclone')
        return dict(ok=True, sha=post['sha'], path=target, data_bytes=post.get('bytes', 0))

    def do_drive_push(self, job):
        src, rels, drive_dir = job['src'], job.get('rels') or [], (job.get('drive_dir') or '').strip('/')
        sb = job.get('src_base') or self.base(src, job.get('root', 'work'))
        if not sb or not rels or not drive_dir or '..' in drive_dir.split('/') or not self.reachable(src):
            return dict(ok=False, err=f'invalid drive_push spec for {src}: {drive_dir}')
        sa = self.pools.get(src, {}).get('ssh')
        scfg = self.drive_cfg(src)
        q = shlex.quote
        cz = 'zstd' if self.codec_of(src) == 'zstd' else 'gzip'
        ext, enc = ('zst', 'PATH="$HOME/.local/bin:$PATH" zstd -1 -q -c -T2') if cz == 'zstd' else ('gz', 'gzip -n -1 -c')
        arc_rel = f'{drive_dir}/outputs.tar.{ext}'
        rem_arc = f"{self.drive['remote']}:{arc_rel}"
        rem_mani = f"{self.drive['remote']}:{drive_dir}/MANIFEST.json"
        tar_setup, tar_c, tar_clean, uses_tar_list = _tar_c_parts(rels)
        sec_excl = "--exclude='*.env' --exclude='*.env.*' --exclude='*secret*' --exclude='*token*' --exclude='*.key' --exclude='*.pem'"
        tar_c = tar_c.replace('tar --format=pax -chf - ', f'tar --format=pax -chf - {sec_excl} ', 1)
        rcl_local = f"{q(self.drive['rclone'])} --config {q(self.drive['conf'])}"
        on_fn = _transfer.rclone_cmd_prefix
        ld_env = self._local_drive_env()
        t0 = self.clock()
        expected = job.get('sha')
        if expected:
            rc, existing, _ = self.runner.run(self.runner.argv('', f'{rcl_local} cat {q(rem_mani)}'),
                                               timeout=60, env=ld_env)
            try:
                meta = json.loads(existing) if rc == 0 else None
            except ValueError:
                meta = None
            if isinstance(meta, dict) and meta.get('sha256') == expected:
                previous = meta.get('archive')
                if previous in (f'{drive_dir}/outputs.tar.gz', f'{drive_dir}/outputs.tar.zst'):
                    target = self.drive['remote'] + ':' + previous
                    rc, info, _ = self.runner.run(self.runner.argv('', f'{rcl_local} lsjson --stat {q(target)}'),
                                                  timeout=60, env=ld_env)
                    try:
                        obj = json.loads(info) if rc == 0 else None
                    except ValueError:
                        obj = None
                    if isinstance(obj, dict) and not obj.get('IsDir') and (obj.get('Size') or 0) > 0:
                        return dict(ok=True, sha=expected, path=previous, route='drive-push', skipped=True,
                                    secs=self.clock() - t0, data_bytes=int(job.get('bytes') or 0))

        tps = float(self.rc.get('drive_tpslimit', 4))
        tps_burst = int(self.rc.get('drive_tpslimit_burst', 8))
        tps_sfx = f' --tpslimit={tps:g} --tpslimit-burst={tps_burst}' if tps > 0 else ''

        def _is_rate_err(e_txt):
            low = str(e_txt or '').lower()
            return any(p in low for p in ('userratelimitexceeded', 'ratelimitexceeded', 'quotaexceeded', 'rate limit exceeded')) or ('403' in low and 'rate' in low)

        def _pipe_push():
            if uses_tar_list:
                s_script = f'set -o pipefail\ncd {qpath(sb)} || exit 3\n{tar_setup}trap {q(tar_clean)} EXIT\n{tar_c} | {enc}\n'
                return self.runner.pipe(self.runner.argv(sa, 'bash -s'),
                                        self.runner.argv('', f'{rcl_local} rcat {q(rem_arc)}{tps_sfx}'),
                                        0, self.timeout_s, src_input=s_script, env=ld_env)
            s_cmd = f'cd {qpath(sb)} && {tar_c} | {enc}'
            return self.runner.pipe(self.runner.argv(sa, s_cmd),
                                    self.runner.argv('', f'{rcl_local} rcat {q(rem_arc)}{tps_sfx}'),
                                    0, self.timeout_s, env=ld_env)

        used_pipe = False
        if (scfg and not scfg.get('local')
                and self._allow_remote_drive_upload(src, int(job.get('bytes') or 0))
                and self._eph_push(src)):
            if uses_tar_list:
                up = f'set -o pipefail\ncd {qpath(sb)} || exit 3\n{tar_setup}trap {q(tar_clean)} EXIT\n{tar_c} | {enc} | {on_fn(scfg)} rcat {q(rem_arc)}{tps_sfx}\n'
                rc, _, err = self.runner.run(self.runner.argv(sa, 'bash -s'), input=up, timeout=self.timeout_s)
            else:
                up = f'set -o pipefail; cd {qpath(sb)} && {tar_c} | {enc} | {on_fn(scfg)} rcat {q(rem_arc)}{tps_sfx}'
                rc, _, err = self.runner.run(self.runner.argv(sa, 'bash -c ' + q(up)), timeout=self.timeout_s)
            if rc and self._note_remote_drive_err(src, err):
                used_pipe = True
                rc, _, _, err = _pipe_push()
        elif scfg and scfg.get('local'):
            up = f'set -o pipefail; cd {qpath(sb)} && {tar_setup}{tar_c} | {enc} | {rcl_local} rcat {q(rem_arc)}{tps_sfx}'
            rc, _, err = self.runner.run(self.runner.argv('', 'bash -c ' + q(up)), timeout=self.timeout_s, env=ld_env)
        else:
            used_pipe = True
            rc, _, _, err = _pipe_push()
        if rc:
            if self.on_drive_rate_limit is not None:
                if self.is_egress_429_err(err):
                    try:
                        self.on_drive_rate_limit(src, self.summarize_rclone_err(err, 220), self.clock(), scope='host')
                    except TypeError:
                        self.on_drive_rate_limit(src, self.summarize_rclone_err(err, 220), self.clock())
                    except Exception:
                        pass
                elif _is_rate_err(err):
                    try:
                        self.on_drive_rate_limit(src, self.summarize_rclone_err(err, 220), self.clock())
                    except Exception:
                        pass
            if used_pipe:
                self.runner.run(self.runner.argv('', f'{rcl_local} deletefile {q(rem_arc)}'), timeout=60, env=ld_env)
            return dict(ok=False, err=f'drive_push {src}->{arc_rel}: {self.summarize_rclone_err(err)}')
        meta_json = json.dumps(dict(job.get('meta') or {}, archive=arc_rel, sha256=expected),
                               ensure_ascii=False, indent=2) + '\n'
        rc, _, err = self.runner.run(self.runner.argv('', f'{rcl_local} rcat {q(rem_mani)}{tps_sfx}'),
                                     input=meta_json, timeout=120, env=ld_env)
        if rc:
            if _is_rate_err(err) and self.on_drive_rate_limit is not None:
                try:
                    self.on_drive_rate_limit(src, err[-240:], self.clock())
                except Exception:
                    pass
            return dict(ok=False, err=f'drive_push manifest {src}->{arc_rel}: {err[-300:]}')
        return dict(ok=True, sha=job.get('sha', ''), path=arc_rel, route='drive-push',
                    secs=self.clock() - t0, data_bytes=int(job.get('bytes') or 0))
