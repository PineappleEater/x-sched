"""The shell commands that the relay runs on nodes: measure, pack, unpack, set aside, and stop."""
from __future__ import annotations

import math
import os
import re
import shlex

from .script_paths import SAFE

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
