"""xkernel relay（11-20 可移植作业：代码+数据+环境）。

主机之间互不能 ssh，只有 hub 所在的 hub-host 能 ssh 到每台机器，所以所有搬运都在 hub-host 上做中转：
  ssh SRC "cd <base> && tar -chf - <rel>… | zstd -1" | (hub-host 限速泵) | ssh DST "zstd -d | tar -xf -"
然后在 DST 上用同一条清单命令重算 sha256，与源端一致才登记副本。三类东西：
  work:<task>               作业产物（# outputs= 或脚本里 --out*/--output-dir "$XP_WORK/…" 推断），相对 $XP_WORK 的路径
  work-static:<线>:<rel>    作业读、但没有上游作业产出的 $XP_WORK 路径（源码、readout、冻结参照），在线的 home 池测量登记
  env:<tag>                 环境；“搬运”= 在 DST 上跑 tools/envs/build_env.sh <tag> <XP_DATA>（按锁文件重建并自检），不拷文件
数据集（needs 标签）只有登记了大小、且不超过 max_dataset_bytes 的才搬；pool:drive 源用 rclone（DST 有 token 就在 DST 上拉，
否则在 hub-host 上经 proxy 代理中转，与 tools/scripts/drive_queue.py 一致）。受限（restricted）数据永不搬运。

11-20 旁路（见 Relay._load_routes 上方的配置说明）：relay.direct 配了的主机对（某一侧能用自己的钥匙 ssh 到另一侧）
在客户端主机上直接 pull/push，relay.shared_fs 同组且两端目录都在共享盘前缀下的，在一台主机上本地 tar | tar；
字节都不经 hub-host，hub-host 只发起、看进度、核 sha。没配的主机对照旧经 hub-host 中转。

本模块不碰 hub 状态：Relay.submit(job) 排队，pump() 按链路并发上限起线程执行，结束时调 deliver(job)（hub 把它排进自己的
单写线程）。runner 可注入：测试用假的 ssh 执行器。纯标准库。"""
from __future__ import annotations
import glob, hashlib, json, math, os, re, shlex, signal, socket, subprocess, threading, time

import resumable_transfer as _transfer

# ------------------------------------------------------------------ 脚本推断（纯函数）
_REL = r'[\w.*/-]+'
WORK_REF = re.compile(r'\$\{?XP_WORK\}?/(' + _REL + ')')
_ENV_PATH_ASSIGN = re.compile(r'\b(?:PYTHONPATH|PATH|LD_LIBRARY_PATH)\s*=\s*(?:"[^"]*"|\'[^\']*\'|[^\s;]+)')
OUT_ARG = re.compile(r'--out[\w-]*(?:=|\s+)["\']?\$\{?XP_WORK\}?/(' + _REL + ')')
WRITE = re.compile(r'>\s*["\']?([^\s<>]+)["\']?')   # 脚本自己写的文件（cat > rel、>$XP_WORK/rel）：算产物不算输入
BLOB = re.compile(r'\.(pt|pth|ckpt|safetensors|bin|npy|npz|h5|parquet|tar|zst|zip|gz|pkl|joblib|onnx)$', re.I)
SAFE = re.compile(r'^[\w.*/-]+$')
DRIVE_SEGMENT_BYTES = 32 * 2**20


def body(text):
    """脚本去掉注释行（头注释）后的正文。"""
    return '\n'.join(x for x in (text or '').splitlines() if not x.lstrip().startswith('#'))


def norm(rel):
    """规范化相对路径；不安全（绝对、..、奇怪字符）返回 None。"""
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
    """脚本正文里用重定向写的路径（相对 $XP_WORK 或相对 cwd）；这些是作业自己造的中间文件，不当输入。"""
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
    """作业产物（相对 $XP_WORK）：# outputs= 优先；显式写 none/null/- 时返回空（不核验也不回传）；旧作业没写就从 --out*/--output-dir 推断。"""
    raw = [str(x).strip() for x in (declared or ()) if str(x).strip()]
    if raw and all(x.lower() in _OUTPUTS_NONE for x in raw):
        return []
    outs = [r for r in (norm(x) for x in raw if x.lower() not in _OUTPUTS_NONE) if r]
    if outs:
        return sorted(dict.fromkeys(outs))
    return sorted(dict.fromkeys(r for r in (norm(x) for x in OUT_ARG.findall(body(script))) if r))


def work_refs(script):
    """脚本正文里出现的全部 $XP_WORK/<rel>（按出现顺序去重；忽略 PYTHONPATH/PATH/LD_LIBRARY_PATH 赋值里的代码搜索路径，避免把 tools/scripts 整目录当静态数据搬运）。"""
    cleaned = _ENV_PATH_ASSIGN.sub(' ', body(script))
    return list(dict.fromkeys(r for r in (norm(x) for x in WORK_REF.findall(cleaned)) if r))


def inputs_of(script, outputs, code=()):
    """作业读的 $XP_WORK 路径：不在自己产物下；是别的引用或自己产物的上级目录的（如 --nextgen-dir "$XP_WORK/ng"）不算——
    那是根目录参数，整个搬会把别的作业的检查点/导出全带上。代码快照（# code=）不可靠（快照在笔记本上打，服务器本机生成的
    source/ 之类不在里面：11-20 试点 gpu-node-b 缺 phystate），所以不因落在 code 路径下就跳过。返回 (全部引用, 输入)。"""
    refs = work_refs(script)
    written = written_paths(script)
    out = [r for r in refs if not under(r, outputs)]
    roots = refs + list(outputs)
    return out, [r for r in out if not under(r, written) and not any(x != r and x.startswith(r.rstrip('/') + '/') for x in roots)]


# ------------------------------------------------------------------ 远端命令（bash -s 从 stdin 读，避免多层转义）
OUTPUT_MTIME_SLOP_S = 5


def manifest_script(items):
    """items: [(key, base, [rel…]) | (key, base, [rel…], allow_partial) | (key, base, [rel…], allow_partial, min_mtime)]。
    rc=0 ok, 3=missing, 4=base missing, 6=failed the output freshness check."""
    import time as _time
    out = ['set -u', 'export LC_ALL=C']
    for row in items:
        key, base, rels = row[0], row[1], row[2]
        allow_partial = bool(row[3]) if len(row) > 3 else False
        min_mtime = int(row[4]) if len(row) > 4 and row[4] else 0
        strict_after = float(row[5] or 0) if len(row) > 5 else 0
        pats = ' '.join(rels)             # rels 已过 SAFE 校验：只含 [\w.*/-]，不加引号以便通配展开
        miss_cond = '[ -z "$L" ]' if allow_partial else '[ -n "$MISS" ] || [ -z "$L" ]'
        stale_check = ''
        if strict_after:
            # The hub and filesystem clocks can differ, and tar can truncate fractional seconds.
            oldest = strict_after - OUTPUT_MTIME_SLOP_S
            checker = shlex.quote(
                "import os, sys; paths = set(sys.stdin.buffer.read().rstrip(bytes([0])).split(bytes([0]))); "
                "sys.exit(6 if any(p and os.stat(p).st_mtime < float(sys.argv[1]) for p in paths) else 0)"
            )
            stale_check = (
                f'find -L $L $F -print0 | python3 -c {checker} {oldest!r}; CK=$?\n'
                f'if [ "$CK" -ne 0 ]; then echo "ITEM {key} $CK - 0 0 $(echo $L | tr \' \' \'|\')"; exit 0; fi\n'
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
cd {shlex.quote(base)} 2>/dev/null || {{ echo "ITEM {key} 4 - 0 0 -"; exit 0; }}
L=""; MISS=""
for r in {pats}; do if [ -e "$r" ]; then case " $L " in *" $r "*) ;; *) L="$L $r";; esac; else MISS="$MISS $r"; fi; done
if {miss_cond}; then echo "ITEM {key} 3 - 0 0 $(echo $MISS | tr ' ' '|')"; exit 0; fi
set -f; F="-type f -not -path */__pycache__/* -not -name *.pyc"
{stale_check}S=$(find -L $L $F -print0 | sort -z | xargs -0 -r sha256sum | sha256sum | cut -c1-64)
B=$(find -L $L $F -print0 | xargs -0 cat | wc -c | tr -d ' ')
N=$(find -L $L $F -print0 | sort -zu | tr -cd '\\000' | wc -c | tr -d ' ')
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


# ------------------------------------------------------------------ 直连 / 共享盘路由（11-20）的远端命令
DIRECT_SSH_OPTS = ('BatchMode=yes', 'ConnectTimeout=15', 'ServerAliveInterval=15', 'ServerAliveCountMax=4',
                   'StrictHostKeyChecking=accept-new')
# 连接/认证类失败：只在内层 ssh 退出码非 0（或外层到客户端的 ssh 本身失败）时才按这些字样判定，避免把 tar 的
# “Cannot open: Permission denied” 当成认证失败
CONN_ERR = re.compile(r'Permission denied|Connection timed out|Operation timed out|Could not resolve|Connection refused|'
                      r'No route to host|Network is unreachable|Host key verification failed|Connection closed by|'
                      r'Connection reset by|kex_exchange_identification|ssh: connect to host')


def qrels(rels):
    """rels 一般已过 SAFE（不加引号以便通配展开）；不合 SAFE 的（来自外部的数据集路径等）一律 shlex 引号。"""
    return ' '.join(r if SAFE.match(r) else shlex.quote(r) for r in rels)


def _needs_tar_list(rels):
    """2026-11-23：避免超长 rels 撞破 Linux MAX_ARG_STRLEN (128 KB) 触发 OSError(7, 'Argument list too long')。"""
    return len(rels) > 150 or sum(len(r) + 1 for r in rels) > 24000


def _tar_c_parts(rels):
    """返回 (setup_sh, tar_cmd, cleanup_sh, uses_list)。短列表保持原单行 tar 语义；长列表改用临时清单 + tar -T。"""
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


def qpath(p):
    """客户端上的路径：~/ 开头保留 $HOME 展开，其余 shlex 引号。"""
    p = str(p)
    return '"$HOME"/' + shlex.quote(p[2:]) if p.startswith('~/') else shlex.quote(p)


def pid_head(tag, role):
    """把本 shell 所在进程组号写进 /tmp/<tag>.<role>.pid，供超时后从 hub-host 整组杀掉。
    只在 进程组 == 会话（sshd 为非 pty 会话 setsid 过）时才写——否则宁可不写、退回 pkill -f <tag>，绝不误杀 sshd。"""
    return (f'PF=/tmp/{tag}.{role}.pid; PG=$(ps -o pgid= -p $$ 2>/dev/null | tr -d " "); '
            f'SI=$(ps -o sid= -p $$ 2>/dev/null | tr -d " "); '
            f'if [ -n "$PG" ] && [ "$PG" = "$SI" ]; then echo "$PG" > "$PF"; fi\n')


def counter_cmd(tag, bps=0):
    """客户端上的字节计数器（stdin→stdout），每 2 s 往 stderr 打 'XKP <累计字节>'，结束打 'XKP <n> END'；bps>0 时限速。
    hub-host 读外层 ssh 的 stderr 判断有没有进度（不另开轮询连接）。末尾的 tag 参数让 pkill -f 能找到它。"""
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
    """在一台主机上清掉某次直连搬运的全部进程：按 pid 文件整组 TERM → 2s → KILL，再 pkill -f <tag> 兜底。"""
    pat = f'[{tag[0]}]{tag[1:]}'
    return (f'for f in /tmp/{tag}.*.pid; do [ -s "$f" ] || continue; p=$(cat "$f"); '
            f'case "$p" in ""|*[!0-9]*|0|1) continue;; esac; kill -TERM -- "-$p" 2>/dev/null; done\n'
            f'sleep 2\n'
            f'for f in /tmp/{tag}.*.pid; do [ -e "$f" ] || continue; p=$(cat "$f" 2>/dev/null); '
            f'case "$p" in ""|*[!0-9]*|0|1) ;; *) kill -KILL -- "-$p" 2>/dev/null;; esac; rm -f "$f"; done\n'
            f'pkill -KILL -f "{pat}" 2>/dev/null; true\n')


def aside_script(base, rels, ts):
    """DST 上已有同名路径（内容不同）：挪到 <rel>.pre-xk-<ts>，不删任何东西。"""
    q = ' '.join(shlex.quote(r) for r in rels)
    return (f'set -eu\nmkdir -p {shlex.quote(base)}\ncd {shlex.quote(base)}\n'
            f'for r in {q}; do if [ -e "$r" ] || [ -L "$r" ]; then mv "$r" "$r.pre-xk-{ts}"; echo "ASIDE $r"; fi; done\n')


def remote_wrap_cmd(cmd: str, timeout: float, tag: str) -> str:
    """SF-20261202-0920-e6ec：所有发往远端 ssh 的命令一律包进远端 timeout -k 30 独立进程组，并写 /tmp/<tag>.pgid。
    严格不读 stdin、不写 stdout（保护 bash -s 与 tar/zstd 二进制流），即使 hub/ssh 断连，远端 timeout 仍会按时整组收尾。"""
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
    from remote_exec import bounded_command
    return bounded_command(f'export XK_RTOK={shlex.quote(tag)}\n' + inner, t_sec,
                           tag=tag, kill_after=30)



def remote_reap_script(tag: str) -> str:
    """本地 ssh 超时或管道断流时，在远端仅对本人账号下该命令所属进程组与 <tag> 进程发 TERM→KILL，绝不触碰他人进程。"""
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


# ------------------------------------------------------------------ 执行器
class Runner:
    """真实执行器：ssh BatchMode、不复用连接（hub-host 的 ssh 配置关了复用）。pipe() 在本机泵字节并限速。
    11-20 红线（调度总指挥）：每个 ssh 子进程都用 start_new_session 放进独立进程组；中止时 killpg 整组
    （SIGTERM → 3s → SIGKILL），绝不留下孤儿 ssh tar 流。链路限速由 link_bps_cap 保证（vol 走 uplink 0.4 MB/s）。"""
    SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', '-o', 'ControlMaster=no', '-o', 'ControlPath=none',
           '-o', 'ServerAliveInterval=30']

    stall_s = float(os.environ.get('XK_RELAY_STALL_S', '300'))   # 管道连续这么久没有字节流动就掐断（0=不检测）
    ssh_pace_s = float(os.environ.get('XK_SSH_PACE_S', '0.5'))
    _pace_lock = threading.Lock()
    _pace_last: dict[str, float] = {}

    def argv(self, alias, cmd='bash -s'):
        return ['bash', '-c', cmd] if not alias else self.SSH + [alias, cmd]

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
        return subprocess.Popen(argv, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=env, start_new_session=True)

    def _killpg(self, p):
        try:
            pgid = os.getpgid(p.pid)
            os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, OSError):
            return
        for _ in range(30):                       # 最多 3 秒等它退出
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
            alias = argv[-2]
            return list(argv[:-1]) + [remote_wrap_cmd(argv[-1], timeout, tag)], alias, tag
        return argv, '', ''

    @staticmethod
    def _close_pipes(p):
        for f in (p.stdin, p.stdout, p.stderr):
            if f is not None:
                try:
                    f.close()
                except OSError:
                    pass

    def _reap_remote(self, alias, tag):
        """本地超时/stall 后尽力 ssh 到远端按进程组收尾（严格本人 uid + 本次 tag，不阻塞超 15s）。"""
        if not alias or not tag:
            return
        from remote_exec import bounded_command
        cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', '-o', 'ControlMaster=no',
               '-o', 'ControlPath=none', alias, bounded_command('bash -s', 12)]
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
        """src stdout → (限速) → dst stdin。返回 (rc, 传输字节, 秒, 错误)。中止时整组杀掉两个 ssh 并收尾远端进程组，不留孤儿。"""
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

        def watchdog():                  # 11-20 vision 报：ssh/飞连挂住时阻塞读永不返回，单件占槽 20+ 分钟、全池回 home 停摆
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
                if bps and bps > 0:              # 令牌桶：累计字节不超过 bps × 已用时间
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
            err = f'stall: {stalled[0]:.0f}s 无进度（已传 {n} B），掐断重排'
        if err:
            self._killpg(src); self._killpg(dst)
            try:
                src.wait(timeout=10); dst.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        else:
            try:
                # 11-20 12:1x：源端发完后 vol 那端 ssh（zstd|tar）不退出，原来最多等到 6 h 总超时，两槽挂 40+ 分钟；
                # 数据已全部送出，远端收尾不该超过 stall_s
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
        """直连/共享盘搬运：字节不经本机。跑 argv（ssh 客户端主机 'bash -c 脚本' 或 'bash -s' + input），读它 stderr 里计数器打的
        'XKP <n>' 判断进度：连续 stall_s 秒字节数不增长（XK_RELAY_STALL_S，0=不检测）或总超时就整组杀掉本地 ssh；
        远端进程由调用方按 tag 清理，且本层额外包远端 timeout + _reap_remote 兜底。返回 dict(rc, bytes, secs, err, stalled, timeout, ps)。"""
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
        threading.Thread(target=lambda: p.stdout.read(), daemon=True).start()   # stdout 通常为空；排空以免阻塞
        stalled, tmo = 0.0, False
        step = min(1.0, max(0.05, (self.stall_s or 10.0) / 10))
        while p.poll() is None:
            time.sleep(step)
            now = time.time()
            if now - t0 > timeout:
                tmo = True
                break
            if st['end'] is not None:                # 数据已送完：远端收尾与管道版一致，最多再等 max(60, stall_s)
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
            err = f'stall: {stalled:.0f}s 无进度（已传 {st["n"]} B），掐断重排 | {err[-300:]}'
        elif tmo:
            err = f'timeout after {timeout}s | {err[-300:]}'
        rc = p.returncode if p.returncode is not None else -9
        return dict(rc=rc if not (stalled or tmo) else (rc or -9), bytes=st['n'], secs=time.time() - t0, err=err,
                    stalled=stalled, timeout=tmo, ps=st['ps'])


# ------------------------------------------------------------------ 中转站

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
    direct, shared = {}, {}                                  # 类级空默认：测试用 __new__ 造的半成品 Relay 也能 pump
    eph, via_drive, drive_hub, local_pools = {}, frozenset(), False, frozenset({'pool:hub'})   # 11-21 经 Drive：同上，类级空默认

    def __init__(self, cfg, runner=None, deliver=None, xk_dir=None, clock=time.time):
        rc = dict(cfg.get('relay') or {})
        self.cfg, self.rc, self.clock = cfg, rc, clock
        self.enabled = bool(cfg.get('relay')) and bool(rc.get('enabled', True))     # hub.json 没有 relay 段 = 关（旧的目标机 stage 指令）
        self.inline = bool(rc.get('inline', False))          # 测试：pump() 同步执行
        self.hub_host = rc.get('hub_host')
        self._link_stats_cache = (float('-inf'), {})
        self.block_reason = ''
        # 11-20 红线（调度总指挥）：中转的字节流 ssh SRC | ssh DST 必须落在 hub 主机（hub-host）本机；
        # 若 relay 被放到别的机器（比如笔记本）跑，字节就会穿越调用方。hub_host 对不上就整段禁用（fail closed）。
        if self.hub_host and not self.inline and socket.gethostname() != self.hub_host:
            self.enabled = False
            self.block_reason = f'relay must run on hub host {self.hub_host}; this host is {socket.gethostname()}（字节会穿越调用方，已禁用）'
        self.runner = runner or Runner()
        self.deliver = deliver or (lambda job: None)
        self.xk_dir = xk_dir or os.path.dirname(os.path.abspath(__file__))
        self.max_link = int(rc.get('max_per_link', 2))
        self.max_total = int(rc.get('max_total', 2))         # 11-20：并发上限默认 2（调度总指挥）
        self.express_max = int(rc.get('express_max', 2))     # 11-20：满槽后另给 measure/小件的额外并发（仍受 link_max）
        self.link_max = dict(rc.get('link_max', {}))         # "pool:vol" 或 "src->dst" -> 并发上限（vol sshd 有 PerSourcePenalties）
        self.link_bps = dict(rc.get('link_bps', {}))         # 同上 -> 字节/秒上限（vol 走 uplink，0.15–0.4 MB/s）
        self.default_bps = float(rc.get('default_bps', 4e6))
        self.max_dataset_bytes = float(rc.get('max_dataset_bytes', 5e9))
        self.max_static_bytes = float(rc.get('max_static_bytes', 2e9))
        self.env_bytes = float(rc.get('env_bytes', 3e9))     # 求解器估“建环境”耗时用的名义大小
        self.timeout_s = float(rc.get('timeout_s', 6 * 3600))
        self.env_timeout_s = float(rc.get('env_timeout_s', 3 * 3600))
        self.envs_src = os.path.expanduser(rc.get('envs_src') or os.path.join(os.path.dirname(self.xk_dir), 'envs'))
        self.drive = dict(remote=rc.get('drive_remote', 'gdrive-own'),
                          rclone=rc.get('rclone', 'rclone'),
                          conf=os.path.expanduser(rc.get('rclone_conf', '~/.config/rclone/rclone.conf')),
                          proxy=rc.get('drive_proxy', 'http://127.0.0.1:18443'),
                          dst=dict(rc.get('rclone_on', {})))  # pool -> {"rclone": 路径, "conf": token 路径}（gpu-node-b 有自己的 token）
        # 11-21 用户：“只 Drive 中转”。vol 进站只能走飞连（单连接 ~0.1 MB/s），但 vol 经公司代理下 Drive 17 MB/s、
        # hub-host 传 Drive 5–8 MB/s → 进 vol 的拷贝改为 源 → hub-host 流式 rcat 到 Drive 临时目录 → vol rclone cat 解包 → 删临时件。
        # vol 是多人共用的 root：不放长期 token，只推 ≤1 h、无 refresh_token 的临时访问令牌（_eph_push）。
        # pool -> {"rclone": vol 上的 rclone, "conf": 临时令牌落点, "env": {代理}, "tmp": Drive 临时目录}
        self.eph = dict(rc.get('drive_ephemeral', {}))
        self.via_drive = set(rc.get('via_drive', list(self.eph)))
        self._eph_until = {}
        # 11-21 用户同意：Drive 作通用中转站——两端主机都能跑 rclone（本机 / 常驻 token / 临时令牌）且没有直连或共享盘旁路时，
        # 源端直接 rcat 上 Drive、目的端直接 cat 下来，字节不经 hub-host。gpu-cluster/h200 经用户本人的 127.0.0.1:17890 代理连 Google。
        import cluster as _cl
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
        self.direct_default_bps = float(rc.get('direct_default_bps', 50e6))   # 直连/共享盘没配 bps 时求解器用的名义速率
        self.direct, self.direct_pairs, self.shared, self.route_errors = {}, {}, {}, []
        self.direct_bad = {}                                 # 路由 key -> (降级到期时刻, 原因)
        self._proxy_cache = {}                               # proxy_url -> (ts, usable)
        self.drive_gate = None                               # () -> (allowed, max_slots, ext_used)
        self.on_drive_rate_limit = None                      # (src, err, now) -> None
        self._load_routes(rc)

    # -------------------------------------------------------------- 直连 / 共享盘路由（11-20）
    # hub.json relay 段（均可选）：
    #   "direct": {                                    # 主机间直连：字节在两台主机之间走，不经 hub-host
    #     "pool:A->pool:B":  {"client": "src"|"dst"|"pool:X", "target": "-p 17014 root@host", "key": "~/.ssh/xk_direct",
    #                         "bps": 0, "max": 2, "opts": ["StrictHostKeyChecking=accept-new", …]},
    #     "pool:A<->pool:B": {"client": "pool:A", …}  # 同一条物理链路两个方向都用；client 必须写池名
    #   }
    #   client 是开 ssh 的一侧：client==dst → pull（dst 上 ssh target 'tar c' | 解包）；client==src → push（src 打包 | ssh target 解包）。
    #   target = client 上 ssh 到另一侧用的参数（shlex 切分后逐个引号）；key = client 上的私钥路径；bps 不写/0 = 不限速
    #   （求解器按 direct_default_bps 估）；max = 该路由并发（默认 2，两个方向合计），不占 max_total / link_max。
    #   "shared_fs": [{"pools": ["pool:gpu-cluster", "pool:gpu-node-c"], "prefix": "/storage/data/hkust_data/", "run_on": "pool:gpu-node-c",
    #                  "max": 2}]
    #   同组两池、且源/目的 base 都在 prefix 下：在 run_on 主机上本地 tar | tar，不走网络、不经 hub-host。
    #   两种路由都沿用 sha 核对 / add-only / 挪开旧件 / 重封；无进度 stall_s 秒（XK_RELAY_STALL_S）掐断并清远端进程组；
    #   连接/认证失败（ssh 255、Permission denied、Connection timed out、Could not resolve…）立即改走 hub-host 中转，
    #   该路由降级 direct_degrade_s（默认 1800 s），状态见 direct_status()；sha 不一致按原失败语义，不回退。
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
                self.route_errors.append(f'direct {k}: 需要 A->B 或 A<->B、client（src/dst/两端之一的池名）、target、key')
                continue
            self.direct[k] = dict(v, client_pool=cp, max=int(v.get('max', 2)), bps=float(v.get('bps') or 0))
            for pair in ([(a, b), (b, a)] if both else [(a, b)]):
                self.direct_pairs[pair] = k
        for i, g in enumerate(rc.get('shared_fs') or []):
            pools, pre, on = list(g.get('pools') or []), str(g.get('prefix') or ''), g.get('run_on')
            if len(pools) < 2 or not pre.startswith('/') or on not in pools:
                self.route_errors.append(f'shared_fs[{i}]: 需要 ≥2 个 pools、绝对 prefix、run_on ∈ pools')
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
        """src->dst 的旁路：('shared'|'direct', key, cfg) 或 None（走 hub-host 中转）。sb/db 不给时按 work 目录判断共享盘。
        active=True 时跳过降级中的路由；两端都要 relay 可达（hub-host 要能 ssh 到客户端/运行端做控制与核对）。"""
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
        """面板/巡检：每条旁路的配置、在跑数、降级状态与实测速率。"""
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

    # -------------------------------------------------------------- 池 → 主机目录
    def load_pools(self, cfg, rc):
        """池 -> {ssh 别名（'' = 本机）, work, data}。来源：hub.json pools[ssh] + deploy/agent_configs/*.json（work、env.XP_DATA），
        relay.pool_dirs 覆盖。"""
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
            for sp in ac.get('shared_pools') or []:          # 共享池（gpu-node-c）：数据目录同 XP_DATA
                pools.setdefault(sp, {}).setdefault('data', (ac.get('env') or {}).get('XP_DATA'))
        for pool, v in (cfg.get('pools') or {}).items():
            pools.setdefault(pool, {})['ssh'] = v.get('ssh', '')
        for pool, v in (rc.get('pool_dirs') or {}).items():
            pools.setdefault(pool, {}).update(v)
        for pool, d in pools.items():
            if 'ssh' not in d:
                d['ssh'] = '' if pool in local else None      # None = 不可达
        return pools

    def reachable(self, pool):
        d = self.pools.get(pool) or {}
        return self.enabled and d.get('ssh') is not None and bool(d.get('work') or d.get('data'))

    def base(self, pool, root):
        d = self.pools.get(pool) or {}
        return d.get('work') if root == 'work' else d.get('data')

    # -------------------------------------------------------------- 链路限额与带宽表
    def _lim(self, table, src, dst, default):
        for k in (f'{src}->{dst}', dst, src):
            if k in table:
                return table[k]
        return default

    def hub_bps_cap(self, src, dst):
        """经 hub-host 中转时的链路限速。"""
        return float(self._lim(self.link_bps, src, dst, self.default_bps))

    def link_bps_cap(self, src, dst):
        """src->dst 当前生效路由的速率上限：旁路用它自己的 bps（没配 = direct_default_bps，偏高），否则中转限速。"""
        r = self.route_for(src, dst) if src != 'pool:drive' else None
        if r:
            return float(r[2]['bps'] or self.direct_default_bps)
        return self.hub_bps_cap(src, dst)

    def bw_table(self):
        """求解器用的 "src->dst" -> 字节/秒：实测（EWMA）优先，否则按限速上限。src->dst 走旁路（未降级）时用旁路实测；
        另给每条配置的旁路一项 "src->dst@direct" / "@shared"（求解器按精确键查，不受影响；面板/ETA 据此看真实速率）。"""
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
        """route='direct'|'shared'：旁路实测记在 "src->dst@<route>"，与经 hub-host 的中转实测分开。"""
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

    # -------------------------------------------------------------- 队列
    def busy(self, key):
        return key in self.pending or key in self.running

    def submit(self, job):
        """job: dict(kind=measure|copy|env|drive, key=…)。同 key 已在排队/在跑就忽略。measure 同池合批。"""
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
                    if it['aid'] not in run:              # 正在测的不重复排
                        b['items'][it['aid']] = it
                return True
            if job['key'] in self.pending or job['key'] in self.running:
                cur = self.pending.get(job['key'])
                if cur is not None and job.get('purpose') in URGENT_PURPOSES and cur.get('purpose') not in URGENT_PURPOSES:
                    cur['purpose'] = job['purpose']   # 11-21：已在排队的 sync 被待放作业需要 → 升为急用，保留原提交时间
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
        """该池主机上怎么跑 rclone：本机（hub-host）→ {'local': True}；常驻 token（rclone_on）；临时令牌（drive_ephemeral）；不能 → None。"""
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
        """Drive 中转站：两端都能连 Drive 的 copy（旁路优先，pump 里已先判过）。"""
        return (self.drive_hub and not job.get('no_drive') and job.get('kind') == 'copy' and job.get('src') != job.get('dst')
                and self.drive_cfg(job.get('src')) is not None and self.drive_cfg(job.get('dst')) is not None)

    def dst_pulls(self, job):
        """Drive 源的件且 DST 能自己跑 rclone（常驻 token 或临时令牌）。"""
        dst = job.get('dst')
        return job.get('kind') == 'drive' and self._remote_drive_healthy(dst) and (dst in self.drive.get('dst', {}) or dst in self.eph)

    def src_pushes_drive(self, job):
        src = job.get('src')
        return (job.get('kind') == 'drive_push' and self.drive_cfg(src) is not None
                and self._allow_remote_drive_upload(src, int(job.get('bytes') or 0)))

    def cap_link(self, job):
        """并发限额按哪条链路算。11-21：经 Drive 进站的件（dst 配了 drive_ephemeral，或源就是 pool:drive）字节不走飞连，
        不占 dst（vol）的飞连名额，只按 源→Drive 那段算；否则同 link_of。"""
        src, dst = self.link_of(job)
        if dst in self.eph and (src == 'pool:drive' or (
                dst in self.via_drive and job.get('kind') == 'copy' and not job.get('no_drive'))):
            return src, 'pool:drive'
        return src, dst

    def link_of(self, job):
        return (job.get('src') or job.get('pool') or 'hub-host', job.get('dst') or job.get('pool'))

    def pump(self):
        """按并发上限启动排队的作业；inline 模式同步执行。返回启动数。"""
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
                # 11-20 旁路（直连/共享盘）：字节不经 hub-host，不占 max_total / link_max / 快车道，只受本路由并发（默认 2）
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
                    # 11-21：DST 自己从 Drive 拉（rclone_on / drive_ephemeral）：字节不经 hub-host，不占 max_total / 快车道 / 链路名额，
                    # 只限每个 DST 同时 drive_pull_max 个（默认 2）。exp-batch Drive→vol 曾被 4 个慢 gpu-cluster→vol sync 占满总名额挡住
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
                express = job_order(job)[1] == 0          # measure 或 <64 MiB 小件：满槽时走快车道，不被大件/挂住的件堵死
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
        except Exception as e:  # noqa: BLE001 — 一次搬运出错只影响这一项
            res = dict(ok=False, err=f'{type(e).__name__}: {e}'[:300])
        if res.get('fallback'):
            # 旁路连接/认证失败：同一作业立即改走 hub-host 中转（重新排队，按中转并发上限起跑；路由已降级）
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

    # -------------------------------------------------------------- 测量（sha256 清单 + 字节数）
    def measure(self, pool, items, timeout=900):
        """items: [(key, root, rels[, allow_partial])] → {key: {rc, sha, bytes, files, rels}}；ssh 一次测完。"""
        alias = (self.pools.get(pool) or {}).get('ssh')
        script = manifest_script([
            (r[0], self.base(pool, r[1]) or '/nonexistent', r[2],
             bool(r[3]) if len(r) > 3 else False,
             int(r[4]) if len(r) > 4 and r[4] else 0, r[5] if len(r) > 5 else 0)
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
             it.get('strict_after', 0) if it.get('verify_mtime', True) else 0)
            for i, it in enumerate(items)
        ])
        out = {}
        for i, it in enumerate(items):
            r = res.get(str(i)) or dict(rc=5, sha='', bytes=0, files=0, rels=[])
            extra = dict(stale=list(r.get('rels') or [])) if r['rc'] == 6 else {}
            out[it['aid']] = dict(r, ok=r['rc'] == 0, **extra)
        return dict(ok=True, items=out)

    # -------------------------------------------------------------- 搬运 work / work-static / 小数据集
    def codec_of(self, pool):
        if pool not in self.codec:
            alias = (self.pools.get(pool) or {}).get('ssh')
            rc, out, _ = self.runner.run(self.runner.argv(alias, 'command -v zstd || true'), timeout=60)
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
        """job: src, dst, root, rels, sha, (src_base, dst_base 可选：数据集)。先核 DST，已一致就跳过；否则挪开旧的再传，传完核 sha。
        add_only（回 home 用）：绝不覆盖 DST 上已存在的文件——tar 解包用 --skip-old-files，只补缺失的，旧文件原样保留。"""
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
            # 共享盘上两池同一目录（如 XP_DATA 都在 NAS 同一路径）：本来就是同一份文件，绝不挪开（会挪走源）、也不拷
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
            enc, dec = ('zstd -1 -q -c -T2', 'zstd -d -q -c') if cz == 'zstd' else ('gzip -n -1 -c', 'gzip -d -c')
            if job.get('delta'):
                pys, pyd = self.py_np_of(src), self.py_np_of(dst)
                if pys and pyd:
                    enc = f"{delta_tar_cmd('enc', pys)} | {enc}"
                    dec = f"{dec} | {delta_tar_cmd('dec', pyd)}"
                    cz = cz + '+tdelta'
        tar_setup, tar_c, tar_clean, uses_tar_list = _tar_c_parts(rels)
        # 11-20 12:2x：--keep-old-files 遇到已有文件退出 2，上次被掐的半截搬运让该件此后每次重试都失败（Cannot open: File exists）；
        # --skip-old-files 同样绝不覆盖，只是静默跳过已有文件，内容是否一致由传完后的 sha 核对把关
        keep = ' $K' if add_only else ''
        probe = ('K=$(tar --skip-old-files -cf /dev/null /dev/null 2>/dev/null && echo --skip-old-files || echo -k); '
                 if add_only else '')                     # GNU tar 用 --skip-old-files；bsdtar（本机测试）的 -k 同义
        resumed = None
        if rkind != 'shared' and exp and 2**20 <= int(job.get('bytes') or 0) <= int(self.rc.get('resume_max_bytes', 512 * 2**20)):
            resumed = self._resumable_copy(job, route, via_drive, sa, da, sb, db, tar_setup, tar_c, tar_clean, enc, dec, probe, keep, cz)
        if resumed is not None:
            rc, n, secs, err, fb = resumed
            if fb:
                self.degrade(route[1], err)
                return dict(ok=False, fallback=True, err=f'{rkind} {src}->{dst}: {err}'[:400])
            if rc:
                return dict(ok=False, err=f'transfer {src}->{dst}: {err}', bytes=n, secs=secs, route=rkind or ('drive' if via_drive else 'hub'))
        elif route:
            rc, n, secs, err, fb = self._bypass(route, src, dst, sb, db, tar_c, enc, dec, probe, keep,
                                                tar_setup=tar_setup, tar_clean=tar_clean)
            if fb:
                self.degrade(route[1], err)
                return dict(ok=False, fallback=True, err=f'{rkind} {src}->{dst} 连接失败，改走 hub-host 中转: {err}'[:400])
            if rc:
                return dict(ok=False, err=f'transfer {src}->{dst} ({rkind}): {err}', bytes=n, secs=secs, route=rkind)
        elif via_drive:
            rc, n, secs, err = self._copy_via_drive(src, dst, sa, da, sb, db, tar_c, enc, dec, probe, keep, cz,
                                                    tar_setup=tar_setup, tar_clean=tar_clean,
                                                    size_bytes=int(job.get('bytes') or 0))
            if rc:
                return dict(ok=False, err=f'transfer {src}->{dst} (via drive): {err}', bytes=n, secs=secs, route='drive')
        else:
            d_cmd = f'{probe}mkdir -p {shlex.quote(db)} && cd {shlex.quote(db)} && {dec} | tar -xf -{keep}'
            if uses_tar_list:
                s_script = f'set -o pipefail\ncd {shlex.quote(sb)} || exit 3\n{tar_setup}trap {shlex.quote(tar_clean)} EXIT\n{tar_c} | {enc}\n'
                rc, n, secs, err = self.runner.pipe(self.runner.argv(sa, 'bash -s'), self.runner.argv(da, d_cmd),
                                                    self.hub_bps_cap(src, dst), self.timeout_s, src_input=s_script)
            else:
                s_cmd = f'cd {shlex.quote(sb)} && {tar_c} | {enc}'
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

    def _resumable_copy(self, job, route, via_drive, sa, da, sb, db, tar_setup, tar_c, tar_clean, enc, dec, probe, keep, cz):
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
            f'cd {q(sb)}\n{tar_setup}{tar_c} | {enc} > "$TMP"\n'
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
        extract = (f'set -o pipefail; {probe}mkdir -p {q(db)} && cd {q(db)} '
                   f'&& {dec} < {part} | tar -xf -{keep}')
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

    # -------------------------------------------------------------- 11-21 经 Drive 进站（vol）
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
        """hub-host 上 Drive token（自动续期的那份）里取当前访问令牌与公开 client_id；剩余 <40 分钟先让 rclone 续一次。"""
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
        """给 dst 推一份只含访问令牌（保留公开 client_id，无 client_secret/refresh_token、≤1 h 过期）的 rclone 配置。"""
        cfg = self.drive_cfg(dst) or {}
        if not cfg.get('ephemeral'):
            return True                                   # 本机 / 常驻 token：不用推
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
        """Check whether source pool allows direct remote upload for size_bytes; falls back to hub pipe when exceeded."""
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

    def _copy_via_drive(self, src, dst, sa, da, sb, db, tar_c, enc, dec, probe, keep, cz, tar_setup='', tar_clean='', size_bytes=0):
        """经 Drive 中转：上传——源端能连 Drive、未超直传上限且开了 drive_hub 就在源端直接 rcat，否则经 hub-host 流式 rcat；
        下载——目的端 rclone cat 解包（本机就本地跑）。无论成败都删临时件。返回 (rc, 字节, 秒, 错误)。"""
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
                s_script = f'set -o pipefail\ncd {q(sb)} || exit 3\n{tar_setup}trap {q(tar_clean)} EXIT\n{tar_c} | {enc}\n'
                return self.runner.pipe(self.runner.argv(sa, 'bash -s'),
                                        self.runner.argv('', f'{rcl} rcat {q(tmp)}'),
                                        self.hub_bps_cap(src, 'pool:drive'), self.timeout_s, src_input=s_script, env=ld_env)
            return self.runner.pipe(self.runner.argv(sa, f'cd {q(sb)} && {tar_c} | {enc}'),
                                    self.runner.argv('', f'{rcl} rcat {q(tmp)}'),
                                    self.hub_bps_cap(src, 'pool:drive'), self.timeout_s, env=ld_env)

        if self.drive_hub and scfg and not scfg.get('local') and self._allow_remote_drive_upload(src, size_bytes) and self._eph_push(src):
            if tar_setup:
                up = f'set -o pipefail\ncd {q(sb)} || exit 3\n{tar_setup}trap {q(tar_clean)} EXIT\n{tar_c} | {enc} | {on(scfg)} rcat {q(tmp)}\n'
                rc, out, err = self.runner.run(self.runner.argv(sa, 'bash -s'), input=up, timeout=self.timeout_s)
            else:
                up = f'set -o pipefail; cd {q(sb)} && {tar_c} | {enc} | {on(scfg)} rcat {q(tmp)}'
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
            body = lambda r: f'set -o pipefail; {probe}mkdir -p {q(db)} && cd {q(db)} && {r} cat {q(tmp)} | {dec} | tar -xf -{keep}'
            if dcfg.get('local'):
                rc2, out, err2 = self.runner.run(self.runner.argv('', 'bash -c ' + q(body(rcl))), timeout=self.timeout_s, env=ld_env)
            elif dcfg and self._eph_push(dst):
                rc2, out, err2 = self.runner.run(self.runner.argv(da, 'bash -c ' + q(body(on(dcfg)))), timeout=self.timeout_s)
                if rc2 and self._note_remote_drive_err(dst, err2):
                    d_cmd = f'set -o pipefail; {probe}mkdir -p {q(db)} && cd {q(db)} && {dec} | tar -xf -{keep}'
                    rc2, _, _, err2 = self.runner.pipe(
                        [self.drive['rclone'], '--config', self.drive['conf'], 'cat', tmp],
                        self.runner.argv(da, 'bash -c ' + q(d_cmd)),
                        self.link_bps_cap('pool:drive', dst), self.timeout_s, env=ld_env,
                    )
            else:
                d_cmd = f'set -o pipefail; {probe}mkdir -p {q(db)} && cd {q(db)} && {dec} | tar -xf -{keep}'
                rc2, _, _, err2 = self.runner.pipe(
                    [self.drive['rclone'], '--config', self.drive['conf'], 'cat', tmp],
                    self.runner.argv(da, 'bash -c ' + q(d_cmd)),
                    self.link_bps_cap('pool:drive', dst), self.timeout_s, env=ld_env,
                )
            return rc2, n, self.clock() - t0, (f'drive -> {dst}: {err2[-300:]}' if rc2 else '')
        finally:
            self.runner.run(self.runner.argv('', f'{rcl} deletefile {q(tmp)}'), timeout=120, env=ld_env)

    def _bypass(self, route, src, dst, sb, db, tar_c, enc, dec, probe, keep, tar_setup='', tar_clean='', sink=None):
        """旁路搬运（直连 pull/push 或共享盘本地管道）。返回 (rc, 字节, 秒, 错误, 是否改走中转)。"""
        kind, rkey, cfg = route
        tag = 'xkd-' + os.urandom(6).hex()
        bps = cfg.get('bps') or 0
        cnt = counter_cmd(tag, bps)
        q = shlex.quote
        trap_clean = f'rm -f "$PF"; {tar_clean}' if tar_clean else 'rm -f "$PF"'
        if kind == 'shared':
            cpool, far, mode = cfg['run_on'], None, 'shared'
            body = (f'{probe}mkdir -p {q(db)} || exit 3\ncd {q(sb)} || exit 3\n'
                    f'{tar_setup}{tar_c} | {cnt} | (cd {q(db)} && tar -xf -{keep})\n')
            ssh_i = None
        else:
            cpool = cfg['client_pool']
            mode = 'push' if cpool == src else 'pull'
            far = dst if mode == 'push' else src
            opts = cfg.get('opts') or DIRECT_SSH_OPTS
            if cfg.get('opts'):                         # 自定 opts 也保留 BatchMode/ConnectTimeout
                opts = ['BatchMode=yes', 'ConnectTimeout=15'] + [o for o in opts if not o.startswith(('BatchMode', 'ConnectTimeout'))]
            ssh = 'ssh' + (' -n' if mode == 'pull' else '') + f' -i {qpath(cfg["key"])}' + \
                  ''.join(f' -o {q(o)}' for o in opts) + ' ' + ' '.join(q(a) for a in shlex.split(cfg['target']))
            far_tmo = max(5, int(math.ceil(float(self.timeout_s or 600))) + 5)
            from remote_exec import bounded_command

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
                    # 远端 pull 超长清单：用 bash -s stdin 传入，避免内层 ssh argv 超长
                    fe = '__XK_FAR_' + os.urandom(5).hex() + '__'
                    far_s = (pid_head(tag, 'far') + f'set -o pipefail\ncd {q(sb)} || exit 3\n{tar_setup}'
                             f'trap \'rm -f "$PF"; {tar_clean}\' EXIT\n{tar_c} | {enc}\n')
                    ssh_no_n = ssh.replace('ssh -n ', 'ssh ', 1)
                    body = (f'{probe}mkdir -p {q(db)} && cd {q(db)} || exit 3\n'
                            f'{ssh_no_n} {q(far_wrap("bash -s"))} <<\'{fe}\' | {cnt} | {dec} | tar -xf -{keep}\n{far_s}{fe}\n')
                else:
                    far_s = (pid_head(tag, 'far') + f'set -o pipefail; cd {q(sb)} && {tar_c} | {enc}; r=$?; rm -f "$PF"; exit $r')
                    body = (f'{probe}mkdir -p {q(db)} && cd {q(db)} || exit 3\n'
                            f'{ssh} {q(far_wrap("bash -c " + q(far_s)))} | {cnt} | {dec} | tar -xf -{keep}\n')
                ssh_i = 0
            else:
                far_s = (pid_head(tag, 'far') + f'set -o pipefail; {probe}mkdir -p {q(db)} && cd {q(db)} && {dec} | tar -xf -{keep}; '
                         f'r=$?; rm -f "$PF"; exit $r')
                body = f'cd {q(sb)} || exit 3\n{tar_setup}{tar_c} | {enc} | {cnt} | {ssh} {q(far_wrap("bash -c " + q(far_s)))}\n'
                ssh_i = -1
        script = pid_head(tag, 'client') + f"trap '{trap_clean}' EXIT\n" + body + PS_TAIL
        alias = self.pools[cpool]['ssh']
        if tar_setup or len(script) > 48000:
            r = self.runner.direct(self.runner.argv(alias, 'bash -s'), self.timeout_s, input=script)
        else:
            r = self.runner.direct(self.runner.argv(alias, 'bash -c ' + q(script)), self.timeout_s)
        rc, ps, err = r['rc'], r.get('ps'), r.get('err') or ''
        if rc:
            # 失败（含 stall/超时）一律清两端：客户端整组 + 远端（直连另一侧）整组，不留孤儿 tar/ssh
            hosts = [alias] + ([self.pools[far]['ssh']] if far else [])
            for h in dict.fromkeys(hosts):
                try:
                    self.runner.run(self.runner.argv(h), input=direct_kill_script(tag), timeout=60)
                except Exception:  # noqa: BLE001 — 清理失败不影响结果上报
                    pass
        if rc and (r.get('stalled') or r.get('timeout')):
            self.degrade(rkey, err)                       # 挂住：本次按原语义失败重排，路由降级让重试走中转
            return rc or 1, r.get('bytes', 0), r.get('secs', 0.0), f'{mode}: {err}', False
        fb = False
        if rc:
            if not ps:                                    # 外层（hub-host→客户端）就没跑起来
                fb = rc == 255 or bool(CONN_ERR.search(err))
            elif ssh_i is not None:                       # 内层 ssh（pull 管道首、push 管道尾）的退出码
                s = ps[ssh_i]
                fb = s == 255 or (s != 0 and bool(CONN_ERR.search(err)))
        return rc, r.get('bytes', 0), r.get('secs', 0.0), f'{mode}: {err}' if rc else '', fb

    def _verify(self, job, src, dst, sb, db, rels, exp, add_only, n, secs, cz):
        post = self._measure_at(dst, db, rels)
        if post.get('rc') != 0:
            return dict(ok=False, err=f'after transfer, paths missing on {dst}: {post.get("rels")}', bytes=n, secs=secs)
        if exp and post['sha'] != exp and job.get('root') == 'work':
            # 11-20 12:4x：作业产物登记后源目录又被写入（如 verify 作业往同一目录补文件），登记 sha 过时，每次重试必然不一致。
            # 源端现状与 DST 一致 → 按现状重封，不再无限重试
            now_src = self._measure_at(src, sb, rels)
            if now_src.get('rc') == 0 and now_src.get('sha') == post['sha']:
                return dict(ok=True, sha=post['sha'], bytes=n, secs=secs, data_bytes=post.get('bytes', 0), base=db, codec=cz,
                            resealed=dict(old=exp, bytes=int(now_src.get('bytes') or post.get('bytes') or 0)))
        if exp and post['sha'] != exp:
            extra = ''
            if add_only and rels:
                extra = self._conflict_detail(src, sb, dst, db, rels)
            kept = (f'（add-only：DST 已有且内容不同的文件被保留{extra}）') if add_only else ''
            return dict(ok=False, err=f'sha256 mismatch on {dst}: {post["sha"][:12]} != {exp[:12]}{kept}', bytes=n, secs=secs)
        return dict(ok=True, sha=post['sha'], bytes=n, secs=secs, data_bytes=post.get('bytes', 0), base=db, codec=cz)

    def _file_stats_at(self, pool, base, rels):
        """Best-effort per-file sha256 + mtime lookup for dst_conflict diagnostics (never raises)."""
        alias = (self.pools.get(pool) or {}).get('ssh')
        if not alias or not base or not rels:
            return {}
        script = (
            "python3 -c 'import hashlib,json,os,sys\n"
            "base=sys.argv[1]; out={}\n"
            "for r in sys.argv[2:]:\n"
            " p=os.path.join(base,r)\n"
            " if os.path.isfile(p):\n"
            "  st=os.stat(p); h=hashlib.sha256()\n"
            "  with open(p,\"rb\") as f:\n"
            "   for b in iter(lambda: f.read(65536), b\"\"): h.update(b)\n"
            "  out[r]=[h.hexdigest()[:12], int(st.st_mtime), int(st.st_size)]\n"
            "print(json.dumps(out))' "
            + shlex.quote(base) + ' ' + ' '.join(shlex.quote(r) for r in list(rels)[:16])
        )
        try:
            rc, out, _ = self.runner.run(self.runner.argv(alias, script), timeout=30)
            if rc == 0 and out:
                doc = json.loads(out.strip().splitlines()[-1])
                return doc if isinstance(doc, dict) else {}
        except Exception:
            pass
        return {}

    def _conflict_detail(self, src, sb, dst, db, rels, max_items=4):
        s_map = self._file_stats_at(src, sb, rels)
        d_map = self._file_stats_at(dst, db, rels)
        if not s_map or not d_map:
            return ''
        diffs = []
        fmt = lambda ts: time.strftime('%m-%d %H:%M', time.localtime(ts)) if ts else '?'
        for r in rels:
            sv, dv = s_map.get(r), d_map.get(r)
            if sv and dv and sv[0] != dv[0]:
                diffs.append(f'{r} [src={fmt(sv[1])}({sv[0]}) vs dst={fmt(dv[1])}({dv[0]}) @ {os.path.join(db, r)}]')
                if len(diffs) >= max_items:
                    break
        return ('；冲突：' + ', '.join(diffs)) if diffs else ''

    def _measure_at(self, pool, base, rels):
        alias = (self.pools.get(pool) or {}).get('ssh')
        rc, out, err = self.runner.run(self.runner.argv(alias), input=manifest_script([('x', base, rels)]), timeout=900)
        return parse_manifest(out).get('x') or dict(rc=rc or 5, err=err)

    # -------------------------------------------------------------- 环境：DST 上按锁文件重建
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
            for cand in (hname, hname + '-native', hname.replace('-theta', '-native')):
                if cand in pmap:
                    out.add(pmap[cand])
            for p, d in (self.pools or {}).items():
                if d.get('ssh') == hname or p == 'pool:' + hname:
                    out.add(p)
        return out

    def do_env(self, job):
        """把 tools/envs/build_env.sh 与 tools/envs/<tag>/ 送到 DST 的 $XP_DATA/_xk_envsrc，再跑
        build_env.sh <tag> <XP_DATA>；契约：退出 0 且打印 'ENV_OK <tag> <sha>'。"""
        tag, dst = job['tag'], job['dst']
        data = self.base(dst, 'data')
        if not data or not self.reachable(dst):
            return dict(ok=False, err=f'{dst} not reachable or has no XP_DATA')
        if not self.env_buildable(tag):
            return dict(ok=False, err=f'tools/envs/{tag} or build_env.sh missing on relay host')
        da = self.pools[dst]['ssh']
        stage = os.path.join(data, '_xk_envsrc')
        repo = os.path.dirname(os.path.dirname(self.envs_src))        # tools/envs → 仓库根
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

    # -------------------------------------------------------------- pool:drive 源（rclone）
    def do_drive(self, job):
        """job: path（可带 @挂载名）、name（落到 $XP_DATA/<name>；root=='work' 时直接解回 $XP_WORK）、dst。"""
        dst, name = job['dst'], job['name']
        path = job['path'].partition('@')[0]
        is_work = job.get('root') == 'work'
        base_dir = self.base(dst, 'work' if is_work else 'data')
        if not base_dir or not self.reachable(dst):
            return dict(ok=False, err=f'{dst} not reachable')
        da, remote = self.pools[dst]['ssh'], f"{self.drive['remote']}:{path}"
        target = base_dir if is_work else os.path.join(base_dir, name)
        packed = path.endswith(('.tar.zst', '.tar.gz', '.tgz', '.tar'))
        dec = 'zstd -d -q -c |' if path.endswith('.zst') else ('gzip -dc |' if path.endswith(('.tar.gz', '.tgz')) else '')
        dec_stream = 'zstd -d -q -c' if path.endswith('.zst') else ('gzip -dc' if path.endswith(('.tar.gz', '.tgz')) else '')
        on = self.drive['dst'].get(dst) if self._remote_drive_healthy(dst) else None
        if not on and dst in self.eph and self._remote_drive_healthy(dst):
            if self._eph_push(dst):
                on = self.eph[dst]
            elif not packed:
                return dict(ok=False, err=f'push drive token to {dst} failed')
        q = shlex.quote
        if is_work:
            if not packed:
                return dict(ok=False, err='work replica on Drive must be packed .tar/.tar.zst/.tar.gz')
            resumed = self._try_resumable_drive_pull(dst, da, remote, on, dec_stream, f'mkdir -p {q(base_dir)} && tar -xf - -C {q(base_dir)}')
            if resumed is not None:
                rc, err = resumed
                if rc:
                    return dict(ok=False, err=f'resumable drive work -> {dst}: {err[-300:]}')
            else:
                rc, err = 1, ''
                if on:
                    rcl = _transfer.rclone_cmd_prefix(on)
                    cmd = f'set -o pipefail; mkdir -p {q(base_dir)} && {rcl} cat {q(remote)} | {dec} tar -xf - -C {q(base_dir)}'
                    rc, out, err = self.runner.run(self.runner.argv(da, 'bash -c ' + q(cmd)), timeout=self.timeout_s)
                    if rc and not self._note_remote_drive_err(dst, err):
                        return dict(ok=False, err=f'rclone work on {dst}: {self.summarize_rclone_err(err)}')
                if rc:
                    env = self._local_drive_env()
                    d_cmd = f'set -o pipefail; mkdir -p {q(base_dir)} && {dec} tar -xf - -C {q(base_dir)}'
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
                    return dict(ok=False, err=f'Drive 目录副本经 hub-host 中转需先落盘；{dst} 没配 rclone，改登记打包副本（.tar.zst）')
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
        ext, enc = ('zst', 'zstd -1 -q -c -T2') if cz == 'zstd' else ('gz', 'gzip -n -1 -c')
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
                s_script = f'set -o pipefail\ncd {q(sb)} || exit 3\n{tar_setup}trap {q(tar_clean)} EXIT\n{tar_c} | {enc}\n'
                return self.runner.pipe(self.runner.argv(sa, 'bash -s'),
                                        self.runner.argv('', f'{rcl_local} rcat {q(rem_arc)}{tps_sfx}'),
                                        0, self.timeout_s, src_input=s_script, env=ld_env)
            s_cmd = f'cd {q(sb)} && {tar_c} | {enc}'
            return self.runner.pipe(self.runner.argv(sa, s_cmd),
                                    self.runner.argv('', f'{rcl_local} rcat {q(rem_arc)}{tps_sfx}'),
                                    0, self.timeout_s, env=ld_env)

        used_pipe = False
        if (scfg and not scfg.get('local')
                and self._allow_remote_drive_upload(src, int(job.get('bytes') or 0))
                and self._eph_push(src)):
            if uses_tar_list:
                up = f'set -o pipefail\ncd {q(sb)} || exit 3\n{tar_setup}trap {q(tar_clean)} EXIT\n{tar_c} | {enc} | {on_fn(scfg)} rcat {q(rem_arc)}{tps_sfx}\n'
                rc, _, err = self.runner.run(self.runner.argv(sa, 'bash -s'), input=up, timeout=self.timeout_s)
            else:
                up = f'set -o pipefail; cd {q(sb)} && {tar_c} | {enc} | {on_fn(scfg)} rcat {q(rem_arc)}{tps_sfx}'
                rc, _, err = self.runner.run(self.runner.argv(sa, 'bash -c ' + q(up)), timeout=self.timeout_s)
            if rc and self._note_remote_drive_err(src, err):
                used_pipe = True
                rc, _, _, err = _pipe_push()
        elif scfg and scfg.get('local'):
            up = f'set -o pipefail; cd {q(sb)} && {tar_setup}{tar_c} | {enc} | {rcl_local} rcat {q(rem_arc)}{tps_sfx}'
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
