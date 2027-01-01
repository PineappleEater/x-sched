"""The ways over a cloud drive (`pool:drive`): uploads and downloads with rclone, on the nodes or on the machine of the Hub."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import socket
import time

from . import resumable_transfer as _transfer
from .relay_commands import _tar_c_parts, qpath

DRIVE_SEGMENT_BYTES = 32 * 2**20


class RelayDriveMixin:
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
