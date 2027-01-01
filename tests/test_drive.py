"""Google Drive: who may write to it, and nodes that cannot reach it."""
import hashlib
import json
import os
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from support.agents import bare_agent
from support.home import new_folder
from support.hubs import HubCase, add_host, new_hub, serve
from support.relay import FakeSSH, RelayCase, write
from support.wait import wait_until

from x_sched.kernel import agent as A, hub_drive, hub_snapshot, relay_runner, resumable_transfer, solver
from x_sched.kernel.agent import sign
from x_sched.kernel.relay import Relay

NOW = 1_760_000_000.0

FAKE_RCLONE = r'''#!/bin/bash
args=(); while [ $# -gt 0 ]; do case "$1" in --config) shift 2;; -*) shift;; *) args+=("$1"); shift;; esac; done
op=${args[0]}; p=${args[1]#*:}
case "$op" in
  rcat) mkdir -p "$(dirname "$FAKE_DRIVE/$p")"; cat > "$FAKE_DRIVE/$p";;
  cat) cat "$FAKE_DRIVE/$p";;
  deletefile) rm -f "$FAKE_DRIVE/$p";;
  about) exit 0;;
esac
'''


class LeaseTests(unittest.TestCase):
    def setUp(self):
        self.td = new_folder(self)
        self.key_node = b"node-a-secret-key"
        Path(self.td, "node-a.key").write_bytes(self.key_node)
        self.hub = new_hub(self.td, keys={name: os.path.join(self.td, name + ".key") for name in ("admin", "node-a")}, pools_of_host={"node-a": "pool:a"}, drive_write_max=2,
                           relay={"enabled": True, "inline": True, "hub_host": "local", "drive_tpslimit": 4, "drive_tpslimit_burst": 8})
        self.now = 1_700_000_000.0

    def test_hub_drive_lease_capacity_ttl_release_and_backoff(self):
        r1 = self.hub.drive.op_lease({"action": "acquire", "lease_id": "l1", "holder": "team-a:1", "line": "team-a", "host": "node-a", "what": "ds1", "ttl_s": 120}, self.now)
        self.assertTrue(r1["granted"])
        r2 = self.hub.drive.op_lease({"action": "acquire", "lease_id": "l2", "holder": "team-b:2", "line": "team-b", "host": "node-b", "what": "ds2", "ttl_s": 120}, self.now + 1)
        self.assertTrue(r2["granted"])
        r3 = self.hub.drive.op_lease({"action": "acquire", "lease_id": "l3", "holder": "team-c:3", "line": "team-c", "host": "node-c", "what": "ds3"}, self.now + 2)
        self.assertFalse(r3["granted"])
        self.assertEqual(r3["reason"], "slots_full")

        self.assertTrue(self.hub.drive.op_lease({"action": "renew", "lease_id": "l1", "ttl_s": 200}, self.now + 100)["granted"])
        r3_after = self.hub.drive.op_lease({"action": "acquire", "lease_id": "l3", "holder": "team-c:3", "line": "team-c", "host": "node-c", "what": "ds3"}, self.now + 130)
        self.assertTrue(r3_after["granted"])
        self.assertEqual([h["id"] for h in r3_after["holders"]], ["l1", "l3"])

        self.assertTrue(self.hub.drive.op_lease({"action": "release", "lease_id": "l1"}, self.now + 135)["released"])
        self.assertTrue(self.hub.drive.op_lease({"action": "release", "lease_id": "l3"}, self.now + 135)["released"])
        self.assertEqual(self.hub.drive.snapshot(self.now + 136)["used"], 0)

        bo = self.hub.drive.op_lease({"action": "backoff", "by": "team-a:node-a", "reason": "403 userRateLimitExceeded", "wait_s": 180}, self.now + 140)
        self.assertGreater(bo["backoff_remaining_s"], 170)
        blocked = self.hub.drive.op_lease({"action": "acquire", "lease_id": "l4", "holder": "team-a:4", "line": "team-a", "host": "node-a"}, self.now + 200)
        self.assertFalse(blocked["granted"])
        self.assertEqual(blocked["reason"], "rate_limit_backoff")
        ok_after = self.hub.drive.op_lease({"action": "acquire", "lease_id": "l4", "holder": "team-a:4", "line": "team-a", "host": "node-a"}, self.now + 330)
        self.assertTrue(ok_after["granted"])

    def test_http_drive_lease_endpoints_loopback_and_node_auth(self):
        url = serve(self, self.hub)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{url}/v1/drive/leases", timeout=3) as resp:
            st0 = json.load(resp)
        self.assertEqual((st0["max_slots"], st0["used"]), (2, 0))

        def post(payload):
            body, ts = json.dumps(payload).encode(), str(int(time.time()))
            headers = {"Content-Type": "application/json", "X-XK-Id": "node-a", "X-XK-Ts": ts, "X-XK-Sig": sign(self.key_node, "POST", "/v1/drive/lease", body, ts)}
            with opener.open(urllib.request.Request(f"{url}/v1/drive/lease", data=body, headers=headers, method="POST"), timeout=3) as resp:
                return json.load(resp)

        acq = post({"action": "acquire", "lease_id": "node-l1", "holder": "team-a:node-a", "line": "team-a", "what": "ds1"})
        self.assertTrue(acq["granted"])
        self.assertEqual(acq["holders"][0]["host"], "node-a")
        rel = post({"action": "release", "lease_id": "node-l1"})
        self.assertTrue(rel["released"])
        self.assertEqual(rel["used"], 0)

    def test_relay_drive_push_respects_global_gate_tpslimit_and_reports_403(self):
        calls = []

        class MockRunner:
            def argv(self, host, cmd):
                return [host or "local", cmd]

            def run(self, argv, input=None, timeout=60, env=None):
                calls.append(argv)
                if " cat " in argv[1]:
                    return 1, "", "not found"
                return 1, "", "ERROR : 403 userRateLimitExceeded"

            def pipe(self, src_argv, dst_argv, bps, timeout, src_input=None, env=None):
                calls.append(dst_argv)
                return 1, 0, 0.1, "403 userRateLimitExceeded"

        rate_hits = []
        r = Relay(
            {"relay": {"enabled": True, "inline": True, "hub_host": "local", "drive_tpslimit": 4, "drive_tpslimit_burst": 8,
                       "pool_dirs": {"pool:local": {"work": self.td, "ssh": ""}},
                       "local_pools": ["pool:local"]}},
            runner=MockRunner(),
            clock=lambda: self.now,
        )
        r.drive_gate = lambda _now: (True, 2, 0)
        r.on_drive_rate_limit = lambda src, err, now: rate_hits.append((src, err, now))

        res = r.do_drive_push({
            "kind": "drive_push",
            "src": "pool:local",
            "src_base": self.td,
            "rels": ["a.txt"],
            "drive_dir": "phd-data/team-a/runs/2026-12-07/job1",
            "sha": "deadbeef",
        })
        self.assertFalse(res["ok"])
        rcat_cmds = [c[1] for c in calls if "rcat" in c[1]]
        self.assertTrue(rcat_cmds)
        self.assertIn("--tpslimit=4 --tpslimit-burst=8", rcat_cmds[0])
        self.assertEqual(len(rate_hits), 1)
        self.assertIn("userRateLimitExceeded", rate_hits[0][1])

        r.inline = False
        r.pending[("drive_push", "work:j1")] = {"kind": "drive_push", "src": "pool:local", "dst": "pool:drive"}
        r.drive_gate = lambda _now: (True, 2, 2)
        self.assertEqual(r.pump(), 0)
        r.drive_gate = lambda _now: (False, 2, 0)
        self.assertEqual(r.pump(), 0)


class CoordinatorTests(unittest.TestCase):
    def test_drive_lease_coordinator_standalone_and_hub_composition(self):
        events = []
        dirty = []
        coord = hub_drive.DriveLeaseCoordinator(
            {'drive_write_max': 1, 'pools': {'pool:a': {'ssh': 'node-a'}}},
            log_fn=lambda ev, **kw: events.append((ev, kw)),
            mark_dirty=lambda: dirty.append(True),
        )
        self.assertEqual(coord.write_max(), 1)
        g1 = coord.op_lease({'action': 'acquire', 'lease_id': 'l1', 'host': 'node-a', 'ttl_s': 60}, NOW)
        self.assertTrue(g1['granted'])
        g2 = coord.op_lease({'action': 'acquire', 'lease_id': 'l2', 'host': 'node-b'}, NOW + 1)
        self.assertFalse(g2['granted'])
        self.assertEqual(g2['reason'], 'slots_full')

        coord.relay_rate_limit('pool:a', '429 automated queries', now=NOW + 2, scope='host')
        self.assertIn('node-a', coord.snapshot(NOW + 3)['host_backoffs'])
        coord.op_lease({'action': 'release', 'lease_id': 'l1'}, NOW + 4)
        blocked_host = coord.op_lease({'action': 'acquire', 'lease_id': 'l3', 'host': 'node-a'}, NOW + 5)
        self.assertFalse(blocked_host['granted'])
        self.assertEqual(blocked_host['reason'], 'host_egress_backoff')
        self.assertTrue(any(e == 'DRIVE_EGRESS_BACKOFF' for e, _ in events))
        self.assertTrue(dirty)


class RefusalTests(RelayCase):
    gib, relay = 48.0, dict(verify_timeout_s=60.0)

    def test_rclone_crash_sanitized_and_per_host_429_backoff(self):
        pref = resumable_transfer.rclone_cmd_prefix({'rclone': 'rclone', 'conf': '/tmp/r.conf'})
        self.assertIn('GOMAXPROCS=4', pref)
        raw_crash = "fatal error: runtime.newosproc\n    0x7f0ab4a56bda\nrdx    0x0\nrdi    0x2\nrsp    0x7f0a86ffc7b8\n"
        summary = Relay.summarize_rclone_err(raw_crash)
        self.assertIn('rclone_crash(node_fault)', summary)
        self.assertNotIn('rdx    0x0', summary)
        self.assertTrue(self.hub.relay._note_remote_drive_err('pool:a', raw_crash))

        res_bo = self.hub.drive.op_lease(
            {'action': 'backoff', 'scope': 'host', 'host': 'node-a', 'reason': '429 automated queries', 'wait_s': 900},
            self.now,
        )
        self.assertIn('node-a', res_bo['host_backoffs'])
        self.assertFalse(self.hub.drive.op_lease({'action': 'acquire', 'host': 'node-a', 'holder': 'u1', 'line': 'ml'}, self.now + 5)['granted'])
        self.assertTrue(self.hub.drive.op_lease({'action': 'acquire', 'host': 'node-b', 'holder': 'u1', 'line': 'ml'}, self.now + 5)['granted'])


class NodeTests(HubCase):
    nodes, config = {}, dict(stale_s=600, pools_of_host={}, pin_soften={'enabled': True})

    # ------------------------------------------------------------------ Fix 1: drive / no_drive cap
    def test_agent_detect_capabilities_drive_probe_and_overrides(self):
        ag = bare_agent(cfg={'caps': []})
        with mock.patch.object(A.shutil, 'which', return_value=None), \
             mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('XK_SKIP_DRIVE_PROBE', None)
            with mock.patch.object(ag, '_probe_drive_access', return_value=True):
                ag.detect_capabilities()
            self.assertIn('drive', ag.caps)
            self.assertNotIn('no_drive', ag.caps)

            with mock.patch.object(ag, '_probe_drive_access', return_value=False):
                ag.detect_capabilities()
            self.assertIn('no_drive', ag.caps)
            self.assertNotIn('drive', ag.caps)

            # Manual config override wins without probing
            ag.cfg = {'caps': ['no_drive']}
            with mock.patch.object(ag, '_probe_drive_access', side_effect=AssertionError('must not probe when overridden')):
                ag.detect_capabilities()
            self.assertEqual(ag.caps, ['no_drive'])

            # drive_probe=False skips probing cleanly
            ag.cfg = {'caps': [], 'drive_probe': False}
            with mock.patch.object(ag, '_probe_drive_access', side_effect=AssertionError('must not probe when disabled')):
                ag.detect_capabilities()
            self.assertEqual(ag.caps, [])

    def test_rclone_job_avoids_no_drive_host_while_regular_job_uses_it(self):
        # 3 hosts in the same shared pool: node-bad has no_drive, node-good1/2 have drive
        add_host(self.hub, 'node-bad', 'pool:shared', self.now, {'0': 80.0}, tier='80g', ram=128.0, cpu=64, caps=['no_drive'])
        add_host(self.hub, 'node-good', 'pool:shared', self.now, {'0': 80.0}, tier='80g', ram=128.0, load1m=4.0, caps=['drive'])

        self.assertTrue(hub_snapshot.script_needs_drive('#!/bin/bash\nrclone copy gdrive-own:a /tmp/a\n'))
        self.assertTrue(hub_snapshot.script_needs_drive('#!/bin/bash\npython3 run.py --rclone-conf /tmp/rclone-local.conf\n'))
        self.assertFalse(hub_snapshot.script_needs_drive('#!/bin/bash\n# comment mentions rclone gdrive-own:\npython3 run.py\n'))

        # Job invoking rclone (no explicit requires_cap=drive!) must auto-require drive and skip node-bad
        rclone_script = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# gpu_gib=0\n# cpu=4\n# pools=pool:shared\n'
            '# pin_reason=shared_fs_pool: shared scratch\n'
            'python3 extract.py --rclone-conf /storage/work/rclone-local.conf\n'
        )
        res = self.hub.op_submit([{'name': 'drv-auto', 'script': rclone_script}], self.now)
        self.assertEqual(res['accepted'], ['drv-auto'])

        # Regular job without rclone can freely land on the lower-cost node-bad
        plain_script = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# gpu_gib=0\n# cpu=4\n# pools=pool:shared\n'
            '# pin_reason=shared_fs_pool: shared scratch\n'
            'python3 extract.py --mode local\n'
        )
        res2 = self.hub.op_submit([{'name': 'plain-job', 'script': plain_script}], self.now)
        self.assertEqual(res2['accepted'], ['plain-job'])

        snap = self.hub.build_snapshot(self.now)
        decs = {d.task: d.slot for d in solver.solve(snap, self.now) if d.kind == 'run'}
        self.assertEqual(decs['drv-auto'], 'node-good/cpu', 'rclone job must avoid no_drive host node-bad')
        self.assertEqual(decs['plain-job'], 'node-bad/cpu', 'non-Drive job should still use idle no_drive host')

        # explain() / why() gives explicit no_drive message
        self.hub.snap = snap
        self.hub.publish(self.now, 0.0, 0)
        ex = solver.explain(snap, 'drv-auto', self.now)
        bad_row = next(r for r in ex['hosts'] if r['host'] == 'node-bad')
        self.assertIn('no_drive', bad_row['reason'])

    def test_rclone_job_backward_compat_when_no_host_probed_drive(self):
        add_host(self.hub, 'legacy-a', 'pool:shared', self.now, {'0': 24.0}, tier='80g', ram=128.0)
        sc = '#!/usr/bin/env bash\n# line=line-a\n# gpu_gib=0\nrclone copy gdrive-own:x /tmp/x\n'
        self.hub.op_submit([{'name': 'drv-legacy', 'script': sc}], self.now)
        snap = self.hub.build_snapshot(self.now)
        decs = [d for d in solver.solve(snap, self.now) if d.kind == 'run']
        self.assertEqual(len(decs), 1)
        self.assertEqual(decs[0].slot, 'legacy-a/cpu')


class MirrorTests(HubCase):
    nodes = {'a': [40.0], 'b': [80.0], 'colab': [40.0]}
    config = dict(pin_soften={'enabled': True}, auto_drive_mirror={'enabled': True, 'blocked_substrings': ['raw_clinical']})

    def test_auto_drive_mirror_event_driven_and_privacy_guarded(self):
        called = []
        done_ev = threading.Event()

        def fake_runner(aid, pool, path):
            called.append((aid, pool, path))
            done_ev.set()
            return True, 'mirrored ok'

        self.hub._mirror_runner = fake_runner

        # Restricted, work:*, env:*, pool:drive, blocked_substrings must NOT trigger mirror
        self.hub.op_stage({'register': {'id': 'ds-secret', 'bytes': 100, 'privacy_tier': 'restricted', 'pool': 'pool:a', 'path': '/mnt/pool_a/secret'}}, self.now)
        self.hub.op_stage({'register': {'id': 'work:t1', 'bytes': 100, 'privacy_tier': 'normal', 'pool': 'pool:a', 'path': '/mnt/pool_a/work_t1'}}, self.now)
        self.hub.op_stage({'register': {'id': 'env:stack-x', 'kind': 'env', 'bytes': 100, 'pool': 'pool:a', 'path': '/opt/envs/stack-x'}}, self.now)
        self.hub.op_stage({'register': {'id': 'ds-already-drive', 'bytes': 100, 'privacy_tier': 'normal', 'pool': 'pool:drive', 'path': 'phd-data/shared/mirror/x.tar.zst@x'}}, self.now)
        self.hub.op_stage({'register': {'id': 'ds-raw_clinical', 'bytes': 100, 'privacy_tier': 'normal', 'pool': 'pool:a', 'path': '/mnt/pool_a/raw_clinical/p1'}}, self.now)
        time.sleep(0.05)
        self.assertEqual(called, [])

        # Normal dataset on pool:a triggers async mirror immediately
        self.hub.op_stage({'register': {'id': 'ds-pub', 'bytes': 100, 'privacy_tier': 'normal', 'pool': 'pool:a', 'path': '/mnt/pool_a/public/ds-pub'}}, self.now)
        self.assertTrue(done_ev.wait(timeout=3.0), 'auto_drive_mirror thread did not run')
        self.assertEqual(called, [('ds-pub', 'pool:a', '/mnt/pool_a/public/ds-pub')])

    def test_the_script_that_makes_the_copy(self):
        """It gets the name of the data and the database of the Hub, and once only while a copy is being made."""
        script = Path(self.td, 'mirror.py')
        script.write_text("import sys, time\nopen(__file__ + '.log', 'a').write(' '.join(sys.argv[1:]) + '\\n')\ntime.sleep(.2)\nsys.exit('full' in sys.argv[-1])\n")
        ended = lambda: [(r['event'], r['artifact']) for r in list(self.hub.log_rows) if r['event'] in ('AUTO_DRIVE_MIRROR_DONE', 'AUTO_DRIVE_MIRROR_ERR')]
        for path, names in (('', ['early']), (script, ['images', 'images', 'full'])):
            self.hub.cfg['auto_drive_mirror']['script'] = str(path)
            for name in names:
                self.hub.op_stage({'register': {'id': name, 'bytes': 100, 'pool': 'pool:a', 'path': '/data/' + name}}, self.now)
            wait_until(lambda: {name for _, name in ended()} >= set(names))
        self.assertEqual(sorted(ended()), [('AUTO_DRIVE_MIRROR_DONE', 'images'), ('AUTO_DRIVE_MIRROR_ERR', 'early'), ('AUTO_DRIVE_MIRROR_ERR', 'full')])
        self.assertEqual(sorted(Path(f'{script}.log').read_text().splitlines()), [f"mirror --db {self.hub.cfg['db']} --only {name}" for name in ('full', 'images')])


class _LocalRunner(relay_runner.Runner):
    ssh_pace_s = 0.0

    def argv(self, alias, cmd='bash -s'):
        return ['bash', '-c', cmd]


class DownloadTests(unittest.TestCase):
    def test_resume_drive_download_from_partial_offset(self):
        td = new_folder(self)
        payload = (b"0123456789abcdef" * 4096)
        sha = hashlib.sha256(payload).hexdigest()
        src_file = os.path.join(td, "archive.tar.zst")
        with open(src_file, "wb") as fh:
            fh.write(payload)
        part_file = os.path.join(td, "dst.part")
        with open(part_file, "wb") as fh:
            fh.write(payload[:20000])
        fake_rclone = os.path.join(td, "rclone")
        with open(fake_rclone, "w", encoding="utf-8") as fh:
            fh.write(
                "#!/usr/bin/env python3\nimport sys\nargs = sys.argv[1:]\n"
                    "off = int(args[args.index('--offset') + 1]) if '--offset' in args else 0\n"
                    f"sys.stdout.buffer.write(open({src_file!r}, 'rb').read()[off:])\n"
            )
        os.chmod(fake_rclone, 0o755)
        fake_conf = os.path.join(td, "r.conf")
        open(fake_conf, "w").close()
        rc, sent, _, err = resumable_transfer.resume_drive_download(
            FakeSSH(), local_rclone=f"{fake_rclone} --config {fake_conf}",
            remote="cloud:data/test.tar.zst", dst_alias="host-b",
            part=part_file, size=len(payload), sha=sha, bps=0, timeout=30,
        )
        self.assertEqual(rc, 0, err)
        self.assertEqual(sent, len(payload) - 20000)
        self.assertEqual(open(part_file, "rb").read(), payload)

    def test_a_node_without_access_to_drive_is_served_by_way_of_the_hub(self):
        td = new_folder(self)
        rclone, broken, conf = (os.path.join(td, name) for name in ("rclone", "broken-rclone", "token.conf"))
        for path, text in ((rclone, FAKE_RCLONE), (broken, "#!/bin/bash\necho 'proxyconnect tcp: Connection refused' >&2\nexit 255\n")):
            write(path, text)
            os.chmod(path, 0o755)
        expiry = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() + 3000)) + ".000000+08:00"
        write(conf, "[gdrive-own]\ntype = drive\ntoken = " + json.dumps({"access_token": "AT", "expiry": expiry}) + "\n")
        dirs = {pool: {kind: os.path.join(td, pool[5:], kind) for kind in ("work", "data")} for pool in ("pool:a", "pool:b")}
        for path in [path for kinds in dirs.values() for path in kinds.values()]:
            os.makedirs(path)
        write(os.path.join(dirs["pool:a"]["work"], "d", "x.txt"), "ok-fallback")
        relay = dict(enabled=True, inline=True, agent_configs=os.path.join(td, "none"), pool_dirs=dirs, rclone=rclone, rclone_conf=conf, drive_hub=True,
                     drive_ephemeral={"pool:a": {"rclone": broken, "conf": os.path.join(td, "a.conf")}, "pool:b": {"rclone": rclone, "conf": os.path.join(td, "b.conf")}})
        done = []
        relay = Relay({"pools": {"pool:a": {"ssh": "ha"}, "pool:b": {"ssh": "hb"}}, "relay": relay}, deliver=done.append, runner=_LocalRunner())
        sha = relay.measure("pool:a", [("0", "work", ["d"])])["0"]["sha"]
        with mock.patch.dict(os.environ, FAKE_DRIVE=os.path.join(td, "drive")):
            relay.submit(dict(kind="copy", key=("copy", "w", "pool:b"), aid="w", src="pool:a", dst="pool:b", root="work", rels=["d"], sha=sha))
            relay.pump()
        self.assertEqual([answer["result"]["ok"] for answer in done], [True], done)
        self.assertEqual(Path(dirs["pool:b"]["work"], "d", "x.txt").read_text(), "ok-fallback")
