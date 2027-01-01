"""Google Drive for Colab and for nodes that are not allowed to keep a key to it: uploads, the key for an hour, and recipes of environments."""
import io
import json
import os
import stat
import sys
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from support import fake_rclone
from support.home import new_folder

from x_sched.kernel import colab_drive, colab_sessions, drive as google_drive
from x_sched.kernel.colab_bundle import sha256
from x_sched.kernel.relay import Relay


class DriveCase(unittest.TestCase):
    minutes_left = 50

    def setUp(self):
        self.dir = Path(new_folder(self))
        self.drive, self.work = self.dir / 'drive', self.dir / 'work'
        for folder in (self.drive, self.work):
            folder.mkdir()
        self.settings(self.minutes_left)
        for change in (mock.patch.dict(os.environ, FAKE_DRIVE=str(self.drive)), mock.patch.object(colab_drive, 'STATE', self.dir / 'colab')):
            change.start()
            self.addCleanup(change.stop)

    def settings(self, minutes_left, **more):
        program, conf = fake_rclone.install(self.dir, minutes_left, **more)
        change = mock.patch.dict(colab_drive.DRIVE, rclone=program, rclone_conf=conf)
        change.start()
        self.addCleanup(change.stop)
        self.conf = Path(conf)

    def asked(self):
        """What rclone had to do since the last time."""
        log = Path(f'{self.drive}.log')
        said = log.read_text().split() if log.exists() else []
        log.unlink(missing_ok=True)
        return said

    def file(self, name, text, folder=None):
        path = (folder or self.work) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path


class TokenTests(DriveCase):
    def test_the_key_for_an_hour(self):
        for left, want, requests in ((50, 'OLD', []), (20, 'NEW', ['about']), (-300, 'NEW', ['about'])):        # 20 minutes are too few, but not yet over for rclone
            self.settings(left)
            before = self.conf.read_text()
            self.assertEqual((colab_drive.access_token(), self.asked()), (want, requests), left)
            self.assertEqual(self.conf.read_text(), before, 'the settings of the user stay as they are')

    def test_what_rclone_reads_for_that_is_private_and_soon_gone(self):
        seen = []

        def ask(path):
            seen.append((path, stat.S_IMODE(os.stat(os.path.dirname(path)).st_mode), Path(path).read_text()))
        self.settings(20)
        found = google_drive.lasting_token(str(self.conf), 'gdrive', 1500, colab_drive.now(), ask)
        (path, mode, text), = seen
        self.assertEqual((found.token['access_token'], found.client_id, mode, os.path.exists(path)), ('OLD', 'ID', 0o700, False))
        self.assertIn('2000-01-01', text)

    def test_without_a_new_one(self):
        self.settings(12, broken='yes')
        self.assertEqual(colab_drive.access_token(), 'OLD', 'it lasts long enough for a download')
        self.settings(5, broken='yes')
        with self.assertRaisesRegex(RuntimeError, 'did not get a new token.*rclone about gdrive:'):
            colab_drive.access_token()
        for text in ('token = {"refresh_token": "PERMANENT"}', '[gdrive]\ntoken = PERMANENT', '[other]\ntype = local', '[gdrive]\ntype = drive'):
            self.conf.write_text(text)
            with self.assertRaisesRegex(RuntimeError, 'no token for gdrive: in .*rclone.conf') as said:
                colab_drive.access_token()
            self.assertNotIn('PERMANENT', str(said.exception))
        self.conf.unlink()
        self.assertRaisesRegex(RuntimeError, 'FileNotFoundError', colab_drive.access_token)

    def test_a_node_gets_only_this_one(self):
        self.settings(20)
        there, drive = self.dir / 'node' / 'rclone.conf', dict(rclone=colab_drive.DRIVE['rclone'], rclone_conf=str(self.conf))
        relay = Relay({'pools': {'pool:b': {'ssh': ''}}, 'drive': drive, 'relay': dict(inline=True, drive_ephemeral={'pool:b': dict(conf=str(there))})})
        self.assertTrue(relay._eph_push('pool:b'))
        text = there.read_text()
        self.assertIn('NEW', text)
        for secret in ('PERMANENT', 'SECRET'):
            self.assertNotIn(secret, text)
        self.conf.write_text('token = PERMANENT')
        relay._eph_until.clear()
        self.assertEqual([relay._eph_push('pool:b') for _ in range(3)], [False] * 3)
        self.assertEqual(relay.route_errors, [f'no token for gdrive in {self.conf} (MissingSectionHeaderError)'], 'once, and without what the file says')


    def test_the_proxy_for_drive(self):
        with mock.patch.dict(colab_drive.DRIVE, proxy='http://proxy:8080'), mock.patch.dict(google_drive._TRIED, {'http://proxy:8080': (time.monotonic(), True)}), \
                mock.patch.object(colab_drive.subprocess, 'run') as run:
            run.return_value.returncode = 0
            colab_drive.rclone(['about', 'gdrive:'])
        env = run.call_args.kwargs['env']
        self.assertEqual((env['HTTPS_PROXY'], env['RCLONE_CONFIG']), ('http://proxy:8080', str(self.conf)))


class UploadTests(DriveCase):
    def upload(self, *names, **how):
        with redirect_stdout(io.StringIO()):
            return colab_drive.prewarm_files([(name, self.work / name) for name in names], **how)

    def test_a_file_is_sent_once(self):
        model = self.file('ckpt/model.pt', 'weights')
        sha = sha256(model)
        want = [dict(id=f'id-of-{sha}', path='ckpt/model.pt', sha256=sha, bytes=7)]
        self.assertEqual(self.upload('ckpt/model.pt'), want)
        self.assertEqual((self.drive / 'x-sched/xk-cache/sha256' / sha[:2] / sha).read_text(), 'weights')
        self.assertIn('copyto', self.asked())
        self.assertEqual((self.upload('ckpt/model.pt', budget=0), self.asked()), (want, []), 'known from the last time')
        (self.dir / 'colab/drive-catalog.json').unlink()
        self.assertEqual((self.upload('ckpt/model.pt', budget=0), self.asked()), (want, ['lsjson']), 'found on Drive')
        self.file('ckpt/model.pt', 'other weights')
        with self.assertRaisesRegex(ValueError, 'not prewarmed to Drive.*colab prewarm'):
            self.upload('ckpt/model.pt', budget=12)
        self.assertNotIn('copyto', self.asked())

    def test_a_damaged_upload_does_not_count(self):
        sha = sha256(self.file('model.pt', 'weights'))
        there, rclone = self.drive / 'x-sched/xk-cache/sha256' / sha[:2] / sha, colab_drive.rclone

        def breaks_off(args, **how):
            said = rclone(args, **how)
            if args[0] == 'copyto':
                there.write_text('wei')
            return said
        for upload in (lambda args, **how: '[]', breaks_off):
            with mock.patch.object(colab_drive, 'rclone', upload):
                self.assertRaisesRegex(RuntimeError, 'sha256 mismatch for model.pt', self.upload, 'model.pt')
            self.assertEqual(colab_drive.catalog(), {})
        self.assertEqual(there.read_text(), 'wei')
        self.upload('model.pt')
        self.assertEqual(there.read_text(), 'weights', 'the next try replaces it')

    def test_inputs_that_are_on_drive_already(self):
        one, two = self.file('sets/a/x.bin', 'x', self.drive), self.file('sets/a/sub/y.bin', 'yy', self.drive)
        images, masks = (self.file(f'mydata/{name}', 'packed', self.drive) for name in ('images.tar.zst', 'masks.tgz'))
        row = lambda path, to, unpack='': dict(id=f'id-of-{path.name}', path=to, sha256=sha256(path), bytes=path.stat().st_size, unpack=unpack)
        found = colab_drive.drive_inputs('#!/bin/bash\n# drive_inputs=/sets/a/:data/a/,sets/a/x.bin:one.bin,mydata/masks.tgz:masks.tgz\n')
        self.assertCountEqual(found, [row(one, 'data/a/x.bin'), row(two, 'data/a/sub/y.bin'), row(one, 'one.bin'), row(masks, 'masks.tgz')])
        needed = 'mydata/images.tar.zst:data/images,mydata/masks.tgz:data/masks,sets/a:data/a,sets/a/x.bin:data/weights'
        with mock.patch.dict(os.environ, XK_DRIVE_INPUTS=needed):
            self.assertCountEqual(colab_drive.drive_inputs(''), [row(images, 'data/images', 'zstd'), row(masks, 'data/masks', 'tar'), row(one, 'data/a/x.bin'),
                                                                 row(two, 'data/a/sub/y.bin'), row(one, 'data/weights/x.bin')], 'each of # needs= becomes a directory')
        for spec in ('sets/a', 'sets/a:../out', '../a:data', ':data', 'sets/.ssh/id_rsa:key'):
            with self.subTest(spec), self.assertRaisesRegex(ValueError, 'invalid drive_inputs path'):
                colab_drive.drive_inputs(f'# drive_inputs={spec}\n')
        for name in ('notes/plan.gdoc', 'backup/.ssh/id_rsa'):
            self.file(name, 'x', self.drive)
            with self.subTest(name), self.assertRaisesRegex(ValueError, f'missing sha256 or unsafe path: {name}'):
                colab_drive.drive_inputs(f"# drive_inputs={name.split('/')[0]}:data\n")


class EnvironmentTests(DriveCase):
    def test_the_recipe_of_an_environment(self):
        recipes = self.dir / 'state' / 'envs'
        with mock.patch.dict(os.environ, XK_STATE_DIR=str(self.dir / 'state'), XK_CLUSTER_CONFIG='none'):
            for name in ('torch/lock.txt', 'build_env.sh', 'torch/python_version', 'torch/probe.py'):
                with self.assertRaisesRegex(colab_drive.EnvSpecError, 'incomplete env spec in .*state/envs/torch'):
                    colab_drive.env_spec('torch')
                self.file(name, 'torch==2.8', recipes)
            sha = sha256(recipes / 'torch/lock.txt')
            want = dict(tag='torch', lock_sha=sha, name=f'torch-{sha[:16]}.tar.zst', cache=None, folder='id-of-torch')
            spec, files = colab_drive.env_spec('torch')
            self.assertEqual([to for to, _ in files], ['_xkenv/build_env.sh', '_xkenv/torch/lock.txt', '_xkenv/torch/probe.py', '_xkenv/torch/python_version'])
            self.assertEqual(spec, want, 'the machine puts it into this directory when it is built')
            self.file('x-sched/xk-envs/torch/torch-of-another-lock.tar.zst', 'older', self.drive)
            self.assertEqual(colab_drive.env_spec('torch')[0], want)
            built = self.file(f"x-sched/xk-envs/torch/{want['name']}", 'packed', self.drive)
            self.assertEqual(colab_drive.env_spec('torch')[0], dict(want, folder=None, cache=dict(id=f"id-of-{want['name']}", sha256=sha256(built), bytes=6)))
            self.assertRaises(colab_drive.EnvSpecError, colab_drive.env_spec, '../torch')
        cluster = self.file('cluster.json', json.dumps(dict(hub_extra=dict(envs_dir=str(recipes)))))
        with mock.patch.dict(os.environ, XK_CLUSTER_CONFIG=str(cluster)):
            self.assertEqual(colab_drive.env_spec('torch')[0]['lock_sha'], sha, 'recipes in another directory')


class MachineTests(unittest.TestCase):
    """The budget for machines, and who uses them."""

    def setUp(self):
        self.dir = Path(new_folder(self))
        self.balance = self.dir / 'balance.json'
        for change in (mock.patch.dict(colab_sessions.SETTINGS, balance_file=str(self.balance), claims_dir=str(self.dir / 'claims')),
                       mock.patch.object(colab_sessions, 'POLICY', self.dir / 'policy.json'), mock.patch.object(colab_sessions, 'STATE', self.dir / 'colab')):
            change.start()
            self.addCleanup(change.stop)

    def test_the_balance_decides_whether_another_machine_may_start(self):
        self.assertEqual(colab_sessions.gate('0', s={}), (False, 'Colab CU balance unavailable'))
        for balance, tranches, may in ((101, [], False), (102, [], True), (3, [], False),
                                       (3, [dict(remaining_cu=3, expires_at='2027-01-20')], True), (3, [dict(remaining_cu=0, expires_at='2027-01-20')], False),
                                       (3, [dict(remaining_cu=3, expires_at='2027-06-20')], False), (1, [dict(remaining_cu=1, expires_at='2027-01-20')], False)):
            self.balance.write_text(json.dumps(dict(balance_cu=balance, tranches=tranches)))
            with self.subTest(balance, tranches=tranches):
                self.assertEqual(colab_sessions.gate('0', s={}, t=1_799_000_000.0)[0], may)         # a day early in January 2027

    def test_a_date_is_one_of_this_computer(self):
        self.addCleanup(time.tzset)
        self.balance.write_text(json.dumps(dict(balance_cu=3, tranches=[dict(remaining_cu=3, expires_at='2027-01-25')])))
        with mock.patch.dict(os.environ, TZ='America/New_York'):
            time.tzset()
            midnight = 1_798_779_600.0                                     # the first of January in New York, 24 days earlier
            self.assertEqual([colab_sessions.gate('0', s={}, t=midnight + seconds)[0] for seconds in (-1, 0)], [False, True])

    def test_reap_leaves_the_machines_of_others_alone(self):
        machines, colab = [], mock.Mock(name='the connection to Colab')
        colab.usage.return_value = dict(balance_cu=500.0)
        colab.sessions.side_effect = lambda: [dict(name=name) for name in machines]
        colab.new.side_effect = lambda name, gpu: machines.append(name) or f'endpoint of {name}'
        colab.stop.side_effect = lambda name, endpoint=None: machines.remove(name) or True

        def say(what, *args, cluster):
            with mock.patch.object(colab_sessions, 'STATE', self.dir / cluster), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(getattr(colab_sessions, what)(*args, colab), 0)
            return out.getvalue()
        for cluster in ('ours', 'theirs'):                                 # with the same account
            say('acquire', '0', cluster=cluster)
        mine, other = machines
        machines += ['xk-colab-by-hand', 'notebook']
        for cluster in ('ours', 'theirs'):
            self.assertEqual(json.loads(say('reap', cluster=cluster)), dict(stopped=[]))
        (self.dir / 'ours/sessions.json').unlink()
        self.assertEqual(json.loads(say('reap', cluster='ours')), dict(stopped=[[mine, True]]), 'nobody would stop it any more')
        self.assertEqual(machines, [other, 'xk-colab-by-hand', 'notebook'])

    def test_other_programs_see_what_a_machine_does(self):
        machine = dict(endpoint='m-1', session='xk-colab-0', started=100.0, gpu='L4')
        colab_sessions.claim_write(machine, line='vision', job='train-1', hb=dict(ts=200.0, util_pct=80))
        said = json.loads((self.dir / 'claims/m-1.json').read_text())
        self.assertEqual((said['session'], said['line'], said['job'], said['gpu'], said['heartbeat']), ('xk-colab-0', 'vision', 'train-1', 'L4', dict(ts=200.0, util_pct=80, util_ts=200.0)))
        for _ in range(2):
            colab_sessions.claim_drop(machine)
        self.assertEqual(list((self.dir / 'claims').iterdir()), [])

    def test_without_a_connection_to_colab(self):
        with mock.patch.dict(colab_sessions.SETTINGS, bridge_module='no_such_bridge'), self.assertRaisesRegex(SystemExit, 'needs a Python module no_such_bridge'):
            colab_sessions.Backend()
        (self.dir / 'half_a_bridge.py').write_text('import no_such_library')
        with mock.patch.dict(colab_sessions.SETTINGS, bridge_module='half_a_bridge'), mock.patch.object(sys, 'path', [str(self.dir), *sys.path]), \
                self.assertRaisesRegex(ModuleNotFoundError, 'no_such_library'):
            colab_sessions.Backend()


if __name__ == '__main__':
    unittest.main()
