"""perf_kit.pagecache_warm: reading a dataset before the job needs it."""
import os
import unittest
from pathlib import Path
from unittest import mock

from support.home import new_folder

from x_sched import perf_kit
from x_sched.client import staging
from x_sched.perf_kit import pagecache_warm


class WarmTests(unittest.TestCase):
    def _make_fake_sys_block(self, td: Path, sample_file: Path, rotational: str) -> str:
        st = os.stat(sample_file)
        maj, min_ = os.major(st.st_dev), os.minor(st.st_dev)
        qdir = td / 'sys_block' / f'{maj}:{min_}' / 'queue'
        qdir.mkdir(parents=True, exist_ok=True)
        (qdir / 'rotational').write_text(f'{rotational}\n', encoding='utf-8')
        return str(td / 'sys_block')

    def _make_fake_meminfo(self, td: Path, avail_gib: float) -> str:
        p = td / 'meminfo'
        kb = int(avail_gib * 1024 * 1024)
        p.write_text(f'MemTotal:       524288000 kB\nMemAvailable:   {kb} kB\n', encoding='utf-8')
        return str(p)

    def test_lazy_exports_and_warm_once_with_ttl(self):
        self.assertIs(perf_kit.warm_mmap_pagecache, pagecache_warm.warm_mmap_pagecache)
        td = new_folder(self)
        tdp = Path(td)
        f = tdp / 'data.npy'
        f.write_bytes(b'1' * 65536)
        sys_blk = self._make_fake_sys_block(tdp, f, '1')
        meminfo = self._make_fake_meminfo(tdp, 256.0)
        lock_dir = str(tdp / 'locks')
        now = {'t': 1000.0}
        r1 = pagecache_warm.warm_mmap_pagecache(f, min_headroom_bytes=1024**3, lock_dir=lock_dir,
                                     sys_dev_block=sys_blk, meminfo_path=meminfo, now_fn=lambda: now['t'])
        self.assertEqual(r1['status'], 'warmed')
        self.assertEqual(r1['warmed_bytes'], 65536)
        now['t'] = 1060.0
        r2 = pagecache_warm.warm_mmap_pagecache(f, min_headroom_bytes=1024**3, lock_dir=lock_dir,
                                     sys_dev_block=sys_blk, meminfo_path=meminfo, now_fn=lambda: now['t'])
        self.assertEqual(r2['status'], 'already_warm')
        self.assertEqual(r2['warmed_bytes'], 0)

    def test_stage_register_remote_cmd_uses_ionice(self):
        cmd = staging.checksum_command('/data/ds')
        self.assertIn('ionice -c3', cmd)
        self.assertIn('nice -n 19', cmd)
        td = new_folder(self)
        tdp = Path(td)
        f = tdp / 'x.bin'
        f.write_bytes(b'x')
        sys_hdd = self._make_fake_sys_block(tdp, f, '1')
        with mock.patch.object(pagecache_warm.shutil, 'which', return_value='/usr/bin/ionice'), \
             mock.patch.object(pagecache_warm.subprocess, 'run', return_value=mock.Mock(returncode=0)) as m_run, \
             mock.patch.object(pagecache_warm.os, 'nice'):
            self.assertTrue(pagecache_warm.apply_idle_ionice_if_rotational(f, sys_dev_block=sys_hdd))
        self.assertEqual(m_run.call_args[0][0][:3], ['/usr/bin/ionice', '-c3', '-p'])
