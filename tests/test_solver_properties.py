"""Property-based tests for x_sched.kernel.solver using stdlib random with fixed seeds."""
from __future__ import annotations

import dataclasses
import random
import unittest

from x_sched.kernel.schema import HostV, Req, RunV, SlotV, Snapshot, TaskV
from x_sched.kernel import solver

NOW = 20000.0
NUM_SNAPSHOTS = 300

LINES = ('line-a', 'line-b', 'line-c', 'line-d')
POOLS = ('pool:p0', 'pool:p1', 'pool:p2')
KINDS = ('', 'train-small', 'train-large', 'eval', 'llm-serve', 'cpu', 'api')
TIERS = (('24g', 24.0), ('40g', 40.0), ('80g', 80.0), ('141g', 136.0))


def _gen_snapshot(seed: int, *, allow_colab: bool = True, allow_preempt: bool = True, allow_multi_gpu: bool = True) -> Snapshot:
    """Generate a diverse, physically valid random cluster Snapshot for a fixed seed."""
    rng = random.Random(seed)
    n_hosts = rng.randint(1, 4)
    hosts = {}
    slots = []
    used_pools = []

    for hi in range(n_hosts):
        hname = f'gpu-node-{hi}'
        pool = POOLS[hi % len(POOLS)]
        used_pools.append(pool)
        cpu = float(rng.choice([16, 32, 64, 96, 128]))
        cpu_phys = float(rng.choice([0, int(cpu), int(cpu // 2)]))
        ram = float(rng.choice([0, 64, 128, 256, 512]))
        paused = rng.random() < 0.10
        caps = frozenset(c for c in ('fast-io', 'drive') if rng.random() < 0.5)
        if 'drive' not in caps and rng.random() < 0.2:
            caps = caps | frozenset({'no_drive'})
        hosts[hname] = HostV(
            name=hname,
            pool=pool,
            cpu=cpu,
            ram=ram,
            paused=paused,
            caps=caps,
            pools=frozenset({pool}),
            cpu_phys=cpu_phys,
            load1m=round(rng.uniform(0.0, 8.0), 2),
        )
        n_gpus = rng.choice([2, 2, 4, 4, 6]) if allow_multi_gpu else rng.randint(1, 3)
        for gi in range(n_gpus):
            tier, vram = rng.choice(TIERS)
            state = rng.choices(
                ['up', 'acquirable', 'booting', 'reclaim', 'down'],
                weights=[70, 10, 5, 8, 7],
            )[0]
            qgrp = f'qg-{hi}' if state in ('acquirable', 'booting') and rng.random() < 0.6 else ''
            slots.append(SlotV(
                id=f'{hname}/{gi}',
                host=hname,
                index=str(gi),
                tier=tier,
                vram=vram,
                state=state,
                acquire_cost=round(rng.uniform(0.0, 2.0), 2) if state == 'acquirable' else 0.0,
                boot_s=float(rng.choice([0, 30, 90])) if state != 'up' else 0.0,
                quota_group=qgrp,
                idle_since=(NOW - rng.randint(0, 900)) if state == 'up' else None,
                release_idle_s=300.0,
                resumable_only=rng.random() < 0.15,
            ))
        if rng.random() < 0.75:
            slots.append(SlotV(
                id=f'{hname}/cpu',
                host=hname,
                index=None,
                tier='cpu',
                vram=0.0,
                state=rng.choices(['up', 'down'], weights=[92, 8])[0],
                resumable_only=rng.random() < 0.10,
            ))

    if allow_colab and rng.random() < 0.35:
        cname = 'cloud-node-0'
        hosts[cname] = HostV(
            name=cname,
            pool='pool:drive',
            cpu=24.0,
            ram=64.0,
            paused=rng.random() < 0.08,
            caps=frozenset({'colab'}),
            pools=frozenset({'pool:drive'}),
        )
        for gi, (tier, vram) in enumerate([('l4', 22.0), ('a100', 38.0)]):
            st = rng.choices(['up', 'acquirable', 'booting', 'down'], weights=[35, 45, 10, 10])[0]
            slots.append(SlotV(
                id=f'{cname}/{gi}',
                host=cname,
                index=str(gi),
                tier=tier,
                vram=vram,
                state=st,
                acquire_cost=1.0 if tier == 'l4' else 3.5,
                boot_s=90.0,
                quota_group='colab',
                resumable_only=rng.random() < 0.10,
            ))

    quotas = {}
    for sl in slots:
        if sl.quota_group:
            quotas[sl.quota_group] = rng.randint(1, 3)

    # Generate running jobs on 'up' / 'reclaim' slots while respecting physical host/card budgets.
    pack = rng.choice([0.85, 0.90, 0.92])
    pack_sm = rng.choice([1.5, 2.0])
    running = []
    slot_vram = {sl.id: 0.0 for sl in slots}
    slot_sm = {sl.id: 0.0 for sl in slots}
    slot_cnt = {sl.id: 0 for sl in slots}
    slot_excl = {sl.id: False for sl in slots}
    host_cpu = {h: 0.0 for h in hosts}
    host_ram = {h: 0.0 for h in hosts}

    run_candidates = [sl for sl in slots if sl.state in ('up', 'reclaim') and sl.host != 'cloud-node-0']
    n_runs = rng.randint(0, min(8, len(run_candidates) * 2)) if run_candidates else 0
    for ri in range(n_runs):
        sl = rng.choice(run_candidates)
        h = hosts[sl.host]
        if sl.index is None:
            vram = 0.0
            sm = 0.0
            excl = False
            kind = 'cpu'
        else:
            if slot_excl[sl.id]:
                continue
            vram = float(rng.choice([4, 8, 12, 16, 20, 32]))
            excl = rng.random() < 0.15 and slot_cnt[sl.id] == 0
            max_v = sl.vram if slot_cnt[sl.id] == 0 else pack * sl.vram
            if slot_vram[sl.id] + vram > max_v - 1e-6:
                continue
            sm = round(rng.choice([0.0, 0.15, 0.5, 0.85, 1.0]), 2)
            if slot_cnt[sl.id] > 0 and slot_sm[sl.id] + sm > pack_sm - 1e-6:
                continue
            kind = rng.choice(['', 'train-small', 'train-large', 'eval', 'api'])
        rcpu = float(rng.choice([1, 2, 4, 8]))
        rram = float(rng.choice([0, 4, 8, 16])) if h.ram > 0 else 0.0
        if host_cpu[sl.host] + rcpu > h.cpu - 1e-6:
            continue
        if h.ram > 0 and host_ram[sl.host] + rram > h.ram - 1e-6:
            continue
        slot_vram[sl.id] += vram
        slot_sm[sl.id] += sm
        slot_cnt[sl.id] += 1
        slot_excl[sl.id] = slot_excl[sl.id] or excl
        host_cpu[sl.host] += rcpu
        host_ram[sl.host] += rram
        resumable = True if sl.resumable_only else (rng.random() < 0.4)
        fg = rng.choice(['', '', '', 'fg-1', 'fg-2'])
        fam = rng.choice(['fam-a', 'fam-b', 'fam-c', f'rf-{ri}'])
        running.append(RunV(
            id=f'r{ri}',
            task=f'rt{ri}',
            slot=sl.id,
            host=sl.host,
            line=rng.choice(LINES),
            priority=rng.randint(1, 9),
            D=Req(vram, sm, rcpu, rram),
            started_ts=NOW - rng.randint(10, 3600),
            est_s=float(rng.choice([600, 1800, 3600, 7200])),
            filler=rng.random() < 0.25,
            exclusive=excl,
            resumable=resumable,
            ckpt_ts=(NOW - rng.randint(5, 300)) if resumable and rng.random() < 0.5 else None,
            array=rng.random() < 0.2,
            draining=rng.random() < 0.1,
            stopping=rng.random() < 0.05,
            fairness_group=fg,
            family=fam,
            est_known=rng.random() < 0.85,
            kind=kind,
        ))

    # Artifacts (optional)
    artifacts = {}
    replicas = {}
    all_pools = sorted({h.pool for h in hosts.values()})
    if rng.random() < 0.4:
        for ai in range(2):
            aid = f'ds:{ai}'
            priv = 'restricted' if rng.random() < 0.25 else 'normal'
            wl = frozenset(rng.sample(all_pools, rng.randint(1, len(all_pools)))) if priv == 'restricted' and rng.random() < 0.5 else None
            artifacts[aid] = (10**8, priv, wl)
            rep_k = rng.randint(0, len(all_pools))
            replicas[aid] = frozenset(rng.sample(all_pools, rep_k))

    # Tasks
    n_tasks = rng.randint(1, 14)
    tasks = []
    all_host_names = sorted(hosts)
    all_slot_ids = [sl.id for sl in slots]
    for ti in range(n_tasks):
        kind = rng.choice(KINDS)
        is_cpu = (kind == 'cpu') or (rng.random() < 0.25)
        if is_cpu:
            vram = 0.0
            sm = 0.0
            excl = False
            gpus = 1
            if kind in ('train-small', 'train-large', 'llm-serve'):
                kind = 'cpu'
        else:
            vram = float(rng.choice([2, 4, 8, 12, 16, 20, 28, 40, 60, 90]))
            sm = round(rng.choice([0.0, 0.1, 0.2, 0.5, 0.9, 1.0]), 2)
            excl = rng.random() < 0.15
            gpus = rng.choices([1, 2, 4], weights=[65, 20, 15])[0] if allow_multi_gpu else 1
        rcpu = float(rng.choice([1, 2, 4, 8, 16]))
        rram = float(rng.choice([0, 4, 8, 16, 32]))
        is_arr = (rng.random() < 0.2) if gpus == 1 else False
        todo = rng.randint(1, 5) if is_arr else 1
        max_w = rng.randint(0, 3) if is_arr else 0
        pools_t = None if rng.random() < 0.6 else frozenset(rng.sample(all_pools, rng.randint(1, len(all_pools))))
        hosts_t = None if rng.random() < 0.85 else frozenset(rng.sample(all_host_names, rng.randint(1, len(all_host_names))))
        req_caps = set()
        if rng.random() < 0.2:
            req_caps.add('fast-io')
        if rng.random() < 0.25:
            req_caps.add('colab')
        if rng.random() < 0.1:
            req_caps.add('a100')
        arts_in = (rng.choice(list(artifacts)),) if artifacts and rng.random() < 0.25 else ()
        avoid = frozenset(rng.sample(all_slot_ids, 1)) if all_slot_ids and rng.random() < 0.1 else frozenset()
        tasks.append(TaskV(
            id=f't{ti}',
            line=rng.choice(LINES),
            priority=rng.randint(0, 9),
            req=Req(vram, sm, rcpu, rram, gpus),
            submit_ts=NOW - rng.randint(0, 2400),
            filler=rng.random() < 0.2,
            exclusive=excl,
            resumable=rng.random() < 0.45,
            fairness_group=rng.choice(['', '', '', 'fg-1', 'fg-2']),
            pools=pools_t,
            prefer=frozenset(rng.sample(all_pools, 1)) if rng.random() < 0.2 else frozenset(),
            requires_cap=frozenset(req_caps),
            artifacts_in=arts_in,
            est_s=float(rng.choice([300, 600, 1800, 3600, 25000])),
            privacy_tier='restricted' if rng.random() < 0.1 else 'normal',
            array=is_arr,
            todo=todo,
            leased=0,
            workers=0,
            max_workers=max_w,
            family=rng.choice(['fam-a', 'fam-b', 'fam-c', f'tf-{ti}']),
            kind=kind,
            hosts=hosts_t,
            avoid_slots=avoid,
        ))

    fam_sm = {f: round(rng.uniform(0.05, 0.95), 2) for f in ('fam-a', 'fam-b', 'fam-c') if rng.random() < 0.6}
    slot_util = {sl.id: round(rng.uniform(0.0, 0.99), 2) for sl in slots if sl.index is not None and rng.random() < 0.4}
    thru = {}
    if rng.random() < 0.4:
        for fam in ('fam-a', 'fam-b'):
            for tier, _ in TIERS[:2]:
                if rng.random() < 0.4:
                    thru[(fam, tier)] = {1: 1.0, 2: round(rng.uniform(0.45, 0.85), 2)}
    desc = {t.id: rng.choice([0, 2, 6, 12]) for t in tasks if rng.random() < 0.2}
    params = dict(
        pack=pack,
        pack_sm=pack_sm,
        allow_stage=rng.random() < 0.5,
        colab_burn=rng.random() < 0.3,
        colab_urgency=rng.choice([0.0, 0.2, 0.5]),
        preempt_tries=4 if allow_preempt else 0,
        no_privacy_rules=rng.random() < 0.15,
    )
    if tasks and rng.random() < 0.12:
        params['hard_exclude_tasks'] = [rng.choice(tasks).id]
    if rng.random() < 0.2:
        params['line_exclude_hosts'] = {rng.choice(LINES): [rng.choice(all_host_names)]}
    if rng.random() < 0.25:
        params['host_baseline'] = {rng.choice(all_host_names): rng.randint(1, 2)}
    if rng.random() < 0.2:
        params['host_mode_params'] = {
            rng.choice(all_host_names): dict(pack=rng.choice([0.85, 0.92]), stack_heavy=rng.random() < 0.7)
        }

    return Snapshot(
        slots=tuple(slots),
        hosts=hosts,
        tasks=tuple(tasks),
        running=tuple(running),
        quotas=quotas,
        line_weights={l: rng.choice([1.0, 2.0]) for l in LINES},
        artifacts=artifacts,
        replicas=replicas,
        tier_speed={'24g': 1.0, '40g': 0.85, '80g': 0.7, '141g': 0.55, 'l4': 1.1, 'a100': 0.75},
        params=params,
        thru=thru,
        fam_sm=fam_sm,
        slot_util=slot_util,
        desc=desc,
    )


def _explain_fits_slots(ex: dict) -> set[str]:
    """Return the set of slot IDs for which explain() reported 'fits now'."""
    out = set()
    for row in ex.get('hosts', ()):
        if row.get('reason'):
            continue
        for note in row.get('slots') or ():
            if note.endswith(': fits now'):
                out.add(note[:-len(': fits now')])
    return out


class SolverPropertyTests(unittest.TestCase):
    def _check_invariants_across_300_random_snapshots(self, scoring: str):
        """Check capacity, state, resumable, uniqueness, exclusive, gang placement, and determinism across 300 random seeds."""
        multi_gpu_runs = 0
        for seed in range(NUM_SNAPSHOTS):
            s = _gen_snapshot(1000 + seed)
            s = dataclasses.replace(s, params={**s.params, 'scoring': scoring})
            decisions = solver.solve(s, NOW)

            # 1. Determinism: identical snapshot -> identical decisions.
            self.assertEqual(decisions, solver.solve(s, NOW), f'scoring={scoring} non-deterministic on seed={seed}')

            s_norm = solver._cpu_only(s)
            slots = {sl.id: sl for sl in s_norm.slots}
            tasks = {t.id: t for t in s_norm.tasks}
            P = {**solver.DEFAULTS, **s_norm.params}
            hmp = P.get('host_mode_params') or {}

            def hpack(hname: str) -> float:
                hm = hmp.get(hname)
                return float(hm['pack']) if (hm and 'pack' in hm) else float(P['pack'])

            # Track existing usage before round.
            card_vram = {sl.id: 0.0 for sl in s_norm.slots}
            card_cnt = {sl.id: 0 for sl in s_norm.slots}
            card_excl = {sl.id: False for sl in s_norm.slots}
            host_cpu = {h: 0.0 for h in s_norm.hosts}
            host_ram = {h: 0.0 for h in s_norm.hosts}
            for r in s_norm.running:
                for rsid in (r.slots or (r.slot,)):
                    if rsid in card_vram:
                        card_vram[rsid] += r.D.vram
                        card_cnt[rsid] += 1
                        card_excl[rsid] = card_excl[rsid] or r.exclusive
                if r.host in host_cpu:
                    host_cpu[r.host] += r.D.cpu
                    host_ram[r.host] += r.D.ram

            dispatched_non_array = set()
            touched_slots = set()
            touched_hosts = set()

            for d in decisions:
                if d.kind == 'acquire':
                    sl = slots[d.slot]
                    self.assertEqual(sl.state, 'acquirable', f'seed={seed} acquire non-acquirable {sl}')
                    continue
                if d.kind != 'run':
                    continue
                t = tasks[d.task]
                d_slots = d.slots or (d.slot,)
                self.assertEqual(d.slot, d_slots[0], f'seed={seed} primary slot mismatch {d}')
                # Multi-GPU gang invariants: exact card count, distinct cards, single host.
                expected_ng = max(1, t.req.gpus) if (t.req.vram > 0 or t.exclusive) else 1
                self.assertEqual(len(d_slots), expected_ng, f'seed={seed} gang size mismatch {t.id}: {d_slots}')
                self.assertEqual(len(set(d_slots)), len(d_slots), f'seed={seed} overlapping cards {t.id}: {d_slots}')
                gang_hosts = {slots[x].host for x in d_slots}
                self.assertEqual(len(gang_hosts), 1, f'seed={seed} gang split across hosts {t.id}: {d_slots}')
                if len(d_slots) > 1:
                    multi_gpu_runs += 1
                hname = next(iter(gang_hosts))

                # 4. Never dispatch the same non-array task twice in a round.
                if not t.array:
                    self.assertNotIn(t.id, dispatched_non_array, f'seed={seed} duplicate run for {t.id}')
                    dispatched_non_array.add(t.id)

                for sid in d_slots:
                    sl = slots[sid]
                    # 2. Never place on reclaim/down slots (nor acquirable/booting for 'run').
                    self.assertEqual(sl.state, 'up', f'seed={seed} run on state={sl.state} slot={sl.id}')
                    self.assertNotIn(sl.state, ('reclaim', 'down'), f'seed={seed}')

                    # 3. Never place non-resumable task on resumable_only slot.
                    if sl.resumable_only:
                        self.assertTrue(t.resumable, f'seed={seed} non-resumable {t.id} on resumable_only {sl.id}')

                    # 5. Exclusive tasks get an empty card, and nothing stacks onto an exclusive card.
                    if t.exclusive:
                        self.assertEqual(card_cnt[sl.id], 0, f'seed={seed} exclusive {t.id} placed on non-empty {sl.id}')
                    self.assertFalse(card_excl[sl.id], f'seed={seed} {t.id} placed onto exclusive card {sl.id}')

                    card_vram[sl.id] += t.req.vram
                    card_cnt[sl.id] += 1
                    card_excl[sl.id] = card_excl[sl.id] or t.exclusive
                    touched_slots.add(sl.id)

                # Host CPU and RAM are counted once per run (even for multi-GPU gangs).
                host_cpu[hname] += t.req.cpu
                host_ram[hname] += t.req.ram
                touched_hosts.add(hname)

            # 6. Never exceed pack*VRAM on co-located cards (or full VRAM on single-job cards) or host CPU/RAM.
            for sid in touched_slots:
                sl = slots[sid]
                if sl.index is not None:
                    cap = sl.vram if card_cnt[sid] == 1 else hpack(sl.host) * sl.vram
                    self.assertLessEqual(
                        card_vram[sid], cap + 1e-6,
                        f'seed={seed} slot={sid} vram {card_vram[sid]} > cap {cap} (cnt={card_cnt[sid]})',
                    )
            for hname in touched_hosts:
                h = s_norm.hosts[hname]
                self.assertLessEqual(host_cpu[hname], h.cpu + 1e-6, f'seed={seed} host={hname} cpu overflow')
                if h.ram > 0:
                    self.assertLessEqual(host_ram[hname], h.ram + 1e-6, f'seed={seed} host={hname} ram overflow')
        self.assertGreater(multi_gpu_runs, 50)

    def test_invariants_across_300_random_snapshots(self):
        self._check_invariants_across_300_random_snapshots('legacy')

    def test_invariants_across_300_random_snapshots_cost(self):
        self._check_invariants_across_300_random_snapshots('cost')

    def _check_explain_fits_now_iff_solver_accepts_sole_candidate(self, scoring: str):
        """explain(task) reports 'fits now' on a slot iff the solver accepts that slot when it is the only candidate."""
        checked_pairs = 0
        fit_count = 0
        reject_count = 0
        for seed in range(NUM_SNAPSHOTS):
            s = _gen_snapshot(5000 + seed)
            s = dataclasses.replace(s, params={**s.params, 'scoring': scoring})
            s_norm = solver._cpu_only(s)
            all_sids = {sl.id for sl in s_norm.slots}
            # Sample up to 3 tasks per snapshot to keep runtime crisp across 300 snapshots (~900 tasks, ~5000 slot checks).
            for t in s_norm.tasks[:3]:
                ex = solver.explain(s, t.id, NOW)
                fit_sids = _explain_fits_slots(ex)
                pools = solver.effective_pools(s_norm, t)
                if t.req.gpus > 1:
                    # For multi-GPU gang tasks, explain() accepts at least one host iff best_slot() accepts.
                    rnd_full = solver._Round(s_norm, NOW)
                    accepted_gang = rnd_full.best_slot(t, pools) is not None
                    explained_gang = any(not row.get('reason') for row in ex.get('hosts', ()))
                    self.assertEqual(
                        explained_gang, accepted_gang,
                        f'seed={seed} gang task={t.id} gpus={t.req.gpus}: explain={explained_gang} != best_slot={accepted_gang} | ex={ex}',
                    )
                    checked_pairs += 1
                    if explained_gang:
                        fit_count += 1
                    else:
                        reject_count += 1
                    continue
                for sl in s_norm.slots:
                    # (A) Full-context sole-candidate check: reserve all other slots in _Round and call best_slot.
                    rnd = solver._Round(s_norm, NOW)
                    for other_sid in all_sids:
                        if other_sid != sl.id:
                            rnd.reserved[other_sid] = '__other__'
                    accepted_full = rnd.best_slot(t, pools) is not None
                    explained_fit = sl.id in fit_sids
                    self.assertEqual(
                        explained_fit, accepted_full,
                        f'seed={seed} task={t.id} slot={sl.id}: explain_fit={explained_fit} != best_slot={accepted_full} | ex={ex}',
                    )
                    checked_pairs += 1
                    if explained_fit:
                        fit_count += 1
                    else:
                        reject_count += 1

                    # (B) Isolated 1-slot Snapshot check: solve() vs explain() when `sl` is literally the only slot in the cluster.
                    h = s_norm.hosts[sl.host]
                    host_runs = tuple(r for r in s_norm.running if r.host == sl.host and (r.slot == sl.id or sl.index is None))
                    t_single = dataclasses.replace(t, todo=1, workers=0, leased=0, array=False) if not t.array else t
                    s_one = dataclasses.replace(
                        s_norm,
                        slots=(sl,),
                        hosts={h.name: h},
                        tasks=(t_single,),
                        running=host_runs,
                    )
                    ex_one = solver.explain(s_one, t_single.id, NOW)
                    one_fit = sl.id in _explain_fits_slots(ex_one)
                    decs_one = solver.solve(s_one, NOW)
                    if sl.state == 'up':
                        solver_accepted = any(d.kind == 'run' and d.task == t_single.id and d.slot == sl.id for d in decs_one)
                    elif sl.state == 'acquirable':
                        solver_accepted = any(d.kind == 'acquire' and d.slot == sl.id for d in decs_one)
                    else:
                        # booting accepts into reservation without emitting run/acquire; reclaim/down never accept.
                        r_one = solver._Round(s_one, NOW)
                        solver_accepted = r_one.best_slot(t_single, solver.effective_pools(s_one, t_single)) is not None
                    self.assertEqual(
                        one_fit, solver_accepted,
                        f'1-slot mismatch seed={seed} task={t_single.id} slot={sl.id} state={sl.state}: '
                        f'explain={one_fit} solver={solver_accepted} decs={decs_one} ex={ex_one}',
                    )

        self.assertGreater(checked_pairs, 2000)
        self.assertGreater(fit_count, 200)
        self.assertGreater(reject_count, 200)

    def test_explain_fits_now_iff_solver_accepts_sole_candidate(self):
        self._check_explain_fits_now_iff_solver_accepts_sole_candidate('legacy')

    def test_explain_fits_now_iff_solver_accepts_sole_candidate_cost(self):
        self._check_explain_fits_now_iff_solver_accepts_sole_candidate('cost')

    def _check_extra_empty_card_never_reduces_placed_count(self, scoring: str):
        """Adding an extra empty 'up' GPU card never reduces the number of placed tasks
        (tested across 300 multi-line/multi-pool/mixed snapshots without preemption or cross-tier fairness locks)."""
        checked = 0
        for seed in range(NUM_SNAPSHOTS):
            s0 = _gen_snapshot(9000 + seed, allow_preempt=False, allow_multi_gpu=False)
            s0 = dataclasses.replace(
                s0,
                params={**s0.params, 'scoring': scoring},
                tasks=tuple(dataclasses.replace(t, fairness_group='') for t in s0.tasks),
                running=tuple(dataclasses.replace(r, fairness_group='') for r in s0.running),
            )
            base_host = next(
                (h for _, h in sorted(s0.hosts.items()) if not h.paused and h.pool != 'pool:drive'),
                None,
            )
            if base_host is None:
                continue
            max_vram = max((sl.vram for sl in s0.slots if sl.index is not None), default=40.0)
            extra_host = dataclasses.replace(
                base_host,
                name='gpu-node-extra',
                cpu=256.0,
                cpu_phys=256.0,
                ram=1024.0,
                paused=False,
            )
            extra_slot = SlotV(
                id='gpu-node-extra/0',
                host='gpu-node-extra',
                index='0',
                tier='80g',
                vram=max(max_vram, 80.0),
                state='up',
            )
            s1 = dataclasses.replace(
                s0,
                hosts={**s0.hosts, extra_host.name: extra_host},
                slots=s0.slots + (extra_slot,),
            )
            n0 = sum(1 for d in solver.solve(s0, NOW) if d.kind == 'run')
            n1 = sum(1 for d in solver.solve(s1, NOW) if d.kind == 'run')
            self.assertGreaterEqual(
                n1, n0,
                f'scoring={scoring} seed={seed}: adding extra empty card reduced placed tasks from {n0} to {n1}',
            )
            checked += 1
        self.assertGreater(checked, 250)

    def test_extra_empty_card_never_reduces_placed_count(self):
        self._check_extra_empty_card_never_reduces_placed_count('legacy')

    def test_extra_empty_card_never_reduces_placed_count_cost(self):
        self._check_extra_empty_card_never_reduces_placed_count('cost')


if __name__ == '__main__':
    unittest.main()
