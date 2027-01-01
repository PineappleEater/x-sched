"""What the solver decides about: nodes, GPUs, and jobs that wait or run."""
import random

from x_sched.kernel.schema import HostV, Req, RunV, SlotV, Snapshot, TaskV

NOW = 10000.0


def host(name, pool=None, cpu=32.0, ram=0.0, caps=(), **more):
    return HostV(name, pool or f'pool:{name}', cpu, ram, caps=frozenset(caps), **more)


def cpu(host):
    """The place for jobs without a GPU."""
    return SlotV(f'{host}/cpu', host, None, 'cpu')


def gpu(host, index, vram=20.0, tier='24g', **more):
    return SlotV(f'{host}/{index}', host, str(index), tier, vram, **more)


def task(name, vram=4.0, prio=5, line='sm', *, sm=0.0, cpu=1.0, ram=0.0, gpus=1, submit=0.0, **more):
    """A job that waits. Each is of a kind of its own if there is no `family`."""
    more = {'family': name, **more}
    more = {key: frozenset(value) if key in ('pools', 'prefer', 'requires_cap', 'avoid_slots') and value is not None else value for key, value in more.items()}
    return TaskV(name, line, prio, Req(vram, sm, cpu, ram, gpus), submit, **more)


def run(name, task, slot, vram=4.0, prio=5, line='sm', *, sm=0.0, cpu=1.0, ram=0.0, started=NOW - 600, slots=(), **more):
    """A job that runs on `slot`, or on all of `slots`."""
    return RunV(name, task, slot, slot.split('/')[0], line, prio, Req(vram, sm, cpu, ram, len(slots) or 1), started, slots=tuple(slots), **{'family': task, **more})


def snap(slots, hosts, tasks=(), running=(), **more):
    return Snapshot(tuple(slots), {h.name: h for h in hosts}, tuple(tasks), tuple(running), **more)


def placed(decisions):
    """{job: its GPU} for the jobs that start."""
    return {d.task: d.slot for d in decisions if d.kind == 'run'}


def busy_cluster():
    """50 GPUs in 10 nodes, 40 running jobs, and 1,000 that wait, 2 of 9 of them without a GPU."""
    rng = random.Random(7)
    spec = [('hub-host', 'pool:hub-host', 1, 21, '24g', 16), ('cloud-4gpu', 'pool:cloud', 4, 22, '24g', 60), ('a800-node', 'pool:a800', 8, 79.5, '80g', 96),
            ('gpu-node-b', 'pool:rtx', 6, 22, '24g', 99), ('gpu-cluster', 'pool:gpu-node-c', 8, 32, '32g', 226), ('gpu-node-c', 'pool:gpu-node-c', 2, 136, '141g', 231),
            ('colab', 'pool:drive', 3, 22, 'l4', 8), ('a800-node-b', 'pool:a800', 8, 79.5, '80g', 96), ('cloud-4gpu-b', 'pool:cloud', 4, 22, '24g', 60),
            ('gpu-cluster-b', 'pool:gpu-node-c', 6, 32, '32g', 226)]
    hosts = [host(name, pool, cores) for name, pool, _, _, _, cores in spec]
    gpus = [gpu(name, i, vram, tier) for name, _, count, vram, tier, _ in spec for i in range(count)]
    lines, pools = ['vision', 'sm', 'bench', 'bio'], sorted({h.pool for h in hosts})
    running = [run(f'r{j}', f'rt{j}', s.id, line=rng.choice(lines), prio=rng.randint(0, 9), vram=rng.choice([4, 8, 12, 20]), cpu=2,
                   started=NOW - rng.randint(0, 900), resumable=rng.random() < .3, array=rng.random() < .2) for j, s in enumerate(gpus[:40])]
    tasks = [task(f't{i}', line=rng.choice(lines), prio=rng.randint(0, 9), vram=rng.choice([0, 0, 2, 4, 6, 8, 12, 20, 40]), cpu=rng.choice([1, 2, 4]), submit=float(i),
                  pools=None if rng.random() < .5 else rng.sample(pools, 2), est_s=rng.choice([60, 600, 3600])) for i in range(1000)]
    return snap([*gpus, *map(cpu, [h.name for h in hosts])], hosts, tasks, running, line_weights={line: 1 for line in lines})
