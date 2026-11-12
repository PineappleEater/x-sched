"""Public command line. No implicit deployment, daemon or network mutation."""
import argparse
import json
from pathlib import Path
import sys
from .policy.core import PolicyStore, Rejected, diff, require, validate
from .storage import read
from .pool.queue import Queue


def parser():
    p = argparse.ArgumentParser(prog='compute-scheduler')
    p.add_argument('--policy', default='policy.json')
    p.add_argument('--state', default='.compute_scheduler')
    sub = p.add_subparsers(dest='area', required=True)
    policy = sub.add_parser('policy').add_subparsers(dest='action', required=True)
    policy.add_parser('show'); policy.add_parser('rollback')
    for name in ('validate', 'apply', 'diff'):
        q = policy.add_parser(name); q.add_argument('file', nargs='?')
    pool = sub.add_parser('pool').add_subparsers(dest='action', required=True)
    def submission(q):
        q.add_argument('--name', required=True)
        inp = q.add_mutually_exclusive_group(required=True)
        inp.add_argument('--script'); inp.add_argument('--cmd')
        q.add_argument('--gpu-gib', type=float, default=0)
        q.add_argument('--cpu', type=int, default=1); q.add_argument('--cpu-max', type=int, default=0)
        q.add_argument('--processes', type=int, default=1); q.add_argument('--memory-gib', type=float, default=0)
        for key in ('needs', 'machines', 'after'):
            q.add_argument('--' + key, default='')
        for key in ('anywhere', 'resumable', 'is-probe'):
            q.add_argument('--' + key, action='store_true')
        q.add_argument('--priority', type=int, default=5); q.add_argument('--est-h', type=float, default=0)
        for key in ('probe', 'util-waiver', 'entrypoint', 'model'):
            q.add_argument('--' + key, default='')
    submission(pool.add_parser('submit'))
    backlog = pool.add_parser('backlog').add_subparsers(dest='backlog_action', required=True)
    submission(backlog.add_parser('add')); backlog.add_parser('list')
    pool.add_parser('status')
    for name in ('show', 'cancel', 'retry', 'set-cpu'):
        q = pool.add_parser(name); q.add_argument('name')
        if name == 'retry': q.add_argument('--cascade', action='store_true')
        if name == 'set-cpu': q.add_argument('cpu', type=int)
    for name in ('router', 'node'):
        q = pool.add_parser(name); q.add_argument('--once', action='store_true'); q.add_argument('--interval', type=float, default=5)
    monitor = sub.add_parser('monitor')
    monitor.add_argument('--demo', action='store_true'); monitor.add_argument('--port', type=int, default=8787)
    monitor.add_argument('--bind', default='127.0.0.1')
    return p


def execute(args):
    if args.area == 'monitor':
        from .monitor.server import serve
        return serve(args)
    if args.area == 'policy':
        store = PolicyStore(args.policy)
        if args.action == 'validate':
            validate(read(args.file or args.policy)); return {'valid': True}
        if args.action == 'show': return store.load()
        if args.action == 'rollback': return store.apply(None, rollback=True)
        require(bool(args.file), 'missing policy file', 'provide a proposed JSON file')
        proposed = read(args.file)
        if args.action == 'diff': return diff(store.load(), validate(proposed))
        return store.apply(proposed)
    queue = Queue(args.state, args.policy)
    if args.action in ('submit', 'backlog') and (args.action == 'submit' or args.backlog_action == 'add'):
        keys = ('gpu_gib', 'cpu', 'cpu_max', 'processes', 'memory_gib', 'anywhere', 'resumable', 'priority',
                'est_h', 'probe', 'is_probe', 'util_waiver', 'entrypoint', 'model')
        kwargs = {k: getattr(args, k) for k in keys}
        kwargs.update({k: [x for x in getattr(args, k).split(',') if x] for k in ('needs', 'machines', 'after')})
        script = Path(args.script).read_text() if args.script else args.cmd
        return queue.submit(args.name, script, backlog=args.action == 'backlog', **kwargs)
    if args.action == 'status': return queue.load()
    if args.action == 'backlog': return {n: j for n, j in queue.load().items() if j['state'] == 'backlog'}
    if args.action == 'show':
        jobs = queue.load(); require(args.name in jobs, 'unknown job', 'use pool status'); return jobs[args.name]
    if args.action == 'cancel': return queue.cancel(args.name)
    if args.action == 'retry': return queue.retry(args.name, args.cascade)
    if args.action == 'set-cpu': return queue.set_cpu(args.name, args.cpu)
    if args.action in ('router', 'node'):
        from .pool.router import run
        return run(queue, args.once, args.interval)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # Pool commands also have concise top-level spellings.
    pos = 0
    while pos < len(argv) and argv[pos] in ('--policy', '--state'):
        pos += 2
    if pos < len(argv) and argv[pos] in ('submit','status','show','cancel','retry','set-cpu','backlog','router','node'):
        argv.insert(pos, 'pool')
    try:
        result = execute(parser().parse_args(argv))
        if result is not None:
            print(result if isinstance(result, str) else json.dumps(result, indent=2))
    except (Rejected, OSError, ValueError, KeyError) as exc:
        message = str(exc)
        if 'fix:' not in message:
            message += '; fix: check the selected policy, state directory and command arguments'
        print(f'compute-scheduler: {message}', file=sys.stderr)
        raise SystemExit(2)
