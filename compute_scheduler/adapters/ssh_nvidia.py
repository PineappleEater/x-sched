"""SSH invokes a fixed installed telemetry entry point; aliases stay in SSH config."""
import json
import shlex
import subprocess
import time


def command(machine, module):
    return ['ssh', '-oBatchMode=yes', '-oConnectTimeout=10', '--', machine['ssh'],
            shlex.join([machine['python'], '-m', module])]


def collect(machine):
    try:
        proc = subprocess.run(command(machine, 'compute_scheduler.adapters.remote'), input=json.dumps(machine) + '\n',
                              text=True, capture_output=True, timeout=20, check=True)
        return json.loads(proc.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(ok=False, ts=time.time(), error=str(exc), gpus={})
