"""Read sessions and a local CU ledger. Never create, stop or authenticate sessions."""
import json
from pathlib import Path
import subprocess
import time


def collect(machine):
    try:
        result = subprocess.run([machine['colab_cli'], 'sessions', '--json'], capture_output=True, text=True, timeout=15, check=True)
        sessions = json.loads(result.stdout)
        ledger = [json.loads(row) for row in Path(machine['ledger']).read_text().splitlines() if row.strip()] if machine['ledger'] else []
        return dict(ok=True, ts=time.time(), gpus={}, sessions=sessions,
                    cu_used=sum(float(row.get('cu', 0)) for row in ledger))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(ok=False, ts=time.time(), gpus={}, error=str(exc))
