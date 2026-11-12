"""Installed SSH telemetry entry point; reads configuration, never executes jobs."""
import json
import sys
from .local import collect

if __name__ == '__main__':
    print(json.dumps(collect(json.loads(sys.stdin.readline()))))
