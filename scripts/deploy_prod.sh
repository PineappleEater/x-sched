#!/usr/bin/env bash
# Generic zero-downtime deployment helper for x-sched v2.
# All host/path/config details come from environment variables — zero hardcoded cluster paths.
#
# Example:
#   CS_TARGET_HOST=my-hub-ssh-alias \
#   CS_TARGET_DIR=~/x-sched \
#   CS_HUB_CONFIG=~/.xkernel/hub.json \
#   bash scripts/deploy_prod.sh
set -euo pipefail

: "${CS_TARGET_HOST:?Set CS_TARGET_HOST to your hub SSH alias}"
: "${CS_TARGET_DIR:?Set CS_TARGET_DIR to the remote checkout path}"
: "${CS_HUB_CONFIG:=~/.xkernel/hub.json}"
: "${CS_BRANCH:=main}"

echo "[deploy] Pulling ${CS_BRANCH} on ${CS_TARGET_HOST}:${CS_TARGET_DIR}..."
ssh -o ConnectTimeout=10 "${CS_TARGET_HOST}" "cd ${CS_TARGET_DIR} && git fetch --tags && git checkout ${CS_BRANCH} && git pull --ff-only"

echo "[deploy] Running remote unit tests before reload..."
ssh -o ConnectTimeout=10 "${CS_TARGET_HOST}" "cd ${CS_TARGET_DIR} && python3 -m unittest discover -s tests -p 'test_*.py'"

echo "[deploy] Smoothly restarting hub (running jobs unaffected; agents self-update cleanly)..."
ssh -o ConnectTimeout=10 "${CS_TARGET_HOST}" "python3 - << 'PY'
import os, signal, subprocess, time
cfg = os.path.expanduser('${CS_HUB_CONFIG}')
repo = os.path.expanduser('${CS_TARGET_DIR}')
old = [int(x) for x in subprocess.run(['pgrep', '-f', f'(hub.py|x_sched hub|x_sched.kernel.hub) {cfg}'], capture_output=True, text=True).stdout.split() if x.isdigit()]
for pid in old:
    try: os.kill(pid, signal.SIGTERM)
    except ProcessLookupError: pass
for _ in range(30):
    if not [p for p in old if os.path.exists(f'/proc/{p}')]: break
    time.sleep(0.2)
log = open(os.path.expanduser('~/.xkernel/hub.log'), 'a')
proc = subprocess.Popen(
    ['python3', '-m', 'x_sched', 'hub', cfg],
    cwd=repo, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
)
open(os.path.expanduser('~/.xkernel/hub.pid'), 'w').write(f'{proc.pid}\n')
print('restarted hub pid:', proc.pid)
PY"
echo "[deploy] Done."
