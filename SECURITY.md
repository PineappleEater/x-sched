# Security Policy

## Supported Versions

Security fixes are maintained on the current development line and the latest minor release:

| Version | Supported |
| ------- | --------- |
| `3.0.x` / `v3` | Yes |
| `2.x` | Critical security fixes until `3.0.0` is released |
| `< 2.0` | No |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues or pull requests.**

Instead, report vulnerabilities privately through one of the following channels:

1. **GitHub Private Vulnerability Reporting** (preferred): open a private security advisory at
   <https://github.com/PineappleEater/x-sched/security/advisories/new>.
2. **Email**: contact the maintainer at `liangxuange@gmail.com` with the subject prefix `[x-sched security]`.

Please include as much of the following as you can:

- The affected `x-sched` version (`x-sched --version`) and Python version.
- The affected component (`hub`, `agent`, `xctl`, `panel`, `gates`, `hooks`, or packaging).
- Step-by-step reproduction instructions or a minimal proof of concept.
- Potential impact and any suggested mitigation or patch.

### Response Timeline

- **Acknowledgment**: within 72 hours.
- **Triage & status update**: within 7 days with a confirmation or request for details.
- **Coordinated disclosure**: we will work with you on a fix and advisory before public disclosure.

## Deployment Security Notes

- **Keep secrets and deployment facts out of Git**: HMAC keys (`admin.key`, `agent.key`),
  `cluster.json`, host addresses, and private denylists belong in `~/.xkernel/` (or another
  local directory outside the repository), never in committed files.
- **Bind to loopback and tunnel remote nodes**: bind `hub` and `panel` to `127.0.0.1` and
  connect remote worker agents through SSH reverse tunnels (`x-sched tunnel`) rather than
  exposing the Hub HTTP interface directly on untrusted networks.
- **Sandbox & privacy controls**: configure `privacy_hard_exclude`, `colab.red_patterns`,
  `restricted_compute_pools`, and `protected_processes` in your local `hub.json` / `agent.json`
  for sensitive datasets or shared machines.
- **Hygiene gate**: run `python3 scripts/scan_hygiene.py .` (optionally with a local
  `--denylist` JSON file) before sharing forks, patches, or release archives.
