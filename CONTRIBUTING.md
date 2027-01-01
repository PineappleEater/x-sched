# Contributing to x-sched

Thank you for your interest in contributing to `x-sched`. By participating in this project,
you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md). To report a security
vulnerability, follow [SECURITY.md](SECURITY.md) instead of opening a public issue.

To find your way in the code, start with [Where Things Are](docs/architecture.md#where-things-are).

## Development Setup

`x-sched` targets **Python 3.10+** and runs with zero third-party runtime dependencies.

Create an isolated virtual environment and install the package in editable mode:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps -e .
```

### Optional Extras

- **`stats` (`numpy`)** — enables optional NumPy-backed paths and tests in `x_sched.perf_kit`:

  ```bash
  python -m pip install -e ".[stats]"
  ```

- **`dev` (`pytest`, `build`)** — for pytest runners and local distribution builds:

  ```bash
  python -m pip install -e ".[dev]"
  ```

## Running Tests & Checks

Run the full stdlib-only test suite (no GPUs, network access, or external packages needed):

```bash
python -W ignore::ResourceWarning -m unittest discover -s tests -p "test_*.py"
```

When `numpy` is installed via `.[stats]`, the same command automatically exercises the
NumPy-only test cases as well. With Chrome or Chromium on your computer it also opens the
dashboard and clicks through it, headless and with a profile of its own (`tests/test_page.py`).
`CHROME=/path/to/chrome` names another one, and `CHROME=` leaves these tests out.

Before opening a pull request, run the full local validation checklist:

```bash
# 1. Bytecode compile check
python -m compileall -q x_sched tests scripts

# 2. Full unit test suite
python -W ignore::ResourceWarning -m unittest discover -s tests -p "test_*.py"

# 3. The agent matches its parts in x_sched/agent_src/
python scripts/build_agent.py --check

# 4. Hygiene & secret scan (must report 0 hits)
python scripts/scan_hygiene.py .

# 5. Release packaging, version consistency, and CJK gate
python scripts/release/check_release.py
```

If you maintain a local deployment denylist (never committed to Git), pass it to the
hygiene and release checks via `--denylist /path/to/denylist.json`.

If you edit files under `x_sched/panel/`, also look at the page yourself with `x-sched demo`:
in a wide and a narrow window, light and dark, in English and in Chinese. A new text needs a
translation in `x_sched/panel/static/i18n/`, which `tests/test_panel_texts.py` checks.

## Coding Rules

1. **Stdlib-only runtime**: Keep `dependencies = []` in `pyproject.toml`. All core code in
   `x_sched/` must run on Python 3.10+ standard library only. Any third-party dependency
   (such as `numpy`) must be strictly optional and guarded with a clean fallback.
2. **Do not edit `x_sched/kernel/agent.py`**: it is generated. Edit the parts in
   `x_sched/agent_src/` and run `python scripts/build_agent.py`. CI checks that both match.
   The agent is copied to the nodes as a single file, so it uses only the Python standard
   library and no other `x_sched` module.
3. **Package imports only**: Use package-relative imports inside `x_sched/` (for example,
   `from .schema import ...`, `from ..kernel import solver`) and package imports in
   `tests/` (`from x_sched.kernel import solver`). Never use `sys.path.insert`.
4. **English codebase and neutral fixtures**: Write source code, comments, logs, error
   messages, and tests in English. Use neutral placeholder identifiers (`gpu-node-a`,
   `line-a`, RFC 5737 test IPs such as `198.51.100.x`). Localized user-facing strings belong
   only in the translations (`x_sched/panel/static/i18n/*.json`, `README.zh.md`).
5. **Add behavior tests**: Every change to scheduling, admission, gates, artifact staging,
   transfers, or fault recovery should include focused unit tests named after the behavior
   being verified (not internal ticket or issue IDs). Preserve schema compatibility, keep
   numeric thresholds in configuration/policy, and do not weaken hard limits to make a
   fixture pass. Tests must not write to `~/.xkernel` of the person who runs them: see
   `tests/own_home.py`.
6. **No deployment facts in the repository**: Never commit credentials, SSH keys, private
   hostnames, non-loopback/non-RFC5737 IP addresses, personal home directory paths, or
   site-specific policies. Put deployment-specific rules in local configuration files
   (`cluster.json`, `hub.json`, `policy.json`) or pluggable hook modules (`$XK_HOOKS_MODULE`).

## Submitting a Pull Request

- Keep pull requests focused and small enough to review clearly.
- Add a concise bullet to the unreleased version at the top of `CHANGELOG.md` for
  user-visible changes.
- Fill out the pull request checklist and confirm CI passes for both the stdlib-only matrix
  and the optional-dependencies job.
