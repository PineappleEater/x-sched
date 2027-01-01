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

- **`dev` (`pytest`, `build`, `ruff`)** — for pytest runners, local distribution builds and lint:

  ```bash
  python -m pip install -e ".[dev]"
  ```

## Running Tests & Checks

```bash
python scripts/check.py            # everything that CI checks, about a minute
python scripts/check.py solver     # only tests/test_solver.py
```

It needs no GPU and no network. Without [ruff](https://docs.astral.sh/ruff/), which `.[dev]` installs, it leaves out the check for
unused names and for the order of imports; `ruff check --fix` repairs both. [tests/README.md](tests/README.md) says where a new test
belongs and what is there to build on.

With `numpy` from `.[stats]` the tests that need it run as well. With Chrome or Chromium on your computer they also open the
dashboard and click through it, headless and with a profile of its own (`tests/test_page.py`). `CHROME=/path/to/chrome` names
another one, and `CHROME=` leaves these tests out.

When you change the version, the files of the package or the release itself, also run `python scripts/release/check_release.py`.
If you keep a list of private names of your own (never commit it), pass it to `scripts/scan_hygiene.py` and
`scripts/release/check_release.py` with `--denylist /path/to/denylist.json`.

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
   `tests/support/home.py`.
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
