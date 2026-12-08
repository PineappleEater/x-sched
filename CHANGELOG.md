# Changelog

All notable changes to `x-sched` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.0.0] - Unreleased

### Added

- Explicit Filter/Score placement pipeline (`x_sched/kernel/solver_plugins.py`) shared by
  `solver.solve()` and `solver.explain()`, with swappable `scoring` functions and 300-seed
  stdlib property-based tests (`tests/test_solver_properties.py`).
- Offline trace-driven discrete-event scheduling simulator (`x_sched/sim/`, `x-sched sim`,
  `docs/simulator.md`) supporting synthetic traces, `--compare` parameter sweeps, and
  JSON/Markdown reports.
- Pluggable notification and audit hooks (`x_sched/kernel/hooks.py`) with programmatic
  registration (`hooks.register(...)`), `$XK_HOOKS_MODULE` lazy loading, and optional
  JSONL sinks (`notify.jsonl`, `audit.jsonl`) when a state directory is configured.
- Configuration-driven site policy rules (`privacy_hard_exclude`, `colab.red_patterns`,
  `restricted_compute_pools`, and agent `protected_processes`) with unit coverage in
  `tests/test_config_rules.py`, `tests/test_hooks.py`, and `tests/test_plan_specs.py`.
- Optional-dependencies CI job (`optional-deps` installing `.[stats]` / `numpy`) alongside
  the stdlib-only Python 3.10–3.12 test matrix.
- Open-source community and release tooling: `SECURITY.md`, `CODE_OF_CONDUCT.md`,
  `CHANGELOG.md`, GitHub issue/PR templates, `.github/workflows/release.yml`,
  `scripts/release/check_release.py`, and `scripts/release/export_public.sh`.

### Changed

- Standardized internal imports across `x_sched/` to package-relative imports and updated
  `tests/` to package imports (`from x_sched...`), eliminating `sys.path.insert` path
  manipulation.
- Standardized Python source code, docstrings, logs, error messages, test names, and
  fixtures to English with neutral example identifiers (`gpu-node-a`, `line-a`).
- Renamed internal/ticket-numbered test modules to behavior-oriented names (including
  `test_checkpoint_contract_and_why.py`, `test_high_sm_spread.py`,
  `test_pool_normalization.py`, `test_output_verification_and_transfer.py`,
  `test_outputs_home_sync_and_accounting.py`, `test_quota_release_drain_and_transfer.py`,
  `test_relay_oom_breaker_and_staging.py`, and `test_remote_timeout_and_zombie_scan.py`).
- Made `perf_gate` active immediately without hardcoded rollout timestamps.
- Switched `pyproject.toml` to dynamic version sourcing from `x_sched.__version__`
  (bumped to `3.0.0.dev0`).

### Removed

- Removed the legacy migration path and hardcoded internal deployment rules/defaults from
  the core scheduler, agent, and gates.
- Removed `tests/conftest.py` and `sys.path.insert` shims from `x_sched/kernel/__init__.py`.

## [2.2.0] - 2026-11-24

### Changed

- Visual polish for the dashboard and documentation: dark/light SVG branding, architecture
  diagrams, synthetic demo recordings, and refined dashboard CSS.

## [2.1.0] - 2026-11-23

### Fixed

- Relaxed solver microbenchmark timing margin for shared CI runners.

## [2.0.0] - 2026-11-23

### Added

- Microkernel GPU/CPU compute scheduler (`x_sched.kernel`), performance toolkit
  (`x_sched.perf_kit`), GPU waste guard and efficiency gates (`x_sched.gates`), and
  single-process Hub-direct bilingual web dashboard (`x_sched.panel`).
