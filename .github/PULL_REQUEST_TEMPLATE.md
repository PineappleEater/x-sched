## Summary

<!-- Briefly describe what this PR changes and why. -->

## Related Issue

<!-- Link any related issue, e.g. Closes #123 -->

## Testing

<!-- Summarize the checks you ran locally. -->

- [ ] `python scripts/check.py`
- [ ] `python scripts/release/check_release.py` (when packaging, version, or release files changed)
- [ ] Optional `.[stats]` (`numpy`) test suite (if `perf_kit` or stats code changed)
- [ ] Panel desktop/mobile, light/dark, and EN/ZH checks (if `x_sched/panel/` changed)

## Checklist

- [ ] Core runtime remains Python 3.10+ stdlib-only (`dependencies = []` in `pyproject.toml`).
- [ ] `x_sched/kernel/agent.py` remains executable as a standalone script (if modified).
- [ ] Imports use package-relative paths in `x_sched/` and package imports in `tests/` (no `sys.path.insert`).
- [ ] Behavior-named unit tests added or updated for any logic or recovery change.
- [ ] No secrets, personal home paths, real hostnames/IPs, or site-specific deployment facts added.
- [ ] `CHANGELOG.md` updated under the current Unreleased section (for user-visible changes).
