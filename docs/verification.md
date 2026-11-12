# Verification scope

The suite runs against synthetic telemetry, temporary queue/policy directories and
small local CPU shell fixtures. It does not submit real GPU work, access research
datasets or write remote deployment configuration.

| Invariant migrated or added | Coverage |
| --- | --- |
| Data/machine permission intersection, dependency pinning | admission and queue fixtures |
| Peak accounting without double deduction | independent observed/reserved memory fixture |
| Per-card limits, stacking and priority | multi-card synthetic placement |
| Dynamic CPU, recent starts, process counts and mode ceilings | CPU admission fixtures |
| External CPU load below base target, memory-pressure rejection, missing/nonfinite telemetry and recent host-memory reservations | fail-closed admission fixtures |
| Cgroup CPU and memory quotas | synthetic cgroup filesystem |
| Base/excess permissions, policy yield threshold and unknown ownership | shared keeper fixtures |
| Fresh same-entrypoint/model probe on slowest candidate | probe rejection/acceptance fixtures |
| Immutable commands, original-name retry and downstream release | full CPU queue lifecycle |
| Cooperative zero-exit yield requeues without releasing consumers | local CPU race, automatic resume and downstream completion |
| Explicit cancellation and SSH-input disconnect cleanup | owned PID/start identity and child-process fixtures |
| Atomic policy, CAS, hard-limit rejection and rollback | injected I/O failure plus concurrent writers |
| Active CPU time, I/O wait exclusion, quotas and process attribution | counter fixtures, PID reuse/cgroup isolation and live CPU-only collection |
| Sustained CPU underuse, guarded overcommit and telemetry gaps | controlled timestamp/counter admission fixtures |
| Total-memory yield pressure, sequential release and checkpoint grace | consecutive-sample fixtures, durable marker ordering and noisy CPU checkpoint process |
| CPU lanes, measured throughput, editable parameters and preset table | pure annotations and desktop/mobile browser controls |
| Swap check limited to RAM pressure, including disabled branch | below/at/above memory-trigger fixtures |
| Invalid policy denies admission without losing the daemon | schema failure, guarded node and repaired-policy reload |
| Preview policy/cache isolation | two app instances with unchanged deployment bytes and no state writes |
| Demo HTTP tokens, origin/Host checks and rollback | loopback API integration |
| Three tabs, language/theme, small viewport and stable overview DOM | headless Chromium integration |
| Build-free artifacts and packaged agent skill | wheel/sdist build and clean-install smoke |

Screenshots under `docs/screenshots/` come solely from the synthetic demo at desktop
and mobile widths, both themes, with additional Chinese rules views. Browser tests
verify text and DOM behavior; screenshot review checks layout and font rendering.

Before release, export tracked files into a clean directory and run gitleaks plus
`scripts/scan_release.py` with a deployment-specific denylist stored outside Git.
Also scan Git history. Do not add private identifiers to the public scanner source.
A clean scan is evidence for the scanned tree/history, not proof about future edits.

SSH transport is exercised with mocked read-only adapter failures and a local node
guard disconnect fixture. Live multi-host execution, real GPU profiling and Colab
CLI schema compatibility still require deployment acceptance testing. No automatic
migration or legacy-state import is claimed.
