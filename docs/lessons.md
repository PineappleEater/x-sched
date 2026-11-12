# Operational lessons

* **Do not subtract the same memory twice.** Observed usage already includes pool
  allocations. Admission uses the larger of accounted and observed consumption,
  with a separate physical headroom floor. Keep the original request for audit.
* **Measure peaks in the owning process.** A new Python process cannot recover
  another process's allocator peak. Report in-process or supply an explicitly
  measured bound. Request the configured safety factor, not an arbitrary maximum.
* **Container resources are not host resources.** Read cgroup quotas and memory
  usage. Reserve recent starts while load averages catch up; hard ceilings remain.
* **Utilization is not throughput.** Small kernels can make a device look busy
  while larger batches or independent units would complete more work per hour.
* **GPU outputs need numerical tolerances.** Reserve bitwise assertions for input
  and weight identity or deterministic CPU code. Compare GPU outputs with stated
  tolerances and report downstream decision flips.
* **Failure recovery has an identity.** Retrying an original job must invalidate
  old terminal state. Once the backend reports success for the same immutable
  command/attempt, recognize completion; do not put it back in pending because an
  earlier failure was cached. A single durable queue document and attempt counter
  remove that second cache. Tests cover original-name retry and downstream release.
* **Cancellation is not failure recovery.** Do not silently resume intentionally
  cancelled work. Failed dependencies stay held until explicit recovery.
* **Ownership precedes cleanup.** Use the verified supervisor PID/start identity;
  its job guard owns a unique process group. Never use command-line pattern kills.
* **Missing telemetry is unknown.** Do not count long observation gaps as idle
  time. Plans are estimates, not promises of future hardware availability.
* **Sampler termination must not change the job result.** A background sampler's
  signal exit code must not overwrite a successful training return code.
* **A base target is not reserved ownership.** External CPU demand reduces the
  admission ceiling below the nominal base target. Recent starts also need host
  memory reservations while their allocations are absent from telemetry.
* **A checkpoint exit is not completion.** A yielded job may exit successfully
  after saving state. Persist the incomplete marker before signalling, archive
  the yielded attempt, then return resumable work to pending. Consumers wait
  until a resumed attempt actually completes; explicit cancellation stays final.
* **Resource telemetry must fail closed.** Missing or nonfinite memory, disk or
  CPU data cannot grant capacity. A node reporting memory pressure must reject
  new placements at both controller and launch guard.
* **Load averages are not active CPU.** Blocked I/O can make a mostly idle host
  look overloaded. Use CPU counter deltas, respect affinity/container limits,
  measure tagged pool processes independently and never credit reused PIDs or
  another cgroup. Keep unknown attribution conservative and charge unseen starts.
* **Shared work needs a pressure history.** Small external jobs alone are not a
  reason to yield. Debounce total device memory, release the newest owned job
  first, and remeasure before releasing another. Checkpoints need a grace period
  and drained output pipes. Persist incomplete state before sending a signal.
* **Full swap alone is not memory pressure.** Check swap headroom only when
  physical RAM is below its configured trigger. Keep the absolute RAM floor and
  container limit independent; a deployment may disable the swap branch.
* **Node pressure must reach routing.** A node's `mem_low` rejects both controller
  placement and launch-guard admission. Leaving the flag only in a status page
  creates a queue that appears dispatchable but cannot start.
* **Invalid policy grants no capacity.** Validate the full schema before using
  parameters. Record the error, keep the daemon alive for correction, and reject
  new work; do not index a partial fallback dictionary.
* **Waiting reasons have one author.** Show the controller's recorded rejection
  instead of reimplementing scheduling in the monitor. Missing information is
  unknown, not proof of a quota problem.
* **Previews need independent state.** Synthetic preview caches and policy edits
  stay in their own application instance, never in deployment configuration or
  production history. Packaged backend and browser assets travel together.
