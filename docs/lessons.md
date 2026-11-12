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
