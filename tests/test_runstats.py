"""Unit tests for x_sched.kernel.runstats (family keys, family/link/node stats, archive cache)."""
import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock


from x_sched.kernel import hub as H  # noqa: E402
from x_sched.kernel import runstats as RS  # noqa: E402
from x_sched.kernel import schema  # noqa: E402

NOW = 1_800_000_000.0
DAY = 86400.0


def task(tid, fam, line="vision", packed=0, vram=10.0):
    return RS.compact_task(dict(id=tid, family=fam, line=line, hdr=dict(packed=packed, kind="train"), req=dict(vram=vram)))


def att(aid, tid, state="done", host="node-a", slot="node-a/0", start=NOW - DAY, dur=3600.0, vram=12.0, busy=0.8, cpu=2.0, ram=None):
    return RS.compact_attempt(dict(id=aid, task=tid, host=host, slot=slot, state=state, started_ts=start,
                                   finished_ts=start + dur if dur is not None else None,
                                   receipt=dict(vram_peak_gib=vram, gpu_busy_ratio=busy, cpu_cores_avg=cpu, host_pss_peak_gib=ram)))


class FamilyKeys(unittest.TestCase):
    def test_numbers_become_hashes_and_versions_stay(self):
        for fam, want in {"vision-sg19-r3-pf": "vision-sg#-r3-pf", "sm795-raw20-main-q35-9b": "sm#-raw#-main-q#-#b", "x-v2-m3-f2:pack4": "x-v2-m#-f#:pack4", "": ""}.items():
            self.assertEqual(schema.calib_key(fam), want)

    def test_a_row_of_the_database_has_the_key_of_its_task(self):
        for packed in (0, 1, 4):
            t = schema.Task(id="a-s1", line="l", script="", family="fam-N", hdr={"packed": packed})
            self.assertEqual(RS.fam_key_of(dict(id=t.id, family=t.family, hdr=t.hdr)), schema.fam_key(t))


class BuildStats(unittest.TestCase):
    def setUp(self):
        self.tasks = {t["id"]: t for t in (
            task("vision-a-s1", "vision-a"), task("vision-a-s2", "vision-a"), task("vision-a-s3", "vision-a"), task("vision-a-s4", "vision-a"),
            task("old-s1", "old"),
        )}
        self.atts = [
            att("vision-a-s1~1", "vision-a-s1", dur=3600, vram=10, slot="node-a/0"),
            att("vision-a-s2~1", "vision-a-s2", dur=7200, vram=12, slot="node-a/1"),
            att("vision-a-s3~1", "vision-a-s3", dur=5400, vram=20, host="node-b-native", slot="node-b-native/0"),
            att("vision-a-s4~1", "vision-a-s4", state="failed", dur=60, vram=None),
            att("vision-a-s4~2", "vision-a-s4", state="lost", dur=None, vram=None),
            att("vision-a-s1~1", "vision-a-s1", dur=3600, vram=10, slot="node-a/0"),           # Duplicate across hot DB and archive
            att("old-s1~1", "old-s1", start=NOW - 90 * DAY),                               # Outside window
            att("short~1", "vision-a-s1", dur=5),                                            # Instant exit, excluded from duration stats
        ]
        self.tiers = {"node-a/0": "l40s", "node-a/1": "l40s", "node-b-native/0": "a800"}

    def test_measured_estimates_and_override_events(self):
        stats = RS.build_stats(self.tasks, self.atts, [], self.tiers, {}, [], [], NOW)
        h = H.Hub.__new__(H.Hub)
        h.log, h._runstats_warned = mock.Mock(), {}
        t = schema.Task(id="vision-a-s8", line="vision", script="", family="vision-a",
                        est_s=1200, req=schema.Req(8), hdr={"_measured_vram": True})
        entry = stats["families"][schema.fam_key(t)]
        self.assertEqual(h._measured_estimates(t, t.req, {}, adjust_vram=True), (1200, t.req))
        duration, req = h._measured_estimates(t, t.req, entry, adjust_vram=True)
        self.assertEqual((duration, req.vram), (5400, 24))
        h._measured_estimates(t, t.req, entry, adjust_vram=True)
        self.assertEqual([(c.args, c.kwargs["metric"], c.kwargs["declared"], c.kwargs["measured"])
                          for c in h.log.call_args_list],
                         [(("MEASURED_ESTIMATE_OVERRIDE",), "est_s", 1200, 5400),
                          (("MEASURED_ESTIMATE_OVERRIDE",), "vram_gib", 8, 24)])
        t.hdr.pop("_measured_vram")
        self.assertEqual(h._measured_estimates(t, t.req, entry, adjust_vram=True), (5400, t.req))
        t.hdr["measured_estimates_exempt"] = "different input size"
        self.assertEqual(h._measured_estimates(t, t.req, entry, adjust_vram=True), (1200, t.req))

    def test_paired_slowdown_uses_same_card_and_requires_repeats(self):
        tasks = {t["id"]: t for t in (task("a1", "a"), task("b1", "b"))}
        start = NOW - DAY
        runs = [att("solo1", "a1", start=start, dur=100),
                att("solo2", "a1", start=start + 300, dur=100),
                att("pair1", "a1", start=start + 600, dur=200),
                att("peer1", "b1", start=start + 600, dur=200),
                att("pair2", "a1", start=start + 900, dur=240),
                att("peer2", "b1", start=start + 900, dur=240)]
        self.assertEqual(RS.build_stats(tasks, runs, [], self.tiers, {}, [], [], NOW)["paired_slowdown"],
                         {"l40s": {"a": {"b": 2.4}}})
        self.assertEqual(RS.build_stats(tasks, runs[:-1], [], self.tiers, {}, [], [], NOW)["paired_slowdown"], {})

    def test_family_stats_and_recommendation(self):
        st = RS.build_stats(self.tasks, self.atts, [], self.tiers, {}, [], [], NOW)
        self.assertNotIn("old", st["families"])
        f = st["families"]["vision-a"]
        self.assertEqual((f["n_done"], f["outcome"].get("failed"), f["outcome"].get("lost")), (3, 1, 1))
        self.assertEqual(f["dur_s"]["p50"], 5400)
        self.assertEqual(f["recommend"]["run_h_p50"], 1.5)
        self.assertEqual(f["recommend"]["gpu_gib"], 24.0)            # P95(10,12,20,12?)=20 ×1.2
        self.assertEqual(set(f["by_tier"]), {"l40s", "a800"})
        self.assertEqual(f["fail_rate"], round(2 / 6, 3))
        self.assertEqual(f["examples"][0]["task"], "vision-a-s2")     # Most recently finished first

    def test_links_and_nodes(self):
        ev = [dict(ev="relay_done", ts=NOW - DAY, src="pool:node-a", dst="pool:vol", secs=20, bytes=20e6, route="drive"),
              dict(ev="relay_done", ts=NOW - DAY, src="pool:node-a", dst="pool:vol", secs=40, route="drive"),
              dict(ev="relay_failed", ts=NOW - 2 * DAY, src="pool:node-a", dst="pool:vol", err="Broken pipe"),
              dict(ev="relay_failed", ts=NOW - 60 * DAY, src="pool:node-a", dst="pool:vol", err="old")]
        tr = [dict(ts=NOW - 100, tool="git_sync:full", src="hub-host", dst="node-a", ok=False, bytes=38e6, secs=71, err="Broken pipe"),
              dict(ts=NOW - 50, tool="git_sync:incremental", src="mac", dst="node-a", ok=True, bytes=5300, secs=1.7),
              dict(ts=NOW - 90, tool="git_sync:incremental", src="hub-host", dst="node-b", ok=False, bytes=111226572,
                   secs=2409.8, err="timeout after 2344s sending 106 MiB bundle"),
              dict(ts=NOW - 80, tool="git_sync:incremental", src="hub-host", dst="node-c", ok=False, bytes=5300,
                   secs=300, err="timeout after 300s")]
        samples = [dict(ts=NOW - 3600, hosts={"node-a": {"stale": False}}), dict(ts=NOW - 1800, hosts={"node-a": {"stale": True}})]
        st = RS.build_stats(self.tasks, self.atts, ev, self.tiers, {"pool:node-a->pool:vol": 307632.8, "pool:a->pool:b": 1e6}, tr, samples, NOW)
        L = st["links"]["pool:node-a->pool:vol"]
        self.assertEqual((L["n_done"], L["n_failed"]), (2, 1))
        self.assertEqual(L["secs_p50"], 40)
        self.assertEqual(L["mb_per_s_p50"], 1.0)
        self.assertEqual(L["relay_ewma_mb_per_s"], 0.308)
        self.assertEqual(L["last_err"], "Broken pipe")
        self.assertIn("pool:a->pool:b", st["links"])
        self.assertEqual(st["links"]["hub-host->node-a"]["n_failed"], 1)
        self.assertEqual(st["links"]["mac->node-a"]["n_done"], 1)
        # Large-bundle timeout records bandwidth upper bound; tiny-bundle timeout (connectivity) does not
        self.assertEqual(st["links"]["hub-host->node-b"]["timeout_mb_per_s_max"], 0.046)
        self.assertIsNone(st["links"]["hub-host->node-b"]["mb_per_s_p50"])
        self.assertIsNone(st["links"]["hub-host->node-c"]["timeout_mb_per_s_max"])
        self.assertIsNone(st["links"]["mac->node-a"]["mb_per_s_p50"])          # 5.3 KB delta bundle excluded from bandwidth stats
        n = st["nodes"]["node-a"]
        self.assertEqual((n["lost"], n["online_ratio"], n["online_samples"]), (1, 0.5, 2))
        self.assertEqual(n["lost_by"], {"disconnect": 1})
        self.assertEqual(L["fail_artifacts"], 1)
        self.assertEqual(L["err_kinds"], {"network": 1})

    def test_lost_reasons_and_deterministic_transfer_errors(self):
        atts = [RS.compact_attempt(dict(id=f"x~{i}", task="vision-a-s1", host="node-a", slot="node-a/0", state="lost", started_ts=NOW - 100,
                                        finished_ts=NOW, reason=r))
                for i, r in enumerate(["lost: needs_files missing on host", "lost: code snapshot unsafe path", "lost", "lost: needs_files x"])]
        ev = [dict(ev="relay_failed", ts=NOW - 10, src="pool:node-a", dst="pool:vol", artifact="work:a",
                   err="sha 1855 != 4d30 (add-only: existing differing files on destination were preserved)") for _ in range(5)]
        ev.append(dict(ev="relay_failed", ts=NOW - 5, src="pool:node-a", dst="pool:vol", artifact="work:b", err="OSError(7, 'Argument list too long')"))
        st = RS.build_stats(self.tasks, atts, ev, {}, {}, [], [], NOW)
        n = st["nodes"]["node-a"]
        self.assertEqual(n["lost_by"], {"needs_files": 2, "code_snapshot": 1, "disconnect": 1})
        self.assertEqual((n["disconnect_rate"], n["not_ready_rate"]), (0.25, 0.75))
        L = st["links"]["pool:node-a->pool:vol"]
        self.assertEqual((L["fail_artifacts"], L["max_retries_one_artifact"], L["deterministic_fails"]), (2, 5, 6))

    def test_match_family_by_task_name(self):
        st = RS.build_stats(self.tasks, self.atts, [], self.tiers, {}, [], [], NOW)
        self.assertEqual(RS.match_family(st, "vision-a-s9")[0], ("exact", "vision-a"))
        self.assertEqual(RS.match_family(st, "vision-a")[0], ("exact", "vision-a"))
        self.assertEqual(RS.match_family(st, "nothing-like-it"), [])
        self.assertIn("recommended 24.0 GiB", RS.fmt_family("vision-a", st["families"]["vision-a"]))

    def test_exact_family_keeps_model_sizes_apart_with_coarse_fallback(self):
        tasks = {t["id"]: t for t in (
            task("sm795-raw20-main-q35-9b-s0", "sm795-raw20-main-q35-9b", line="sm"),
            task("sm795-raw20-main-q35-9b-s1", "sm795-raw20-main-q35-9b", line="sm"),
            task("sm795-raw20-main-q38-27b-s0", "sm795-raw20-main-q38-27b", line="sm"))}
        atts = [att("a~1", "sm795-raw20-main-q35-9b-s0", dur=1800, vram=30),
                att("a~2", "sm795-raw20-main-q35-9b-s1", dur=2000, vram=31),
                att("b~1", "sm795-raw20-main-q38-27b-s0", dur=5000, vram=44)]
        st = RS.build_stats(tasks, atts, [], {}, {}, [], [], NOW)
        self.assertEqual(st["families"]["sm795-raw20-main-q35-9b"]["recommend"]["gpu_gib"], 37.2)
        self.assertEqual(st["coarse"]["sm#-raw#-main-q#-#b"]["n_done"], 3)
        self.assertEqual(RS.match_family(st, "sm795-raw20-main-q35-9b-s7")[0], ("exact", "sm795-raw20-main-q35-9b"))
        # 27b exact family has only 1 done run: fall back to denser coarse family while retaining exact candidate
        m = RS.match_family(st, "sm795-raw20-main-q38-27b-s1")
        self.assertEqual(m[0], ("coarse", "sm#-raw#-main-q#-#b"))
        self.assertIn(("exact", "sm795-raw20-main-q38-27b"), m)
        self.assertIn("coarse", RS.fmt_family(m[0][1], RS.family_entry(st, *m[0]), m[0][0]))


class ArchiveCache(unittest.TestCase):
    def test_reparses_only_changed_files(self):
        td = tempfile.mkdtemp()
        arc = os.path.join(td, "archive")
        os.makedirs(arc)
        day = time.strftime("%Y-%m-%d", time.gmtime(NOW))
        a_path = os.path.join(arc, f"archive-{day}.jsonl")
        with open(a_path, "w") as f:
            f.write(json.dumps(dict(kind="task", id="t-s1", family="t", line="sm", hdr={}, req={"vram": 4})) + "\n")
            f.write(json.dumps(dict(kind="attempt", id="t-s1~1", task="t-s1", host="node-a", slot="node-a/0", state="done",
                                    started_ts=NOW - 100, finished_ts=NOW, receipt={"vram_peak_gib": 3})) + "\n")
        with open(os.path.join(arc, f"events-{day}.jsonl"), "w") as f:
            f.write(json.dumps(dict(ts=NOW, event="relay_done", src="a", dst="b", secs=3)) + "\n")
            f.write(json.dumps(dict(ts=NOW, event="dispatch", task="x")) + "\n")
        cache = os.path.join(td, "cache.json")
        r1 = RS.load_archive(arc, cache, NOW - DAY)
        self.assertEqual((r1["files"], r1["reparsed"], len(r1["attempts"]), len(r1["events"])), (2, 2, 1, 1))
        r2 = RS.load_archive(arc, cache, NOW - DAY)
        self.assertEqual(r2["reparsed"], 0)
        self.assertEqual(r2["tasks"]["t-s1"]["fam"], "t")
        with open(a_path, "a") as f:
            f.write(json.dumps(dict(kind="attempt", id="t-s1~2", task="t-s1", host="node-a", slot="node-a/0", state="failed",
                                    started_ts=NOW - 50, finished_ts=NOW, receipt={})) + "\n")
        os.utime(a_path, (NOW + 10, NOW + 10))
        r3 = RS.load_archive(arc, cache, NOW - DAY)
        self.assertEqual((r3["reparsed"], len(r3["attempts"])), (1, 2))


if __name__ == "__main__":
    unittest.main()
