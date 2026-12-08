#!/usr/bin/env python3
"""运行统计库（用户 2026-12-02 拍板“统计库现在就开始做”；原则 measured-estimates / transfer / limits 的参数层）。

只读汇总调度已有的测量，不改 hub：
- 作业族：hub 热库 attempts/tasks + 归档 archive-*.jsonl（11-18 起全部尝试，含回执里的显存峰值、GPU 忙比、CPU、主机内存）
  → 每族运行时长 P50/P90、显存峰值 P95、GPU 忙比、失败/掉线率、按卡型拆分、示例作业（引用实测作业名用）。
- 链路：归档 events-*.jsonl 的 relay_done / relay_failed + relay_bw.json 带宽滑动估计 + transfers.jsonl（git 分发等工具自报）
  → 每条 源->目的 的成功率、耗时、最近错误、带宽。
- 节点：尝试的 lost/failed 比例 + 每次构建时对 /v1/snapshot 的在线采样（runstats_nodes.jsonl）→ 掉线率、在线率。

在编排机 hub-host 上由 cron 每 30 分钟 `runstats.py build`，输出 ~/.xkernel/runstats.json；
查询：`runstats.py family <作业名或族名>` / `link [src] [dst]` / `node [host]`（不在编排机时自动经 ssh 取）。
族键口径与 hub.calib_key(fam_key(t)) 一致（数字换 #，打包作业加 :packK），单测保证两边不分叉。
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sqlite3
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from schema import family as task_family  # noqa: E402
try:
    from cluster import stats_remote as _default_stats_remote  # noqa: E402
except ImportError:
    def _default_stats_remote():
        return ""

XK = os.path.expanduser(os.environ.get("XK_STATE_DIR", "~/.xkernel"))
OUT_DEFAULT = os.path.join(XK, "runstats.json")
CACHE_DEFAULT = os.path.join(XK, "runstats_cache.json")
NODES_LEDGER = os.path.join(XK, "runstats_nodes.jsonl")
TRANSFERS_LEDGER = os.path.join(XK, "transfers.jsonl")
WINDOWS = dict(family_days=60.0, link_days=30.0, node_days=14.0)
MIN_DUR_S = 30.0          # 短于此的 done 不进时长统计（冒烟/秒退）
KEEP_EVENTS = ("relay_done", "relay_failed", "lost")
CACHE_VERSION = 4          # 4：过滤 vram_unattributed 共享卡噪点，并记录同卡叠放密度 n_avg 供 compute_eta 折算


# ---------------------------------------------------------------- 口径（与 hub.calib_key / fam_key 保持一致，见单测）
_CALIB_TOK = re.compile(r'((?:^|(?<=-))(?:p\d+r\d+|v\d+(?:\.\d+)?|r\d+)(?=-|$))|\d+', re.I)


def calib_key(fam: str) -> str:
    base, sep, k = (fam or "").partition(":pack")
    return _CALIB_TOK.sub(lambda m: m.group(1) if m.group(1) else "#", base) + sep + k


def fam_key_of(task: dict) -> str:
    k = int(((task.get("hdr") or {}).get("packed")) or task.get("packed") or 0)
    f = task.get("family") or task.get("id") or ""
    return f"{f}:pack{k}" if k > 1 else f


def pctl(xs, q):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    return xs[int(q * (len(xs) - 1) + 0.5)]      # 四舍五入取下标（避免 Python 银行家舍入）


def _r(x, nd=2):
    return None if x is None else round(float(x), nd)


# ---------------------------------------------------------------- 原始记录 → 紧凑行
def lost_category(reason: str) -> str:
    r = reason.lower()
    if "needs_files" in r:
        return "needs_files"
    if "code snapshot" in r:
        return "code_snapshot"
    if "env " in r and "missing" in r:
        return "env_missing"
    if "remote session" in r or "colab" in r:
        return "remote_session"
    return "disconnect"


def err_kind(err: str) -> str:
    """传输错误归类：确定性错误（重试不会好）与网络/临时错误分开。"""
    e = (err or "").lower()
    if "add-only" in e or "内容不同" in (err or ""):
        return "dst_conflict"
    if "argument list too long" in e or "e2big" in e:
        return "arg_too_long"
    if "missing" in e or "no such file" in e or "paths missing" in e or "cannot stat" in e or "does not exist" in e:
        return "src_missing"
    if "sha256 mismatch" in e:
        return "checksum"
    if any(k in e for k in ("timed out", "timeout", "broken pipe", "connection closed", "connection reset", "banner")):
        return "network"
    if "token" in e or "drive" in e:
        return "drive"
    return "other" if e else "unknown"


TIMEOUT_BW_MIN_BYTES = 2 ** 20      # 带宽只用 ≥1 MiB 的样本估计：小包耗时是连接延迟；小包超时多半是连不上
DETERMINISTIC_ERRS = ("dst_conflict", "arg_too_long", "src_missing")


def compact_task(t: dict) -> dict:
    hdr = t.get("hdr") or {}
    req = t.get("req") or {}
    return dict(id=t.get("id"), family=t.get("family") or "", fkey=fam_key_of(t), fam=calib_key(fam_key_of(t)), line=t.get("line") or "",
                kind=str(hdr.get("kind") or ""), packed=int(hdr.get("packed") or 0),
                gpu_gib=req.get("vram") if isinstance(req, dict) else None, est_s=t.get("est_s"))


def compact_attempt(a: dict) -> dict:
    rc = a.get("receipt") or {}
    sm = a.get("samples") or {}
    rams = [v for v in list(sm.get("ram") or []) + [rc.get("host_pss_peak_gib")] if isinstance(v, (int, float))]
    st, fi = float(a.get("started_ts") or 0), a.get("finished_ts")
    first_busy = rc.get("first_gpu_busy_ts")
    startup = first_busy - st if st and isinstance(first_busy, (int, float)) and fi and st <= first_busy <= fi else None
    n_avg_raw = rc.get("n_avg")
    if n_avg_raw is None and isinstance(rc.get("card_jobs"), (int, float)) and rc.get("card_jobs") >= 1:
        n_avg_raw = float(rc["card_jobs"])
    vram_raw = None if rc.get("vram_unattributed") else rc.get("vram_peak_gib")
    return dict(id=a.get("id"), task=a.get("task"), host=a.get("host") or "", slot=a.get("slot") or "",
                state=a.get("state") or "", rc=a.get("rc"), reason=(a.get("reason") or "")[:100],
                started=st or None, finished=float(fi) if fi else None,
                dur=(float(fi) - st) if (fi and st) else None, gpu_startup_s=startup,
                gpu_zero_tail_s=rc.get("gpu_zero_tail_s"),
                vram=vram_raw, busy=rc.get("gpu_busy_ratio"), cpu=rc.get("cpu_cores_avg"),
                n_avg=float(n_avg_raw) if isinstance(n_avg_raw, (int, float)) and n_avg_raw >= 1.0 else None,
                ram=max(rams) if rams and max(rams) > 0.05 else None)


def compact_event(e: dict) -> dict | None:
    ev = e.get("event")
    if ev not in KEEP_EVENTS:
        return None
    if ev == "lost":
        return dict(ev=ev, ts=e.get("ts"), host=e.get("host"), attempt=e.get("attempt"))
    if ev == "relay_done" and e.get("skipped"):
        return None
    return dict(ev=ev, ts=e.get("ts"), src=e.get("src"), dst=e.get("dst"), secs=e.get("secs"), bytes=e.get("bytes"),
                route=e.get("route") or "", err=(e.get("err") or "")[:160], artifact=(e.get("artifact") or "")[:80])


def parse_archive_file(path: str) -> dict:
    tasks, attempts, events = {}, [], []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                r = json.loads(raw)
            except ValueError:
                continue
            k = r.get("kind")
            if k == "task":
                tasks[r.get("id")] = compact_task(r)
            elif k == "attempt":
                attempts.append(compact_attempt(r))
            elif "event" in r:
                c = compact_event(r)
                if c:
                    events.append(c)
    return dict(tasks=tasks, attempts=attempts, events=events)


def load_archive(archive_dir: str, cache_path: str | None, since_ts: float) -> dict:
    """解析 archive-*.jsonl 与 events-*.jsonl；按 (size, mtime) 缓存紧凑结果，只重读变过的文件。"""
    cache = {}
    if cache_path and os.path.isfile(cache_path):
        try:
            with open(cache_path, encoding="utf-8") as fh:
                c = json.load(fh)
            if c.get("version") == CACHE_VERSION:
                cache = c.get("files", {})
        except (OSError, ValueError):
            cache = {}
    since_day = time.strftime("%Y-%m-%d", time.gmtime(since_ts - 86400))
    out = dict(tasks={}, attempts=[], events=[], files=0, reparsed=0)
    new_cache = {}
    for path in sorted(glob.glob(os.path.join(archive_dir, "archive-*.jsonl")) + glob.glob(os.path.join(archive_dir, "events-*.jsonl"))):
        name = os.path.basename(path)
        day = name.split("-", 1)[1][:10]
        if day < since_day:
            continue
        stt = os.stat(path)
        sig = [stt.st_size, int(stt.st_mtime)]
        ent = cache.get(name)
        if not ent or ent.get("sig") != sig:
            ent = dict(sig=sig, **parse_archive_file(path))
            out["reparsed"] += 1
        new_cache[name] = ent
        out["files"] += 1
        out["tasks"].update(ent["tasks"])
        out["attempts"].extend(ent["attempts"])
        out["events"].extend(ent["events"])
    if cache_path:
        tmp = cache_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(dict(version=CACHE_VERSION, files=new_cache), fh, ensure_ascii=False)
        os.replace(tmp, cache_path)
    return out


def load_hot_db(db_path: str) -> dict:
    out = dict(tasks={}, attempts=[], tiers={})
    if not os.path.isfile(db_path):
        return out
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10)
    try:
        for (doc,) in con.execute("SELECT doc FROM tasks"):
            t = json.loads(doc)
            out["tasks"][t.get("id")] = compact_task(t)
        for (doc,) in con.execute("SELECT doc FROM attempts"):
            out["attempts"].append(compact_attempt(json.loads(doc)))
        for sid, doc in con.execute("SELECT id, doc FROM slots"):
            try:
                out["tiers"][sid] = json.loads(doc).get("tier") or ""
            except ValueError:
                pass
    finally:
        con.close()
    return out


def read_jsonl(path: str, since_ts: float = 0.0) -> list[dict]:
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            try:
                r = json.loads(raw)
            except ValueError:
                continue
            if float(r.get("ts") or 0) >= since_ts:
                rows.append(r)
    return rows


# ---------------------------------------------------------------- 汇总
def attempt_counts_for_duration(a: dict) -> bool:
    """该尝试能否进时长统计：state==done、rc 为 0（或缺失）、started/finished 齐全且 dur ≥ MIN_DUR_S。"""
    if a.get("state") != "done" or a.get("rc") not in (0, None):
        return False
    return bool(a.get("started") and a.get("finished")) and (a.get("dur") or 0) >= MIN_DUR_S


def _family_stats(rows, tiers, windows):

    # SF-20261203-0703-b476 / SF-20261203-1835-a7e7：时长统计只认成功完成（rc==0，缺 rc 的旧归档按 done 算）的尝试，
    # 取该次尝试自己的 started->finished；rc=-1（掉线/卡死，如 195 分钟挂死后 13–22 分钟重试成功）和其他失败不进 P50/P90。
    done = [a for a, _ in rows if attempt_counts_for_duration(a)]
    outcome = collections.Counter(a["state"] for a, _ in rows)
    vr = [a["vram"] for a, _ in rows if isinstance(a.get("vram"), (int, float)) and a["vram"] > 0.1]
    busy = [a["busy"] for a, _ in rows if isinstance(a.get("busy"), (int, float))]
    by_tier = collections.defaultdict(list)
    for a in done:
        by_tier[tiers.get(a["slot"], "") or a["slot"].split("/")[0]].append(a)
    vram_p95 = pctl(vr, 0.95)
    dur_p50, dur_p90 = pctl([a["dur"] for a in done], 0.5), pctl([a["dur"] for a in done], 0.9)
    startup = [a["gpu_startup_s"] for a in done if isinstance(a.get("gpu_startup_s"), (int, float))]
    zero_tail = [a["gpu_zero_tail_s"] for a in done if isinstance(a.get("gpu_zero_tail_s"), (int, float))]
    recent = sorted(done, key=lambda a: -(a.get("finished") or 0))[:3]
    ended = sum(outcome[s] for s in ("done", "failed", "lost", "preempted"))
    cpus = [a["cpu"] for a, _ in rows if isinstance(a.get("cpu"), (int, float)) and a["cpu"] > 0]
    n_avgs = [float(a["n_avg"]) for a in done if isinstance(a.get("n_avg"), (int, float)) and a["n_avg"] >= 1.0]
    return dict(
        lines=sorted({t["line"] for _, t in rows if t.get("line")}),
        families=sorted({t["family"] for _, t in rows})[:8],
        n=len(rows), n_done=len(done), outcome=dict(outcome),
        fail_rate=_r((outcome["failed"] + outcome["lost"]) / ended, 3) if ended else None,
        dur_s=dict(p50=_r(dur_p50, 0), p90=_r(dur_p90, 0), max=_r(max([a["dur"] for a in done], default=None), 0)),
        vram_gib=dict(p50=_r(pctl(vr, 0.5)), p95=_r(vram_p95), max=_r(max(vr, default=None)), n=len(vr)),
        gpu_busy=dict(p50=_r(pctl(busy, 0.5), 3), p25=_r(pctl(busy, 0.25), 3), n=len(busy)),
        coloc_n_avg=dict(p50=_r(pctl(n_avgs, 0.5), 2), p90=_r(pctl(n_avgs, 0.9), 2), n=len(n_avgs)),
        gpu_startup_s=dict(p90=_r(pctl(startup, 0.9), 0), n=len(startup)),
        gpu_zero_tail_s=dict(p50=_r(pctl(zero_tail, 0.5), 0), n=len(zero_tail)),
        cpu_avg_p50=_r(pctl(cpus, 0.5)),
        cpu_avg_p95=_r(pctl(cpus, 0.95)),
        cpu_n=len(cpus),
        ram_gib_p95=_r(pctl([a["ram"] for a, _ in rows if isinstance(a.get("ram"), (int, float))], 0.95)),
        by_tier={k: dict(n=len(v), dur_p50=_r(pctl([a["dur"] for a in v], 0.5), 0),
                         vram_p95=_r(pctl([a["vram"] for a in v if isinstance(a.get("vram"), (int, float))], 0.95)))
                 for k, v in sorted(by_tier.items())},
        hosts=dict(collections.Counter(a["host"] for a, _ in rows).most_common(6)),
        last_ts=_r(max((a.get("finished") or a.get("started") or 0) for a, _ in rows), 0),
        examples=[dict(task=a["task"], host=a["host"], dur_h=_r(a["dur"] / 3600, 2), vram=_r(a.get("vram"))) for a in recent],
        recommend=dict(
            run_h_p50=_r(dur_p50 / 3600, 2) if dur_p50 else None,
            run_h_p90=_r(dur_p90 / 3600, 2) if dur_p90 else None,
            gpu_gib=_r(vram_p95 * 1.2, 1) if vram_p95 else None,       # AGENTS.md：显存按实测峰值×1.2 申请
            basis=f"实测 done {len(done)} 次、显存样本 {len(vr)} 个（近 {windows['family_days']:g} 天）",
        ),
    )


def _paired_slowdowns(attempts, tasks, tiers, cutoff, *, include_fallback: bool = False):
    """Compare solo and overlapping runs of the same family on the same card.
    Returns exact pairs `result[tier][family][peer]`; when `include_fallback=True`,
    returns `(exact, fallback)` where `fallback[tier]` holds `_coarse` (calib_key) and `_kind` tables."""
    cards = collections.defaultdict(list)
    for a in attempts:
        if a.get('slot') in tiers and a.get('started') and (a.get('finished') or 0) >= cutoff:
            cards[a['slot']].append(a)
    samples = collections.defaultdict(list)
    coarse_samples = collections.defaultdict(list)
    kind_samples = collections.defaultdict(list)
    for slot, rows in cards.items():
        active, overlaps = [], collections.defaultdict(list)
        for a in sorted(rows, key=lambda r: r['started']):
            active = [b for b in active if b['finished'] > a['started']]
            for b in active:
                overlaps[a['id']].append(b)
                overlaps[b['id']].append(a)
            active.append(a)
        solo, paired = collections.defaultdict(list), collections.defaultdict(list)
        c_solo, c_paired = collections.defaultdict(list), collections.defaultdict(list)
        k_solo, k_paired = collections.defaultdict(list), collections.defaultdict(list)
        for a in rows:
            t = tasks.get(a['task']) or {}
            family = t.get('fkey') or t.get('family')
            if not family or not t.get('gpu_gib') or not attempt_counts_for_duration(a):
                continue
            cfam = t.get('fam') or calib_key(family)
            tkind = str(t.get('kind') or '').strip()
            peers = overlaps[a['id']]
            if not peers:
                solo[family].append(a['dur'])
                c_solo[cfam].append(a['dur'])
                if tkind:
                    k_solo[tkind].append(a['dur'])
            elif len(peers) == 1:
                b = peers[0]
                bt = tasks.get(b['task']) or {}
                peer = bt.get('fkey') or bt.get('family')
                cpeer = bt.get('fam') or (calib_key(peer) if peer else '')
                pkind = str(bt.get('kind') or '').strip()
                overlap = min(a['finished'], b['finished']) - max(a['started'], b['started'])
                if peer and bt.get('gpu_gib') and overlap >= 0.8 * a['dur']:
                    paired[family, peer].append(a['dur'])
                    if cfam and cpeer:
                        c_paired[cfam, cpeer].append(a['dur'])
                    if tkind and pkind:
                        k_paired[tkind, pkind].append(a['dur'])
        for (family, peer), durations in paired.items():
            if len(solo[family]) >= 2:
                baseline = pctl(solo[family], 0.5)
                if baseline and baseline > 0:
                    samples[tiers[slot], family, peer].extend(d / baseline for d in durations)
        for (cfam, cpeer), durations in c_paired.items():
            if len(c_solo[cfam]) >= 2:
                baseline = pctl(c_solo[cfam], 0.5)
                if baseline and baseline > 0:
                    coarse_samples[tiers[slot], cfam, cpeer].extend(d / baseline for d in durations)
        for (tkind, pkind), durations in k_paired.items():
            if len(k_solo[tkind]) >= 2:
                baseline = pctl(k_solo[tkind], 0.5)
                if baseline and baseline > 0:
                    kind_samples[tiers[slot], tkind, pkind].extend(d / baseline for d in durations)
    result = {}
    fallback = {}
    for (tier, family, peer), ratios in sorted(samples.items()):
        if len(ratios) >= 2:
            result.setdefault(tier, {}).setdefault(family, {})[peer] = max(1.0, _r(pctl(ratios, 0.5), 3))
    for (tier, cfam, cpeer), ratios in sorted(coarse_samples.items()):
        if len(ratios) >= 2:
            fallback.setdefault(tier, {}).setdefault('_coarse', {}).setdefault(cfam, {})[cpeer] = max(1.0, _r(pctl(ratios, 0.5), 3))
    for (tier, tkind, pkind), ratios in sorted(kind_samples.items()):
        if len(ratios) >= 2:
            fallback.setdefault(tier, {}).setdefault('_kind', {}).setdefault(tkind, {})[pkind] = max(1.0, _r(pctl(ratios, 0.5), 3))
    return (result, fallback) if include_fallback else result


def build_stats(tasks: dict, attempts: list, events: list, tiers: dict, relay_bw: dict, transfers: list,
                node_samples: list, now: float, windows: dict = WINDOWS) -> dict:
    fam_cut = now - windows["family_days"] * 86400
    link_cut = now - windows["link_days"] * 86400
    node_cut = now - windows["node_days"] * 86400

    # 去重：同一尝试可能既在热库又在归档（归档前后），以结束时间较新的为准
    by_id = {}
    for a in attempts:
        if a.get("id") and (a["id"] not in by_id or (a.get("finished") or 0) >= (by_id[a["id"]].get("finished") or 0)):
            by_id[a["id"]] = a
    atts = list(by_id.values())

    exact, coarse = collections.defaultdict(list), collections.defaultdict(list)
    for a in atts:
        t = tasks.get(a.get("task"))
        if not t or (a.get("finished") or a.get("started") or 0) < fam_cut:
            continue
        exact[t.get("fkey") or t["family"]].append((a, t))     # 精确族（保留模型规模等数字），时长/显存首选
        coarse[t["fam"]].append((a, t))                        # 粗族（数字换 #，与 hub 校准口径一致），精确族样本不足时兜底
    families = {f: _family_stats(rows, tiers, windows) for f, rows in exact.items()}
    coarse_out = {f: _family_stats(rows, tiers, windows) for f, rows in coarse.items()}

    # 链路
    links = collections.defaultdict(lambda: dict(n_done=0, n_failed=0, secs=[], routes=collections.Counter(),
                                                 last_err="", last_fail_ts=None, last_ok_ts=None, tools=collections.Counter(),
                                                 mb_per_s=[], timeout_bw=[], fail_arts=collections.Counter(), err_kinds=collections.Counter()))
    for e in events:
        if e.get("ev") not in ("relay_done", "relay_failed") or float(e.get("ts") or 0) < link_cut:
            continue
        L = links[f"{e.get('src')}->{e.get('dst')}"]
        L["tools"]["relay"] += 1
        if e["ev"] == "relay_done":
            L["n_done"] += 1
            L["routes"][e.get("route") or "direct"] += 1
            if isinstance(e.get("secs"), (int, float)):
                L["secs"].append(e["secs"])
            if isinstance(e.get("bytes"), (int, float)) and e["bytes"] >= TIMEOUT_BW_MIN_BYTES and e.get("secs"):
                L["mb_per_s"].append(e["bytes"] / e["secs"] / 1e6)
            L["last_ok_ts"] = max(L["last_ok_ts"] or 0, float(e["ts"]))
        else:
            L["n_failed"] += 1
            L["fail_arts"][e.get("artifact") or "?"] += 1
            L["err_kinds"][err_kind(e.get("err") or "")] += 1
            if float(e["ts"]) >= (L["last_fail_ts"] or 0):
                L["last_fail_ts"], L["last_err"] = float(e["ts"]), e.get("err") or ""
    for r in transfers:
        if float(r.get("ts") or 0) < link_cut:
            continue
        L = links[f"{r.get('src')}->{r.get('dst')}"]
        L["tools"][r.get("tool") or "tool"] += 1
        if r.get("ok"):
            L["n_done"] += 1
            if isinstance(r.get("secs"), (int, float)):
                L["secs"].append(r["secs"])
            if float(r.get("bytes") or 0) >= TIMEOUT_BW_MIN_BYTES and r.get("secs"):    # 小包耗时是连接延迟，不是带宽
                L["mb_per_s"].append(r["bytes"] / r["secs"] / 1e6)
            L["last_ok_ts"] = max(L["last_ok_ts"] or 0, float(r["ts"]))
        else:
            L["n_failed"] += 1
            ek = err_kind(r.get("err") or "")
            L["err_kinds"][ek] += 1
            # 12-02：≥1 MiB 的包超时 = 带宽上界（字节/耗时）；只算成功样本会把“106 MiB 传 40 分钟超时”的链路当成没数据
            if ek == "network" and float(r.get("bytes") or 0) >= TIMEOUT_BW_MIN_BYTES and float(r.get("secs") or 0) > 0:
                L["timeout_bw"].append(float(r["bytes"]) / float(r["secs"]) / 1e6)
            if float(r["ts"]) >= (L["last_fail_ts"] or 0):
                L["last_fail_ts"], L["last_err"] = float(r["ts"]), (r.get("err") or "")[:160]
    link_out = {}
    for k, L in links.items():
        tot = L["n_done"] + L["n_failed"]
        ewma = relay_bw.get(k)
        link_out[k] = dict(n_done=L["n_done"], n_failed=L["n_failed"], fail_rate=_r(L["n_failed"] / tot, 3) if tot else None,
                           secs_p50=_r(pctl(L["secs"], 0.5), 1), secs_p90=_r(pctl(L["secs"], 0.9), 1),
                           mb_per_s_p50=_r(pctl(L["mb_per_s"], 0.5), 3),
                           timeout_mb_per_s_max=_r(max(L["timeout_bw"]), 3) if L["timeout_bw"] else None,
                           relay_ewma_mb_per_s=_r(ewma / 1e6, 3) if isinstance(ewma, (int, float)) else None,
                           routes=dict(L["routes"]), tools=dict(L["tools"]),
                           fail_artifacts=len(L["fail_arts"]),
                           max_retries_one_artifact=max(L["fail_arts"].values(), default=0),
                           err_kinds=dict(L["err_kinds"]),
                           deterministic_fails=sum(v for k, v in L["err_kinds"].items() if k in DETERMINISTIC_ERRS),
                           last_ok_ts=_r(L["last_ok_ts"], 0), last_fail_ts=_r(L["last_fail_ts"], 0), last_err=L["last_err"])
    for k, v in relay_bw.items():          # 只有带宽估计、窗口内没有事件的链路也列出来
        if k not in link_out and isinstance(v, (int, float)):
            link_out[k] = dict(n_done=0, n_failed=0, fail_rate=None, relay_ewma_mb_per_s=_r(v / 1e6, 3))

    # 节点
    nodes = collections.defaultdict(lambda: dict(attempts=0, done=0, failed=0, lost=0, preempted=0,
                                                 lost_by=collections.Counter()))
    for a in atts:
        if (a.get("finished") or a.get("started") or 0) < node_cut or not a.get("host"):
            continue
        N = nodes[a["host"]]
        N["attempts"] += 1
        if a["state"] in ("done", "failed", "lost", "preempted"):
            N[a["state"]] += 1
        if a["state"] == "lost":
            N["lost_by"][lost_category(a.get("reason") or "")] += 1
    up = collections.defaultdict(lambda: [0, 0])
    for s in node_samples:
        if float(s.get("ts") or 0) < node_cut:
            continue
        for h, hv in (s.get("hosts") or {}).items():
            up[h][1] += 1
            if not hv.get("stale"):
                up[h][0] += 1
    node_out = {}
    for h in sorted(set(nodes) | set(up)):
        N = nodes.get(h) or dict(attempts=0, done=0, failed=0, lost=0, preempted=0, lost_by=collections.Counter())
        ended = N["done"] + N["failed"] + N["lost"] + N["preempted"]
        ok, tot = up.get(h, [0, 0])
        lb = dict(N["lost_by"])
        not_ready_n = lb.get("needs_files", 0) + lb.get("code_snapshot", 0) + lb.get("env_missing", 0)
        node_out[h] = dict({k: v for k, v in N.items() if k != "lost_by"}, lost_by=lb,
                           # 掉线率只算真正失联（agent 失去联系）；“数据未就绪/代码快照失败/环境缺失”是放置问题，单列
                           disconnect_rate=_r(lb.get("disconnect", 0) / ended, 3) if ended else None,
                           not_ready_rate=_r(not_ready_n / ended, 3) if ended else None,
                           online_ratio=_r(ok / tot, 3) if tot else None, online_samples=tot)

    paired_exact, paired_fb = _paired_slowdowns(atts, tasks, tiers, fam_cut, include_fallback=True)
    return dict(
        version=1, ts=round(now), generated_at=time.strftime("%Y-%m-%d %H:%M", time.localtime(now)),
        windows=windows, families=families, coarse=coarse_out, links=link_out, nodes=node_out,
        paired_slowdown=paired_exact,
        paired_slowdown_fallback=paired_fb,
        counts=dict(tasks=len(tasks), attempts=len(atts), families=len(families), coarse=len(coarse_out), links=len(link_out), nodes=len(node_out)),
    )


# ---------------------------------------------------------------- 节点在线采样
def sample_nodes(xctl_path: str, ledger: str, now: float) -> bool:
    try:
        r = subprocess.run([sys.executable, xctl_path, "status", "--json"], capture_output=True, text=True, timeout=60)
        snap = json.loads(r.stdout)
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return False
    hosts = {h: dict(stale=bool(v.get("stale")), paused=bool(v.get("paused"))) for h, v in (snap.get("hosts") or {}).items()}
    with open(ledger, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(ts=round(now), hosts=hosts)) + "\n")
    return True


def record_transfer(src: str, dst: str, ok: bool, nbytes: float = 0, secs: float = 0, err: str = "", tool: str = "tool",
                    ledger: str = TRANSFERS_LEDGER, now: float | None = None) -> dict:
    """供 git_sync_nodes 等工具自报一次跨机传输（成功或失败）；不在编排机时由调用方另行转发。"""
    rec = dict(ts=round(time.time() if now is None else now, 2), tool=tool, src=src, dst=dst, ok=bool(ok),
               bytes=int(nbytes or 0), secs=round(float(secs or 0), 2), err=(err or "")[:200])
    os.makedirs(os.path.dirname(os.path.abspath(ledger)), exist_ok=True)
    with open(ledger, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


# ---------------------------------------------------------------- 查询
def load_stats(path: str = OUT_DEFAULT, remote: str | None = None) -> dict:
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    if remote is None:
        remote = _default_stats_remote()
    if remote in ("", "local", "none"):
        raise FileNotFoundError(path)
    from remote_exec import ssh_argv
    r = subprocess.run(ssh_argv(remote, "cat ~/.xkernel/runstats.json", 80,
                                options=("-o", "ControlPath=none")),
                       capture_output=True, text=True, timeout=90)
    if r.returncode != 0 or not r.stdout.strip():
        raise FileNotFoundError(f"{remote}:~/.xkernel/runstats.json ({r.stderr.strip()[-120:]})")
    return json.loads(r.stdout)


def match_family(stats: dict, query: str) -> list[tuple[str, str]]:
    """按作业名或族名找族，返回 [(层级, 族键)]，层级 exact=精确族（保留模型规模等数字）、coarse=粗族（数字换 #）。
    精确族有 >=2 次 done 时优先；否则用样本更多的粗族兜底；再不行按前缀找。最多 8 个候选。"""
    ex, co = stats.get("families") or {}, stats.get("coarse") or {}
    q = (query or "").strip()
    if not q:
        return []
    tf = task_family(q)
    out = []
    for k in (q, tf):
        if k in ex and ("exact", k) not in out:
            out.append(("exact", k))
    ck = calib_key(tf)
    for k in (calib_key(q), ck):
        if k in co and ("coarse", k) not in out:
            out.append(("coarse", k))
    if out:
        best_exact = next((k for lv, k in out if lv == "exact" and (ex[k].get("n_done") or 0) >= 2), None)
        if best_exact:
            return [("exact", best_exact)] + [x for x in out if x != ("exact", best_exact)]
        return sorted(out, key=lambda x: -((ex if x[0] == "exact" else co)[x[1]].get("n_done") or 0))
    cands = [("exact", k) for k in ex if k.startswith(tf)] or [("coarse", k) for k in co if k.startswith(ck)]
    if not cands:
        cands = [("exact", k) for k in ex if q.lower() in k.lower()]
    return sorted(cands, key=lambda x: -((ex if x[0] == "exact" else co)[x[1]].get("n_done") or 0))[:8]


def family_entry(stats: dict, level: str, key: str) -> dict:
    return (stats.get("families") if level == "exact" else stats.get("coarse") or {})[key]


def fmt_family(name: str, d: dict, level: str = "exact") -> str:
    rec = d.get("recommend") or {}
    ex = "；".join(f"{e['task']}@{e['host']} {e['dur_h']} h" for e in d.get("examples") or [])
    tiers = "，".join(f"{k}:{v['n']}次/{(v['dur_p50'] or 0) / 3600:.2f}h" for k, v in (d.get("by_tier") or {}).items())
    lv = "精确族" if level == "exact" else "粗族（数字合并，含不同规模）"
    return (f"{name}  [{lv}]（线 {','.join(d.get('lines') or []) or '?'}）\n"
            f"  done {d['n_done']}/{d['n']}，失败+掉线率 {d.get('fail_rate')}；时长 P50 {rec.get('run_h_p50')} h、P90 {rec.get('run_h_p90')} h；"
            f"显存 P95 {d['vram_gib'].get('p95')} GiB → 建议申请 {rec.get('gpu_gib')} GiB；GPU 忙比 P50 {d['gpu_busy'].get('p50')}\n"
            f"  按卡型：{tiers or '—'}\n  最近实测：{ex or '—'}\n  依据：{rec.get('basis')}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="运行统计库：作业族/链路/节点实测统计")
    sp = ap.add_subparsers(dest="op", required=True)
    b = sp.add_parser("build", help="在编排机上重建 runstats.json")
    b.add_argument("--db", default=os.path.join(XK, "hub.db"))
    b.add_argument("--archive", default=os.path.join(XK, "archive"))
    b.add_argument("--relay-bw", default=os.path.join(XK, "relay_bw.json"))
    b.add_argument("--out", default=OUT_DEFAULT)
    b.add_argument("--cache", default=CACHE_DEFAULT)
    b.add_argument("--no-sample", action="store_true", help="不做本轮节点在线采样")
    for name in ("family", "link", "node"):
        q = sp.add_parser(name)
        q.add_argument("args", nargs="*")
        q.add_argument("--stats", default=OUT_DEFAULT)
        q.add_argument("--remote", default=None)
        q.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    if a.op == "build":
        now = time.time()
        if not a.no_sample:
            sample_nodes(os.path.join(HERE, "xctl.py"), NODES_LEDGER, now)
        since = now - max(WINDOWS.values()) * 86400
        arc = load_archive(a.archive, a.cache, since)
        hot = load_hot_db(a.db)
        tasks = dict(arc["tasks"])
        tasks.update(hot["tasks"])
        relay_bw = {}
        if os.path.isfile(a.relay_bw):
            try:
                relay_bw = json.load(open(a.relay_bw))
            except ValueError:
                relay_bw = {}
        st = build_stats(tasks, arc["attempts"] + hot["attempts"], arc["events"], hot["tiers"], relay_bw,
                         read_jsonl(TRANSFERS_LEDGER, now - WINDOWS["link_days"] * 86400),
                         read_jsonl(NODES_LEDGER, now - WINDOWS["node_days"] * 86400), now)
        st["sources"] = dict(archive_files=arc["files"], reparsed=arc["reparsed"], build_s=round(time.time() - now, 1))
        tmp = a.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(st, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, a.out)
        print(json.dumps(dict(counts=st["counts"], sources=st["sources"]), ensure_ascii=False))
        return 0

    st = load_stats(a.stats, a.remote)
    if a.op == "family":
        names = match_family(st, " ".join(a.args))
        if a.json:
            print(json.dumps({f"{lv}:{n}": family_entry(st, lv, n) for lv, n in names}, ensure_ascii=False, indent=1))
        elif not names:
            print("没有匹配的作业族（统计窗口内没有实测）；按申报值估计并写明“未实测”。")
            return 1
        else:
            for lv, n in names[:3]:
                print(fmt_family(n, family_entry(st, lv, n), lv))
            if len(names) > 3:
                print(f"（另有 {len(names) - 3} 个候选：{', '.join(n for _, n in names[3:])}）")
        return 0
    if a.op == "link":
        src, dst = (a.args + ["", ""])[:2]
        rows = {k: v for k, v in st["links"].items() if (not src or src in k.split("->")[0]) and (not dst or dst in k.split("->")[-1])}
        if a.json:
            print(json.dumps(rows, ensure_ascii=False, indent=1))
            return 0
        for k, v in sorted(rows.items(), key=lambda kv: -((kv[1].get("n_done") or 0) + (kv[1].get("n_failed") or 0))):
            ek = ",".join(f"{k2}:{n}" for k2, n in sorted((v.get("err_kinds") or {}).items(), key=lambda x: -x[1])[:3])
            print(f"{k:34s} 成功 {v.get('n_done', 0):4d} 失败 {v.get('n_failed', 0):4d}（{v.get('fail_artifacts', 0)} 个产物，单个最多重试 {v.get('max_retries_one_artifact', 0)} 次）"
                  f" 失败率 {v.get('fail_rate')}  耗时P50 {v.get('secs_p50')} s  带宽 {v.get('mb_per_s_p50') or v.get('relay_ewma_mb_per_s')} MB/s"
                  + (f"  错误类型 {ek}" if ek else "") + (f"（确定性 {v.get('deterministic_fails')} 次，重试无用）" if v.get("deterministic_fails") else ""))
        return 0
    if a.op == "node":
        rows = {k: v for k, v in st["nodes"].items() if not a.args or a.args[0] in k}
        if a.json:
            print(json.dumps(rows, ensure_ascii=False, indent=1))
            return 0
        for h, v in sorted(rows.items()):
            lb = v.get("lost_by") or {}
            nr = lb.get("needs_files", 0) + lb.get("code_snapshot", 0) + lb.get("env_missing", 0)
            print(f"{h:14s} 尝试 {v['attempts']:5d} 完成 {v['done']:5d} 失败 {v['failed']:5d}  失联 {lb.get('disconnect', 0):4d}（失联率 {v.get('disconnect_rate')}）"
                  f"  数据/代码未就绪 {nr:5d}（{v.get('not_ready_rate')}）"
                  f"  在线率 {v.get('online_ratio')}（{v.get('online_samples')} 次采样）")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
