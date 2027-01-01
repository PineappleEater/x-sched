"""Auto-registering project line registry with a 64-color FIFO palette.

Any submitted job carrying a non-empty `--line <name>` is normalized to a CSS-safe
slug, automatically registered, and assigned one of 64 perceptually distinct
light/dark color pairs. When all 64 slots are occupied, the oldest entry is
recycled in strict FIFO order so new projects never fall into "Unassigned" (`other`).
"""
from __future__ import annotations

import colorsys
import json
import os
import re
import threading
import time
from pathlib import Path

CAPACITY = 64

SENTINELS = frozenset({
    "", "other", "unknown", "none", "null", "unassigned", "xkernel", "external", "foreign",
})

_EXTERNAL_SENTINELS = frozenset({"external", "foreign"})

_BASE_COLORS = (
    ("#2a78d6", "#3987e5"),
    ("#eb6834", "#d95926"),
    ("#1593ab", "#22a7c0"),
    ("#eda100", "#c98500"),
    ("#1baf7a", "#199e70"),
    ("#8b5cf6", "#a78bfa"),
)

_OTHER_ENTRY = {
    "id": "other",
    "name": "Unassigned",
    "light": "#e87ba4",
    "dark": "#d55181",
    "prefixes": [],
}

_SPLIT_RE = re.compile(r"[/\s·,\uff0c]")
_STRIP_XP_RE = re.compile(r"^(?:xp-)+")
_STRIP_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}-")
_SLUG_BAD_RE = re.compile(r"[^a-z0-9_-]+")


def _hls_hex(h_deg: float, l_val: float, s_val: float) -> str:
    r, g, b = colorsys.hls_to_rgb((h_deg % 360.0) / 360.0, l_val, s_val)
    return f"#{int(round(r * 255)):02x}{int(round(g * 255)):02x}{int(round(b * 255)):02x}"


def _build_palette_64() -> tuple[tuple[str, str], ...]:
    colors = list(_BASE_COLORS)
    golden = 137.50776405003785
    bands = (
        (0.42, 0.72, 0.62, 0.76),
        (0.36, 0.62, 0.56, 0.68),
        (0.48, 0.78, 0.68, 0.80),
    )
    for k in range(CAPACITY - len(colors)):
        hue = (195.0 + k * golden) % 360.0
        if hue >= 352.0 or hue <= 8.0:
            hue = (hue + 14.0) % 360.0
        ll, ls, dl, ds = bands[k % len(bands)]
        colors.append((_hls_hex(hue, ll, ls), _hls_hex(hue, dl, ds)))
    return tuple(colors)


PALETTE_64: tuple[tuple[str, str], ...] = _build_palette_64()


def sanitize_line_id(raw: str) -> str:
    s = _SLUG_BAD_RE.sub("-", str(raw or "").strip().lower()).strip("-_")[:32]
    if not s or s in SENTINELS:
        return "other"
    if s[0].isdigit():
        s = "l-" + s[:30]
    return s


def resolve_line(line=None, name="", prefixes=None) -> tuple[str, str]:
    """Resolve (canonical_line_id, display_name) without dropping named lines into 'other'."""
    raw_l = str(line or "").strip()
    base_raw = _SPLIT_RE.split(raw_l, 1)[0].strip() if raw_l else ""
    base = base_raw.lower()

    if base in _EXTERNAL_SENTINELS:
        return "other", "Unassigned"

    if base and base not in SENTINELS:
        cid = sanitize_line_id(base)
        if cid != "other":
            return cid, base_raw[:32]

    clean_name = _STRIP_DATE_RE.sub("", _STRIP_XP_RE.sub("", str(name or "").strip().lower()))
    if clean_name and prefixes:
        for pfx, target in prefixes:
            if pfx and clean_name.startswith(pfx) and target and target != "other":
                cid = sanitize_line_id(target)
                if cid != "other":
                    return cid, str(target).strip()[:32]

    return "other", "Unassigned"


class LinePaletteRegistry:
    """Thread-safe persistent 64-color FIFO registry for auto-discovered lines."""

    def __init__(self, path: str | os.PathLike | None = None, seeds=None, capacity: int = CAPACITY):
        self.path = Path(path) if path else None
        self.capacity = max(1, min(CAPACITY, int(capacity)))
        self._seeds = list(seeds or ())
        self._lock = threading.Lock()
        self._order: list[str] = []
        self._entries: dict[str, dict] = {}
        self._loaded_mtime: float = -1.0
        self._load_or_seed()

    def _seed_configured(self, now: float) -> None:
        used = {int(e["color_idx"]) for e in self._entries.values()}
        for item in self._seeds:
            if not isinstance(item, dict):
                continue
            lid = sanitize_line_id(item.get("id") or "")
            if lid == "other" or lid in self._entries:
                continue
            free = [i for i in range(self.capacity) if i not in used]
            if not free:
                break
            cidx = free[0]
            used.add(cidx)
            fl, fd = PALETTE_64[cidx]
            self._order.append(lid)
            self._entries[lid] = {
                "id": lid,
                "name": str(item.get("name") or lid)[:32],
                "color_idx": cidx,
                "light": str(item.get("light") or fl),
                "dark": str(item.get("dark") or fd),
                "prefixes": list(item.get("prefixes") or []),
                "first_seen": now,
                "last_seen": now,
            }

    def _load_or_seed(self) -> None:
        now = time.time()
        loaded = False
        if self.path and self.path.is_file():
            try:
                st = self.path.stat()
                data = json.loads(self.path.read_text(encoding="utf-8"))
                order = [str(x) for x in (data.get("order") or []) if isinstance(x, str) and x and x != "other"]
                entries = data.get("entries") or {}
                clean_order, clean_entries, used = [], {}, set()
                for lid in order:
                    ent = entries.get(lid)
                    if not isinstance(ent, dict) or lid in clean_entries:
                        continue
                    cidx = ent.get("color_idx")
                    if not isinstance(cidx, int) or not (0 <= cidx < self.capacity) or cidx in used:
                        continue
                    used.add(cidx)
                    fl, fd = PALETTE_64[cidx]
                    clean_order.append(lid)
                    clean_entries[lid] = {
                        "id": lid,
                        "name": str(ent.get("name") or lid)[:32],
                        "color_idx": cidx,
                        "light": str(ent.get("light") or fl),
                        "dark": str(ent.get("dark") or fd),
                        "prefixes": list(ent.get("prefixes") or []),
                        "first_seen": float(ent.get("first_seen") or now),
                        "last_seen": float(ent.get("last_seen") or now),
                    }
                    if len(clean_order) >= self.capacity:
                        break
                self._order = clean_order
                self._entries = clean_entries
                self._loaded_mtime = st.st_mtime
                loaded = True
            except (OSError, ValueError, TypeError):
                loaded = False
        if not loaded:
            self._order = []
            self._entries = {}
        self._seed_configured(now)
        if not loaded and self._order:
            self._save_locked()

    def _save_locked(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"version": 1, "capacity": self.capacity, "order": list(self._order), "entries": self._entries}
            tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
            self._loaded_mtime = self.path.stat().st_mtime
        except OSError:
            pass

    def register(self, line_id: str, display_name: str | None = None, now: float | None = None) -> dict | None:
        lid = sanitize_line_id(line_id)
        if lid == "other":
            return None
        ts = time.time() if now is None else float(now)
        name = str(display_name or lid).strip()[:32] or lid
        with self._lock:
            existing = self._entries.get(lid)
            if existing is not None:
                changed = False
                existing["last_seen"] = max(float(existing.get("last_seen") or 0.0), ts)
                if display_name and existing.get("name") == lid and name != lid:
                    existing["name"] = name
                    changed = True
                if changed:
                    self._save_locked()
                return dict(existing)

            used = {int(e["color_idx"]) for e in self._entries.values()}
            free = [i for i in range(self.capacity) if i not in used]
            if free:
                cidx = free[0]
            else:
                evicted_id = self._order.pop(0)
                evicted = self._entries.pop(evicted_id)
                cidx = int(evicted["color_idx"])
            light, dark = PALETTE_64[cidx]
            ent = {
                "id": lid,
                "name": name,
                "color_idx": cidx,
                "light": light,
                "dark": dark,
                "prefixes": [],
                "first_seen": ts,
                "last_seen": ts,
            }
            self._order.append(lid)
            self._entries[lid] = ent
            self._save_locked()
            return dict(ent)

    def _resolve(self, line, name) -> tuple[str, str]:
        with self._lock:
            pfx = [(str(p).lower(), lid) for lid in self._order for p in (self._entries.get(lid, {}).get("prefixes") or ())]
        return resolve_line(line, name=name, prefixes=pfx)

    def resolve(self, line=None, name="") -> str:
        """The id of a line that has a color; `other` for the rest."""
        lid = self._resolve(line, name)[0]
        return lid if lid in self._entries else "other"

    def resolve_and_register(self, line=None, name="", now=None) -> str:
        lid, dname = self._resolve(line, name)
        if lid != "other":
            self.register(lid, dname, now=now)
        return lid

    def export_lines(self) -> list[dict]:
        with self._lock:
            out = [
                {
                    "id": self._entries[lid]["id"],
                    "name": self._entries[lid]["name"],
                    "light": self._entries[lid]["light"],
                    "dark": self._entries[lid]["dark"],
                    "color_idx": self._entries[lid]["color_idx"],
                    "prefixes": list(self._entries[lid].get("prefixes") or []),
                }
                for lid in self._order
                if lid in self._entries
            ]
            out.append(dict(_OTHER_ENTRY))
            return out
