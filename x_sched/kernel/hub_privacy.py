"""Which jobs and files have to stay where they are."""
from __future__ import annotations

DEFAULT_HARD_EXCLUDE = ()


class HubPrivacyMixin:
    def no_privacy_rules(self):
        """When True, disable general job/data privacy gates so datasets and jobs may run on any reachable machine,
        while still honoring immutable privacy_hard_exclude patterns and credential/SSH-key safety."""
        return bool(
            self.cfg.get('no_privacy_rules')
            or (self.policy or {}).get('no_privacy_rules')
            or (((self.policy or {}).get('colab') or {}).get('no_privacy_rules'))
        )

    def privacy_hard_exclude(self):
        pats = []
        for src in (
            DEFAULT_HARD_EXCLUDE,
            self.cfg.get('privacy_hard_exclude') or (),
            (self.policy or {}).get('privacy_hard_exclude') or (),
        ):
            for x in src:
                s = str(x or '').strip().lower()
                if s and s not in pats:
                    pats.append(s)
        return tuple(pats)

    def is_hard_excluded_text(self, text):
        tl = str(text or '').lower()
        return bool(tl) and any(pat in tl for pat in self.privacy_hard_exclude())

    def is_hard_excluded_artifact(self, aid, art=None, paths=()):
        if self.is_hard_excluded_text(aid):
            return True
        for p in (self.replicas.get(aid) or {}).values():
            if self.is_hard_excluded_text(p):
                return True
        for p in paths or ():
            if self.is_hard_excluded_text(p):
                return True
        if art is not None:
            for r in (art.rels or ()):
                if self.is_hard_excluded_text(r):
                    return True
        return False

    def is_hard_excluded_task(self, t):
        if self.is_hard_excluded_text(t.script):
            return True
        for x in (t.artifacts_in or ()):
            if self.is_hard_excluded_artifact(x, self.artifacts.get(x)):
                return True
        hdr = t.hdr or {}
        for k in ('code', 'needs_files', 'outputs'):
            for v in (hdr.get(k) or ()):
                if self.is_hard_excluded_text(v):
                    return True
        return False
