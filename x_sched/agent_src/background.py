"""Work that can hang, such as reading from NFS while its server is gone."""
from __future__ import annotations

import threading


class MayHang:
    """Runs functions in a thread, one at a time, and waits only so long for each. While one hangs, no other is started."""

    def __init__(self):
        self.thread = None

    def run(self, work, timeout_s):
        """Whether `work` has been started and has come to its end in time."""
        if self.thread and self.thread.is_alive():
            return False
        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()
        self.thread.join(timeout_s)
        return not self.thread.is_alive()
