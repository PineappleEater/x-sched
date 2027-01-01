"""Receipts as perf_kit.train_runner signs them."""
import hashlib
from pathlib import Path

from x_sched.gates import probe_receipt_gate


def signed_receipt(script=None, **changes):
    """A receipt with nothing wrong, apart from these changes, for this script."""
    receipt = dict(schema=probe_receipt_gate.SCHEMA, script_sha256=hashlib.sha256(Path(script).read_bytes()).hexdigest() if script else 'a' * 64,
                   step_wall_ms=100.0, cuda_kernel_ms=82.0, cuda_over_wall=0.82, cpu_dispatch_gap=0.18, vram_peak_gib=64.0, slot_usable_gib=78.0, vram_frac=0.8205,
                   in_pack_dead_zone=False, h2d_pin_alloc_count=0, zero_sync_mode=2, probe_version=1, verdict='PASS')
    receipt.update(changes)
    receipt['receipt_sig'] = probe_receipt_gate.sign_receipt(receipt)
    return receipt
