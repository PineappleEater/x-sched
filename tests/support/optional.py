"""Packages that x-sched can use but does not need. Here they are None if this computer does not have them."""
import importlib


def _maybe(name):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


np, torch = _maybe("numpy"), _maybe("torch")
