"""Methods compared in the paper. Each is ``Method(procedure, **options)`` with
``materialize(task)``, see :mod:`recpo.interface`.
"""
from __future__ import annotations

import importlib

_REGISTRY = {
    "SR": ("recpo.methods.baselines.sr", "SR"),
    "SSR": ("recpo.methods.baselines.ssr", "SSR"),
    "SC": ("recpo.methods.baselines.sc", "SC"),
    "RecPo": ("recpo.methods.recpo", "RecPo"),
}


def method_class(name: str):
    """A registered method, or ``"module:Class"`` imported on use."""
    if name in _REGISTRY:
        module, attr = _REGISTRY[name]
    else:
        module, sep, attr = name.partition(":")
        if not sep or not module or not attr:
            raise KeyError(f"unknown method {name!r}; expected one of {sorted(_REGISTRY)} or 'module:Class'")
    return getattr(importlib.import_module(module), attr)
