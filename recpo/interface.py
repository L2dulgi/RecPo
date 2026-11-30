"""The contract between the evaluation shell and every method.

A method is built once from a procedure spec and then materializes each task spec
(:mod:`recpo.specs`). Both specs are method-agnostic. Protocol variables such as the
waypoint gap H, ground-truth boundaries, or task names stay on the environment side.
Methods differ only inside their implementations, selected by their options.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from .specs import ProcedureSpec, TaskSpec


class Plan(Protocol):
    """One episode's executor. A fresh plan is drawn for every episode."""

    def predict(self, observation: np.ndarray) -> str:
        """The next skill label, or ``"noop"``."""

    def observe(self, observation: np.ndarray) -> None:
        """The observation after executing the predicted skill."""

    def info(self) -> dict:
        """Optional diagnostics: ``n_replans``, ``replan_total_ms``, ``replan_mean_ms``."""


class Materialized(Protocol):
    chain_len: int  # 0 for methods without an offline chain
    build_ms: float  # materialization time; RecPo and SC include task-query abstraction
    # Methods that time abstraction separately can report that interval in abstraction_ms.

    def new_plan(self) -> Plan: ...


class Method(Protocol):
    def __init__(self, procedure: ProcedureSpec, **options) -> None: ...

    def materialize(self, task: TaskSpec) -> Materialized: ...
