"""RecPo: build K_Ω once, materialize each task spec, execute the chain open-loop or gated."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from ...utils.clustering import ClusteringSpec
from ...specs import ProcedureSpec, TaskSpec
from .execution import GatedPlan, gate_points
from .materialization import BEAM_WIDTH, Components, Materialization, materialize_segments, rebind
from .procedure_kb import build_procedure_knowledge_base
from .specification import procedure_specification

COSINE_GATES = {"disabled": None, "threshold_0p00": 0.0, "threshold_0p10": 0.10}
EXECUTIONS = ("open_loop", "gated", "gated_all_views")


class ChainPlan:
    """One skill per environment step, then ``noop``."""

    def __init__(self, chain: Sequence[str]) -> None:
        self._chain = list(chain)
        self._cursor = 0

    def predict(self, observation: np.ndarray) -> str:
        if self._cursor >= len(self._chain):
            return "noop"
        skill = self._chain[self._cursor]
        self._cursor += 1
        return skill

    def observe(self, observation: np.ndarray) -> None:
        pass

    def info(self) -> dict:
        return {}


@dataclass(frozen=True)
class MaterializedChain:
    chain: tuple[str, ...]
    build_ms: float  # task-query abstraction and materialization
    gated: Callable[[], GatedPlan] | None = field(default=None, repr=False)  # plan factory when gated

    @property
    def chain_len(self) -> int:
        return len(self.chain)

    def new_plan(self) -> ChainPlan | GatedPlan:
        return ChainPlan(self.chain) if self.gated is None else self.gated()


class RecPo:
    """``materialize`` abstracts the task demonstration into its waypoints J̄ (decision
    points, then consolidation) and binds the segments between them.
    The options select ablated components (see ``Components``), the
    endpoint partition of the procedure substrate (see ``recpo.utils.clustering`` and
    ``vision_manifold`` in ``procedure_kb.substrate``), and its exact nearest-neighbor
    backend ``nn_backend`` (``"auto"``: ``"faiss"`` if installed, else ``"numpy"``).
    ``execution`` runs the chain ``"open_loop"``, or ``"gated"`` per segment with local
    rematerialization, checking the skill-bearing active views (``"gated_all_views"``:
    every active view; see ``execution``).
    """

    def __init__(
        self, procedure: ProcedureSpec, *, cosine_gate: str = "threshold_0p10",
        salience: str = "dominant", compatibility: str = "signature",
        path_search: str = "beam", covering_order: bool = True,
        graph_clustering: dict | str | None = None, beam_width: int = BEAM_WIDTH,
        nn_backend: str = "auto", execution: str = "open_loop",
    ) -> None:
        if cosine_gate not in COSINE_GATES:
            raise ValueError(f"undeclared cosine gate: {cosine_gate!r}")
        if execution not in EXECUTIONS:
            raise ValueError(f"execution must be one of {EXECUTIONS}; got {execution!r}")
        self.execution = execution
        self.components = Components(salience, compatibility, path_search,
                                     bool(covering_order), COSINE_GATES[cosine_gate])
        self.beam_width = int(beam_width)
        self.kb = build_procedure_knowledge_base(
            procedure_specification(procedure), ClusteringSpec.parse(graph_clustering), nn_backend)

    def materialize(self, task: TaskSpec) -> MaterializedChain:
        started = time.perf_counter()
        materialization = materialize_segments(self.kb, task.observations,
                                               beam_width=self.beam_width,
                                               components=self.components)
        build_ms = (time.perf_counter() - started) * 1000.0
        gated = None if self.execution == "open_loop" else self._gated(materialization)
        return MaterializedChain(materialization.chain, build_ms, gated)

    def _gated(self, materialization: Materialization) -> Callable[[], GatedPlan]:
        """A factory of fresh gated plans; gate points are execution, not build time."""
        views = None if self.execution == "gated_all_views" else self.kb.skill_bearing_views() or None
        gates = gate_points(materialization, views)

        def rebinding(current: np.ndarray, goal: np.ndarray) -> tuple[str, ...]:
            return rebind(self.kb, current, goal, beam_width=self.beam_width,
                          components=self.components)

        return lambda: GatedPlan(materialization.chain, gates, self.kb,
                                 materialization.observations, rebinding)
