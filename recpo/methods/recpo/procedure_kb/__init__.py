"""Procedure Knowledge Base K_Ω built from the procedure-side specification.

Tree of what is stored and where it is consumed during task materialization::

    K_Ω
    ├── procedure substrate
    │   ├── graphs G_v, c_v ............ active views, decision points
    │   └── predictivity λ_ω(v) ........ decision points, candidate projection
    └── skill evidence
        ├── effects E(v, n, ω) ......... retrieved candidates
        ├── signatures Σ_ω ............. compatibility, consolidation
        ├── centroids μ^s_ω, μ^e_ω ..... support ρ, path cost
        ├── unidirectional views ....... compatible-candidate projection backoff
        └── adjacency →_Ω .............. unique covering order
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ....utils.clustering import ClusteringSpec
from ..specification import ProcedureSpecification
from .salience import skill_view_predictivity
from .skill_evidence import (
    empirical_effects,
    endpoint_centroids,
    skill_adjacency,
    unidirectional_views,
    view_change_signatures,
)
from .substrate import SkillTransitionGraph, build_skill_transition_graph


@dataclass(frozen=True)
class ProcedureKnowledgeBase:
    graphs: dict[str, SkillTransitionGraph]  # interface view order
    view_masks: dict[str, np.ndarray]  # (D,) bool projection indicator per view
    predictivity: dict[str, dict[str, float]]  # λ_ω(v)
    effects: dict[tuple[str, int], tuple[str, ...]]  # (v, n) → {ω : E(v, n, ω) = 1}
    signatures: dict[str, frozenset[str]]  # Σ_ω
    centroids: dict[str, tuple[np.ndarray, np.ndarray]]  # (μ^s_ω, μ^e_ω)
    unidirectional: frozenset[str]
    adjacency: frozenset[tuple[str, str]]  # →_Ω
    num_records: int

    def dominant_view(self, skill: str) -> tuple[str, float]:
        """(v*_ω, λ_ω(v*_ω)), the first maximizer in interface view order."""
        return max(self.predictivity[skill].items(), key=lambda item: float(item[1]))

    def skill_bearing_views(self) -> frozenset[str]:
        """Views that are v*_ω for at least one stored skill."""
        return frozenset(self.dominant_view(skill)[0] for skill in self.predictivity)

    def projection(self, views) -> np.ndarray:
        """f32 indicator of the union of the given views' projections."""
        mask = np.zeros_like(next(iter(self.view_masks.values())))
        for view in views:
            mask |= self.view_masks[view]
        return mask.astype(np.float32)


def build_procedure_knowledge_base(
    spec: ProcedureSpecification, clustering: ClusteringSpec = ClusteringSpec(),
    nn_backend: str = "auto",
) -> ProcedureKnowledgeBase:
    graphs = {
        view.key: build_skill_transition_graph(view.key, view.dims, spec.starts, spec.ends,
                                               clustering, skills=spec.skills,
                                               nn_backend=nn_backend)
        for view in spec.views
    }
    view_masks = {}
    for view in spec.views:
        mask = np.zeros(spec.observation_dim, dtype=bool)
        mask[view.dims] = True
        view_masks[view.key] = mask
    effects_by_view = {
        view.key: spec.ends[:, view.dims] - spec.starts[:, view.dims] for view in spec.views
    }
    return ProcedureKnowledgeBase(
        graphs=graphs,
        view_masks=view_masks,
        predictivity=skill_view_predictivity(effects_by_view, spec.skills),
        effects=empirical_effects(graphs, spec.skills),
        signatures=view_change_signatures(graphs, spec.skills),
        centroids=endpoint_centroids(spec.starts, spec.ends, spec.skills),
        unidirectional=unidirectional_views(graphs),
        adjacency=skill_adjacency(spec.sequences),
        num_records=len(spec.skills),
    )


__all__ = ["ProcedureKnowledgeBase", "build_procedure_knowledge_base"]
