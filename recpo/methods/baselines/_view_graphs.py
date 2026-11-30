"""Per-view skill-transition graphs and the skill evidence SC reads from them.

A procedure record is one maximal same-skill run of a demonstration: its first and last
observations and its skill. For every supplied view, in supplied order, the projected
record endpoints are partitioned (:func:`recpo.utils.clustering.partition`) into canonical
nodes. A task observation is canonicalized to the node of its nearest stored endpoint.

Skill evidence, all derived from records and graphs:

* effect E(v, n, ω) = 1 when at least half of ω's records starting at node n change
  view v (ω's records in v from any node decide when none start at n);
* predictivity λ_ω(v): skill-label purity of the 32 nearest view-local effects of each
  ω record, averaged over ω's records and max-normalized over views;
* centroids: mean initiation and termination observations of ω's records.

View keys are used only as mapping keys. Ties follow the supplied view order.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...utils.clustering import ClusteringSpec, partition
from ...specs import ProcedureSpec
from ...utils.nearest import nearest, resolve_backend, stable_self_knn
from ...utils.runs import run_endpoints, skill_runs

_EFFECT_RATIO = 0.5
_K_NEAREST = 32
_EPS = 1e-6


@dataclass(frozen=True)
class ViewGraph:
    dims: np.ndarray  # (d_v,) intp
    endpoints: np.ndarray  # (2N, d_v) f32: record starts, then record ends
    nodes: np.ndarray  # (2N,) int64 node of each endpoint
    nn_backend: str = "numpy"

    @property
    def start_nodes(self) -> np.ndarray:
        return self.nodes[: len(self.nodes) // 2]

    @property
    def end_nodes(self) -> np.ndarray:
        return self.nodes[len(self.nodes) // 2:]

    def canonicalize(self, observations: np.ndarray) -> np.ndarray:
        """Node of the nearest stored endpoint (lowest row on ties) for each row."""
        queries = np.asarray(observations, dtype=np.float32)[:, self.dims]
        return self.nodes[nearest(self.endpoints, queries, self.nn_backend)]


@dataclass(frozen=True)
class ViewGraphEvidence:
    graphs: dict[str, ViewGraph]  # supplied view order
    masks: dict[str, np.ndarray]  # (D,) bool projection indicator per view
    effects: dict[tuple[str, int], tuple[str, ...]]  # (v, n) -> sorted {ω : E(v, n, ω) = 1}
    predictivity: dict[str, dict[str, float]]  # λ_ω(v), views in supplied order
    centroids: dict[str, tuple[np.ndarray, np.ndarray]]  # ω -> (initiation, termination) f32
    signatures: dict[str, frozenset[str]]  # ω -> views where an ω record changes node

    def dominant_view(self, skill: str) -> tuple[str, float]:
        """The first maximizer of λ_ω(v) in supplied view order."""
        return max(self.predictivity[skill].items(), key=lambda item: float(item[1]))

    def skill_bearing_views(self) -> frozenset[str]:
        """Views that are the dominant view of at least one stored skill."""
        return frozenset(self.dominant_view(skill)[0] for skill in self.predictivity)

    def projection(self, views) -> np.ndarray:
        """f32 indicator of the union of the given views' projections."""
        mask = np.zeros_like(next(iter(self.masks.values())))
        for view in views:
            mask |= self.masks[view]
        return mask.astype(np.float32)


def procedure_records(procedure: ProcedureSpec) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """``(starts, ends, skills)`` of every maximal same-skill run, in procedure-spec order."""
    starts, ends, skills = [], [], []
    for demo in procedure.demonstrations:
        first, last = skill_runs(demo.skills)
        if first:
            run_starts, run_ends = run_endpoints(demo.observations, first, last)
            starts.append(run_starts)
            ends.append(run_ends)
            skills.extend(str(demo.skills[t]) for t in first)
    return (np.concatenate(starts).astype(np.float32), np.concatenate(ends).astype(np.float32),
            tuple(skills))


def build_view_graph_evidence(
    procedure: ProcedureSpec, clustering: ClusteringSpec = ClusteringSpec(), nn_backend: str = "auto"
) -> ViewGraphEvidence:
    """``nn_backend`` serves canonicalization and the clustering neighbor graph."""
    nn_backend = resolve_backend(nn_backend)
    starts, ends, skills = procedure_records(procedure)
    graphs: dict[str, ViewGraph] = {}
    masks: dict[str, np.ndarray] = {}
    for view in procedure.views:
        points = np.ascontiguousarray(
            np.concatenate([starts[:, view.dims], ends[:, view.dims]], axis=0), dtype=np.float32)
        labels = partition(points, clustering, point_skills=skills, nn_backend=nn_backend)
        graphs[view.key] = ViewGraph(view.dims, points, labels, nn_backend)
        mask = np.zeros(starts.shape[1], dtype=bool)
        mask[view.dims] = True
        masks[view.key] = mask
    effects_by_view = {v.key: ends[:, v.dims] - starts[:, v.dims] for v in procedure.views}
    return ViewGraphEvidence(
        graphs=graphs,
        masks=masks,
        effects=_empirical_effects(graphs, skills),
        predictivity=_predictivity(effects_by_view, skills),
        centroids=_centroids(starts, ends, skills),
        signatures=_signatures(graphs, skills),
    )


def _signatures(graphs: dict[str, ViewGraph], skills: tuple[str, ...]) -> dict[str, frozenset[str]]:
    """Views in which at least one record of the skill changes the canonical node."""
    labels = np.asarray(skills)
    out: dict[str, set[str]] = {}
    for key, graph in graphs.items():
        for skill in set(labels[graph.start_nodes != graph.end_nodes].tolist()):
            out.setdefault(str(skill), set()).add(key)
    return {skill: frozenset(views) for skill, views in out.items()}


def _empirical_effects(
    graphs: dict[str, ViewGraph], skills: tuple[str, ...]
) -> dict[tuple[str, int], tuple[str, ...]]:
    universe = sorted(set(skills))
    index = {skill: i for i, skill in enumerate(universe)}
    skill_of = np.fromiter((index[skill] for skill in skills), dtype=np.intp, count=len(skills))
    out: dict[tuple[str, int], tuple[str, ...]] = {}
    for key, graph in graphs.items():
        nodes, node_of = np.unique(graph.nodes, return_inverse=True)
        # Per (start node, skill) and per skill: records and records that change the node.
        cell = node_of.reshape(-1)[: len(skills)] * len(universe) + skill_of
        changed = graph.start_nodes != graph.end_nodes
        size = len(nodes) * len(universe)
        at_node = np.bincount(cell, minlength=size).reshape(len(nodes), len(universe))
        changed_at = np.bincount(cell[changed], minlength=size).reshape(at_node.shape)
        in_view = np.bincount(skill_of, minlength=len(universe))
        changed_in = np.bincount(skill_of[changed], minlength=len(universe))
        changed_n = np.where(at_node > 0, changed_at, changed_in[None, :])
        total = np.where(at_node > 0, at_node, in_view[None, :])
        with np.errstate(divide="ignore", invalid="ignore"):
            effective = (total > 0) & (changed_n / total >= _EFFECT_RATIO)  # float64 quotients
        patterns, pattern_of = np.unique(effective, axis=0, return_inverse=True)
        names = [tuple(s for s, on in zip(universe, row) if on) for row in patterns.tolist()]
        out.update({(key, node): names[p]
                    for node, p in zip(nodes.tolist(), pattern_of.reshape(-1).tolist())})
    return out


def _predictivity(
    effects_by_view: dict[str, np.ndarray], skills: tuple[str, ...]
) -> dict[str, dict[str, float]]:
    views = list(effects_by_view)
    labels = np.asarray(skills)
    n = len(labels)
    purity = np.zeros((n, len(views)), dtype=np.float32)
    own = np.arange(n, dtype=np.int64)[:, None]
    codes = np.unique(labels, return_inverse=True)[1].reshape(-1)  # label equality as ints
    for column, view in enumerate(views):
        neighbors = stable_self_knn(effects_by_view[view], _K_NEAREST)
        others = neighbors != own
        same = (codes[neighbors] == codes[:, None]) & others
        count = others.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(count > 0, same.sum(axis=1) / np.maximum(count, 1), 0.0)
        purity[:, column] = ratio.astype(np.float32, copy=False)
    out: dict[str, dict[str, float]] = {}
    for skill in sorted(set(skills)):
        mean = purity[np.flatnonzero(labels == skill)].mean(axis=0)
        average = {view: float(mean[c]) for c, view in enumerate(views)}
        peak = max(average.values())
        out[skill] = ({view: 0.0 for view in average} if peak <= _EPS
                      else {view: float(value / peak) for view, value in average.items()})
    return out


def _centroids(
    starts: np.ndarray, ends: np.ndarray, skills: tuple[str, ...]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    labels = np.asarray(skills)
    out = {}
    for skill in sorted(set(skills)):
        rows = np.flatnonzero(labels == skill)
        out[skill] = (starts[rows].mean(axis=0).astype(np.float32),
                      ends[rows].mean(axis=0).astype(np.float32))
    return out
