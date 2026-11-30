"""Skill-level evidence derived from the procedure records and the graphs G_v.

* empirical effect E(v, n, ω): ω changes view v from node n
* view-change signature Σ_ω
* initiation / termination centroids μ^s_ω, μ^e_ω
* unidirectional views (one supported node relation without its reverse)
* empirical skill adjacency →_Ω
"""
from __future__ import annotations

from collections import Counter
from typing import Mapping

import numpy as np

from .substrate import SkillTransitionGraph

_EFFECT_RATIO = 0.5
_SUPPORT_COUNT = 2


def empirical_effects(
    graphs: Mapping[str, SkillTransitionGraph], skills: tuple[str, ...]
) -> dict[tuple[str, int], tuple[str, ...]]:
    """Skills with E(v, n, ω) = 1, for every view v and node n of G_v.

    E(v, n, ω) = 1 when at least half of the ω records starting at n change view v.
    When no ω record starts at n, the ω records of view v from any start node decide.
    """
    universe = sorted(set(skills))
    index = {skill: i for i, skill in enumerate(universe)}
    skill_of = np.fromiter((index[skill] for skill in skills), dtype=np.intp, count=len(skills))
    out: dict[tuple[str, int], tuple[str, ...]] = {}
    for view, graph in graphs.items():
        nodes, node_of = np.unique(graph.endpoint_nodes, return_inverse=True)
        node_of = node_of.reshape(-1)
        start_of = node_of[: len(skills)]
        changed = graph.start_nodes != graph.end_nodes
        effective = effect_matrix(start_of, skill_of, changed, len(nodes), len(universe))
        out.update(effect_entries(view, nodes, effective, universe))
    return out


def effect_matrix(start_of: np.ndarray, skill_of: np.ndarray, changed: np.ndarray,
                  num_nodes: int, num_skills: int) -> np.ndarray:
    """(nodes, skills) bool E: the changed fraction of the skill's records starting at the
    node (else of all its records) is at least one half. Ratios are float64 quotients of
    exact integer counts, as ``changed / total`` of Python ints."""
    cell = start_of * num_skills + skill_of
    size = num_nodes * num_skills
    at_node = np.bincount(cell, minlength=size).reshape(num_nodes, num_skills)
    changed_at_node = np.bincount(cell[changed], minlength=size).reshape(num_nodes, num_skills)
    in_view = np.bincount(skill_of, minlength=num_skills)
    changed_in_view = np.bincount(skill_of[changed], minlength=num_skills)
    with np.errstate(divide="ignore", invalid="ignore"):
        fallback = np.where(in_view > 0, changed_in_view / in_view, 0.0)
        ratio = np.where(at_node > 0, changed_at_node / at_node, fallback[None, :])
    return ratio >= _EFFECT_RATIO


def effect_entries(view: str, nodes: np.ndarray, effective: np.ndarray,
                   universe: list[str]) -> dict[tuple[str, int], tuple[str, ...]]:
    """``{(view, node): skills with E = 1, in universe order}`` in node order."""
    patterns, pattern_of = np.unique(effective, axis=0, return_inverse=True)
    names = [tuple(skill for skill, on in zip(universe, row) if on) for row in patterns.tolist()]
    return {(view, node): names[p]
            for node, p in zip(nodes.tolist(), pattern_of.reshape(-1).tolist())}


def view_change_signatures(
    graphs: Mapping[str, SkillTransitionGraph], skills: tuple[str, ...]
) -> dict[str, frozenset[str]]:
    """Σ_ω: views in which at least one ω record changes the canonical node."""
    signatures: dict[str, set[str]] = {}
    labels = np.asarray(skills)
    for view, graph in graphs.items():
        changed = graph.start_nodes != graph.end_nodes
        for skill in set(labels[changed].tolist()):
            signatures.setdefault(str(skill), set()).add(view)
    return {skill: frozenset(views) for skill, views in signatures.items()}


def endpoint_centroids(
    starts: np.ndarray, ends: np.ndarray, skills: tuple[str, ...]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """(μ^s_ω, μ^e_ω): mean initiation and termination observations of ω's records."""
    labels = np.asarray(skills)
    out = {}
    for skill in sorted(set(skills)):
        rows = np.flatnonzero(labels == skill)
        out[skill] = (
            starts[rows].mean(axis=0).astype(np.float32),
            ends[rows].mean(axis=0).astype(np.float32),
        )
    return out


def unidirectional_views(graphs: Mapping[str, SkillTransitionGraph]) -> frozenset[str]:
    """Views with exactly one supported node relation whose reverse is unsupported."""
    out = set()
    for view, graph in graphs.items():
        counts = Counter(
            (start, end)
            for start, end in zip(graph.start_nodes.tolist(), graph.end_nodes.tolist())
            if start != end
        )
        supported = {pair for pair, count in counts.items() if count >= _SUPPORT_COUNT}
        if sum((end, start) not in supported for start, end in supported) == 1:
            out.add(view)
    return frozenset(out)


def skill_adjacency(sequences: tuple[tuple[str, ...], ...]) -> frozenset[tuple[str, str]]:
    """→_Ω: ordered pairs of distinct skills executed back to back in a procedure."""
    return frozenset(
        (a, b) for sequence in sequences for a, b in zip(sequence, sequence[1:]) if a != b
    )
