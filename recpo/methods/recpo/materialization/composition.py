"""Task-level composition of the segment bindings into one executable skill chain.

    earliest binding ...... every selected skill once, at its first segment occurrence
    covering order ........ reorder only when →_Ω admits exactly one path through all
"""
from __future__ import annotations

from typing import Iterable, Sequence


def earliest_bindings(bindings: Iterable[Sequence[str]]) -> list[str]:
    chain: list[str] = []
    for binding in bindings:
        for skill in binding:
            if skill not in chain:
                chain.append(skill)
    return chain


def unique_covering_order(
    chain: Sequence[str], adjacency: frozenset[tuple[str, str]]
) -> list[str]:
    """The only →_Ω path that visits every chained skill once, or the chain unchanged."""
    skills = frozenset(chain)
    if len(skills) <= 1:
        return list(chain)
    successors: dict[str, set[str]] = {}
    for a, b in adjacency:
        if a in skills and b in skills:
            successors.setdefault(a, set()).add(b)

    paths: list[tuple[str, ...]] = []

    def visit(node: str, visited: set[str], path: list[str]) -> bool:
        """Depth-first enumeration; returns False once a second covering path exists."""
        extended = False
        for successor in successors.get(node, ()):
            if successor in visited:
                continue
            extended = True
            visited.add(successor)
            path.append(successor)
            keep_searching = visit(successor, visited, path)
            path.pop()
            visited.remove(successor)
            if not keep_searching:
                return False
        if not extended and len(path) == len(skills):
            if tuple(path) not in paths:
                paths.append(tuple(path))
            if len(paths) >= 2:
                return False
        return True

    for start in sorted(skills):
        if not visit(start, {start}, [start]):
            break
    return list(paths[0]) if len(paths) == 1 else list(chain)
