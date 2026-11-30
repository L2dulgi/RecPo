"""Skill-delta retrieval shared by the SR and SSR comparison methods.

Procedure-spec demonstrations are segmented into procedure records, one per maximal
same-label skill run, with the run's first and last observations as endpoints.
Each record is projected onto every supplied view. A view contributes its start,
end, and skill-effect delta ``end - start`` rows.

A query delta ``alpha_v(goal) - alpha_v(obs)`` is matched per view. Candidate skills
are the union of the labels of each view's top-k nearest delta rows. Views are
visited in supplied order and identified by position only.

Scores are lower-is-better. Stored rows are float32. Distances follow the float32
and float64 operation order of the original implementation, so scores and ties are
reproduced exactly. Per-call work reuses arrays prepared once per index: per-view row
blocks grouped by skill, prototype tensors, and the transition matrix.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ...utils.nearest import candidate_blocks, distinct_rows, resolve_backend, tree_applies
from ...specs import ProcedureSpec
from ...utils.runs import run_endpoints, skill_runs

NN_BACKENDS = ("numpy", "faiss")
# Up to this (end rows × start rows, ×4 beyond one dimension) the transition scores every
# pair; above it, k-d tree candidates (same values, faster).
_TRANSITION_DENSE_COST = 1_000_000

try:  # the kernel np.einsum(optimize=True) runs for a two-operand contraction
    from numpy._core.einsumfunc import bmm_einsum as _bmm_einsum
except ImportError:  # pragma: no cover - older NumPy
    _bmm_einsum = None


def _self_dot(eq: str, x: np.ndarray) -> np.ndarray:
    """``np.einsum(eq, x, x, optimize=True)`` without the per-call path search."""
    if _bmm_einsum is None:
        return np.einsum(eq, x, x, optimize=True)
    return _bmm_einsum(eq, x, x)


def _stable_topk(squared: np.ndarray, k: int) -> np.ndarray:
    """``np.argsort(squared, kind="stable")[:k]`` via a partition (ascending row on ties)."""
    n = int(squared.shape[0])
    if k >= n:
        return np.argsort(squared, kind="stable")
    kth = np.partition(squared, k - 1)[k - 1]
    if kth != kth:  # NaN within the top k: keep the reference ordering
        return np.argsort(squared, kind="stable")[:k]
    less = np.flatnonzero(squared < kth)
    tied = np.flatnonzero(squared == kth)[: k - less.size]
    sel = np.concatenate([less, tied])
    return sel[np.lexsort((sel, squared[sel]))]


@dataclass
class Hop:
    """A retrieval result: the executed skill, its score, and the winning chain."""

    label: str | None
    score: float
    chain: list[str]


EMPTY_HOP = Hop(None, float("inf"), [])


def fit_width(observation: np.ndarray, width: int) -> np.ndarray:
    """Flatten to float32, then truncate or zero-pad to ``width``."""
    q = np.asarray(observation, dtype=np.float32).reshape(-1)
    if q.size > width:
        return q[:width]
    if q.size < width:
        return np.pad(q, (0, width - q.size))
    return q


@dataclass
class Materialized:
    """A retrieval method has no offline chain; each plan follows the task route."""

    make_plan: Callable[[], object]
    chain_len: int = 0
    build_ms: float = 0.0

    def new_plan(self):
        return self.make_plan()


class _ExactTopK:
    """Exact top-k row search over one float32 matrix.

    Ties break by ascending row index. ``numpy`` computes float64 distances.
    ``faiss`` uses an exact float32 ``IndexFlatL2`` with a boundary refinement that
    makes tied rows deterministic.
    """

    def __init__(self, base: np.ndarray, backend: str) -> None:
        backend = resolve_backend(backend, NN_BACKENDS)
        self.base = np.ascontiguousarray(base, dtype=np.float32)
        self.backend = backend
        if backend == "numpy":
            self._base64 = self.base.astype(np.float64, copy=True)
            self._diff = np.empty((1,) + self._base64.shape, dtype=np.float64)
            self._squared = np.empty((1, self._base64.shape[0]), dtype=np.float64)
        else:
            import faiss

            self._faiss = faiss.IndexFlatL2(int(self.base.shape[1]))
            self._faiss.add(self.base)

    def rows(self, query: np.ndarray, k: int) -> np.ndarray:
        k = min(int(k), int(self.base.shape[0]))
        if k <= 0:
            return np.empty(0, dtype=np.intp)
        q = np.asarray(query, dtype=np.float64).reshape(1, -1)
        if self.backend == "numpy":
            diff = np.subtract(self._base64[None, :, :], q[:, None, :], out=self._diff)
            squared = np.einsum("qnd,qnd->qn", diff, diff, out=self._squared)
            return _stable_topk(squared[0], k)
        return self._faiss_rows(np.ascontiguousarray(q, dtype=np.float32), k)

    def _faiss_rows(self, q: np.ndarray, k: int) -> np.ndarray:
        n = int(self.base.shape[0])
        # One extra neighbor shows whether the k-th distance is tied past the boundary.
        search_squared, search_indices = self._faiss.search(q, min(k + 1, n))
        found_idx = search_indices[0].astype(np.int64)
        found_sq = search_squared[0].astype(np.float64)
        if k == n:
            return found_idx[np.lexsort((found_idx, found_sq))[:k]].astype(np.intp, copy=False)
        if found_sq[k] > found_sq[k - 1]:  # the top k is unambiguous
            idx, sq = found_idx[:k], found_sq[:k]
            return idx[np.lexsort((idx, sq))].astype(np.intp, copy=False)
        # Re-collect every row inside the k-th distance so that ties at the boundary
        # are resolved by row index rather than by FAISS heap order.
        radius = np.nextafter(
            np.float32(search_squared[0, k - 1]), np.float32(np.inf), dtype=np.float32
        )
        limits, range_squared, range_indices = self._faiss.range_search(q, float(radius))
        start, stop = int(limits[0]), int(limits[1])
        idx = np.asarray(range_indices[start:stop], dtype=np.int64)
        sq = np.asarray(range_squared[start:stop], dtype=np.float64)
        inside = sq < float(radius)
        idx = np.concatenate([idx[inside], found_idx[:k]])
        sq = np.concatenate([sq[inside], found_sq[:k]])
        by_row = np.lexsort((sq, idx))  # per row, its smallest distance first
        idx, sq = idx[by_row], sq[by_row]
        first = np.concatenate([[True], idx[1:] != idx[:-1]])
        idx, sq = idx[first], sq[first]
        return idx[np.lexsort((idx, sq))[:k]].astype(np.intp, copy=False)


def _view_min_distance(
    by_label: list[np.ndarray], query: np.ndarray, candidates: list[int]
) -> np.ndarray:
    """Per candidate, the minimum float32 L2 distance of its rows to ``query`` (float64).

    ``inf`` marks a candidate without rows in this view.
    """
    C = len(candidates)
    per_lbl_min = np.full(C, np.inf, dtype=np.float64)
    chunks: list[np.ndarray] = []
    chunk_idx: list[int] = []
    for c_idx, lbl in enumerate(candidates):
        arr = by_label[lbl]
        if arr.shape[0] == 0:
            continue
        chunks.append(arr)
        chunk_idx.extend([c_idx] * int(arr.shape[0]))
    if not chunks:
        return per_lbl_min
    all_rows = np.concatenate(chunks, axis=0).astype(np.float32)
    diff = all_rows - query
    d = np.sqrt(np.maximum(np.einsum("nd,nd->n", diff, diff, optimize=True), 0.0))
    np.minimum.at(per_lbl_min, np.asarray(chunk_idx, dtype=np.int64), d.astype(np.float64))
    return per_lbl_min


class _LabelRows:
    """One view's rows of every skill, grouped by skill, for repeated per-skill minima.

    ``min_distance`` equals ``_view_min_distance(by_label, query, all labels)``: every
    row's float32 distance is computed by the same kernel, row by row, then reduced by
    an exact minimum per skill.
    """

    def __init__(self, by_label: list[np.ndarray]) -> None:
        self.by_label = by_label
        self.size = len(by_label)
        counts = np.asarray([int(a.shape[0]) for a in by_label], dtype=np.int64)
        self.present = np.flatnonzero(counts > 0)
        self.counts = counts
        if self.present.size:
            self.rows = np.ascontiguousarray(
                np.concatenate([by_label[i] for i in self.present], axis=0), dtype=np.float32)
        else:
            self.rows = None
        self.offsets = np.concatenate([[0], np.cumsum(counts[self.present])[:-1]]).astype(np.intp)

    def min_distance(self, query: np.ndarray) -> np.ndarray:
        """(L,) float64 per-skill minimum distance, ``inf`` for skills without rows."""
        out = np.full(self.size, np.inf, dtype=np.float64)
        if self.rows is None:
            return out
        if self.rows.shape[0] == 1:  # a single row takes a different einsum kernel
            return _view_min_distance(self.by_label, query, list(range(self.size)))
        diff = self.rows - query
        d = np.sqrt(np.maximum(_self_dot("nd,nd->n", diff), 0.0))
        out[self.present] = np.minimum.reduceat(d, self.offsets).astype(np.float64)
        return out

    def min_distance_subset(self, query: np.ndarray, cands: list[int],
                            full: np.ndarray | None = None) -> np.ndarray:
        """``_view_min_distance(by_label, query, cands)``; ``full`` reuses ``min_distance``."""
        if int(self.counts[cands].sum()) == 1:  # the reference ran the single-row kernel
            return _view_min_distance(self.by_label, query, cands)
        if full is None:
            full = self.min_distance(query)
        return full[cands]


def _mean_over_views(per_view: list[np.ndarray], size: int, missing: float) -> np.ndarray:
    """Average finite per-view values; ``missing`` where no view has a value."""
    sums = np.zeros(size, dtype=np.float64)
    used = np.zeros(size, dtype=np.int64)
    for values in per_view:
        present = np.isfinite(values)
        sums[present] += values[present]
        used[present] += 1
    return np.where(used > 0, sums / np.maximum(used, 1), missing)


class SkillDeltaIndex:
    """Per-(view, skill) record rows built from the procedure spec, in its row order.

    Row order is load-bearing. Prototype selection takes index-spaced rows, so the
    file x demo x time order of the procedure spec is preserved within every skill.
    """

    def __init__(self, procedure: ProcedureSpec, *, nn_backend: str = "auto") -> None:
        starts: list[np.ndarray] = []
        ends: list[np.ndarray] = []
        skills: list[str] = []
        for demo in procedure.demonstrations:
            first, last = skill_runs(demo.skills)
            if first:
                run_starts, run_ends = run_endpoints(demo.observations, first, last)
                starts.append(run_starts)
                ends.append(run_ends)
                skills.extend(str(demo.skills[t]) for t in first)
        starts_full = np.concatenate(starts).astype(np.float32, copy=False)
        ends_full = np.concatenate(ends).astype(np.float32, copy=False)

        self.skills = skills
        self.labels: tuple[str, ...] = tuple(sorted(set(skills)))
        label_idx = {lbl: i for i, lbl in enumerate(self.labels)}
        self.row_label = np.asarray([label_idx[s] for s in skills], dtype=np.int64)
        rows_by_label = [np.flatnonzero(self.row_label == i) for i in range(len(self.labels))]

        self.view_dims = [np.asarray(v.dims, dtype=np.intp) for v in procedure.views]
        self.deltas: list[list[np.ndarray]] = []
        self.starts: list[list[np.ndarray]] = []
        self.ends: list[list[np.ndarray]] = []
        self._delta_search: list[_ExactTopK] = []
        for dims in self.view_dims:
            s = np.ascontiguousarray(starts_full[:, dims], dtype=np.float32)
            e = np.ascontiguousarray(ends_full[:, dims], dtype=np.float32)
            delta = e - s
            self.starts.append([s[rr] for rr in rows_by_label])
            self.ends.append([e[rr] for rr in rows_by_label])
            self.deltas.append([delta[rr] for rr in rows_by_label])
            self._delta_search.append(_ExactTopK(delta, nn_backend))
        self.nn_backend = self._delta_search[0].backend if self._delta_search else nn_backend
        self._delta_rows = [_LabelRows(by) for by in self.deltas]
        self._start_rows = [_LabelRows(by) for by in self.starts]
        self._proto: dict[int, list[np.ndarray]] = {}
        self._transition: np.ndarray | None = None
        self._transition_sub: dict[tuple[int, ...], np.ndarray] = {}

    # -------------------------------------------------------------- shared steps

    def query_deltas(self, obs: np.ndarray, goal: np.ndarray) -> list[np.ndarray]:
        """Per-view query delta ``alpha_v(goal) - alpha_v(obs)`` (float32)."""
        return [(goal[dims].ravel() - obs[dims].ravel()).astype(np.float32)
                for dims in self.view_dims]

    def candidates(self, q_deltas: list[np.ndarray], topk: int) -> list[int]:
        """Label indices in the union of each view's top-k delta rows (sorted).

        ``topk <= 0`` admits every label.
        """
        if topk <= 0:
            return list(range(len(self.labels)))
        found = np.zeros(len(self.labels), dtype=bool)
        for search, qv in zip(self._delta_search, q_deltas):
            found[self.row_label[search.rows(qv, topk)]] = True
        return np.flatnonzero(found).tolist()

    # -------------------------------------------------------------- SR

    def one_hop(self, obs: np.ndarray, goal: np.ndarray, topk: int) -> Hop:
        """The skill whose stored deltas best match the hop, averaged over views.

        Score is the mean over views of the minimum row distance. Ties break by label.
        """
        q_deltas = self.query_deltas(obs, goal)
        cands = self.candidates(q_deltas, topk)
        if not cands:
            return EMPTY_HOP
        scores = _mean_over_views(
            [self._delta_rows[v].min_distance_subset(qv.reshape(1, -1), cands)
             for v, qv in enumerate(q_deltas)],
            len(cands),
            missing=np.inf,
        )
        valid = [i for i in range(len(cands)) if np.isfinite(scores[i])]
        if not valid:
            return EMPTY_HOP
        best = min(valid, key=lambda i: (float(scores[i]), self.labels[cands[i]]))
        label = self.labels[cands[best]]
        return Hop(label, float(scores[best]), [label])

    # -------------------------------------------------------------- SSR

    def _all_prototypes(self, p: int) -> list[np.ndarray]:
        """Per view, the (L, P, d_v) prototype tensor of every skill, built once per P."""
        if p not in self._proto:
            self._proto[p] = self._prototypes(list(range(len(self.labels))), p)
        return self._proto[p]

    def _prototypes(self, cands: list[int], p: int) -> list[np.ndarray]:
        """Per view, a (C, P, d_v) tensor of index-spaced prototype deltas per skill.

        A skill with at most P rows uses them all and repeats the last one.
        """
        out = []
        for v, dims in enumerate(self.view_dims):
            pt = np.zeros((len(cands), p, len(dims)), dtype=np.float32)
            for c_idx, lbl in enumerate(cands):
                arr = self.deltas[v][lbl]
                n = arr.shape[0]
                if n == 0:
                    continue
                if n <= p:
                    pt[c_idx, :n] = arr.astype(np.float32)
                    if n < p:
                        pt[c_idx, n:] = arr[-1].astype(np.float32)
                else:
                    idx = np.linspace(0, n - 1, p).round().astype(int)
                    pt[c_idx] = arr[idx].astype(np.float32)
            out.append(pt)
        return out

    def start_feasibility(self, obs: np.ndarray, cands: list[int],
                          per_view: list[np.ndarray] | None = None) -> np.ndarray:
        """Mean over views of the distance from ``obs`` to each skill's nearest start.

        ``per_view`` reuses :meth:`start_distances` of the same ``obs``.
        """
        if per_view is None:
            per_view = [None] * len(self.view_dims)
        return _mean_over_views(
            [self._start_rows[v].min_distance_subset(obs[dims].ravel()[None, :], cands, full)
             for (v, dims), full in zip(enumerate(self.view_dims), per_view)],
            len(cands),
            missing=0.0,
        )

    def start_distances(self, obs: np.ndarray) -> list[np.ndarray]:
        """Per view, every skill's nearest-start distance from ``obs`` (goal-independent)."""
        return [self._start_rows[v].min_distance(obs[dims].ravel()[None, :])
                for v, dims in enumerate(self.view_dims)]

    def transition(self) -> np.ndarray:
        """(L, L) skill-order cost: how far skill b's starts lie from skill a's ends.

        Mean over views of the minimum end-to-start distance. Computed once from the procedure spec.
        """
        if self._transition is not None:
            return self._transition
        L = len(self.labels)
        sums = np.zeros((L, L), dtype=np.float64)
        used = np.zeros((L, L), dtype=np.int64)
        for v in range(len(self.view_dims)):
            e_lbl = [i for i in range(L) if self.ends[v][i].shape[0]]
            s_lbl = [i for i in range(L) if self.starts[v][i].shape[0]]
            if not e_lbl or not s_lbl:
                continue
            ends_all = np.concatenate([self.ends[v][i] for i in e_lbl]).astype(np.float32)
            starts_all = np.concatenate([self.starts[v][i] for i in s_lbl]).astype(np.float32)
            cost = len(ends_all) * len(starts_all) * (1 if ends_all.shape[1] == 1 else 4)
            if cost > _TRANSITION_DENSE_COST and tree_applies(ends_all, starts_all):
                d_es_min = self._label_min_distances(v, e_lbl, s_lbl, ends_all)
            else:
                d_es_min = _label_min_distances_dense(
                    ends_all, starts_all,
                    np.repeat(e_lbl, [self.ends[v][i].shape[0] for i in e_lbl]).astype(np.int64),
                    np.repeat(s_lbl, [self.starts[v][i].shape[0] for i in s_lbl]).astype(np.int64))
            block = np.ix_(e_lbl, s_lbl)
            sums[block] += d_es_min
            used[block] += 1
        self._transition = np.where(used > 0, sums / np.maximum(used, 1), 0.0)
        return self._transition

    def _label_min_distances(self, v: int, e_lbl: list[int], s_lbl: list[int],
                             ends_all: np.ndarray) -> np.ndarray:
        """``_label_min_distances_dense`` of view ``v`` from k-d tree candidates.

        Per end row and start skill, the smallest squared distance of the dense kernel
        (``einsum(..., optimize=True)`` of the float32 differences) over the candidate
        starts, which hold every start at that minimum; then the minimum over each end
        skill's rows. ``max(·, 0)``, ``sqrt`` and the float64 cast are monotone, so they
        commute with the minima.
        """
        bounds = np.cumsum([0] + [self.ends[v][i].shape[0] for i in e_lbl])[:-1]
        end_first, end_of = distinct_rows(ends_all)  # duplicate rows share their minima
        ends = ends_all[end_first]
        squared = np.empty((len(e_lbl), len(s_lbl)), dtype=np.float32)
        for b_pos, b in enumerate(s_lbl):
            starts = np.ascontiguousarray(self.starts[v][b], dtype=np.float32)
            starts = starts[distinct_rows(starts)[0]]
            per_end = np.empty(len(ends), dtype=np.float32)
            for done, rows in candidate_blocks(starts, ends, 1, np.float32):
                valid = rows < len(starts)
                diff = ends[np.broadcast_to(done[:, None], rows.shape)[valid]] - starts[rows[valid]]
                d2 = np.full(rows.shape, np.inf, dtype=np.float32)
                d2[valid] = np.einsum("ijd,ijd->ij", diff[None], diff[None], optimize=True)[0]
                per_end[done] = d2.min(axis=1)
            squared[:, b_pos] = np.minimum.reduceat(per_end[end_of], bounds)
        return np.sqrt(np.maximum(squared, 0.0)).astype(np.float64)

    def sequence(
        self,
        obs: np.ndarray,
        goal: np.ndarray,
        *,
        topk: int,
        max_depth: int,
        beam_width: int,
        prototypes_per_skill: int,
        first_start_weight: float,
        transition_weight: float,
        start_distances: list[np.ndarray] | None = None,
    ) -> Hop:
        """Beam search over additive prototype-delta chains toward the hop delta.

        Each level extends every beam state by one candidate prototype and re-scores the
        cumulative sum against the query delta, averaged over views. Level 0 adds the
        weighted start feasibility. Later levels add the weighted transition cost. The
        best chain over all levels wins, the shallower chain on ties. Within a level,
        ties break by (state, candidate, prototype) order. ``start_distances`` reuses
        :meth:`start_distances` of the same ``obs``.
        """
        q_deltas = self.query_deltas(obs, goal)
        cands = self.candidates(q_deltas, topk)
        if not cands or not self.view_dims:
            return EMPTY_HOP
        P = max(1, int(prototypes_per_skill))
        fs_w = float(first_start_weight)
        tr_w = float(transition_weight)
        cand_idx = np.asarray(cands, dtype=np.intp)
        proto = [pt[cand_idx] for pt in self._all_prototypes(P)]
        C = len(cands)
        fs_per_c = (self.start_feasibility(obs, cands, start_distances) if fs_w > 0.0
                    else np.zeros(C, dtype=np.float64))
        tr_matrix = None

        state_sums = [np.zeros((1, pt.shape[2]), dtype=np.float32) for pt in proto]
        state_chain: list[tuple[int, ...]] = [()]
        state_fs = np.zeros(1, dtype=np.float64)
        state_tr = np.zeros(1, dtype=np.float64)
        best_chain: tuple[int, ...] = ()
        best_score = float("inf")

        for level in range(max(1, int(max_depth))):
            S = len(state_chain)
            per_view = []
            for qv, ss, pt in zip(q_deltas, state_sums, proto):
                cs = ss[:, None, None, :] + pt[None, :, :, :]  # (S, C, P, d_v)
                df = np.subtract(qv.astype(np.float32, copy=False), cs, out=cs)
                d2 = _self_dot("scpd,scpd->scp", df)
                per_view.append(np.sqrt(np.maximum(d2, 0.0)))
            chain_delta = np.mean(np.stack(per_view, axis=0), axis=0).astype(np.float64)

            new_fs = np.zeros((S, C), dtype=np.float64)
            if level == 0 and fs_w > 0.0:
                new_fs = new_fs + fs_w * fs_per_c[None, :]
            new_tr = np.zeros((S, C), dtype=np.float64)
            if level >= 1 and tr_w > 0.0:
                if tr_matrix is None:
                    tr_matrix = self._transition_sub.get(tuple(cands))
                    if tr_matrix is None:
                        tr_matrix = self.transition()[np.ix_(cands, cands)]
                        self._transition_sub[tuple(cands)] = tr_matrix
                last_c = np.asarray([chain[-1] for chain in state_chain], dtype=np.int64)
                new_tr = tr_w * tr_matrix[last_c]

            total = (chain_delta + state_fs[:, None, None] + state_tr[:, None, None]
                     + new_fs[:, :, None] + new_tr[:, :, None])
            flat = total.reshape(-1)
            finite = np.isfinite(flat)
            if not finite.any():
                break
            order = np.argsort(flat, kind="stable")
            sel = order[finite[order]][: max(1, int(beam_width))].astype(np.int64, copy=False)
            s_idx, c_idx, p_idx = np.unravel_index(sel, total.shape)

            state_sums = [ss[s_idx] + pt[c_idx, p_idx] for ss, pt in zip(state_sums, proto)]
            state_chain = [state_chain[int(s)] + (int(c),)
                           for s, c in zip(s_idx.tolist(), c_idx.tolist())]
            state_fs = state_fs[s_idx] + new_fs[s_idx, c_idx]
            state_tr = state_tr[s_idx] + new_tr[s_idx, c_idx]
            if float(flat[sel][0]) < best_score:
                best_score = float(flat[sel][0])
                best_chain = state_chain[0]

        if not best_chain:
            return EMPTY_HOP
        chain = [self.labels[cands[c]] for c in best_chain]
        return Hop(chain[0], best_score, chain)


def _label_min_distances_dense(ends_all: np.ndarray, starts_all: np.ndarray, eli: np.ndarray,
                               sli: np.ndarray) -> np.ndarray:
    """(end skills, start skills) minimum float32 L2 distance between their rows, as float64."""
    diff = ends_all[:, None, :] - starts_all[None, :, :]
    d2 = np.einsum("ijd,ijd->ij", diff, diff, optimize=True)
    d = np.sqrt(np.maximum(d2, 0.0)).astype(np.float64)

    e_order = np.argsort(eli, kind="stable")
    e_unique, e_starts = np.unique(eli[e_order], return_index=True)
    d_e_min = np.minimum.reduceat(d[e_order, :], e_starts, axis=0)
    s_order = np.argsort(sli, kind="stable")
    s_unique, s_starts = np.unique(sli[s_order], return_index=True)
    return np.minimum.reduceat(d_e_min[:, s_order], s_starts, axis=1)
