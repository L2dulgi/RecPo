"""Procedure substrate: view-level skill-transition graphs G_v and canonicalization c_v.

For each view, the projected record endpoints are partitioned into canonical view nodes
N_v (default: cuML DBSCAN, eps 0.1, min_samples 20, with noise joining its nearest
clustered endpoint; see ``recpo.utils.clustering``). Record i contributes the edge
c_v(z_i,v) → c_v(z'_i,v). A query observation is canonicalized to the node of its
nearest stored endpoint.

Camera-embedding views use the ``vision_manifold`` partition instead: a four-dimensional
UMAP of the endpoints, connected components of its thresholded k-nearest-neighbor graph,
and a union of start and end components for skills that rarely change the view.

``nn_backend`` selects the exact nearest-neighbor kernel of canonicalization and of the
manifold neighbor graph. ``numpy`` computes float64 distances. ``faiss`` computes
float32 distances with an exact ``IndexFlatL2``. Both break ties by the lowest row.
``auto`` (the default) is ``faiss`` when it imports, else ``numpy``.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ....utils.clustering import ClusteringSpec, partition, require_cuml
from ....utils.nearest import _faiss_nearest, resolve_backend

# Query rows per distance chunk, bounded by this float64 workspace.
_DISTANCE_WORKSPACE_BYTES = 128 * 1024 * 1024
NN_BACKENDS = ("numpy", "faiss")
VISION_MANIFOLD = "vision_manifold"
# vision_manifold: UMAP, neighbor graph, and the two-mode thresholds of edges and no-ops.
_UMAP = dict(n_components=4, n_neighbors=48, min_dist=0.12, spread=1.4, random_state=0)
_GRAPH_DEGREE = 32
_EDGE_EPS = 0.5
_EDGE_BIMODAL_RATIO, _EDGE_BIMODAL_POS = 2.0, 0.7
_NOOP_BIMODAL_RATIO, _NOOP_SKILL_FRACTION = 3.0, 0.8
_FAISS_RANGE_BATCH = 256


@dataclass(frozen=True)
class SkillTransitionGraph:
    """G_v: canonical nodes of every stored endpoint and the per-record edges."""

    view: str
    dims: np.ndarray  # (d_v,) intp, the projection α_v
    endpoints: np.ndarray  # (2N, d_v) f64: record starts, then record ends
    endpoint_nodes: np.ndarray  # (2N,) int64 canonical node of each endpoint
    nn_backend: str = "numpy"

    @property
    def start_nodes(self) -> np.ndarray:
        """c_v(z_i,v) for every record i."""
        return self.endpoint_nodes[: len(self.endpoint_nodes) // 2]

    @property
    def end_nodes(self) -> np.ndarray:
        """c_v(z'_i,v) for every record i."""
        return self.endpoint_nodes[len(self.endpoint_nodes) // 2:]

    def canonicalize(self, observations: np.ndarray) -> np.ndarray:
        """c_v(α_v(q)) for each row of a ``(T, D)`` observation sequence."""
        queries = np.asarray(observations, dtype=np.float32)[:, self.dims]
        if self.nn_backend == "faiss":
            base = self.endpoints.astype(np.float32)
            return self.endpoint_nodes[_faiss_nearest(base, queries)]
        queries = queries.astype(np.float64)
        rows = max(1, _DISTANCE_WORKSPACE_BYTES // max(1, self.endpoints.size * 8))
        nearest = np.empty(len(queries), dtype=np.intp)
        for start in range(0, len(queries), rows):
            diff = self.endpoints[None, :, :] - queries[start:start + rows, None, :]
            squared = np.einsum("qnd,qnd->qn", diff, diff)
            nearest[start:start + rows] = np.argmin(squared, axis=1)
        return self.endpoint_nodes[nearest]


def build_skill_transition_graph(
    view: str, dims: np.ndarray, starts: np.ndarray, ends: np.ndarray,
    clustering: ClusteringSpec = ClusteringSpec(), *, skills: tuple[str, ...] = (),
    nn_backend: str = "auto",
) -> SkillTransitionGraph:
    """Build G_v from the full-observation record endpoints projected through α_v."""
    nn_backend = resolve_backend(nn_backend, NN_BACKENDS)
    points = np.ascontiguousarray(
        np.concatenate([starts[:, dims], ends[:, dims]], axis=0), dtype=np.float32
    )
    if clustering.name == VISION_MANIFOLD:
        nodes = _vision_manifold(points, skills, nn_backend)
    else:
        nodes = partition(points, clustering)
    return SkillTransitionGraph(
        view=view,
        dims=dims,
        endpoints=points.astype(np.float64),
        endpoint_nodes=nodes,
        nn_backend=nn_backend,
    )


# ── vision manifold partition ───────────────────────────────────────


def _vision_manifold(points: np.ndarray, skills: tuple[str, ...], nn_backend: str) -> np.ndarray:
    require_cuml("The vision_manifold partition")
    from cuml.manifold import UMAP
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    total, n = len(points), len(skills)
    if total != 2 * n:
        raise ValueError(f"vision_manifold expects two endpoints per record: {total} != 2 * {n}")
    if total <= 2:
        return np.arange(total, dtype=np.int64)
    umap = dict(_UMAP, n_neighbors=min(_UMAP["n_neighbors"], max(2, total - 1)))
    reduced = np.ascontiguousarray(UMAP(**umap).fit_transform(points), dtype=np.float32)

    degree = max(1, min(_GRAPH_DEGREE, total - 1))
    indices, distances = _exact_knn(reduced, reduced, degree, nn_backend)
    sources = np.repeat(np.arange(total, dtype=np.int64), degree)
    destinations = indices.reshape(-1).astype(np.int64)
    flat = distances.reshape(-1)
    non_self = flat[sources != destinations]
    edge_eps = _EDGE_EPS
    if non_self.size >= 10:
        low, high = _two_means(non_self)
        if (high + 1e-8) / max(low, 1e-8) >= _EDGE_BIMODAL_RATIO:
            edge_eps = low + _EDGE_BIMODAL_POS * (high - low)
    keep = flat < edge_eps
    diagonal = np.arange(total, dtype=np.int64)  # keeps isolated endpoints in the graph
    src = np.concatenate([sources[keep], diagonal])
    dst = np.concatenate([destinations[keep], diagonal])
    adjacency = coo_matrix((np.ones(len(src), dtype=np.uint8), (src, dst)), shape=(total, total))
    component = np.asarray(
        connected_components(adjacency, directed=False, return_labels=True)[1], dtype=np.int64)

    # Skills that leave this view unchanged join their start and end components.
    effect = np.linalg.norm(points[n:] - points[:n], axis=1)
    noop_eps = 0.0
    if effect.size >= 4:
        low, high = _two_means(effect)
        if (high + 1e-8) / max(low, 1e-8) >= _NOOP_BIMODAL_RATIO:
            noop_eps = 0.5 * (low + high)
    noop: set[str] = set()
    if noop_eps > 0.0:
        rows: dict[str, list[int]] = defaultdict(list)
        for row, skill in enumerate(skills):
            rows[str(skill)].append(row)
        noop = {s for s, r in rows.items()
                if sum(effect[i] < noop_eps for i in r) / len(r) >= _NOOP_SKILL_FRACTION}
    parent = {int(c): int(c) for c in np.unique(component)}

    def find(c: int) -> int:
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    for row, skill in enumerate(skills):
        if str(skill) in noop:
            a, b = find(int(component[row])), find(int(component[n + row]))
            if a != b:
                parent[a] = b
    merged = np.asarray([find(int(c)) for c in component], dtype=np.int64)
    # Number components by their first endpoint row.
    _, first, inverse = np.unique(merged, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(len(first))
    return rank[inverse]


def _two_means(values: np.ndarray) -> tuple[float, float]:
    """Sorted centers of a deterministic two-means fit of scalar values."""
    from cuml.cluster import KMeans

    model = KMeans(n_clusters=2, random_state=0, n_init=3)
    model.fit(np.asarray(values, dtype=np.float32).reshape(-1, 1))
    low, high = np.sort(np.asarray(model.cluster_centers_).reshape(-1).astype(np.float64))
    return float(low), float(high)


# ── exact nearest neighbors ─────────────────────────────────────────


def _exact_knn(base: np.ndarray, queries: np.ndarray, k: int, backend: str):
    """``(rows, l2)`` of the k nearest base rows, ascending, lowest row on ties."""
    if backend == "faiss":
        return _faiss_knn(base, queries, k)
    b = base.astype(np.float64)
    q = queries.astype(np.float64)
    rows = max(1, _DISTANCE_WORKSPACE_BYTES // max(1, b.size * 8))
    indices = np.empty((len(q), k), dtype=np.intp)
    distances = np.empty((len(q), k), dtype=np.float64)
    for start in range(0, len(q), rows):
        diff = b[None, :, :] - q[start:start + rows, None, :]
        squared = np.einsum("qnd,qnd->qn", diff, diff)
        order = np.argsort(squared, axis=1, kind="stable")[:, :k]
        indices[start:start + rows] = order
        distances[start:start + rows] = np.sqrt(np.take_along_axis(squared, order, axis=1))
    return indices, distances


def _faiss_knn(base: np.ndarray, queries: np.ndarray, k: int):
    """Exact float32 ``IndexFlatL2`` search with deterministic ties.

    Rows tied with the k-th distance are recovered by a range search just past it, so
    the result does not depend on FAISS heap order.
    """
    import faiss

    base = np.ascontiguousarray(base, dtype=np.float32)
    q = np.ascontiguousarray(queries, dtype=np.float32)
    index = faiss.IndexFlatL2(base.shape[1])
    index.add(base)
    squared, rows = index.search(q, k)
    out_rows = np.empty((len(q), k), dtype=np.intp)
    out_dist = np.empty((len(q), k), dtype=np.float64)
    if k == len(base):
        for i in range(len(q)):
            order = np.lexsort((rows[i].astype(np.int64), squared[i].astype(np.float64)))[:k]
            out_rows[i] = rows[i][order]
            out_dist[i] = np.sqrt(np.maximum(squared[i].astype(np.float64)[order], 0.0))
        return out_rows, out_dist
    radii = np.nextafter(squared[:, k - 1].astype(np.float32), np.float32(np.inf),
                         dtype=np.float32)
    for batch in range(0, len(q), _FAISS_RANGE_BATCH):
        stop = min(len(q), batch + _FAISS_RANGE_BATCH)
        limits, range_sq, range_rows = index.range_search(q[batch:stop],
                                                          float(np.max(radii[batch:stop])))
        for local, i in enumerate(range(batch, stop)):
            lo, hi = int(limits[local]), int(limits[local + 1])
            cand_rows = np.asarray(range_rows[lo:hi], dtype=np.int64)
            cand_sq = np.asarray(range_sq[lo:hi], dtype=np.float64)
            inside = cand_sq < float(radii[i])
            cand_rows = np.concatenate([cand_rows[inside], rows[i].astype(np.int64)])
            cand_sq = np.concatenate([cand_sq[inside], squared[i].astype(np.float64)])
            best: dict[int, float] = {}
            for r, s in zip(cand_rows.tolist(), cand_sq.tolist()):
                best[r] = min(best.get(r, float("inf")), s)
            cand_rows = np.fromiter(best.keys(), dtype=np.int64, count=len(best))
            cand_sq = np.fromiter(best.values(), dtype=np.float64, count=len(best))
            order = np.lexsort((cand_rows, cand_sq))[:k]
            out_rows[i] = cand_rows[order]
            out_dist[i] = np.sqrt(np.maximum(cand_sq[order], 0.0))
    return out_rows, out_dist
