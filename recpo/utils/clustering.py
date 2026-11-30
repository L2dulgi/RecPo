"""Endpoint-partition strategies for skill-transition graphs.

A strategy maps a ``(N, d)`` float32 point cloud to ``(N,)`` int64 partition labels.
Each point receives a non-negative cluster id. Partitioning uses view-local coordinates.

``density_noise_reassigned`` (the default, cuML DBSCAN eps 0.1 and min_samples 20) gives
each DBSCAN noise point the cluster of its nearest clustered point. It keeps cuML's
cluster numbering. Without cuML or a CUDA device it runs scikit-learn's DBSCAN instead,
with a warning. On every point set of the shipped sensor configurations (all tasks, views
and DBSCAN settings) both return the same labels, numbering included. The other
strategies number clusters by their first point.

``vision_manifold`` partitions record endpoints (rows ``0..N-1`` initiations, ``N..2N-1``
terminations) and needs each record's skill label (``point_skills``, length N). It also
builds a k-NN graph with the exact-NN ``nn_backend`` (:mod:`recpo.utils.nearest`).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, fields
from typing import Callable, Mapping, Sequence

import numpy as np

DENSITY = "density_noise_reassigned"
EPSILON = "epsilon_connectivity"
SILHOUETTE = "silhouette_partition"
IDENTITY = "identity"
VISION_MANIFOLD = "vision_manifold"


@dataclass(frozen=True)
class ClusteringSpec:
    name: str = DENSITY
    eps: float = 0.1  # density, epsilon
    min_samples: int = 20  # density
    auto_k_max: int = 20  # silhouette: K = 2..min(auto_k_max, N - 1, #unique points)
    silhouette_min: float = 0.10  # silhouette: below this the partition is one cluster
    random_state: int = 0  # silhouette
    n_init: int = 10  # silhouette
    silhouette_backend: str = "cuml"  # silhouette: "cuml" or "sklearn"
    manifold_n_components: int = 4  # vision_manifold: UMAP embedding
    manifold_n_neighbors: int = 48
    manifold_min_dist: float = 0.12
    manifold_spread: float = 1.4
    manifold_graph_degree: int = 32  # vision_manifold: k-NN graph in the embedding
    manifold_edge_eps: float = 0.5  # edge distance threshold unless set adaptively
    manifold_edge_eps_auto: bool = True
    manifold_edge_bimodal_min_ratio: float = 2.0
    manifold_edge_bimodal_pos: float = 0.7
    manifold_noop_bimodal_min_ratio: float = 3.0
    manifold_noop_skill_fraction: float = 0.8

    @classmethod
    def parse(cls, value: "ClusteringSpec | Mapping[str, object] | str | None") -> "ClusteringSpec":
        """A spec from ``None`` (default), a strategy name, or an options mapping."""
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(name=value)
        unknown = set(value) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown clustering options: {sorted(unknown)}")
        casts = {f.name: type(getattr(cls(), f.name)) for f in fields(cls)}
        return cls(**{k: casts[k](v) for k, v in value.items()})


def partition(
    points: np.ndarray, spec: ClusteringSpec = ClusteringSpec(), *,
    point_skills: Sequence[str] | None = None, nn_backend: str = "auto",
) -> np.ndarray:
    """``(N,)`` int64 cluster labels of a ``(N, d)`` point cloud under ``spec``.

    ``point_skills`` and ``nn_backend`` are read only by ``vision_manifold``.
    """
    if spec.name not in _STRATEGIES:
        raise ValueError(f"unknown clustering strategy {spec.name!r}")
    pts = np.ascontiguousarray(points, dtype=np.float32)
    if spec.name == VISION_MANIFOLD:
        if point_skills is None:
            raise ValueError("vision_manifold needs point_skills")
        return _vision_manifold(pts, spec, tuple(str(s) for s in point_skills), nn_backend)
    return _STRATEGIES[spec.name](pts, spec)


def _dbscan(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """DBSCAN labels (-1 noise): cuML on the GPU, scikit-learn when cuML cannot run."""
    try:
        from cuml.cluster import DBSCAN

        # Labels only: no core-sample indices, host output (the labels do not change).
        model = DBSCAN(eps=eps, min_samples=min_samples, calc_core_sample_indices=False,
                       output_type="numpy")
        return np.array(model.fit_predict(points), dtype=np.int64)
    except (ImportError, RuntimeError) as error:  # not installed, or no CUDA device
        _warn_cpu_dbscan(error)
    from sklearn.cluster import DBSCAN

    return np.array(DBSCAN(eps=eps, min_samples=min_samples).fit_predict(points),
                    dtype=np.int64)


_CPU_DBSCAN_WARNED = False
_NO_CUML = ("{what} needs cuML (pip install --extra-index-url https://pypi.nvidia.com "
            "-e '.[gpu]') and a CUDA device. {alternative}")


def require_cuml(what: str, alternative: str = "") -> None:
    """Raise an ImportError naming ``what`` and a CPU alternative when cuML is missing."""
    try:
        import cuml  # noqa: F401
    except ImportError as error:
        raise ImportError(_NO_CUML.format(what=what, alternative=alternative).strip()) from error


def _warn_cpu_dbscan(error: Exception) -> None:
    global _CPU_DBSCAN_WARNED
    if not _CPU_DBSCAN_WARNED:
        _CPU_DBSCAN_WARNED = True
        warnings.warn(
            f"cuML DBSCAN unavailable ({type(error).__name__}: {error}); using scikit-learn "
            "DBSCAN, which matched cuML on the paper's data. cuML needs the [gpu] extra "
            "and a CUDA device.",
            RuntimeWarning, stacklevel=3)


def _density_noise_reassigned(points: np.ndarray, spec: ClusteringSpec) -> np.ndarray:
    labels = _dbscan(points, float(spec.eps), int(spec.min_samples))
    noise = labels == -1
    if not noise.any():
        return labels
    if noise.all():
        return np.arange(len(labels), dtype=np.int64)
    clustered = np.flatnonzero(~noise)
    noisy = np.flatnonzero(noise)
    labels[noisy] = labels[clustered[_first_nearest(points[clustered], points[noisy])]]
    return labels


def _first_nearest(base: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Per query, ``argmin(np.linalg.norm(base - query, axis=-1))`` (float32 arithmetic,
    first row on ties), rescoring k-d tree candidates (every pair when small or non-finite)."""
    from .nearest import candidate_blocks, distinct_rows, tree_applies

    nearest = np.empty(len(queries), dtype=np.intp)
    if len(base) * len(queries) <= _NOISE_DENSE_PAIRS or not tree_applies(base, queries):
        step = max(1, _NOISE_WORKSPACE_BYTES // max(1, base.nbytes))
        for start in range(0, len(queries), step):
            diff = base[None, :, :] - queries[start:start + step, None, :]
            nearest[start:start + step] = np.argmin(
                np.sqrt(np.add.reduce(diff * diff, axis=-1)), axis=1)
        return nearest
    # Duplicate base rows tie; the first of them wins. Duplicate queries share a result.
    base_first, _ = distinct_rows(base)
    distinct = base[base_first]
    query_first, query_of = distinct_rows(queries)
    unique_queries = queries[query_first]
    found = np.empty(len(unique_queries), dtype=np.intp)
    for done, rows in candidate_blocks(distinct, unique_queries, 1, np.float32):
        valid = rows < len(distinct)
        diff = distinct[rows[valid]] - unique_queries[
            np.broadcast_to(done[:, None], rows.shape)[valid]]
        distance = np.full(rows.shape, np.inf, dtype=np.float32)
        distance[valid] = np.sqrt(np.add.reduce(diff * diff, axis=-1))
        found[done] = rows[np.arange(len(done)), np.argmin(distance, axis=1)]
    return base_first[found][query_of]


# Noise points per brute-force block, bounded by this workspace; up to this many
# (noise, clustered) pairs every pair is scored (faster than the k-d tree).
_NOISE_WORKSPACE_BYTES = 16 * 1024 * 1024
_NOISE_DENSE_PAIRS = 200_000


def _epsilon_connectivity(points: np.ndarray, spec: ClusteringSpec) -> np.ndarray:
    """Connected components of the strict ``distance < eps`` graph."""
    if len(points) == 0:
        return np.empty(0, dtype=np.int64)
    from sklearn.cluster import DBSCAN

    # DBSCAN with min_samples=1 is radius-graph connectivity; one float step below eps
    # makes the inclusive radius strict.
    labels = DBSCAN(
        eps=np.nextafter(float(spec.eps), -np.inf), min_samples=1,
        metric="euclidean", algorithm="kd_tree", n_jobs=1,
    ).fit_predict(points)
    return _number_by_first_point(labels)


def _silhouette_partition(points: np.ndarray, spec: ClusteringSpec) -> np.ndarray:
    """K-means with the silhouette-best K, or one cluster below ``silhouette_min``."""
    n = len(points)
    if n < 3:
        return np.zeros(n, dtype=np.int64)
    k_max = min(int(spec.auto_k_max), n - 1, len(np.unique(points, axis=0)))
    if k_max < 2:
        return np.zeros(n, dtype=np.int64)
    if spec.silhouette_backend == "cuml":
        require_cuml("silhouette_partition with silhouette_backend='cuml'",
                     "Pass silhouette_backend='sklearn' to run on the CPU.")
        from cuml.cluster import KMeans
        from cuml.metrics.cluster import silhouette_score

        def fit(k: int) -> np.ndarray:
            model = KMeans(n_clusters=k, random_state=int(spec.random_state), n_init=int(spec.n_init))
            return np.asarray(model.fit_predict(points), dtype=np.int64)

        def score(labels: np.ndarray) -> float:
            return float(silhouette_score(points, labels))
    elif spec.silhouette_backend == "sklearn":
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score

        def fit(k: int) -> np.ndarray:
            model = KMeans(n_clusters=k, random_state=int(spec.random_state),
                           n_init=int(spec.n_init), algorithm="lloyd")
            return np.asarray(model.fit_predict(points), dtype=np.int64)

        def score(labels: np.ndarray) -> float:
            return float(silhouette_score(points, labels, metric="euclidean"))
    else:
        raise ValueError(f"unknown silhouette backend {spec.silhouette_backend!r}")

    best_score, best_labels = float("-inf"), None
    for k in range(2, k_max + 1):
        labels = fit(k)
        if len(np.unique(labels)) < 2:
            continue
        candidate = score(labels)
        if np.isfinite(candidate) and candidate > best_score:  # ties keep the smaller K
            best_score, best_labels = candidate, labels
    if best_labels is None or best_score < float(spec.silhouette_min):
        return np.zeros(n, dtype=np.int64)
    return _number_by_first_point(best_labels)


def _identity(points: np.ndarray, spec: ClusteringSpec) -> np.ndarray:
    return np.arange(len(points), dtype=np.int64)


def _number_by_first_point(labels: np.ndarray) -> np.ndarray:
    """Renumber clusters 0, 1, ... in order of their first point."""
    _, first, inverse = np.unique(np.asarray(labels, dtype=np.int64).reshape(-1),
                                  return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(len(first))
    return rank[inverse]


def _two_means_centers(values: np.ndarray) -> tuple[float, float]:
    """Sorted centers of a K=2 k-means over scalar values."""
    from cuml.cluster import KMeans

    model = KMeans(n_clusters=2, random_state=0, n_init=3)
    model.fit(np.asarray(values, dtype=np.float32).reshape(-1, 1))
    low, high = np.sort(np.asarray(model.cluster_centers_).reshape(-1).astype(np.float64))
    return float(low), float(high)


def _vision_manifold(
    points: np.ndarray, spec: ClusteringSpec, skills: tuple[str, ...], nn_backend: str
) -> np.ndarray:
    """UMAP embedding, thresholded k-NN components, then a per-skill no-op merge.

    Edges join endpoints closer than the edge threshold in the embedding. When the k-NN
    distances are bimodal the threshold sits between the two modes. A skill whose records
    mostly barely move (bimodal effect norms) joins each record's initiation and
    termination components.
    """
    require_cuml("The vision_manifold partition")
    from cuml.manifold import UMAP
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from .nearest import knn

    total, n = len(points), len(skills)
    if total != 2 * n:
        raise ValueError(f"vision_manifold expects 2 endpoints per skill; {total} vs {n}")
    if total <= 2:
        return np.arange(total, dtype=np.int64)

    reduced = np.ascontiguousarray(UMAP(
        n_components=int(spec.manifold_n_components),
        n_neighbors=min(int(spec.manifold_n_neighbors), max(2, total - 1)),
        min_dist=float(spec.manifold_min_dist),
        spread=float(spec.manifold_spread),
        random_state=0,
    ).fit_transform(points), dtype=np.float32)

    degree = max(1, min(int(spec.manifold_graph_degree), total - 1))
    rows, distances = knn(reduced, reduced, degree, nn_backend)
    sources = np.repeat(np.arange(total, dtype=np.int64), degree)
    destinations = np.asarray(rows, dtype=np.int64).reshape(-1)
    flat = np.asarray(distances, dtype=np.float64).reshape(-1)
    non_self = flat[sources != destinations]

    edge_eps = float(spec.manifold_edge_eps)
    if spec.manifold_edge_eps_auto and non_self.size >= 10:
        low, high = _two_means_centers(non_self)
        if (high + 1e-8) / max(low, 1e-8) >= float(spec.manifold_edge_bimodal_min_ratio):
            edge_eps = low + float(spec.manifold_edge_bimodal_pos) * (high - low)

    keep = flat < edge_eps
    diagonal = np.arange(total, dtype=np.int64)  # self loops keep isolated endpoints
    src = np.concatenate([sources[keep], diagonal])
    dst = np.concatenate([destinations[keep], diagonal])
    adjacency = coo_matrix((np.ones(len(src), dtype=np.uint8), (src, dst)), shape=(total, total))
    component = np.asarray(
        connected_components(adjacency, directed=False, return_labels=True)[1], dtype=np.int64)

    effect_norms = np.linalg.norm(points[n:] - points[:n], axis=1)
    noop_eps = 0.0
    if effect_norms.size >= 4:
        low, high = _two_means_centers(effect_norms)
        if (high + 1e-8) / max(low, 1e-8) >= float(spec.manifold_noop_bimodal_min_ratio):
            noop_eps = 0.5 * (low + high)
    noop_skills: set[str] = set()
    if noop_eps > 0.0:
        rows_by_skill: dict[str, list[int]] = {}
        for row, skill in enumerate(skills):
            rows_by_skill.setdefault(skill, []).append(row)
        for skill, skill_rows in rows_by_skill.items():
            still = sum(effect_norms[row] < noop_eps for row in skill_rows) / len(skill_rows)
            if still >= float(spec.manifold_noop_skill_fraction):
                noop_skills.add(skill)

    parent = {int(label): int(label) for label in np.unique(component)}

    def find(label: int) -> int:
        while parent[label] != label:
            parent[label] = parent[parent[label]]
            label = parent[label]
        return label

    for row, skill in enumerate(skills):
        if skill in noop_skills:
            a, b = find(int(component[row])), find(int(component[n + row]))
            if a != b:
                parent[a] = b
    merged = np.asarray([find(int(label)) for label in component], dtype=np.int64)
    return _number_by_first_point(merged)


_STRATEGIES: dict[str, Callable[[np.ndarray, ClusteringSpec], np.ndarray]] = {
    DENSITY: _density_noise_reassigned,
    EPSILON: _epsilon_connectivity,
    SILHOUETTE: _silhouette_partition,
    IDENTITY: _identity,
    VISION_MANIFOLD: None,  # dispatched in partition (needs point_skills)
}
