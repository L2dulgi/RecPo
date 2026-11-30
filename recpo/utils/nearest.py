"""Exact nearest neighbors over numeric arrays, shared by every method.

``knn(points, queries, k, backend)`` returns, per query row, the ``k`` nearest point rows
in ascending L2 distance with ascending row index breaking ties, and their L2 distances.

* ``numpy``: float64 distances over float32 storage.
* ``cupy``: the same arithmetic on the GPU.
* ``faiss``: ``IndexFlatL2`` float32 squared distances. A radius refinement at the
  k-th distance plus a (distance, row) sort makes tied rows deterministic. FAISS and the
  float64 backends can differ on nearly equal distances.

``nearest`` equals the first column of a full-length ``knn`` (every point ranked), which is
how canonicalization queries the index. It computes the same distances but ranks no more
points than needed: ``numpy`` takes the first minimum, ``faiss`` widens its search only
for queries whose nearest distance is tied.

``auto`` (every method's default ``nn_backend``) resolves to ``faiss`` when the ``faiss``
module imports and to ``numpy`` otherwise (:func:`resolve_backend`).
"""
from __future__ import annotations

import functools

import numpy as np

BACKENDS = ("numpy", "cupy", "faiss")
AUTO = "auto"
_DISTANCE_WORKSPACE_BYTES = 128 * 1024 * 1024
_FAISS_RANGE_BATCH = 256


@functools.lru_cache(maxsize=None)
def faiss_available() -> bool:
    try:
        import faiss  # noqa: F401
    except ImportError:
        return False
    return True


def resolve_backend(backend: str, allowed: tuple[str, ...] = BACKENDS) -> str:
    """``backend`` itself, or for ``"auto"`` ``faiss`` if importable else ``numpy``."""
    if backend == AUTO:
        backend = "faiss" if "faiss" in allowed and faiss_available() else "numpy"
    if backend not in allowed:
        raise ValueError(f"nn_backend must be one of {(AUTO,) + tuple(allowed)}, got {backend!r}")
    return backend


def nearest(points: np.ndarray, queries: np.ndarray, backend: str = "numpy") -> np.ndarray:
    """``(Q,)`` row of the nearest point to each query row (lowest row on ties)."""
    backend = resolve_backend(backend)
    base = np.ascontiguousarray(points, dtype=np.float32)
    q = np.asarray(queries)
    if q.ndim == 1:
        q = q[None, :]
    if len(base) > 0 and len(q) > 0:
        if backend == "numpy":
            return _numpy_nearest(base, q)
        if backend == "faiss":
            return _faiss_nearest(base, q)
    return knn(points, queries, len(points), backend)[0][:, 0]


def knn(
    points: np.ndarray, queries: np.ndarray, k: int, backend: str = "numpy"
) -> tuple[np.ndarray, np.ndarray]:
    """``(rows (Q, k') intp, l2 (Q, k') f64)`` with ``k' = min(k, N)``."""
    backend = resolve_backend(backend)
    base = np.ascontiguousarray(points, dtype=np.float32)
    q = np.asarray(queries)
    if q.ndim == 1:
        q = q[None, :]
    k = min(int(k), len(base))
    if k <= 0 or len(q) == 0:
        return np.empty((len(q), max(k, 0)), dtype=np.intp), np.empty((len(q), max(k, 0)))
    return {"numpy": _numpy, "cupy": _cupy, "faiss": _faiss}[backend](base, q, k)


def _stable_topk_rows(values: np.ndarray, k: int) -> np.ndarray:
    """``np.argsort(values, axis=1, kind="stable")[:, :k]`` of a 2-D array, without the full sort.

    Per row, the entries below the k-th smallest value and the lowest-column entries tied
    with it are selected, then ordered by (value, column). A row whose k-th smallest value
    is NaN takes the full sort.
    """
    n, m = values.shape
    k = min(int(k), m)
    if k <= 0 or n == 0:
        return np.empty((n, max(k, 0)), dtype=np.intp)
    if k == m:
        return np.argsort(values, axis=1, kind="stable")
    kth = np.partition(values, k - 1, axis=1)[:, k - 1:k]
    take = values <= kth
    tied = np.count_nonzero(take, axis=1) > k  # more ties with the k-th value than slots
    if tied.any():
        sub = values[tied]
        equal = sub == kth[tied]
        need = k - np.count_nonzero(sub < kth[tied], axis=1)
        take[tied] = (sub < kth[tied]) | (equal & (np.cumsum(equal, axis=1) <= need[:, None]))
    nan = np.isnan(kth[:, 0])  # nothing compares with NaN: such a row selects nothing
    cols = np.zeros((n, k), dtype=np.intp)
    cols[~nan] = np.nonzero(take)[1].reshape(-1, k)
    picked = np.take_along_axis(values, cols, axis=1)
    out = np.take_along_axis(cols, np.argsort(picked, axis=1, kind="stable"), axis=1)
    if nan.any():
        out[nan] = np.argsort(values[nan], axis=1, kind="stable")[:, :k]
    return out


def candidate_blocks(points: np.ndarray, queries: np.ndarray, k: int, kernel: type):
    """Candidate rows of a k-d tree search, for an exact rescoring by another kernel.

    Yields ``(query_rows (t,), rows (t, m) intp)``, together covering every query once.
    ``rows`` lists, ascending with ``len(points)`` padding at the end, every point row
    whose float64 L2 distance to the query is at most ``(1 + rel) · r_k + abs``, ``r_k``
    the query's k-th smallest tree distance. ``kernel`` is the float type (``np.float32``
    or ``np.float64``) of the rescoring L2 kernel: differences, squares and a sum of
    ``d`` terms in any order are within a relative ``(d + 2) · eps / 2`` of the exact
    distance, and ``rel`` is eight times that bound (``abs`` covers underflowed squares).
    So the k nearest rows under the kernel, and every row tied with the k-th, are among
    the candidates. Inputs must pass :func:`tree_applies`; ``1 <= k <= len(points)``.
    """
    from scipy.spatial import cKDTree

    base = np.asarray(points, dtype=np.float64)
    q = np.asarray(queries, dtype=np.float64)
    n = len(base)
    eps = float(np.finfo(kernel).eps)
    rel = 4.0 * (base.shape[1] + 2) * eps
    absolute = _UNDERFLOW_MARGIN[np.dtype(kernel)]
    tree = cKDTree(base)
    todo = np.arange(len(q))
    width = min(n, k + 1 + k // 8)  # one past k shows whether the margin holds more
    while todo.size:
        dist, found = tree.query(q[todo], k=list(range(1, width + 1)))
        inside = dist <= (dist[:, k - 1] * (1.0 + rel) + absolute)[:, None]
        done = ~inside[:, -1] if width < n else np.ones(len(todo), dtype=bool)
        if done.any():
            yield todo[done], np.sort(np.where(inside[done], found[done], n), axis=1)
        todo = todo[~done]
        width = min(n, 4 * width)


def distinct_rows(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(first, inverse)``: the first row of every distinct (bytewise) row, in row order,
    and each row's position in ``first``. Identical rows give identical distances under
    any elementwise kernel."""
    a = np.ascontiguousarray(values).reshape(len(values), -1)
    keys = a.view(np.dtype((np.void, a.dtype.itemsize * max(1, a.shape[1]))))
    _, first, inverse = np.unique(keys.ravel(), return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(first), dtype=np.intp)
    rank[order] = np.arange(len(first))
    return first[order], rank[inverse.reshape(-1)]


def tree_applies(*arrays: np.ndarray) -> bool:
    """Whether k-d tree candidates apply (and pay off): non-empty 2-D arrays of at most
    ``_TREE_MAX_DIMS`` columns, with finite values far from overflow in float32 squares."""
    return all(a.ndim == 2 and 0 < a.shape[1] <= _TREE_MAX_DIMS and a.size > 0
               and np.isfinite(a).all() and float(np.abs(a).max()) < _CANDIDATE_MAX_ABS
               for a in arrays)


def stable_self_knn(values: np.ndarray, k: int) -> np.ndarray:
    """``(N, min(k, N))`` nearest rows of every row of ``values`` among all rows, itself included.

    Exactly ``np.argsort(D, axis=1, kind="stable")[:, :k]`` for the float64 distances
    ``D = sqrt(einsum("ijk,ijk->ij", diff, diff))``, ``diff = v[:, None] - v[None]``.
    A k-d tree proposes, per query, every row within ``(1 + rel) · r_k + abs`` of it
    (``r_k`` its k-th tree distance), a superset of the k nearest rows under ``D`` and of
    the rows tied with the k-th; the candidates are rescored with that arithmetic and
    ranked by (distance, row). Identical rows have identical distance rows, so each
    distinct row is queried once. Small or non-finite inputs score every pair.
    """
    values = np.ascontiguousarray(values, dtype=np.float64)
    n = len(values)
    k = min(int(k), n)
    if k <= 0:
        return np.empty((n, 0), dtype=np.intp)
    if n <= _SELF_KNN_DENSE_ROWS or not tree_applies(values):
        return _brute_self_knn(values, k)
    first, inverse = distinct_rows(values)
    queries = values[first]
    ranked = np.empty((len(queries), k), dtype=np.intp)
    for done, rows in candidate_blocks(values, queries, k, np.float64):
        valid = rows < n
        query = np.broadcast_to(done[:, None], rows.shape)[valid]
        diff = queries[query] - values[rows[valid]]
        distance = np.full(rows.shape, np.inf)
        distance[valid] = np.sqrt(np.einsum("ijk,ijk->ij", diff[None], diff[None]))[0]
        ranked[done] = np.take_along_axis(rows, _stable_topk_rows(distance, k), axis=1)
    return ranked[inverse]


def _brute_self_knn(values: np.ndarray, k: int) -> np.ndarray:
    n = len(values)
    out = np.empty((n, k), dtype=np.intp)
    step = max(1, _SELF_KNN_WORKSPACE_BYTES // max(1, values.size * 8))
    for start in range(0, n, step):
        diff = values[start:start + step, None, :] - values[None, :, :]
        distance = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        out[start:start + step] = _stable_topk_rows(distance, k)
    return out


# Absolute candidate margin: distances whose squares underflow, per kernel type.
_UNDERFLOW_MARGIN = {np.dtype(np.float32): 1e-15, np.dtype(np.float64): 1e-140}
_SELF_KNN_WORKSPACE_BYTES = 32 * 1024 * 1024
_SELF_KNN_DENSE_ROWS = 512  # up to this many rows, every pair is scored (faster)
_CANDIDATE_MAX_ABS = 1e15
_TREE_MAX_DIMS = 16


def _chunk_rows(base: np.ndarray) -> int:
    return max(1, _DISTANCE_WORKSPACE_BYTES // max(1, base.size * 8))


def _numpy(base: np.ndarray, queries: np.ndarray, k: int):
    base64 = base.astype(np.float64)
    q = np.asarray(queries, dtype=np.float64)
    rows = np.empty((len(q), k), dtype=np.intp)
    dist = np.empty((len(q), k), dtype=np.float64)
    step = _chunk_rows(base)
    for start in range(0, len(q), step):
        diff = base64[None, :, :] - q[start:start + step, None, :]
        squared = np.einsum("qnd,qnd->qn", diff, diff)
        order = np.argsort(squared, axis=1, kind="stable")[:, :k]
        rows[start:start + step] = order
        dist[start:start + step] = np.sqrt(np.take_along_axis(squared, order, axis=1))
    return rows, dist


def _numpy_nearest(base: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """``_numpy(base, queries, len(base))[0][:, 0]``: the first minimum of the same distances."""
    base64 = base.astype(np.float64)
    q = np.asarray(queries, dtype=np.float64)
    rows = np.empty(len(q), dtype=np.intp)
    step = _chunk_rows(base)
    for start in range(0, len(q), step):
        diff = base64[None, :, :] - q[start:start + step, None, :]
        squared = np.einsum("qnd,qnd->qn", diff, diff)
        rows[start:start + step] = np.argmin(squared, axis=1)
        nan = np.isnan(squared).any(axis=1)
        if nan.any():  # argsort ranks NaN last, argmin first
            rows[start:start + step][nan] = np.argsort(squared[nan], axis=1, kind="stable")[:, 0]
    return rows


def _faiss_nearest(base: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Lowest row at the smallest FAISS ``IndexFlatL2`` distance, per query.

    Queries go in batches below FAISS's BLAS threshold, so every distance is the direct
    float32 sum of squared differences rather than the norm expansion used for large
    batches, which loses precision on nearby points. For sparse task inputs (fewer than
    20 rows) this is exactly ``_faiss(base, queries, len(base))[0][:, 0]``. A query whose
    nearest distance is tied with its last returned neighbor is searched again with more
    neighbors until the tie is enclosed.
    """
    import faiss

    index = faiss.IndexFlatL2(base.shape[1])
    index.add(base)
    q = np.ascontiguousarray(queries, dtype=np.float32)
    step = max(1, int(faiss.cvar.distance_compute_blas_threshold) - 1)
    return np.concatenate([_faiss_nearest_batch(index, len(base), q[start:start + step])
                           for start in range(0, len(q), step)])


def _faiss_nearest_batch(index, n: int, q: np.ndarray) -> np.ndarray:
    k = min(2, n)
    squared, found = index.search(q, k)
    rows = found[:, 0].astype(np.intp)
    tied = np.flatnonzero(~(squared[:, k - 1] > squared[:, 0]))  # also NaN
    while True:
        if k == n:
            open_rows = np.empty(0, dtype=np.intp)
        else:
            open_rows = tied[~(squared[tied, k - 1] > squared[tied, 0])]
        for row in np.setdiff1d(tied, open_rows, assume_unique=True):
            order = np.lexsort((found[row].astype(np.int64), squared[row].astype(np.float64)))
            rows[row] = int(found[row][order[0]])
        if open_rows.size == 0:
            return rows
        tied = open_rows
        k = min(n, 8 * k)
        squared, found = index.search(q, k)


def _cupy(base: np.ndarray, queries: np.ndarray, k: int):
    import cupy as cp

    base64 = cp.asarray(base, dtype=cp.float64)
    q = np.asarray(queries, dtype=np.float64)
    rows = np.empty((len(q), k), dtype=np.intp)
    dist = np.empty((len(q), k), dtype=np.float64)
    step = _chunk_rows(base)
    for start in range(0, len(q), step):
        chunk = cp.asarray(q[start:start + step], dtype=cp.float64)
        diff = base64[None, :, :] - chunk[:, None, :]
        squared = cp.einsum("qnd,qnd->qn", diff, diff)
        order = cp.argsort(squared, axis=1, kind="stable")[:, :k]
        rows[start:start + step] = cp.asnumpy(order).astype(np.intp, copy=False)
        dist[start:start + step] = cp.asnumpy(cp.sqrt(cp.take_along_axis(squared, order, axis=1)))
    return rows, dist


def _faiss(base: np.ndarray, queries: np.ndarray, k: int):
    import faiss

    index = faiss.IndexFlatL2(base.shape[1])
    index.add(base)
    q = np.ascontiguousarray(queries, dtype=np.float32)
    found_squared, found_rows = index.search(q, k)
    rows = np.empty((len(q), k), dtype=np.intp)
    dist = np.empty((len(q), k), dtype=np.float64)

    def keep_k(row: int, cand_rows: np.ndarray, cand_squared: np.ndarray) -> None:
        order = np.lexsort((cand_rows, cand_squared))[:k]
        rows[row] = cand_rows[order]
        dist[row] = np.sqrt(np.maximum(cand_squared[order], 0.0), dtype=np.float64)

    if k == len(base):
        for row in range(len(q)):
            keep_k(row, found_rows[row].astype(np.int64), found_squared[row].astype(np.float64))
        return rows, dist

    # Every point within the k-th distance is a candidate, so ties at the boundary resolve
    # by row index instead of FAISS heap order.
    radii = np.nextafter(np.asarray(found_squared[:, k - 1], dtype=np.float32),
                         np.float32(np.inf), dtype=np.float32)
    for batch in range(0, len(q), _FAISS_RANGE_BATCH):
        stop = min(len(q), batch + _FAISS_RANGE_BATCH)
        limits, range_squared, range_rows = index.range_search(
            q[batch:stop], float(np.max(radii[batch:stop])))
        for local, row in enumerate(range(batch, stop)):
            lo, hi = int(limits[local]), int(limits[local + 1])
            cand_rows = np.asarray(range_rows[lo:hi], dtype=np.int64)
            cand_squared = np.asarray(range_squared[lo:hi], dtype=np.float64)
            inside = cand_squared < float(radii[row])
            # The ordinary top-k is always included, also when the radius rounds back.
            cand_rows = np.concatenate([cand_rows[inside], found_rows[row].astype(np.int64)])
            cand_squared = np.concatenate(
                [cand_squared[inside], found_squared[row].astype(np.float64)])
            unique: dict[int, float] = {}
            for r, s in zip(cand_rows.tolist(), cand_squared.tolist()):
                unique[r] = min(unique.get(r, float("inf")), s)
            keep_k(row, np.fromiter(unique.keys(), dtype=np.int64, count=len(unique)),
                   np.fromiter(unique.values(), dtype=np.float64, count=len(unique)))
    return rows, dist
