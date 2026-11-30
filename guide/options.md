# RecPo options

The main sensor experiment uses the defaults below, including open-loop execution.

| Option | Default | Alternatives |
|---|---|---|
| `salience` | `"dominant"` view per candidate skill | `"uniform"` over all active views |
| `compatibility` | `"signature"`, view-change signatures | `"effects"`, every matched effect |
| `path_search` | `"beam"` over endpoint paths | `"local"`, descending support |
| `covering_order` | `True`, observed-adjacency reordering | `False` |
| `cosine_gate` | `"threshold_0p10"`, drop candidates whose support is below 0.10 | `"threshold_0p00"`, drop candidates with negative support; `"disabled"` |
| `graph_clustering` | DBSCAN (eps 0.1, min_samples 20) | `"epsilon_connectivity"`, `"silhouette_partition"`, `"vision_manifold"` for camera embeddings |
| `execution` | `"open_loop"`, one chain skill per step | `"gated"` checks skill-bearing active views. `"gated_all_views"` checks all active views. Both allow one local rematerialization per failed gate and then advance if the retry fails. |
| `nn_backend` | `"auto"`: `"faiss"` if installed, else `"numpy"` | `"numpy"` (float64), `"faiss"` (exact float32 `IndexFlatL2`); both gave identical decisions on the sensor configurations |

Options are keyword arguments of `RecPo(procedure, **options)`. In an experiment config they go in the method's entry, for example `RecPo: {salience: uniform}`.

SC applies RecPo's task-query abstraction with the same criteria (signature compatibility and support gate 0.10) on its own evidence, and takes `graph_clustering` and `nn_backend`. SR and SSR take `nn_backend` and their retrieval sizes (`candidate_topk`; SSR also `max_depth`, `beam_width`, `window` and the cost weights, see `recpo/methods/baselines/ssr.py`). Both also take `goal_rule` (default `next`: a monotone pointer just past the route frame nearest the observation; SSR scores `window` frames from it; a `module:Class` rule takes `goal_options`). See `recpo/methods/baselines/_goals.py`.

## Kitchen start and endpoint variation

Use `--kitchen-noise-mode bounded` with `python -m experiments.run`, or set
`kitchen_noise_mode: bounded` at the top level of an experiment YAML. A direct
Kitchen server client can send `"noise_mode": "bounded"` in `configure`.
The experiment default is `standard`. Bounded runs use a separate default
results directory with the suffix `_bounded`.

On reset, every object's coordinates are sampled near the initial configuration.
A successful interaction samples only its object's coordinates near the forward
goal or reverse initial configuration. For scalar joints, the sampler centers
on the closest legal configuration and draws uniformly within joint limits.
The per-coordinate half-width is the smaller of 1% of joint travel and
`0.005 / sqrt(number of object coordinates)`. For the kettle, translation
varies by at most 5 mm in Euclidean distance and the reference orientation is
normalized. Ordered reward uses the usual observed distance threshold of 0.3.
Robot poses still come from the demonstration pool. The seed controls physical
state sampling, while sensor readings have independent noise.
In this mode the fixed bounds replace Gaussian endpoint noise. Setting
`deterministic: true` in the server request disables both start and endpoint variation.
