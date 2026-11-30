# RecPo

Code for **Reconfiguring Procedural Knowledge for Compositional Robot Skill Adaptation** ([NeurIPS 2026](https://neurips.cc/virtual/2026/poster/153621)).

[Project page](https://l2dulgi.github.io/RecPo/) · [Paper (PDF)](https://arxiv.org/pdf/2611.22174) · [arXiv](https://arxiv.org/abs/2611.22174) · [OpenReview](https://openreview.net/forum?id=K1mT5TrRq3)

https://github.com/user-attachments/assets/0a01bf48-65e7-4a9f-a53e-4fff1b98cb79

RecPo builds a Procedure Knowledge Base from skill demonstrations and materializes a new
task into a skill chain. The task is given only as a few sparse observations. RecPo
needs no language command and no complete intermediate action sequence.

- The **knowledge base** describes what can be done. It stores observed state changes
  of each skill within each supplied view.
- The **task** describes what should be done. It is a short sequence of target
  observations. Missing intermediate observations are normal input.
- **Views** are subsets of observation dimensions, such as one object's state or one
  camera's embedding. RecPo matches evidence inside each view and then composes the
  results. View keys are opaque. The method never reads meaning from a key's name.

This repository serves three uses. You can read the method next to the paper. You can
reproduce the paper's sensor experiments on Franka Kitchen. You can move the RecPo module into
your own environment without the simulator.

## Quick start

```bash
pip install -e .
python examples/minimal_recpo.py
```

The example runs on CPU in a few seconds. Three switches each own one observation
dimension, and each switch is a view. Demonstrations flip the switches in four of the six
possible orders. The task gives only two observations, all switches off and then all on.
RecPo outputs the chain `['b', 'a', 'c']` and executes it to `[1. 1. 1.]`.

## From the paper to the code

The method has two stages, as in the paper's Methods section. Each module docstring
names the paper symbols it implements.

| Paper | Code |
|---|---|
| Procedure and task specifications φ_Ω, φ_τ | `recpo/specs.py`, `recpo/methods/recpo/specification.py` |
| **Procedure Knowledge Base** K_Ω | `recpo/methods/recpo/procedure_kb/` |
| ├ procedure substrate: skill-transition graphs G_v | `procedure_kb/substrate.py`, `recpo/utils/clustering.py` |
| ├ salience marks and skill-view predictivity | `procedure_kb/salience.py` |
| └ skill evidence: effects, view-change signatures | `procedure_kb/skill_evidence.py` |
| **Task Materialization** | `recpo/methods/recpo/materialization/` |
| ├ task-query abstraction | `materialization/query_abstraction.py` |
| ├ segment binding and support score | `materialization/segment_binding.py`, `segment.py` |
| ├ path operator over skill endpoints | `materialization/path_operator.py` |
| └ composition into one executable chain | `materialization/composition.py` |
| RecPo as a policy (build once, materialize, execute) | `recpo/methods/recpo/policy.py` |
| Comparison methods SR, SSR, SC | `recpo/methods/baselines/` (`sr.py`, `ssr.py`, `sc.py`) |

## Repository layout

```
recpo/                  the method layer, no simulator dependency
├── specs.py            ProcedureSpec (demonstrations + views), TaskSpec (task demonstration)
├── interface.py        the Method / Materialized / Plan contract every method follows
├── utils/              exact nearest neighbours, endpoint partitions
└── methods/            recpo/ (RecPo), baselines/ (SC, SR, SSR)
kitchen/                Franka Kitchen environment served over a socket
experiments/            the only place that joins kitchen and recpo
├── configs/            main/ and appendix/ experiment YAMLs, views/ view definitions
├── visualization/      figure scripts, run after an experiment
└── run.py              grid runner
examples/               RecPo on a toy domain
guide/                  reproducing the paper, RecPo options
docs/                   project page
data/                   demonstrations, task demonstrations, results and figures (not in git)
```

The method and simulator packages are independent. After constructing each method,
the worker checks for simulator imports and allows the shared `kitchen.protocol` module.

## Using RecPo in your own project

The package installs NumPy, SciPy, scikit-learn, PyYAML and faiss-cpu.
At runtime, nearest-neighbor search falls back to NumPy if FAISS is unavailable.
You supply three things.

**1. Demonstrations.** Each demonstration is an observation array with one skill label
per step. RecPo segments a demonstration into maximal runs of the same label. Each run
becomes one procedure record (start, end, skill).

```python
from recpo.specs import Demonstration, ProcedureSpec, TaskSpec, View

demo = Demonstration(observations=obs,          # (T, D) float32
                     skills=("open", "open", ..., "pour"))  # length T
```

**2. Views.** A view is a key and the observation dimensions it covers. Use one view per
part of the state whose change you want treated as separate evidence, for example one
per object or one per camera. Views may overlap. Any string can be a key.

```python
views = (View("v0", np.array([0, 1, 2])), View("v1", np.array([3, 4])))
procedure = ProcedureSpec(demonstrations=demos, views=views)
```

**3. A task demonstration.** This is a `(K, D)` float32 array `query` of target observations,
wrapped in a `TaskSpec`. It may be sparse (a few waypoints) or dense (every frame). Its
first row is the current state.

```python
from recpo.methods.recpo import RecPo

method = RecPo(procedure)              # builds the knowledge base once
materialized = method.materialize(TaskSpec(query))
materialized.chain                     # e.g. ("open", "pour")
plan = materialized.new_plan()         # one executor per episode
skill = plan.predict(observation)      # next skill, "noop" when done
```

Execute the predicted skills with your own low-level controllers. The default executor
follows the materialized chain open-loop.

Every method in `recpo/methods/` (SR, SSR, SC, RecPo) has this interface,
`Method(procedure, **options)` and `materialize(task)`, see `recpo/interface.py`.
Protocol variables such as the waypoint gap H stay with the caller.

### What transfers and what to check

The method reads observations, skill labels, and view dimensions. Nothing else is
specific to Kitchen. Check three assumptions before you port it.

- **Segmented demonstrations.** Each demonstration step carries the label of the skill
  being executed.
- **Comparable start and end states.** A skill's effect is the change from its start
  observation to its end observation. This change should be similar across
  demonstrations of the same skill within at least one view.
- **Skill execution.** RecPo outputs skill labels. Executing them is your controller's
  job.

The default endpoint partition is DBSCAN (eps 0.1, min_samples 20), run by cuML on a GPU.
Without cuML or a CUDA device it runs scikit-learn's DBSCAN with a warning; on every point
set of the paper's sensor configurations both give identical labels. `eps` is in the scale
of Kitchen observations; for your own data pass e.g.
`graph_clustering={"name": "epsilon_connectivity", "eps": ...}` as in the example.
`vision_manifold` and `silhouette_partition` with `silhouette_backend="cuml"` need cuML.

All options of `RecPo` and their ablation alternatives: [guide/options.md](guide/options.md).

## Reproducing the paper

The main sensor grid runs from the release checkout with the environments and data
described in [the reproduction guide](guide/reproducing.md).

```bash
python -m experiments.run experiments/configs/main/main_paper.yaml --workers 32 --gpu 0,1
```
