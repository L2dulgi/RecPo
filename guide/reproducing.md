# Reproducing the paper

## Setup

Run the sensor experiments from the release checkout on Linux. The simulator and the methods run in separate processes and separate environments.

```bash
# Kitchen server (Python 3.10, MuJoCo 3.1.6)
conda create -n kitchen python=3.10 && conda activate kitchen
pip install -e ".[kitchen]"

# Methods and runner (Python 3.12, CUDA 12)
conda create -n recpo python=3.12 && conda activate recpo
pip install --extra-index-url https://pypi.nvidia.com -e ".[gpu,figures]"
export RECPO_KITCHEN_PYTHON=$(conda run -n kitchen which python)
```

Extract the companion archive from the release checkout. It provides `data/kb/sensor/length_4/`
and the four task directories under `data/tasks/`.

```bash
tar -xzf ../RecPo_v0.2_sensor_data.tar.gz
```

SHA-256 for `RecPo_v0.2_sensor_data.tar.gz` is
`2e62e581c8777471693efa8fe99625b8bd9e116893d4912481f858db335f7b7a`. The Kitchen scene assets are included under `kitchen/assets`
(Apache-2.0, see `kitchen/NOTICE`).

## Experiments

The canonicalization configuration uses cuML for its silhouette-partition variant.

The sensor experiment configs live in `experiments/configs/main/` and `experiments/configs/appendix/`. Results go to `data/results/<main|appendix>/<name>/`, with one CSV per
cell and the cell means in `summary.csv`. Ordered completion (OC) is the length of the
correct prefix of executed skills divided by the target sequence length.
All four KB sizes use the same length-7 target demonstration. The largest archive
manifest, `baseline_k33`, contains 33 length-4 orderings and is plotted at the paper's K = 32.
A view configuration `[V, s]` in a config names `experiments/configs/views/<views>/v{V}_s{s}.json`,
V supplied views in variant s (for random partitions, the partition seed; the episode seeds are `seeds`). `view_configs` takes a list of pairs or their product `{V: [...], s: [...]}`. A `variants` section runs every method once per variant (for example one view family per overlap ratio), labelled `{method}.{variant}`; a list of variant maps is crossed (DBSCAN eps × min_samples). A view file lists `{"key": ..., "dims": [...]}` entries, or
`"ranges": [[start, stop], ...]` (half-open) in place of `dims`. Cell files are `{label}__{task}__v{V}_s{s}__H{H}.csv`.
A config's `task_spec` sets the task demonstration every method receives: `sparse`
waypoints at each gap H in `gaps` (default), or `dense`, every frame, which has no H and
runs once. Every episode row records `build_ms` (materialization) and `predict_ms` (summed
time inside `plan.predict`).

Where the paper reports time (`main/main_paper.yaml`), the config has a `timing` section. After
the quality grid, the runner repeats exactly the same cells in an isolated timing pass into
`data/results/main/main_paper/timing/cells/`, with the same file names. As in the paper, one
worker and its Kitchen server run on two distinct physical cores, over seeds {0, 1} with 100
rollouts each. The first rollout of each seed is a warmup (`warmup = 1`), leaving 198 timed
episodes per cell. Each timing episode materializes afresh, and `kb_build_ms` records the
shard's procedure loading and initial method construction. The appendix KB preparation
table uses a separate benchmark with five warm builds per condition. `--only quality`
or `--only timing` runs one pass. `--seeds` and `--rollouts` override both passes.

```bash
python -m experiments.run experiments/configs/main/main_paper.yaml --workers 32 --gpu 0,1
python -m experiments.run experiments/configs/main/main_paper.yaml --methods RecPo --only quality --seeds 1 --rollouts 1 --out data/results/quick_check
python -m experiments.visualization.main_paper --time-includes-abstraction  # figures again, from data/results/main/main_paper
```

A config with a `figures` section renders its figures right after the run, so the first
command writes `data/results/main/main_paper/` and `data/figures/main_paper/` together. The
figure script reads both the quality and the timing cells and requires the same cell set in
each. The reported time is abstraction + materialization + predict.

| Config | Experiment | Methods |
|---|---|---|
| `main/main_paper.yaml` | Main paper RQ1/RQ2 figures (waypoint gap H × knowledge-base size × view configuration; RQ1 averages all 196 configurations and RQ2 groups them by H = 1 through 7), appendix `rq1_*`/`rq2_*` tables | SR, SSR, SC, RecPo |
| `appendix/component_factorial.yaml` | Appendix `tab:component-factorial`: candidate-specific mask × observed-bigram reordering, on the main-paper grid | RecPo |
| `appendix/dbscan_sensitivity.yaml` | Appendix `tab:dbscan-sensitivity`: DBSCAN eps × min_samples | RecPo |
| `appendix/canonicalization.yaml` | Appendix `tab:canonicalization-alternatives`: alternative endpoint-partition strategies | RecPo |
| `appendix/view_partitions.yaml` | Fixed main-grid object partitions and random balanced splits with default method settings | SR, SSR, SC, RecPo |
| `appendix/factor_duplicated_views.yaml` | Appendix `tab:factor-duplicated-views`: object-block views with overlap ratio ρ | SR, SSR, SC, RecPo |

For the appendix random-view table (`tab:random-view-partitions`), the reference
column uses the zero-overlap variant of `factor_duplicated_views.yaml` with five
partitions per V. The random column uses the `random` partitions above. Its RecPo row
uses DBSCAN `eps: 0.04`, `min_samples: 5`, and `cosine_gate: threshold_0p10`.
The table reports the mean and sample standard deviation across five partition-seed
means, each averaged over K, V and H.

With these configs, RecPo and SC execute a fixed open-loop chain for each cell.
SR and SSR read the noisy sensor observation at each step. Their decisions can vary
between runs with the same episode seeds.
