"""Run an experiment grid: methods × tasks × view configurations × waypoint gaps H.

    python -m experiments.run experiments/configs/main/main_paper.yaml --workers 32

A view configuration ``[V, s]`` names ``experiments/configs/views/<views>/v{V}_s{s}.json``:
V supplied views, variant s. ``view_configs`` is a list of such pairs or their product
``{V: [...], s: [...]}``. A ``variants`` section runs every method once per
variant (option overrides such as another view family) as ``{method}.{variant}``; a list of
such maps is crossed (e.g. DBSCAN eps × min_samples), and overrides merge into nested options. Method labels that share an environment and procedure spec (task, views,
view configuration, observation, task spec) form a group. A shard is a group, or a near-equal chunk of
one when there would otherwise be fewer than ``4 × workers`` shards. Each shard gets a fresh Kitchen
server, loads the procedure spec once, and runs its labels in turn, each with its own method instance
and its gaps in config order. Every cell opens a fresh connection.
Shards run in parallel, one CPU set each.
Each cell writes one CSV with one row per episode. ``summary.csv`` holds cell means.

Every method is built from the same procedure spec and materializes the same task spec
(:mod:`recpo.specs`). The runner never reads method options. ``task_spec`` (global or per
method) chooses the task demonstration the methods receive:

* ``sparse`` (default): the waypoints at gap H, one cell per H in ``gaps``.
* ``dense``: every frame. It has no H axis, so it runs once, as the cell ``H1``.

RecPo and SC include task-query abstraction in ``build_ms``. The runner records
``abstraction_ms`` separately when a method supplies it and writes zero otherwise.
``materialize_ms`` measures the whole ``materialize`` call and ``predict_ms`` sums
time inside ``plan.predict`` across the episode.
``n_replans`` and ``n_gate_failures`` count a gated plan's rematerializations and failed gate checks.
The last two task frame indices supply the CSV metadata ``last_start_t`` and ``goal_t``.

Figures. A config with a ``figures`` section, e.g. ``figures: {script: main_paper,
time_includes_abstraction: true}``, renders ``experiments.visualization.<script>`` from the
results after the run (skipped with ``--only quality``) into ``data/figures`` (or
``<out>/figures`` with ``--out`` or bounded Kitchen noise).

Timing. A config with a ``timing`` section, e.g.
``timing: {seeds: [0, 1], rollouts: 100, warmup_rollouts: 1, workers: 1}``, gets a second,
isolated pass over exactly the same cells into ``<out>/timing/cells/`` with the same file
names, one shard per method label, task and view configuration. Each timing episode materializes afresh (the knowledge
base is built once per shard and reused), so ``build_ms`` is measured per episode. The
first ``warmup_rollouts`` of each seed are flagged ``warmup = 1``. Each timing worker and
its Kitchen server are pinned to one distinct physical core each (highest cores first, SMT
siblings left idle), with one numerical thread. Rows also carry ``kb_build_ms``, the
shard's one-time procedure-spec loading and method construction.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["algo", "stride", "seed", "rollout", "last_start_t", "goal_t", "chain_len",
           "ord_sr", "prefix", "full_task", "sub_sr", "build_ms", "predict_calls",
           "n_replans", "replan_total_ms", "view_count", "view_seed", "predict_ms",
           "abstraction_ms", "materialize_ms", "n_gate_failures"]
TIMING_COLUMNS = COLUMNS + ["warmup", "kb_build_ms"]
TASK_SPECS = ("sparse", "dense")


# ── grid expansion ──────────────────────────────────────────────────


def results_name(config: Path) -> Path:
    """``main/main_paper`` for ``experiments/configs/main/main_paper.yaml``; the stem elsewhere."""
    try:
        return config.resolve().relative_to(ROOT / "experiments/configs").with_suffix("")
    except ValueError:
        return Path(config.stem)


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg.setdefault("seeds", list(range(10)))
    cfg.setdefault("rollouts", 100)
    return cfg


def view_config_list(spec) -> list[list[int]]:
    """``[[V, s], ...]`` as written, or the product ``{V: [...], s: [...]}`` (V outer)."""
    if isinstance(spec, dict):
        return [[v, s] for v in spec["V"] for s in spec["s"]]
    return [list(pair) for pair in spec]


def merged(base: dict, overrides: dict) -> dict:
    """``base`` with ``overrides`` applied, nested dicts merged key by key."""
    out = dict(base)
    for key, value in (overrides or {}).items():
        out[key] = merged(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def method_specs(cfg: dict) -> list[tuple[str, dict]]:
    """``(label, options)`` per run label: ``methods``, or ``variants`` × ``methods``.

    ``variants`` maps a name to option overrides, or is a list of such maps whose product is
    taken (first map outermost, names joined with "."). Every method runs once per variant as
    ``{method label}.{variant}``, variants outer; overrides merge into nested option dicts.
    """
    methods = [(label, {"method": label, **(spec or {})}) for label, spec in cfg["methods"].items()]
    axes = cfg.get("variants")
    if axes is None:
        return methods
    variants = [("", {})]
    for axis in axes if isinstance(axes, list) else [axes]:
        variants = [(f"{name}.{key}" if name else key, merged(spec, extra or {}))
                    for name, spec in variants for key, extra in axis.items()]
    return [(f"{label}.{name}", merged(spec, overrides))
            for name, overrides in variants for label, spec in methods]


def expand(cfg: dict, labels: list[str] | None) -> list[dict]:
    noise_mode = cfg.get("kitchen_noise_mode", "standard")
    if noise_mode not in ("standard", "bounded"):
        raise ValueError(f"unknown kitchen_noise_mode {noise_mode!r}")
    jobs = []
    for label, spec in method_specs(cfg):
        if labels and label not in labels and label.split(".")[0] not in labels:
            continue
        spec = dict(spec)
        name = spec.pop("method", label)
        family = spec.pop("views", cfg["views"])
        view_configs = view_config_list(spec.pop("view_configs", cfg["view_configs"]))
        observation = spec.pop("observation", cfg.get("observation", "sensor"))
        if observation != "sensor":
            raise ValueError(f"this release supports sensor observations, got {observation!r}")
        task_spec = spec.pop("task_spec", cfg.get("task_spec", "sparse"))
        if task_spec not in TASK_SPECS:
            raise ValueError(f"unknown task_spec {task_spec!r}")
        gaps = list(cfg["gaps"]) if task_spec == "sparse" else [1]
        for task in cfg["tasks"]:
            for v, vs in view_configs:
                jobs.append({"label": label, "method": name, "options": spec, "task": task,
                             "kitchen_noise_mode": noise_mode, "views": family, "view": [int(v), int(vs)],
                             "task_spec": task_spec, "gaps": gaps, "seeds": list(cfg["seeds"]),
                             "rollouts": int(cfg["rollouts"]), "observation": observation})
    return jobs


def group_key(job: dict) -> tuple:
    """Everything that fixes a shard's environment and procedure spec."""
    return (job["task"], job["views"], tuple(job["view"]), job["observation"], job["task_spec"])


def shards(jobs: list[dict], min_shards: int) -> list[list[dict]]:
    """Group jobs by :func:`group_key`, splitting each group into near-equal chunks
    until there are at least ``min_shards`` shards (or every shard holds one job)."""
    groups: dict[tuple, list[dict]] = {}
    for job in jobs:
        groups.setdefault(group_key(job), []).append(job)
    parts = -(-min_shards // max(len(groups), 1))
    out = []
    for group in groups.values():
        n = min(parts, len(group))
        out += [group[len(group) * i // n:len(group) * (i + 1) // n] for i in range(n)]
    return out


def cell_path(out: Path, job: dict, gap: int) -> Path:
    v, vs = job["view"]
    return out / "cells" / f"{job['label']}__{job['task']}__v{v}_s{vs}__H{gap}.csv"


# ── one shard (worker process) ──────────────────────────────────────


def build_task_spec(query, kind: str, gap: int):
    """Return the task observations and the frame indices used for CSV metadata.

    Sparse input uses the waypoints at gap H. Dense input uses every observation
    and records the supplied boundary indices as metadata.
    """
    from recpo.specs import TaskSpec

    if kind == "dense":
        return TaskSpec(query["dense"]), query["boundaries"].tolist()
    return TaskSpec(query[f"sparse_H{gap}"]), query[f"frames_H{gap}"].tolist()


def run_shard(jobs: list[dict], port: int, out: Path) -> None:
    """Run jobs that share :func:`group_key` against one server and one procedure spec."""
    from recpo.specs import load_procedure_spec, load_views
    from recpo.methods import method_class

    first = jobs[0]
    task_dir = ROOT / "data/tasks" / first["task"]
    task = json.loads((task_dir / "task.json").read_text())
    query = np.load(task_dir / "query.npz")
    v, vs = first["view"]
    views = load_views(ROOT / "experiments/configs/views" / first["views"] / f"v{v}_s{vs}.json")
    if len(views) != v:
        raise ValueError(f"{first['views']}/v{v}_s{vs}.json holds {len(views)} views, not {v}")
    kb = task["knowledge_base"]
    started = time.perf_counter()
    procedure = load_procedure_spec([ROOT / "data" / f for f in kb["files"]], views,
                                    max_per_file=kb.get("max_demos_per_file"))
    load_ms = (time.perf_counter() - started) * 1000.0
    for job in jobs:
        started = time.perf_counter()
        method = method_class(job["method"])(procedure, **job["options"])
        kb_build_ms = load_ms + (time.perf_counter() - started) * 1000.0
        leaked = sorted(m for m in sys.modules
                        if m.startswith("kitchen") and m not in {"kitchen", "kitchen.protocol"})
        if leaked:
            raise RuntimeError(f"method layer imported environment modules: {leaked}")
        for gap in job["gaps"]:
            run_cell(job, gap, port, out, task, query, method, kb_build_ms)


def timed_materialize(method, spec):
    """The materialized task and the wall-clock ms of the whole ``materialize`` call."""
    started = time.perf_counter()
    materialized = method.materialize(spec)
    return materialized, (time.perf_counter() - started) * 1000.0


def run_cell(job, gap, port, out, task, query, method, kb_build_ms) -> None:
    """One cell: a fresh connection and episode runner, as if the shard held only this cell."""
    from experiments.client import KitchenClient
    from experiments.rollout import CellRunner

    v, vs = job["view"]
    timing = job.get("timing")  # None in the quality pass
    spec, frames = build_task_spec(query, job.get("task_spec", "sparse"), gap)
    materialized, materialize_ms = timed_materialize(method, spec)
    goal_t = int(frames[-1])
    last_start_t = int(frames[-2]) if len(frames) >= 2 else goal_t
    client = KitchenClient(port=port, noise_mode=job.get("kitchen_noise_mode", "standard"))
    runner = CellRunner(client, task["env_task"])
    rows = []
    try:
        for seed in job["seeds"]:
            for rollout in range(job["rollouts"]):
                if timing is not None:  # re-measure materialization every episode
                    materialized, materialize_ms = timed_materialize(method, spec)
                ep = runner.episode(materialized.new_plan(), seed=seed, rollout=rollout)
                row = {
                    "algo": job["label"], "stride": gap, "seed": seed, "rollout": rollout,
                    "last_start_t": last_start_t, "goal_t": goal_t,
                    "chain_len": int(materialized.chain_len),
                    "ord_sr": ep.ordered_completion, "prefix": ep.prefix,
                    "full_task": int(ep.full_task), "sub_sr": ep.subtask_success,
                    "build_ms": float(materialized.build_ms), "predict_calls": ep.predict_calls,
                    "n_replans": int(ep.info.get("n_replans", 0)),
                    "replan_total_ms": float(ep.info.get("replan_total_ms", 0.0)),
                    "view_count": v, "view_seed": vs, "predict_ms": ep.predict_ms,
                    "abstraction_ms": float(getattr(materialized, "abstraction_ms", 0.0)),
                    "materialize_ms": materialize_ms,
                    "n_gate_failures": int(ep.info.get("n_gate_failures", 0)),
                }
                if timing is not None:
                    row["warmup"] = int(rollout < timing["warmup_rollouts"])
                    row["kb_build_ms"] = kb_build_ms
                rows.append(row)
    finally:
        client.close()
    path = cell_path(out, job, gap)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS if timing is None else TIMING_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


# ── orchestration ───────────────────────────────────────────────────


def _environment(gpu: str) -> dict:
    env = dict(os.environ)
    env.update(PYTHONHASHSEED="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", MUJOCO_GL="egl",
               CUDA_VISIBLE_DEVICES=gpu, MUJOCO_EGL_DEVICE_ID="0", PYTHONPATH=str(ROOT))
    return env


def _wait_for_port(port: int, server: subprocess.Popen, timeout: float = 120.0) -> None:
    deadline = time.monotonic() + timeout
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"Kitchen server on port {port} exited")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Kitchen server on port {port} did not start")
            time.sleep(0.1)


def physical_cores() -> list[int]:
    """One CPU per physical core available to this process, highest core first."""
    cpus = os.sched_getaffinity(0)
    cores = set()
    for cpu in cpus:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        siblings = set()
        for part in path.read_text().strip().split(","):
            lo, _, hi = part.partition("-")
            siblings.update(range(int(lo), int(hi or lo) + 1))
        if siblings <= cpus:
            cores.add(min(siblings))
    return sorted(cores, reverse=True)


def isolated_pins(workers: int) -> list[tuple[str, str]]:
    """Per slot (server CPU, worker CPU), each on its own physical core."""
    cores = physical_cores()
    if 2 * workers > len(cores):
        raise ValueError(f"{workers} isolated timing workers need {2 * workers} physical cores, "
                         f"{len(cores)} available")
    return [(str(cores[2 * i]), str(cores[2 * i + 1])) for i in range(workers)]


def run_grid(cfg: dict, shards: list[list[dict]], out: Path, *, workers: int, base_port: int,
             kitchen_python: str, gpu: str, isolated: bool = False) -> None:
    """``isolated`` pins each slot's server and worker to two distinct physical cores;
    otherwise a slot's server and worker share every ``workers``-th CPU."""
    slots = list(range(workers))
    lock = threading.Lock()
    cpus = sorted(os.sched_getaffinity(0))
    if isolated:
        pins = isolated_pins(workers)
    else:
        pins = [(",".join(map(str, cpus[i::workers])),) * 2 for i in range(workers)]
    gpus = gpu.split(",")  # shard slots take the listed devices in turn
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    done = [0]

    def execute(index: int) -> None:
        shard = shards[index]
        with lock:
            slot = slots.pop()
        port = base_port + slot
        server_pin = ["taskset", "-c", pins[slot][0]]
        worker_pin = ["taskset", "-c", pins[slot][1]]
        env = _environment(gpus[slot % len(gpus)])
        job_file = out / "jobs" / f"{index:05d}.json"
        job_file.write_text(json.dumps(shard))
        log = out / "jobs" / f"{index:05d}.log"
        server = None
        try:
            with log.open("w") as handle:
                server = subprocess.Popen(
                    server_pin + [kitchen_python, "-m", "kitchen.server", "--host", "127.0.0.1",
                           "--port", str(port)], cwd=ROOT, env=env, stdout=handle,
                    stderr=subprocess.STDOUT)
                _wait_for_port(port, server)
                worker = subprocess.run(
                    worker_pin + [sys.executable, "-m", "experiments.run", "--worker", str(job_file),
                           "--port", str(port), "--out", str(out)],
                    cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
            if worker.returncode:
                raise RuntimeError(f"shard {index} failed, see {log}")
        finally:
            if server is not None and server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
            with lock:
                slots.append(slot)
                done[0] += 1
                more = f" +{len(shard) - 1}" if len(shard) > 1 else ""
                print(f"[{done[0]}/{len(shards)}] {shard[0]['label']}{more} {shard[0]['task']} "
                      f"{shard[0]['view']}", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        for future in [pool.submit(execute, i) for i in range(len(shards))]:
            future.result()


def summarize(out: Path) -> dict[str, float]:
    rows = []
    for path in sorted((out / "cells").glob("*.csv")):
        with path.open() as f:
            episodes = list(csv.DictReader(f))
        label, task, view, gap = path.stem.split("__")
        rows.append({"algo": label, "task": task, "view": view, "H": gap[1:],
                     "episodes": len(episodes),
                     "oc": float(np.mean([float(e["ord_sr"]) for e in episodes])),
                     "subtask_success": float(np.mean([float(e["sub_sr"]) for e in episodes])),
                     "full_task": float(np.mean([float(e["full_task"]) for e in episodes]))})
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    means: dict[str, list[float]] = {}
    for row in rows:
        means.setdefault(row["algo"], []).append(row["oc"])
    return {label: 100.0 * float(np.mean(v)) for label, v in means.items()}


def summarize_timing(out: Path) -> dict[str, float]:
    """Cell means of the timed (non-warmup) episodes; returns build + predict ms per label.

    ``time_ms`` is build + predict. ``time_with_abstraction_ms`` also includes any
    separately reported abstraction interval. Cells written before ``abstraction_ms`` and
    ``materialize_ms`` were recorded leave those columns empty.
    """
    rows = []
    for path in sorted((out / "cells").glob("*.csv")):
        with path.open() as f:
            timed = [e for e in csv.DictReader(f) if int(e["warmup"]) == 0]
        label, task, view, gap = path.stem.split("__")
        build = float(np.mean([float(e["build_ms"]) for e in timed]))
        predict = float(np.mean([float(e["predict_ms"]) for e in timed]))
        abstraction = _mean_column(timed, "abstraction_ms")
        rows.append({"algo": label, "task": task, "view": view, "H": gap[1:],
                     "timed_episodes": len(timed), "build_ms": build, "predict_ms": predict,
                     "time_ms": build + predict, "kb_build_ms": float(timed[0]["kb_build_ms"]),
                     "abstraction_ms": abstraction,
                     "materialize_ms": _mean_column(timed, "materialize_ms"),
                     "time_with_abstraction_ms": ("" if abstraction == ""
                                                  else abstraction + build + predict)})
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    means: dict[str, list[float]] = {}
    for row in rows:
        means.setdefault(row["algo"], []).append(row["time_ms"])
    return {label: float(np.mean(v)) for label, v in means.items()}


def _mean_column(episodes: list[dict], column: str) -> float | str:
    """Mean of ``column``, or ``""`` when the cell predates the column."""
    if not episodes or column not in episodes[0]:
        return ""
    return float(np.mean([float(e[column]) for e in episodes]))


def timing_jobs(cfg: dict, jobs: list[dict]) -> list[dict]:
    """The quality cells again, with the timing seeds, rollouts and warmup."""
    spec = cfg["timing"]
    warmup = int(spec.get("warmup_rollouts", 1))
    if int(cfg["timing_rollouts"]) <= warmup:
        raise ValueError(f"timing needs more than {warmup} rollouts per seed")
    return [{**job, "seeds": list(cfg["timing_seeds"]), "rollouts": int(cfg["timing_rollouts"]),
             "timing": {"warmup_rollouts": warmup}} for job in jobs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", nargs="?")
    ap.add_argument("--methods", nargs="*", help="method labels or method names to run (default: all)")
    ap.add_argument("--workers", type=int, default=8, help="quality-pass workers")
    ap.add_argument("--base-port", type=int, default=14000)
    ap.add_argument("--out", type=Path, help="results directory (default: data/results/<main|appendix>/<name>)")
    ap.add_argument("--only", choices=("quality", "timing"),
                    help="run one pass (default: quality, then timing when the config has one)")
    ap.add_argument("--seeds", type=int, help="override for both passes: first N seeds")
    ap.add_argument("--rollouts", type=int, help="override for both passes: rollouts per seed")
    ap.add_argument("--kitchen-noise-mode", choices=("standard", "bounded"))
    ap.add_argument("--kitchen-python", default=os.environ.get("RECPO_KITCHEN_PYTHON", "python"))
    ap.add_argument("--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
                    help="device, or comma-separated devices assigned to shard slots in turn")
    ap.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        run_shard(json.loads(args.worker.read_text()), args.port, args.out)
        return
    cfg = load_config(Path(args.config))
    if args.kitchen_noise_mode is not None:
        cfg["kitchen_noise_mode"] = args.kitchen_noise_mode
    timing = cfg.get("timing")
    if timing is not None:
        cfg["timing_seeds"] = list(timing.get("seeds", [0, 1]))
        cfg["timing_rollouts"] = int(timing.get("rollouts", 3))
    if args.seeds is not None:
        cfg["seeds"] = cfg["timing_seeds"] = list(range(args.seeds))
    if args.rollouts is not None:
        cfg["rollouts"] = cfg["timing_rollouts"] = args.rollouts
    if args.only == "timing" and timing is None:
        ap.error(f"{args.config} has no timing section")
    out = args.out or ROOT / "data" / "results" / results_name(Path(args.config))
    bounded = cfg.get("kitchen_noise_mode") == "bounded"
    if bounded and args.out is None:
        out = out.with_name(out.name + "_bounded")
    jobs = expand(cfg, args.methods)
    report = {}
    if args.only != "timing":
        started = time.perf_counter()
        run_grid(cfg, shards(jobs, 4 * args.workers), out, workers=args.workers,
                 base_port=args.base_port, kitchen_python=args.kitchen_python, gpu=args.gpu)
        report["quality"] = {"wall_s": round(time.perf_counter() - started, 1),
                             "mean_oc": summarize(out)}
    if timing is not None and args.only != "quality":
        started = time.perf_counter()
        run_grid(cfg, [[job] for job in timing_jobs(cfg, jobs)], out / "timing",
                 workers=int(timing.get("workers", 1)), base_port=args.base_port,
                 kitchen_python=args.kitchen_python, gpu=args.gpu, isolated=True)
        report["timing"] = {"wall_s": round(time.perf_counter() - started, 1),
                            "mean_build_plus_predict_ms": summarize_timing(out / "timing")}
    figures = cfg.get("figures")
    if figures is not None and args.only != "quality":
        options = dict(figures)
        script = importlib.import_module(f"experiments.visualization.{options.pop('script')}")
        target = ROOT / "data" / "figures" if args.out is None and not bounded else out / "figures"
        script.render(out, target, **options)
        report["figures"] = str(target)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
