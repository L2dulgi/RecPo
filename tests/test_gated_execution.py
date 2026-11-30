"""Segment-gated execution of RecPo chains (recpo/methods/recpo/execution.py)."""
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from recpo.methods.recpo import RecPo
from recpo.methods.recpo.execution import GatedPlan, gate_points
from recpo.methods.recpo.materialization import materialize, materialize_segments
from recpo.specs import Demonstration, ProcedureSpec, TaskSpec, View

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ("a", "b", "c")


def _toy_procedure() -> ProcedureSpec:
    """examples/minimal_recpo.py: three switches, one view and one flipping skill each."""
    rng = np.random.default_rng(0)
    demos = []
    for order in list(itertools.permutations(SKILLS))[:4]:
        for _ in range(10):
            state = np.zeros(3, dtype=np.float32)
            observations, labels = [], []
            for skill in order:
                for step in range(5):
                    state[SKILLS.index(skill)] = step / 4
                    observations.append(state + rng.normal(0.0, 0.01, size=3))
                    labels.append(skill)
            demos.append(Demonstration(np.asarray(observations, np.float32), tuple(labels)))
    views = tuple(View(f"view_{i}", np.array([i])) for i in range(3))
    return ProcedureSpec(tuple(demos), views)


TASK = TaskSpec(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]], np.float32))


@pytest.fixture(scope="module")
def toy():
    return _toy_procedure()


def _run(plan, start: np.ndarray, effect, horizon: int = 12) -> list[str]:
    observation, emitted = start.copy(), []
    for _ in range(horizon):
        skill = plan.predict(observation)
        if skill == "noop":
            break
        emitted.append(skill)
        observation = effect(observation, skill, emitted)
        plan.observe(observation)
    return emitted


def _flip(observation, skill, emitted):
    out = observation.copy()
    out[SKILLS.index(skill)] = 1.0
    return out


def test_open_loop_is_the_default_and_unchanged(toy):
    method = RecPo(toy, graph_clustering={"name": "epsilon_connectivity", "eps": 0.2})
    materialized = method.materialize(TASK)
    assert method.execution == "open_loop" and materialized.gated is None
    assert list(materialized.chain) == materialize(method.kb, TASK.observations,
                                                   components=method.components)
    with pytest.raises(ValueError):
        RecPo(toy, execution="closed")


def test_gated_emits_the_chain_when_every_gate_passes(toy):
    method = RecPo(toy, graph_clustering={"name": "epsilon_connectivity", "eps": 0.2},
                   execution="gated")
    materialized = method.materialize(TASK)
    assert list(materialized.chain) == ["a", "b", "c"]
    plan = materialized.new_plan()
    assert _run(plan, TASK.observations[0], _flip) == list(materialized.chain)
    info = plan.info()
    assert info["n_replans"] == 0 and info["n_gate_failures"] == 0
    assert info["n_gate_checks"] == 3


def test_a_failed_gate_rematerializes_its_segment_alone(toy):
    """``b`` does nothing the first time; its gate fails and the segment is rebound once."""
    method = RecPo(toy, graph_clustering={"name": "epsilon_connectivity", "eps": 0.2},
                   execution="gated")
    plan = method.materialize(TASK).new_plan()

    def flaky(observation, skill, emitted):
        return observation.copy() if emitted == ["a", "b"] else _flip(observation, skill, emitted)

    assert _run(plan, TASK.observations[0], flaky) == ["a", "b", "b", "c"]
    info = plan.info()
    assert info["n_replans"] == 1 and info["n_gate_failures"] == 1


def test_retries_are_bounded_then_execution_advances(toy):
    method = RecPo(toy, graph_clustering={"name": "epsilon_connectivity", "eps": 0.2},
                   execution="gated")
    plan = method.materialize(TASK).new_plan()

    def broken_b(observation, skill, emitted):
        return observation.copy() if skill == "b" else _flip(observation, skill, emitted)

    assert _run(plan, TASK.observations[0], broken_b) == ["a", "b", "b", "c"]
    info = plan.info()
    assert info["n_replans"] == 1 and info["n_gate_failures"] == 2


def test_rebound_skills_are_not_emitted_again():
    """A rebinding that pulls a later chain skill forward replaces its chain slot."""
    from recpo.methods.recpo.execution import Gate

    class _AlwaysFail:
        def canonicalize(self, rows):
            return np.array([-1])

    kb = type("KB", (), {"graphs": {"v": _AlwaysFail()}})()
    gates = [Gate(1, (0,), 1, {"v": 0})]
    plan = GatedPlan(["a", "b", "c"], gates, kb, np.zeros((2, 1), np.float32),
                     lambda current, goal: ("b", "a"))
    emitted = [plan.predict(np.zeros(1, np.float32)) for _ in range(5)]
    assert emitted == ["a", "b", "a", "c", "noop"]


def _cells():
    for task in ("baseline_k04", "baseline_k33"):
        for v, s in ((8, 0), (3, 0)):
            yield task, v, s


def test_gates_skip_views_no_skill_bears(toy):
    """Only skill-bearing views are gated; ``gated_all_views`` keeps every active view."""
    from recpo.methods.recpo.materialization import BoundSegment, Materialization
    from recpo.methods.recpo.materialization.segment import Segment

    nodes = {"arm": np.array([0, 3]), "door": np.array([0, 1])}
    bound = BoundSegment(Segment(0, 1, ("arm", "door"), ("open",)), {"arm": 3, "door": 1},
                         ("open",))
    materialization = Materialization(("open",), (bound,), (0,), np.zeros((2, 1)), nodes)
    assert gate_points(materialization, frozenset({"door"}))[0].targets == {"door": 1}
    assert gate_points(materialization)[0].targets == {"arm": 3, "door": 1}
    for execution in ("gated", "gated_all_views"):
        method = RecPo(toy, graph_clustering={"name": "epsilon_connectivity", "eps": 0.2},
                       execution=execution)
        assert _run(method.materialize(TASK).new_plan(), TASK.observations[0], _flip) == list(SKILLS)



@pytest.mark.parametrize("execution", ["gated", "gated_all_views"])
@pytest.mark.parametrize("task,v,s", list(_cells()))
def test_gate_invariant_on_the_main_cells(task, v, s, execution):
    """Fed the query point each gate expects, a gated plan emits the open-loop chain."""
    from recpo.specs import load_procedure_spec, load_views

    task_dir = ROOT / "data/tasks" / task
    if not task_dir.exists():
        pytest.skip("task data not available")
    spec = json.loads((task_dir / "task.json").read_text())["knowledge_base"]
    views = load_views(ROOT / f"experiments/configs/views/object_factor/v{v}_s{s}.json")
    procedure = load_procedure_spec([ROOT / "data" / f for f in spec["files"]], views,
                                    max_per_file=spec.get("max_demos_per_file"))
    method = RecPo(procedure, execution=execution)
    views = None if execution == "gated_all_views" else method.kb.skill_bearing_views()
    query = np.load(task_dir / "query.npz")
    for gap in range(1, 8):
        observations = query[f"sparse_H{gap}"]
        materialization = materialize_segments(method.kb, observations,
                                               components=method.components)
        gates = gate_points(materialization, views)
        positions = [gate.position for gate in gates]
        assert positions == sorted(set(positions))
        assert all(1 <= p <= len(materialization.chain) for p in positions)
        plan = method.materialize(TaskSpec(observations)).new_plan()
        emitted, observation = [], observations[0]
        while (skill := plan.predict(observation)) != "noop":
            emitted.append(skill)
            due = [gate for gate in gates if gate.position <= len(emitted)]
            observation = observations[due[-1].goal] if due else observations[0]
            plan.observe(observation)
        assert emitted == list(materialization.chain)
        assert plan.info()["n_gate_failures"] == 0
