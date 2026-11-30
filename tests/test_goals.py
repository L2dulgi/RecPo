"""Goal candidates of SR and SSR (recpo/methods/baselines/_goals.py)."""
import numpy as np
import pytest

from recpo.methods.baselines._goals import NextGoal, goal_rule_class, make_goal_rule


def test_next_rule_is_the_monotone_pointer():
    route = np.arange(10, dtype=np.float32)[:, None]
    rule = NextGoal(route, window=3)
    assert list(rule.candidates(np.array([4.1], np.float32))) == [5, 6, 7]
    assert list(rule.candidates(np.array([1.0], np.float32))) == [5, 6, 7]  # never back
    assert list(rule.candidates(np.array([9.0], np.float32))) == [9]


def test_single_frame_route_aims_at_it():
    assert tuple(NextGoal(np.zeros((1, 2))).candidates(np.zeros(2))) == (0,)


class _Fixed:
    def __init__(self, route, *, window=1, frame=0):
        self.frame = frame

    def candidates(self, q):
        return (self.frame,)


def test_module_class_rule_takes_options():
    assert goal_rule_class("next") is NextGoal
    rule = make_goal_rule(f"{__name__}:_Fixed", np.zeros((4, 1)), options={"frame": 2})
    assert rule.candidates(np.zeros(1)) == (2,)


def test_unknown_rule():
    for name in ("bisect", "farthest", ":X", "mod:"):
        with pytest.raises(ValueError):
            goal_rule_class(name)
