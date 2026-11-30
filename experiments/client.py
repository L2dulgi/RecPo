"""Connection to the Kitchen server and the skill vocabulary it executes.

Methods predict skill labels from the knowledge base (object names such as
``"microwave"``). The environment executes directed primitives (``"microwave_open"``).
Every task in the paper uses the forward primitive of each object.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kitchen import protocol

SENSOR_DIM = 30  # wire observations append a goal tail that policies never see

FORWARD_SKILLS = {
    "microwave": "microwave_open",
    "kettle": "kettle_move",
    "bottom burner": "bottom_burner_on",
    "top burner": "top_burner_on",
    "right bottom burner": "right_bottom_burner_on",
    "right top burner": "right_top_burner_on",
    "light switch": "light_switch_on",
    "slide cabinet": "slide_cabinet_open",
    "hinge cabinet": "hinge_cabinet_open",
}


def skill_id(label: str) -> str | None:
    """The executed primitive of a skill label, or None when the label has none."""
    return FORWARD_SKILLS.get(str(label))


def sensor_observation(raw) -> np.ndarray:
    q = np.asarray(raw, dtype=np.float32).reshape(-1)
    if q.size >= SENSOR_DIM:
        return q[:SENSOR_DIM]
    return np.pad(q, (0, SENSOR_DIM - q.size))


@dataclass
class Step:
    observation: np.ndarray
    reward: float
    done: bool
    info: dict


def _first(values, default):
    return values[0] if isinstance(values, (list, tuple)) and values else default


class KitchenClient:
    """One connection carries one configured environment."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9999, *, noise_mode: str = "standard") -> None:
        self.noise_mode = noise_mode
        self._sock = protocol.connect(host, port)

    def close(self) -> None:
        try:
            protocol.send(self._sock, {"cmd": "shutdown"})
        except OSError:
            pass
        self._sock.close()

    def _call(self, message: dict) -> dict:
        response = protocol.request(self._sock, message)
        if response is None:
            raise ConnectionError(f"server closed during {message.get('cmd')!r}")
        if "error" in response:
            raise RuntimeError(f"server error on {message.get('cmd')!r}: {response['error']}")
        return response

    def observation(self, raw) -> np.ndarray:
        return sensor_observation(raw)

    def start(self, task: dict, seed: int) -> np.ndarray:
        """Configure the task and reset with ``seed``."""
        configured = self._call({"cmd": "configure", "tasks": [task], "noise_scale": 0.0,
                                 "noise_mode": self.noise_mode, "seed": int(seed)})
        if self.noise_mode == "bounded":
            if configured["config"].get("noise_mode") != "bounded":
                raise RuntimeError("Kitchen server does not support bounded noise")
            return self.reseed(seed)
        return self.observation(self._call({"cmd": "reset"})["observations"][0])

    def reseed(self, seed: int) -> np.ndarray:
        """Reset the configured task with a new seed, without rebuilding the simulator."""
        return self.observation(self._call({"cmd": "reseed", "seed": int(seed)})["observations"][0])

    def reset(self) -> None:
        self._call({"cmd": "reset"})

    def step(self, skill: str) -> Step:
        r = self._call({"cmd": "step", "skill": [str(skill)]})
        info = _first(r.get("info"), {})
        return Step(self.observation(_first(r.get("observations"), [0.0] * SENSOR_DIM)),
                    float(_first(r.get("rewards"), 0.0)), bool(_first(r.get("done"), False)),
                    dict(info) if isinstance(info, dict) else {})
