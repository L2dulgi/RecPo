"""TCP server exposing the skill-level Kitchen environment.

Commands (``{"cmd": ...}`` requests, framing in :mod:`kitchen.protocol`):

* ``configure``: build environments. Fields: ``tasks`` (list of
  ``{"task": {"sequence": [...], "name": ...}}``), ``noise_scale`` (object
  endpoint noise, default 0.3), ``seed``, ``deterministic`` (forces zero
  endpoint noise), ``noise_mode`` (standard or bounded), and optional ``skills_config`` / ``robot_pool_dir``
  overrides. Replies ``{"ack": True, "config": {...}}``.
* ``reset``: reset every environment. Replies observations.
* ``reseed``: reseed the skill generators with ``seed`` and reset.
* ``step``: execute ``skill`` (one skill id per environment). Replies
  observations, rewards, done flags and per-environment info.
* ``set_state``: write ``states`` (qpos, qpos+qvel, or 2*nq vectors).
* ``render``: studio-camera frames of the current state, without stepping or
  drawing noise. Optional ``size`` (default 224). Replies ``images``: one
  ``{"<camera>_image": (size, size, 3) uint8}`` per environment, for cameras
  ``agentview`` (overview), ``eye_in_hand`` (wrist), ``ovens``, ``pannels`` and
  ``cabinets``.
* ``shutdown``: acknowledge and close the connection.

Each connection owns its environments. Errors are replied as
``{"error": {"type": ..., "msg": ...}}``.

Usage: ``python -m kitchen.server --host 127.0.0.1 --port 9999``.
"""
from __future__ import annotations

import argparse
import logging
import socket
import threading
from pathlib import Path

from kitchen import protocol
from kitchen.env import MultiSkillEnv
from kitchen.errors import OntologyError

_log = logging.getLogger("kitchen.server")

DEFAULT_SKILLS_YAML = Path(__file__).resolve().parent / "configs" / "skills.yaml"
DEFAULT_POOL_DIR = (Path(__file__).resolve().parents[1]
                    / "data" / "kb" / "sensor" / "length_4")


class KitchenServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 9999,
                 skills_yaml: str | Path = DEFAULT_SKILLS_YAML,
                 pool_dir: str | Path = DEFAULT_POOL_DIR):
        self.skills_yaml = skills_yaml
        self.pool_dir = pool_dir
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind((host, port))
        self._server.listen(1)
        self.host = host
        self.port = self._server.getsockname()[1]

    def serve_forever(self) -> None:
        while True:
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self._handle, args=(conn,),
                             daemon=True).start()

    def close(self) -> None:
        self._server.close()

    def _handle(self, conn: socket.socket) -> None:
        env: MultiSkillEnv | None = None
        protocol.send(conn, protocol.GREETING)
        while True:
            msg = protocol.recv(conn)
            if msg is None:
                break
            cmd = msg.get("cmd") if isinstance(msg, dict) else None
            try:
                if cmd == "shutdown":
                    protocol.send(conn, {"shutdown": "ack"})
                    break
                if cmd == "configure":
                    env = self._configure(msg)
                    reply = {"ack": True, "config": env.config}
                elif cmd in ("step", "reset", "reseed", "set_state", "render"):
                    if env is None:
                        raise OntologyError(f"must configure before {cmd}")
                    reply = _dispatch(env, cmd, msg)
                else:
                    reply = {"error": f"unknown cmd {cmd!r}"}
            except Exception as e:  # noqa: BLE001 - every error is replied
                if not isinstance(e, OntologyError):
                    _log.exception("unexpected error")
                reply = {"error": {"type": type(e).__name__, "msg": str(e)}}
            protocol.send(conn, reply)
        conn.close()

    def _configure(self, msg: dict) -> MultiSkillEnv:
        noise_scale = msg.get("obj_noise_scale", msg.get("noise_scale"))
        return MultiSkillEnv(
            skills_yaml=msg.get("skills_config", self.skills_yaml),
            robot_pool_dir=msg.get("robot_pool_dir", self.pool_dir),
            tasks=msg.get("tasks") or msg.get("eval_configure"),
            noise_scale=noise_scale,
            noise_mode=msg.get("noise_mode", "standard"),
            seed=int(msg.get("seed", 0)),
            deterministic=bool(msg.get("deterministic", False)),
        )


def _observation_reply(obs_list) -> dict:
    return {"ack": True,
            "observations": [o.tolist() for o in obs_list],
            "info": [{} for _ in obs_list]}


_IMAGE_KEYS = {"overview": "agentview_image", "wrist": "eye_in_hand_image",
               "ovens": "ovens_image", "pannels": "pannels_image",
               "cabinets": "cabinets_image"}


def _dispatch(env: MultiSkillEnv, cmd: str, msg: dict) -> dict:
    if cmd == "render":
        size = int(msg.get("size", 224))
        return {"ack": True, "images": [
            {_IMAGE_KEYS[name]: frame for name, frame in frames.items()}
            for frames in env.render_studio(size, size)]}
    if cmd == "step":
        if "skill" not in msg:
            raise KeyError("step payload must contain 'skill' field (list[str])")
        obs, rewards, done, infos = env.step(msg["skill"])
        return {"observations": [o.tolist() for o in obs],
                "rewards": rewards.tolist(), "done": done, "info": infos}
    if cmd == "reset":
        return _observation_reply(env.reset_model())
    if cmd == "reseed":
        if msg.get("seed") is None:
            raise OntologyError("reseed payload requires 'seed'")
        return _observation_reply(env.reseed(int(msg["seed"])))
    env.set_state(msg.get("states", []))
    return {"ack": True}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9999)
    ap.add_argument("--skills-yaml", default=str(DEFAULT_SKILLS_YAML))
    ap.add_argument("--pool-dir", default=str(DEFAULT_POOL_DIR))
    args = ap.parse_args()
    server = KitchenServer(args.host, args.port, args.skills_yaml, args.pool_dir)
    _log.info("serving on %s:%d", server.host, server.port)
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
