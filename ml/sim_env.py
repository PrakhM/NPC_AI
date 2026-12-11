from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BRIDGE = ROOT / "dist-sim" / "sim" / "bridge.js"


class SimEnv:
    """Thin subprocess wrapper around the deterministic TypeScript sim bridge."""

    def __init__(
        self,
        seed: int = 1,
        config: dict[str, Any] | None = None,
        bridge_path: str | Path | None = None,
        node: str = "node",
    ) -> None:
        bridge = Path(bridge_path) if bridge_path is not None else DEFAULT_BRIDGE
        if not bridge.exists():
            raise FileNotFoundError(f"missing {bridge} — run `npm run sim:build` first")
        self._proc = subprocess.Popen(
            [node, str(bridge)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._closed = False
        meta = self._send({"cmd": "meta"})
        self.actions: list[str] = meta["actions"]
        self.features: list[str] = meta["features"]
        self.reset(seed=seed, config=config)

    def _send(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._closed or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("sim bridge is closed")
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            stderr = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"sim bridge exited unexpectedly: {stderr}")
        response = json.loads(line)
        if not response.get("ok"):
            raise RuntimeError(f"sim bridge error: {response.get('error')}")
        return response

    def reset(
        self,
        seed: int | None = None,
        config: dict[str, Any] | None = None,
        player_hostile: bool = False,
    ) -> dict[str, Any]:
        settings = dict(config or {})
        if seed is not None:
            settings["seed"] = int(seed)
        return self._send(
            {
                "cmd": "reset",
                "config": settings,
                "playerHostile": player_hostile,
            }
        )["state"]

    def observe(self) -> list[list[float]]:
        return self._send({"cmd": "observe"})["features"]

    def step(
        self,
        actions: list[int],
        player_hostile: bool | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"cmd": "step", "actions": [int(a) for a in actions]}
        if player_hostile is not None:
            payload["playerHostile"] = player_hostile
        return self._send(payload)

    def set_player_hostile(self, hostile: bool) -> None:
        self._send({"cmd": "hostile", "hostile": bool(hostile)})

    def state(self) -> dict[str, Any]:
        return self._send({"cmd": "state"})["state"]

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._send({"cmd": "close"})
        except (RuntimeError, BrokenPipeError, OSError):
            pass
        if self._proc.stdin is not None:
            self._proc.stdin.close()
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        if self._proc.stderr is not None:
            self._proc.stderr.close()
        self._closed = True

    def __enter__(self) -> SimEnv:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
