#!/usr/bin/env python3
"""End-to-end check of a running server over the wire. Never touches a robot.

    # inside the container (server already listening)
    python -m serving.pi05_openpi_agent.tools.smoke_client --n 300

    # from the host with openpi's own client library (what rollout uses):
    ~/AIHA_LAB/openpi/.venv/bin/python serving/pi05_openpi_agent/tools/smoke_client.py \
        --use-openpi-client --obs ~/.cache/flashrt_serving/calib150_pick_and_place_N_v1.npz

Checks
  1. GET /healthz -> 200
  2. metadata frame on connect (action_horizon, cameras)
  3. N requests cycling through real observations (many prompt lengths):
     actions (H, 32) float32 finite, server_timing present, no latency spike
  4. request without prompt -> default prompt works
  5. error path: bad request -> text frame + close; server still serves a new connection
  6. over-long prompt -> text frame + close; server still serves
Exit code 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import urllib.request

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
    __package__ = "serving.pi05_openpi_agent.tools"  # noqa: A001

from .. import msgpack_numpy  # noqa: E402
from ..observation import DEFAULT_OBS_PATH, load_obs_file  # noqa: E402

SPIKE_MS = 300.0


class RawClient:
    """Minimal openpi-protocol client (same frames as openpi_client.WebsocketClientPolicy)."""

    def __init__(self, uri: str) -> None:
        import websockets.sync.client

        self._ws = websockets.sync.client.connect(uri, compression=None, max_size=None)
        self.metadata = msgpack_numpy.unpackb(self._ws.recv())
        self._packer = msgpack_numpy.Packer()

    def send_recv(self, obs: dict):
        self._ws.send(self._packer.pack(obs))
        resp = self._ws.recv()
        return resp if isinstance(resp, str) else msgpack_numpy.unpackb(resp)

    def close(self) -> None:
        self._ws.close()


class OpenpiClient:
    """openpi_client.WebsocketClientPolicy (the rollout's client)."""

    def __init__(self, host: str, port: int) -> None:
        from openpi_client import websocket_client_policy

        self._c = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)
        self.metadata = self._c.get_server_metadata()

    def send_recv(self, obs: dict):
        try:
            return self._c.infer(obs)
        except RuntimeError as e:  # server error text frame
            return str(e)

    def close(self) -> None:
        self._c._ws.close()  # noqa: SLF001


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--obs", default="/root/.cache/flashrt_serving/calib150_pick_and_place_N_v1.npz")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--use-openpi-client", action="store_true")
    p.add_argument("--wait-s", type=float, default=0, help="wait for /healthz up to this long")
    p.add_argument("--report", default=None)
    args = p.parse_args(argv)

    obs_path = pathlib.Path(args.obs).expanduser()
    if not obs_path.is_file():
        obs_path = DEFAULT_OBS_PATH
    obs_list, _ = load_obs_file(obs_path)
    checks: dict[str, bool] = {}
    rep: dict = {"obs_file": str(obs_path), "client": "openpi_client" if args.use_openpi_client else "raw"}

    # 1. health
    url = f"http://{args.host}:{args.port}/healthz"
    deadline = time.time() + args.wait_s
    while True:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                checks["healthz"] = r.status == 200
            break
        except OSError:
            if time.time() > deadline:
                checks["healthz"] = False
                break
            time.sleep(2)
    if not checks["healthz"]:
        print(json.dumps({"checks": checks}, indent=2))
        return 1

    def connect():
        if args.use_openpi_client:
            return OpenpiClient(args.host, args.port)
        return RawClient(f"ws://{args.host}:{args.port}")

    # 2. metadata
    client = connect()
    md = client.metadata
    rep["metadata"] = md
    horizon = int(md.get("action_horizon", -1))
    checks["metadata"] = horizon > 0 and md.get("cameras") == ["cam_high", "cam_right_wrist"]

    # 3. load
    rtt, srv, tokens, bad = [], [], [], []
    for i in range(args.n):
        obs = obs_list[i % len(obs_list)]
        t0 = time.perf_counter()
        out = client.send_recv({"state": obs["state"], "images": dict(obs["images"]), "prompt": obs["prompt"]})
        rtt.append((time.perf_counter() - t0) * 1e3)
        if isinstance(out, str):
            bad.append(f"request {i}: server error {out[:200]}")
            break
        a = out.get("actions")
        if not (isinstance(a, np.ndarray) and a.shape == (horizon, 32) and a.dtype == np.float32
                and np.isfinite(a).all()):
            bad.append(f"request {i}: bad actions {getattr(a, 'shape', None)} {getattr(a, 'dtype', None)}")
        st = out.get("server_timing", {})
        if "infer_ms" not in st:
            bad.append(f"request {i}: no server_timing.infer_ms")
        srv.append(float(st.get("infer_ms", np.nan)))
        tokens.append(int(out.get("policy_timing", {}).get("prompt_tokens", -1)))
    rtt_a, srv_a = np.asarray(rtt), np.asarray(srv)
    rep["requests"] = len(rtt)
    rep["rtt_ms"] = {"p50": float(np.percentile(rtt_a, 50)), "p90": float(np.percentile(rtt_a, 90)),
                     "p99": float(np.percentile(rtt_a, 99)), "max": float(rtt_a.max())}
    rep["server_infer_ms"] = {"p50": float(np.nanpercentile(srv_a, 50)), "p99": float(np.nanpercentile(srv_a, 99)),
                              "max": float(np.nanmax(srv_a))}
    rep["prompt_token_lengths"] = sorted(set(tokens))
    rep["spikes_over_300ms_rtt"] = int((rtt_a > SPIKE_MS).sum())
    rep["errors"] = bad[:10]
    checks["load_requests_ok"] = not bad and len(rtt) == args.n
    checks["no_latency_spikes"] = rep["spikes_over_300ms_rtt"] == 0

    # 4. default prompt
    o = obs_list[0]
    out = client.send_recv({"state": o["state"], "images": dict(o["images"])})
    checks["default_prompt"] = isinstance(out, dict) and out["actions"].shape == (horizon, 32)
    client.close()

    # 5./6. error paths, each followed by a fresh connection that must work
    def error_then_recover(bad_obs: dict, expect: str) -> bool:
        c = connect()
        resp = c.send_recv(bad_obs)
        try:
            c.close()
        except Exception:  # noqa: BLE001
            pass
        got_text = isinstance(resp, str) and expect in resp
        c2 = connect()
        ok = c2.send_recv({"state": o["state"], "images": dict(o["images"]), "prompt": o["prompt"]})
        c2.close()
        return got_text and isinstance(ok, dict) and ok["actions"].shape == (horizon, 32)

    checks["error_missing_camera"] = error_then_recover(
        {"state": o["state"], "images": {"cam_high": o["images"]["cam_high"]}, "prompt": o["prompt"]},
        "missing cameras")
    checks["error_prompt_too_long"] = error_then_recover(
        {"state": o["state"], "images": dict(o["images"]), "prompt": "pick up the corn " * 20},
        "tokens")

    rep["checks"] = checks
    rep["passed"] = all(checks.values())
    text = json.dumps(rep, indent=2, default=str)
    print(text)
    if args.report:
        pathlib.Path(args.report).expanduser().write_text(text + "\n")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
