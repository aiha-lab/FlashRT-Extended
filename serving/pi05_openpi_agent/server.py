#!/usr/bin/env python3
"""FlashRT Pi0.5 server speaking openpi's websocket protocol.

Drop-in replacement for openpi's ``WebsocketPolicyServer`` + Pi0.5 policy, so
openpi clients (``openpi_client.WebsocketClientPolicy``, the AIHA rollout)
connect unchanged:

  * on connect the server sends one msgpack frame with metadata;
  * each request frame is a msgpack-numpy obs dict, each reply a msgpack-numpy
    dict with ``actions`` (H, 32) float32 plus ``server_timing``;
  * on error the server sends the traceback as a *text* frame and closes the
    connection (the client raises and holds the robot), then keeps serving;
  * ``GET /healthz`` returns 200.

The model is loaded, calibrated and warmed up before the port opens.

    cd /opt/FlashRT
    python -m serving.pi05_openpi_agent.server --precision fp8 \
        --calib-obs /root/.cache/flashrt_serving/calib_pick_and_place_N_v1.npz
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import http
import logging
import socket
import sys
import time
import traceback
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # allow `python serving/pi05_openpi_agent/server.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "serving.pi05_openpi_agent"  # noqa: A001

from . import msgpack_numpy  # noqa: E402
from .observation import DEFAULT_OBS_PATH, load_obs_file  # noqa: E402
from .policy import (  # noqa: E402
    DEFAULT_ASSET_ID, DEFAULT_CHECKPOINT, DEFAULT_PROMPT, PRECISIONS, PolicyConfig, Pi05OpenpiPolicy,
)

logger = logging.getLogger("pi05_openpi_agent")

# Written by tools/make_calib_obs.py; used automatically when present.
STANDARD_CALIB_OBS = Path("/root/.cache/flashrt_serving/calib_pick_and_place_N_v1.npz")


@dataclasses.dataclass
class ServeArgs:
    """Same role as openpi ``cli/serve.py`` ``ServeArgs``."""

    checkpoint: str = DEFAULT_CHECKPOINT
    asset_id: str = DEFAULT_ASSET_ID
    action_horizon: int = 50
    default_prompt: str | None = DEFAULT_PROMPT
    precision: str = "fp8"
    use_fa4: bool = False
    state_prompt_mode: str = "fixed"
    state_prompt_fixed_max_len: int = 64
    autotune: int = 3
    calib_obs: str | None = None
    calib_max_frames: int | None = None
    calib_percentile: float = 99.9
    warmup_iters: int = 10
    odd_prompt_fix: bool = True
    host: str = "0.0.0.0"
    port: int = 8000
    log_every: int = 100
    verbose_flashrt: bool = False

    def policy_config(self) -> PolicyConfig:
        return PolicyConfig(
            checkpoint=self.checkpoint, asset_id=self.asset_id, action_horizon=self.action_horizon,
            default_prompt=self.default_prompt, precision=self.precision, use_fa4=self.use_fa4,
            state_prompt_mode=self.state_prompt_mode,
            state_prompt_fixed_max_len=self.state_prompt_fixed_max_len, autotune=self.autotune,
            calib_percentile=self.calib_percentile, warmup_iters=self.warmup_iters,
            odd_prompt_fix=self.odd_prompt_fix)


# --------------------------------------------------------------------------
# Websocket server (wire-identical to openpi's WebsocketPolicyServer)
# --------------------------------------------------------------------------
class _Latency:
    def __init__(self) -> None:
        self.values: list[float] = []

    def add(self, ms: float) -> None:
        self.values.append(ms)

    def summary(self) -> str:
        if not self.values:
            return "no requests"
        a = np.asarray(self.values)
        return (f"n={a.size} p50={np.percentile(a, 50):.1f}ms p90={np.percentile(a, 90):.1f}ms "
                f"p99={np.percentile(a, 99):.1f}ms max={a.max():.1f}ms")


class PolicyWebsocketServer:
    def __init__(self, policy, host: str, port: int, metadata: dict, log_every: int = 100) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata
        self._log_every = max(1, int(log_every))
        self._total = _Latency()

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self) -> None:
        import websockets.asyncio.server as ws_server

        logging.getLogger("websockets.server").setLevel(logging.INFO)
        async with ws_server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            process_request=_health_check,
            ping_interval=20,
            ping_timeout=600,
            close_timeout=600,
        ) as server:
            logger.info("listening on ws://%s:%d (health: http://<host>:%d/healthz)",
                        self._host, self._port, self._port)
            await server.serve_forever()

    async def _handler(self, websocket) -> None:
        import websockets
        import websockets.frames

        peer = websocket.remote_address
        logger.info("connection from %s opened", peer)
        packer = msgpack_numpy.Packer()
        conn = _Latency()
        await websocket.send(packer.pack(self._metadata))

        while True:
            try:
                raw = await websocket.recv()
                t_recv = time.perf_counter()
                obs = msgpack_numpy.unpackb(raw)
                # Blocking on purpose: CUDA graphs were captured on this (main) thread.
                t0 = time.perf_counter()
                out = self._policy.infer(obs)
                infer_ms = (time.perf_counter() - t0) * 1e3
                out["server_timing"] = {
                    "infer_ms": infer_ms,
                    "e2e_ms": (time.perf_counter() - t_recv) * 1e3,
                }
                await websocket.send(packer.pack(out))
                conn.add(infer_ms)
                self._total.add(infer_ms)
                if len(self._total.values) % self._log_every == 0:
                    logger.info("served %d requests: %s", len(self._total.values), self._total.summary())
            except websockets.ConnectionClosed:
                logger.info("connection from %s closed (%s)", peer, conn.summary())
                break
            except Exception:
                tb = traceback.format_exc()
                logger.error("request from %s failed:\n%s", peer, tb)
                try:
                    await websocket.send(tb)
                    await websocket.close(
                        code=websockets.frames.CloseCode.INTERNAL_ERROR,
                        reason="Internal server error. Traceback included in previous frame.",
                    )
                except websockets.ConnectionClosed:
                    pass
                break  # unlike openpi we do not re-raise: the server keeps serving


def _health_check(connection, request):
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------
def _local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "unknown"


def build_policy(args: ServeArgs) -> Pi05OpenpiPolicy:
    if args.calib_obs:
        calib_path = Path(args.calib_obs)
    elif STANDARD_CALIB_OBS.is_file():
        calib_path = STANDARD_CALIB_OBS
    else:
        calib_path = DEFAULT_OBS_PATH
        logger.warning("no calibration file (%s); using the bundled single frame %s. "
                       "Run tools/make_calib_obs.py for representative FP8/FP4 scales.",
                       STANDARD_CALIB_OBS, calib_path)
    calib_obs, _ = load_obs_file(calib_path)
    if args.calib_max_frames:
        calib_obs = calib_obs[: args.calib_max_frames]
    logger.info("calibration observations: %d from %s", len(calib_obs), calib_path)
    return Pi05OpenpiPolicy(args.policy_config(), calib_obs)


def serve(args: ServeArgs) -> None:
    """Load, calibrate, warm up, then serve forever. Does not return."""
    t0 = time.perf_counter()
    policy = build_policy(args)
    metadata = policy.metadata
    print("=== FlashRT pi05 openpi-compatible server ===")
    for k in ("checkpoint", "asset_id", "frontend", "precision", "action_horizon",
              "state_prompt_mode", "state_prompt_fixed_max_len", "odd_prompt_fix", "cameras"):
        print(f"  {k:28s}: {metadata[k]}")
    print(f"  {'norm_stats':28s}: {policy.norm_stats_path}")
    print(f"  {'startup':28s}: {time.perf_counter() - t0:.1f}s {policy.startup_s}")
    print(f"  {'listen':28s}: {args.host}:{args.port}  (container IP {_local_ip()})")
    print("=============================================", flush=True)
    if not args.verbose_flashrt:
        # FlashRT logs one INFO line per request (in-place prompt update); keep warnings only.
        logging.getLogger("flash_rt").setLevel(logging.WARNING)
    PolicyWebsocketServer(policy, args.host, args.port, metadata, args.log_every).serve_forever()


def parse_args(argv: list[str] | None = None) -> ServeArgs:
    d = ServeArgs()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=d.checkpoint, help="openpi PyTorch checkpoint dir (model.safetensors)")
    p.add_argument("--asset-id", default=d.asset_id, help="norm stats at <checkpoint>/assets/<asset-id>/norm_stats.json")
    p.add_argument("--action-horizon", type=int, default=d.action_horizon,
                   help="trained action horizon (the checkpoint has no config.json; FlashRT would default to 10)")
    p.add_argument("--default-prompt", default=d.default_prompt, help="used when a request has no prompt")
    p.add_argument("--precision", choices=sorted(PRECISIONS), default=d.precision)
    p.add_argument("--fa4", dest="use_fa4", action=argparse.BooleanOptionalAction, default=d.use_fa4)
    p.add_argument("--state-prompt-mode", choices=("fixed", "exact"), default=d.state_prompt_mode,
                   help="fixed: one graph, no recapture (default). exact: recapture when the prompt length changes")
    p.add_argument("--state-prompt-fixed-max-len", type=int, default=d.state_prompt_fixed_max_len)
    p.add_argument("--autotune", type=int, default=d.autotune)
    p.add_argument("--calib-obs", default=d.calib_obs,
                   help=".npz (tools/make_calib_obs.py) or .pkl with client-format observations. "
                        f"Default: {STANDARD_CALIB_OBS} if present, else the bundled single frame")
    p.add_argument("--calib-max-frames", type=int, default=d.calib_max_frames)
    p.add_argument("--calib-percentile", type=float, default=d.calib_percentile)
    p.add_argument("--warmup-iters", type=int, default=d.warmup_iters)
    p.add_argument("--odd-prompt-fix", action=argparse.BooleanOptionalAction, default=d.odd_prompt_fix,
                   help="mask FlashRT's even-padding token for odd prompt lengths (fixed mode)")
    p.add_argument("--host", default=d.host)
    p.add_argument("--port", type=int, default=d.port)
    p.add_argument("--log-every", type=int, default=d.log_every)
    p.add_argument("--verbose-flashrt", action="store_true", help="keep FlashRT per-request INFO logs")
    ns = p.parse_args(argv)
    return ServeArgs(**vars(ns))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    serve(parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
