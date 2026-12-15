#!/usr/bin/env python3
"""FlashRT server policy vs openpi PyTorch reference, same obs and same noise.

    cd /opt/FlashRT
    python -m serving.pi05_openpi_agent.tools.parity_check --precision fp8 \
        --obs /root/.cache/flashrt_serving/eval_pick_and_place_N_v1.npz \
        --reference /root/.cache/flashrt_serving/reference_eval.npz \
        --calib-obs /root/.cache/flashrt_serving/calib_pick_and_place_N_v1.npz

The policy object is the one the server uses (``Pi05OpenpiPolicy``), driven
in-process so the noise can be pinned (``noise_seed``) to the reference's.

Metrics on the robot dims (first 9) of the (H, 32) chunk:
  * normalized space ([-1, 1] via action q01/q99): mean / worst cosine, max |diff|, RMSE
  * degrees: max |diff|, RMSE, per-joint RMSE
  * error budget vs fp32 truth (``--reference-fp32``, openpi_reference --dtype float32):
    RMSE(FlashRT, fp32) / RMSE(openpi bf16, fp32) -- how far FlashRT is from the exact
    result compared with openpi's own deployed bf16 path
  * (info) sampling noise floor: openpi bf16 vs itself with other noise seeds

PASS (all of):
  * shape (H, 32), finite
  * normalized mean cosine >= 0.999, worst >= 0.995 vs openpi bf16 (docs/thor/pi05.md)
  * budget ratio <= 2.0 (FlashRT at most 2x openpi-bf16's own numerical error), if fp32 given
  * no in-process latency sample > 300 ms
History: the first criterion set used "RMSE(FlashRT, bf16) < 0.5 * sampling noise
floor". It failed for every tier including unquantized FP16, because this policy is
nearly deterministic (tiny noise floor) and bf16 itself is not exact. The floor
ratio is still reported for information.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
    __package__ = "serving.pi05_openpi_agent.tools"  # noqa: A001

from ..observation import load_obs_file  # noqa: E402
from ..policy import PRECISIONS, PolicyConfig, Pi05OpenpiPolicy  # noqa: E402

COS_MEAN_MIN, COS_WORST_MIN, BUDGET_RATIO_MAX = 0.999, 0.995, 2.0
DEFAULT_REF_FP32 = "/root/.cache/flashrt_serving/reference_eval_fp32.npz"


def metrics(actual: np.ndarray, reference: np.ndarray) -> dict:
    a = actual.reshape(len(actual), -1).astype(np.float64)
    b = reference.reshape(len(reference), -1).astype(np.float64)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    err = a - b
    return {"mean_cosine": float(cos.mean()), "worst_cosine": float(cos.min()),
            "max_abs": float(np.abs(err).max()), "rmse": float(np.sqrt((err ** 2).mean()))}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--precision", choices=sorted(PRECISIONS), default="fp8")
    p.add_argument("--state-prompt-mode", choices=("fixed", "exact"), default="fixed")
    p.add_argument("--state-prompt-fixed-max-len", type=int, default=64)
    p.add_argument("--fa4", dest="use_fa4", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--odd-prompt-fix", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--obs", default="/root/.cache/flashrt_serving/eval_pick_and_place_N_v1.npz")
    p.add_argument("--reference", default="/root/.cache/flashrt_serving/reference_eval.npz")
    p.add_argument("--reference-fp32", default=DEFAULT_REF_FP32,
                   help="openpi_reference --dtype float32 output (same obs/seeds); skipped if missing")
    p.add_argument("--calib-obs", default="/root/.cache/flashrt_serving/calib_pick_and_place_N_v1.npz")
    p.add_argument("--calib-percentile", type=float, default=99.9)
    p.add_argument("--latency-iters", type=int, default=200)
    p.add_argument("--report", default=None, help="write the JSON report here")
    args = p.parse_args(argv)

    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    obs_list, extra = load_obs_file(args.obs)
    calib_obs, _ = load_obs_file(args.calib_obs)
    with np.load(args.reference, allow_pickle=False) as r:
        ref, ref_alt, seeds = r["actions"], r["actions_alt"], r["seeds"]
    if len(ref) != len(obs_list):
        raise SystemExit(f"reference has {len(ref)} entries, obs has {len(obs_list)}")
    ref32 = None
    if args.reference_fp32 and pathlib.Path(args.reference_fp32).is_file():
        with np.load(args.reference_fp32, allow_pickle=False) as r:
            if not np.array_equal(r["seeds"], seeds):
                raise SystemExit("fp32 reference was made with different seeds")
            ref32 = r["actions"]

    cfg = PolicyConfig(precision=args.precision, state_prompt_mode=args.state_prompt_mode,
                       state_prompt_fixed_max_len=args.state_prompt_fixed_max_len, use_fa4=args.use_fa4, odd_prompt_fix=args.odd_prompt_fix,
                       calib_percentile=args.calib_percentile)
    t0 = time.perf_counter()
    policy = Pi05OpenpiPolicy(cfg, calib_obs)
    startup = time.perf_counter() - t0

    actual, tokens = [], []
    for i, obs in enumerate(obs_list):
        out = policy.infer(obs, noise_seed=int(seeds[i]))
        actual.append(out["actions"])
        tokens.append(out["policy_timing"]["prompt_tokens"])
    actual = np.stack(actual)

    d = policy.robot_dim
    q01 = np.asarray(policy._stats["actions"]["q01"])[:d]  # noqa: SLF001
    q99 = np.asarray(policy._stats["actions"]["q99"])[:d]  # noqa: SLF001

    def norm(x):
        return (x[..., :d] - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0

    rep = {
        "precision": args.precision, "frontend": policy.frontend_class,
        "state_prompt_mode": args.state_prompt_mode, "use_fa4": args.use_fa4, "odd_prompt_fix": bool(policy._pipe._odd_prompt_fix),  # noqa: SLF001
        "n_obs": len(obs_list), "n_calib": len(calib_obs), "calib_percentile": args.calib_percentile, "shape": list(actual.shape),
        "prompt_tokens": tokens, "startup_s": round(startup, 1),
        "normalized": metrics(norm(actual), norm(ref)),
        "degrees": metrics(actual[..., :d], ref[..., :d]),
        "noise_floor_normalized": metrics(norm(ref_alt), norm(ref)),
        "noise_floor_degrees": metrics(ref_alt[..., :d], ref[..., :d]),
        "per_obs_max_abs_deg": [float(np.abs(actual[i, :, :d] - ref[i, :, :d]).max()) for i in range(len(ref))],
    }
    rep["per_joint_rmse_deg"] = [float(np.sqrt(((actual[..., j] - ref[..., j]) ** 2).mean())) for j in range(d)]
    if ref32 is not None:
        rep["vs_fp32_normalized"] = {"flashrt": metrics(norm(actual), norm(ref32)),
                                     "openpi_bf16": metrics(norm(ref), norm(ref32))}
        rep["vs_fp32_degrees_rmse"] = {"flashrt": metrics(actual[..., :d], ref32[..., :d])["rmse"],
                                       "openpi_bf16": metrics(ref[..., :d], ref32[..., :d])["rmse"]}
        rep["budget_ratio"] = (rep["vs_fp32_normalized"]["flashrt"]["rmse"]
                               / max(rep["vs_fp32_normalized"]["openpi_bf16"]["rmse"], 1e-12))
    if "actions_gt" in extra:
        gt = extra["actions_gt"][:, : actual.shape[1], :d]
        rep["mae_vs_dataset_deg"] = {"flashrt": float(np.abs(actual[..., :d] - gt).mean()),
                                     "openpi": float(np.abs(ref[..., :d] - gt).mean())}
    rep["floor_ratio"] = rep["normalized"]["rmse"] / max(rep["noise_floor_normalized"]["rmse"], 1e-12)

    # latency, in-process (no network)
    lat = []
    for i in range(args.latency_iters):
        out = policy.infer(obs_list[i % len(obs_list)])
        lat.append(out["policy_timing"]["infer_ms"])
    lat = np.asarray(lat)
    rep["latency_ms"] = {"p50": float(np.median(lat)), "p90": float(np.percentile(lat, 90)),
                         "p99": float(np.percentile(lat, 99)), "max": float(lat.max()),
                         "spikes_over_300ms": int((lat > 300).sum())}

    nm = rep["normalized"]
    rep["checks"] = {
        "shape": actual.shape[1:] == (cfg.action_horizon, 32),
        "finite": bool(np.isfinite(actual).all()),
        "mean_cosine": nm["mean_cosine"] >= COS_MEAN_MIN,
        "worst_cosine": nm["worst_cosine"] >= COS_WORST_MIN,
        "error_budget_vs_fp32": (rep["budget_ratio"] <= BUDGET_RATIO_MAX) if ref32 is not None else None,
        "no_latency_spikes": rep["latency_ms"]["spikes_over_300ms"] == 0,
    }
    rep["passed"] = all(v for v in rep["checks"].values() if v is not None)
    text = json.dumps(rep, indent=2)
    print(text)
    if args.report:
        path = pathlib.Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
        np.save(path.with_suffix(".actions.npy"), actual)
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
