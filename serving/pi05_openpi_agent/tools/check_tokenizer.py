#!/usr/bin/env python3
"""Unit check: server preprocessing == openpi preprocessing (no GPU needed).

Run with the openpi reference interpreter inside flashrt:dev:

    cd /opt/FlashRT
    /opt/reference/openpi-venv/bin/python -m serving.pi05_openpi_agent.tools.check_tokenizer

Checks
  1. state normalization: server formula vs openpi ``transforms.Normalize`` (quantile)
  2. prompt tokens + mask: ``OpenpiEquivalentTokenizer`` vs openpi ``PaligemmaTokenizer``
     on dataset states and on random / out-of-range normalized states
  3. (info) FlashRT's no-openpi fallback ``format_pi05_prompt`` differs (32-dim pad)
Exit code 0 only if 1 and 2 match exactly.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
    __package__ = "serving.pi05_openpi_agent.tools"  # noqa: A001

from .. import tokenizer as tok  # noqa: E402
from ..observation import load_obs_file  # noqa: E402

DEFAULT_CKPT = "/root/.cache/openpi/openpi-assets/checkpoints/pi05-pick_and_place_N_v1-fp-v2"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=DEFAULT_CKPT)
    p.add_argument("--asset-id", default="sm-park/pick_and_place_N_v1")
    p.add_argument("--obs", nargs="*", default=["/root/.cache/flashrt_serving/calib_pick_and_place_N_v1.npz",
                                               "/root/.cache/flashrt_serving/eval_pick_and_place_N_v1.npz"])
    p.add_argument("--random", type=int, default=5000)
    p.add_argument("--max-len", type=int, default=200)
    args = p.parse_args(argv)

    from openpi import transforms as T
    from openpi.models.tokenizer import PaligemmaTokenizer
    from openpi.shared import normalize as _normalize

    stats_dir = pathlib.Path(args.checkpoint) / "assets" / args.asset_id
    norm_stats = _normalize.load(stats_dir)
    openpi_norm = T.Normalize(norm_stats, use_quantiles=True)
    q01 = np.asarray(norm_stats["state"].q01)
    q99 = np.asarray(norm_stats["state"].q99)

    states = []
    for path in args.obs:
        if pathlib.Path(path).is_file():
            obs, _ = load_obs_file(path)
            states += [np.asarray(o["state"], dtype=np.float64) for o in obs]
    print(f"dataset states: {len(states)}")

    # 1. normalization
    worst = 0.0
    norm_states = []
    for s in states:
        ref = openpi_norm({"state": s.copy()})["state"]
        ours = (s - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
        worst = max(worst, float(np.abs(ref - ours).max()))
        if not np.array_equal(ref, ours):
            print(f"normalization mismatch: openpi {ref} vs ours {ours}")
        norm_states.append(ours)
    norm_ok = worst == 0.0
    print(f"[1] normalization identical: {norm_ok} (max |diff| {worst:g})")

    # 2. tokenization
    rng = np.random.default_rng(0)
    cases = list(norm_states)
    cases += [rng.uniform(-1, 1, 9) for _ in range(args.random)]
    cases += [rng.uniform(-1.5, 1.5, 9) for _ in range(args.random // 5)]       # out of range
    cases += [np.full(9, v) for v in (-1.0, -1.0 - 1e-9, 1.0, 1.0 - 1e-12, 0.0)]  # bin edges
    cases += [rng.uniform(-1, 1, 9).astype(np.float32) for _ in range(200)]      # float32 input
    ref_tok = PaligemmaTokenizer(max_len=args.max_len)
    our_tok = tok.OpenpiEquivalentTokenizer(args.max_len)
    prompt = "pick up the corn and place it on the plate"
    mismatches, lengths = 0, []
    for s in cases:
        rt, rm = ref_tok.tokenize(prompt, s)
        ot, om = our_tok.tokenize(prompt, s)
        if not (np.array_equal(rt, ot) and np.array_equal(rm, om)):
            mismatches += 1
            if mismatches <= 5:
                print(f"token mismatch for state {s}:\n  openpi {rt[:rm.sum()]}\n  ours   {ot[:om.sum()]}")
        lengths.append(int(rm.sum()))
    tok_ok = mismatches == 0
    ds_len = lengths[: len(norm_states)]
    print(f"[2] tokens identical: {tok_ok} ({len(cases)} cases, {mismatches} mismatches); "
          f"length range all {min(lengths)}-{max(lengths)}, dataset {min(ds_len, default=0)}-{max(ds_len, default=0)}")

    # 3. FlashRT fallback (info only)
    try:
        from flash_rt.core.utils.pi05_prompt import format_pi05_prompt

        sp = tok.load_sentencepiece()
        fb = [len(sp.encode(format_pi05_prompt(prompt, s), add_bos=True)) for s in norm_states[:50] or cases[:50]]
        print(f"[3] (info) FlashRT no-openpi fallback prompt length: {min(fb)}-{max(fb)} tokens "
              f"(32-dim padded state) -> differs from openpi, hence the hook")
    except Exception as e:  # noqa: BLE001
        print(f"[3] (info) FlashRT fallback not checked: {type(e).__name__}: {e}")

    ok = norm_ok and tok_ok
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
