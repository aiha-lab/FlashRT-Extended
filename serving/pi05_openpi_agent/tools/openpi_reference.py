#!/usr/bin/env python3
"""openpi PyTorch (bf16) reference actions for parity checks.

Run with the openpi reference interpreter inside flashrt:dev (GPU):

    cd /opt/FlashRT
    /opt/reference/openpi-venv/bin/python -m serving.pi05_openpi_agent.tools.openpi_reference \
        --obs /root/.cache/flashrt_serving/eval_pick_and_place_N_v1.npz \
        --output /root/.cache/flashrt_serving/reference_eval.npz

Builds the same policy openpi's ``create_trained_policy`` builds for the AIHA
``pi05_pick_and_place_N_v2`` config, from upstream openpi modules (that config
only exists in the AIHA fork, so the pieces are assembled here):

  inputs : InjectDefaultPrompt, AlohaSoloInputs(adapt_to_pi=False) [re-implemented],
           Normalize(quantile), InjectDefaultPrompt, ResizeImages(224),
           TokenizePrompt(discrete_state_input=True), PadStatesAndActions(32)
  model  : PI0Pytorch(Pi0Config(pi05=True, action_horizon=50)), bf16 params like openpi
  outputs: Unnormalize(quantile), AlohaSoloOutputs(adapt_to_pi=False) == identity

Noise is pinned per observation exactly like FlashRT draws it:
``np.random.seed(seed); np.random.randn(H, 32).astype(np.float16)``. A second
set of seeds gives the sampling noise floor (reference vs reference).
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import pathlib
import sys
import time

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import numpy as np  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
    __package__ = "serving.pi05_openpi_agent.tools"  # noqa: A001

from ..observation import load_obs_file  # noqa: E402

DEFAULT_CKPT = "/root/.cache/openpi/openpi-assets/checkpoints/pi05-pick_and_place_N_v1-fp-v2"
ALT_SEED_OFFSET = 1_000_003


def make_aloha_solo_inputs():
    """AIHA fork ``AlohaSoloInputs(adapt_to_pi=False)`` (policies/aloha_policy.py)."""
    from openpi import transforms

    @dataclasses.dataclass(frozen=True)
    class AlohaSoloInputs(transforms.DataTransformFn):
        expected = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")

        def __call__(self, data: dict) -> dict:
            def convert_image(img):
                img = np.asarray(img)
                if np.issubdtype(img.dtype, np.floating):
                    img = (255 * img).astype(np.uint8)
                return np.transpose(img, (1, 2, 0))  # c h w -> h w c

            in_images = {k: convert_image(v) for k, v in data["images"].items()}
            if set(in_images) - set(self.expected):
                raise ValueError(f"unexpected cameras {tuple(in_images)}")
            base = in_images["cam_high"]
            images, masks = {"base_0_rgb": base}, {"base_0_rgb": np.True_}
            for dest, src in (("left_wrist_0_rgb", "cam_left_wrist"), ("right_wrist_0_rgb", "cam_right_wrist")):
                if src in in_images:
                    images[dest], masks[dest] = in_images[src], np.True_
                else:
                    images[dest], masks[dest] = np.zeros_like(base), np.False_
            out = {"image": images, "image_mask": masks, "state": np.asarray(data["state"])}
            if "prompt" in data:
                out["prompt"] = data["prompt"]
            return out

    return AlohaSoloInputs()


def build_policy(checkpoint: str, asset_id: str, horizon: int, default_prompt: str, dtype: str = "bfloat16"):
    import safetensors.torch
    import torch
    from openpi import transforms as T
    from openpi.models import pi0_config
    from openpi.models import tokenizer as _tokenizer
    from openpi.models_pytorch import pi0_pytorch
    from openpi.policies import policy as _policy
    from openpi.shared import normalize as _normalize

    torch.backends.cuda.enable_mem_efficient_sdp(False)  # as examples/thor/pi05.py reference mode
    cfg = pi0_config.Pi0Config(pi05=True, action_horizon=horizon, pytorch_compile_mode=None, dtype=dtype)
    model = pi0_pytorch.PI0Pytorch(config=cfg)
    safetensors.torch.load_model(model, str(pathlib.Path(checkpoint) / "model.safetensors"))
    # bfloat16 == create_trained_policy (openpi's deployed precision).
    # float32 == numerical "truth": fp32 params (exact copies of the bf16/f32 weights)
    # and IEEE fp32 matmuls (PI0Pytorch enables TF32 via set_float32_matmul_precision("high")).
    model.paligemma_with_expert.to_bfloat16_for_selected_params(dtype)
    if dtype == "float32":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    norm_stats = _normalize.load(pathlib.Path(checkpoint) / "assets" / asset_id)
    inputs = [
        T.InjectDefaultPrompt(default_prompt),
        make_aloha_solo_inputs(),
        T.Normalize(norm_stats, use_quantiles=True),
        T.InjectDefaultPrompt(default_prompt),
        T.ResizeImages(224, 224),
        T.TokenizePrompt(_tokenizer.PaligemmaTokenizer(cfg.max_token_len), discrete_state_input=True),
        T.PadStatesAndActions(cfg.action_dim),
    ]
    outputs = [T.Unnormalize(norm_stats, use_quantiles=True)]
    return _policy.Policy(model, transforms=inputs, output_transforms=outputs,
                          is_pytorch=True, pytorch_device="cuda"), cfg


def pinned_noise(seed: int, horizon: int) -> np.ndarray:
    np.random.seed(seed)
    return np.random.randn(horizon, 32).astype(np.float16).astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=DEFAULT_CKPT)
    p.add_argument("--asset-id", default="sm-park/pick_and_place_N_v1")
    p.add_argument("--action-horizon", type=int, default=50)
    p.add_argument("--default-prompt", default="pick up the corn and place it on the plate")
    p.add_argument("--obs", default="/root/.cache/flashrt_serving/eval_pick_and_place_N_v1.npz")
    p.add_argument("--seed-base", type=int, default=20261111)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16",
                   help="bfloat16 = openpi deployment; float32 = numerical truth for error budgets")
    p.add_argument("--output", default="/root/.cache/flashrt_serving/reference_eval.npz")
    args = p.parse_args(argv)

    obs_list, _ = load_obs_file(args.obs)
    t0 = time.perf_counter()
    policy, cfg = build_policy(args.checkpoint, args.asset_id, args.action_horizon, args.default_prompt,
                               args.dtype)
    print(f"openpi PyTorch reference ({args.dtype}) loaded in {time.perf_counter() - t0:.1f}s")

    seeds = np.arange(len(obs_list)) + args.seed_base
    ref, ref_alt, ms = [], [], []
    policy.infer(obs_list[0], noise=pinned_noise(0, cfg.action_horizon))  # warm-up
    for i, obs in enumerate(obs_list):
        t = time.perf_counter()
        a = policy.infer(dict(obs), noise=pinned_noise(int(seeds[i]), cfg.action_horizon))["actions"]
        ms.append((time.perf_counter() - t) * 1e3)
        b = policy.infer(dict(obs), noise=pinned_noise(int(seeds[i]) + ALT_SEED_OFFSET, cfg.action_horizon))["actions"]
        ref.append(np.asarray(a, np.float32))
        ref_alt.append(np.asarray(b, np.float32))
        print(f"obs {i}: actions {ref[-1].shape}, a[0,:9]={np.round(ref[-1][0, :9], 2)}  {ms[-1]:.0f} ms")

    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, actions=np.stack(ref), actions_alt=np.stack(ref_alt), seeds=seeds,
             alt_seed_offset=ALT_SEED_OFFSET, obs_path=str(args.obs), latency_ms=np.asarray(ms),
             dtype=args.dtype)
    print(f"wrote {out} (reference latency p50 {np.median(ms):.0f} ms)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
