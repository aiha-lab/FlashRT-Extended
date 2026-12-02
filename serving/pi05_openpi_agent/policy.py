"""openpi-equivalent Pi0.5 policy on FlashRT (Jetson Thor).

Reproduces what openpi's ``create_trained_policy`` does for the
``pi05_pick_and_place_N_v2`` config, without importing openpi:

  openpi step                         here
  ----------------------------------  ---------------------------------------------
  AlohaSoloInputs(adapt_to_pi=False)  CHW->HWC, views [cam_high, cam_right_wrist]
                                      (masked left-wrist slot dropped: same positions
                                      and attention as openpi, num_views=2)
  Normalize(quantile)                 _normalize_state (float64, openpi formula)
  InjectDefaultPrompt                 default_prompt
  ResizeImages(224, 224)              observation.to_model_image
  TokenizePrompt(discrete_state)      tokenizer.install_flashrt_hook (9-dim, no pad)
  model (bf16, 10 steps, horizon 50)  flash_rt.load_model(..., action_horizon=50)
  Unnormalize(quantile)               FlashRT unnormalize_actions with OUR norm stats
  AlohaSoloOutputs(adapt_to_pi=False) identity -> actions (50, 32)
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import logging
import pathlib
import time
from typing import Any

import numpy as np

from . import tokenizer as _tok
from .observation import VIEW_KEYS, to_model_image

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT = "/root/.cache/openpi/openpi-assets/checkpoints/pi05-pick_and_place_N_v1-fp-v2"
DEFAULT_ASSET_ID = "sm-park/multitask_combined_N_v1"
DEFAULT_PROMPT = "pick up the corn and place it on the plate"
MODEL_ACTION_DIM = 32
PI05_STATE_PROMPT_MAX_LEN = 200  # FlashRT's exact-mode tokenizer max_len

# load_model options per precision tier. FP4 tiers must name encoder_p1_combiner
# explicitly: load_model forwards None otherwise and the FP4 frontend rejects it.
PRECISIONS: dict[str, dict[str, Any]] = {
    "fp8": {},
    "fp16": {"use_fp16": True, "use_fp8": False},
    "fp4": {"use_fp4": True, "use_fp4_decoder": False, "awq_alpha": 0.5,
            "encoder_p1_combiner": "epilogue_hw"},
    # docs/thor/pi05.md benchmark tier (validated there at horizon 10 only)
    "fp4_full": {"use_fp4": True, "use_fp4_decoder": True, "awq_alpha": 0.5,
                 "encoder_p1_combiner": "epilogue_hw_nod", "encoder_down_variant": 8},
}


@dataclasses.dataclass
class PolicyConfig:
    checkpoint: str = DEFAULT_CHECKPOINT
    asset_id: str = DEFAULT_ASSET_ID
    action_horizon: int = 50
    default_prompt: str | None = DEFAULT_PROMPT
    precision: str = "fp8"
    use_fa4: bool = False  # FA4 cannot run fixed-shape state prompts (attn_backend.set_fixed_shape)
    state_prompt_mode: str = "fixed"
    state_prompt_fixed_max_len: int = 64
    autotune: int = 3
    calib_percentile: float = 99.9
    warmup_iters: int = 10
    odd_prompt_fix: bool = True  # fixed mode only

    def __post_init__(self) -> None:
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {sorted(PRECISIONS)}, got {self.precision!r}")
        if self.state_prompt_mode not in ("fixed", "exact"):
            raise ValueError(f"state_prompt_mode must be 'fixed' or 'exact', got {self.state_prompt_mode!r}")
        if not 1 <= int(self.action_horizon) <= 256:
            raise ValueError(f"action_horizon must be in [1, 256], got {self.action_horizon}")
        if int(self.state_prompt_fixed_max_len) <= 0:
            raise ValueError("state_prompt_fixed_max_len must be positive")
        if self.use_fa4 and self.state_prompt_mode == "fixed":
            raise ValueError("use_fa4=True is not supported with state_prompt_mode='fixed' "
                             "(FlashRT Thor FA4 has no fixed-shape state-prompt attention); "
                             "use --no-fa4, or --state-prompt-mode exact (recaptures on prompt-length change)")

    @property
    def tokenizer_max_len(self) -> int:
        """max_len FlashRT passes to the tokenizer for a state prompt."""
        return int(self.state_prompt_fixed_max_len) if self.state_prompt_mode == "fixed" else PI05_STATE_PROMPT_MAX_LEN


# --------------------------------------------------------------------------
# Norm stats (R3)
# --------------------------------------------------------------------------
def load_norm_stats(checkpoint: str | pathlib.Path, asset_id: str) -> tuple[dict, pathlib.Path]:
    """Read ``<ckpt>/assets/<asset_id>/norm_stats.json`` (openpi layout)."""
    path = pathlib.Path(checkpoint) / "assets" / asset_id / "norm_stats.json"
    if not path.is_file():
        raise FileNotFoundError(f"norm_stats.json not found: {path}")
    data = json.loads(path.read_text())
    stats = data.get("norm_stats", data)
    for key in ("state", "actions"):
        if key not in stats or "q01" not in stats[key] or "q99" not in stats[key]:
            raise ValueError(f"{path}: missing {key}.q01/q99 (pi05 uses quantile normalization)")
    return stats, path


@contextlib.contextmanager
def _frontend_norm_stats(stats: dict):
    """Make the Thor frontend use ``stats`` instead of its own file search.

    FlashRT's search list does not contain ``assets/<asset_id>/`` and may pick up
    LIBERO stats from neighbouring directories, so the lookup is replaced for
    the duration of ``load_model`` only.
    """
    from flash_rt.frontends.torch.pi05_thor import Pi05TorchFrontendThor as cls

    original = cls.__dict__["_load_norm_stats"]

    def _load_norm_stats(self, checkpoint_dir):  # noqa: ARG001
        self.norm_stats = copy.deepcopy(stats)
        logger.info("FlashRT norm_stats injected by pi05_openpi_agent")

    cls._load_norm_stats = _load_norm_stats
    try:
        yield
    finally:
        cls._load_norm_stats = original


# --------------------------------------------------------------------------
# Odd prompt length correction
# --------------------------------------------------------------------------
_ODD_FIX: dict = {}


def install_fixed_mode_odd_prompt_fix() -> None:
    """Mask FlashRT's even-padding token in fixed state-prompt mode.

    FlashRT keeps ``S_sig + valid_lang`` even: for an odd-length prompt it
    appends a copy of the last token embedding as a *valid* (attended) token and
    starts the decoder RoPE one position late. openpi has no such token. Measured
    on this checkpoint (FP16 tier vs fp32 openpi): even-length prompts deviate
    0.0002-0.0004 (normalized RMSE), odd-length ones 0.0027-0.0069.

    Fixed mode already masks keys beyond a device-side valid length, so after
    FlashRT's ``set_prompt`` we set the valid length to the true
    ``S_sig + prompt_len`` (the copy falls outside it and is zeroed) and restart
    the decoder RoPE there. No recapture: both are read at graph replay.
    Exact mode has no masking and cannot be corrected this way.
    """
    from flash_rt.frontends.torch.pi05_thor import Pi05TorchFrontendThor as cls

    if _ODD_FIX.get("installed"):
        return
    original = cls.set_prompt

    def set_prompt(self, prompt_text, state=None):
        original(self, prompt_text, state=state)
        if not (self._fixed_shape_active and getattr(self, "_odd_prompt_fix", False)):
            return
        n = int(self.current_prompt_len)
        true_valid = int(self.sig_S) + n
        if true_valid % 2 == 0:
            return  # FlashRT added no extra token
        self._lang_emb[n:n + 1].zero_()                       # the duplicated row
        self._dec_rope.copy_(
            torch_cat_rope(self._kc_t, self._ks_t, true_valid, self.Sa))
        self._attn.set_fixed_valid_len(true_valid)

    def torch_cat_rope(kc, ks, start, sa):
        import torch

        return torch.cat([kc[start:start + sa, :, None], ks[start:start + sa, :, None]], dim=2).reshape(sa, 256)

    cls.set_prompt = set_prompt
    _ODD_FIX.update(installed=True, original=original)


# --------------------------------------------------------------------------
# Policy
# --------------------------------------------------------------------------
class Pi05OpenpiPolicy:
    """``infer(obs) -> {"actions": (H, 32) float32, ...}`` like an openpi Policy."""

    def __init__(self, config: PolicyConfig, calib_obs: list[dict]) -> None:
        import flash_rt

        if not calib_obs:
            raise ValueError("calib_obs must contain at least one observation")
        self.config = cfg = config
        ckpt = pathlib.Path(cfg.checkpoint)
        if not (ckpt / "model.safetensors").is_file():
            raise FileNotFoundError(f"model.safetensors not found in {ckpt}")

        self._stats, self.norm_stats_path = load_norm_stats(ckpt, cfg.asset_id)
        self._state_q01 = np.asarray(self._stats["state"]["q01"])
        self._state_q99 = np.asarray(self._stats["state"]["q99"])
        self.robot_dim = int(len(self._stats["actions"]["q01"]))
        logger.info("norm_stats: %s (state %d-dim, actions %d-dim)",
                    self.norm_stats_path, len(self._state_q01), self.robot_dim)

        # R1: openpi-equivalent tokenization inside FlashRT's set_prompt.
        _tok.install_flashrt_hook()
        self._tokenizer = _tok.OpenpiEquivalentTokenizer(cfg.tokenizer_max_len)
        install_fixed_mode_odd_prompt_fix()  # active per instance via _odd_prompt_fix

        t0 = time.perf_counter()
        with _frontend_norm_stats(self._stats):
            self._model = flash_rt.load_model(
                str(ckpt), config="pi05", framework="torch", hardware="thor",
                num_views=len(VIEW_KEYS), autotune=cfg.autotune,
                action_horizon=cfg.action_horizon,                      # R2
                state_prompt_mode=cfg.state_prompt_mode,                # R4
                state_prompt_fixed_max_len=cfg.state_prompt_fixed_max_len,
                use_fa4=cfg.use_fa4,
                **PRECISIONS[cfg.precision])                            # R5
        self._pipe = self._model.pipeline
        self._pipe._odd_prompt_fix = bool(cfg.odd_prompt_fix and cfg.state_prompt_mode == "fixed")
        self.frontend_class = type(self._pipe).__name__
        logger.info("FlashRT loaded: %s in %.1fs", self.frontend_class, time.perf_counter() - t0)

        # Startup guards.
        if int(getattr(self._pipe, "Sa", -1)) != cfg.action_horizon:
            raise RuntimeError(f"frontend action horizon {getattr(self._pipe, 'Sa', None)} != {cfg.action_horizon}")
        if self._pipe.norm_stats["actions"]["q01"] != self._stats["actions"]["q01"]:
            raise RuntimeError("frontend norm_stats were not replaced by the checkpoint's stats")
        if not _tok.hook_installed():
            raise RuntimeError("openpi-equivalent tokenizer hook is not installed")

        self.request_count = 0
        self.startup_s: dict[str, float] = {}
        self._prepare_runtime(calib_obs)

    # ---- startup ---------------------------------------------------------
    def _prepare_runtime(self, calib_obs: list[dict]) -> None:
        cfg = self.config
        # First call: set_prompt (graph capture) + lazy single-frame calibration.
        t0 = time.perf_counter()
        first = self.infer(calib_obs[0])
        self.startup_s["first_infer"] = time.perf_counter() - t0
        self._check_output(first["actions"])

        # Multi-frame calibration (FP8/FP4 activation scales). FP16 has none.
        if len(calib_obs) > 1 and cfg.precision != "fp16":
            t0 = time.perf_counter()
            frames = []
            for o in calib_obs:
                imgs, _, _ = self._prepare(o)
                frames.append({"image": imgs[0], "wrist_image": imgs[1]})
            self._model.calibrate(frames, percentile=cfg.calib_percentile)
            self.startup_s["calibrate"] = time.perf_counter() - t0
            logger.info("calibrated on %d frames (percentile %.2f) in %.1fs",
                        len(frames), cfg.calib_percentile, self.startup_s["calibrate"])
        elif cfg.precision != "fp16":
            logger.warning("only 1 calibration frame; pass --calib-obs with more real frames "
                           "(tools/make_calib_obs.py) for representative FP8/FP4 scales")

        # Warm-up so the first client request is not the slow one.
        t0 = time.perf_counter()
        lat = []
        for i in range(cfg.warmup_iters):
            out = self.infer(calib_obs[i % len(calib_obs)])
            self._check_output(out["actions"])
            lat.append(out["policy_timing"]["infer_ms"])
        self.startup_s["warmup"] = time.perf_counter() - t0
        if lat:
            logger.info("warm-up %d calls: infer p50 %.1f ms, max %.1f ms",
                        len(lat), float(np.median(lat)), float(np.max(lat)))
        self.request_count = 0

    def _check_output(self, actions: np.ndarray) -> None:
        exp = (self.config.action_horizon, MODEL_ACTION_DIM)
        if actions.shape != exp:
            raise RuntimeError(f"FlashRT actions shape {actions.shape}, expected {exp}")
        if not np.all(np.isfinite(actions)):
            raise RuntimeError("FlashRT actions contain NaN/Inf")

    # ---- per request -----------------------------------------------------
    def _normalize_state(self, state: np.ndarray) -> np.ndarray:
        """openpi ``Normalize._normalize_quantile``."""
        d = state.shape[-1]
        q01, q99 = self._state_q01[..., :d], self._state_q99[..., :d]
        return (state - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0

    def _prepare(self, obs: dict) -> tuple[list[np.ndarray], np.ndarray, str]:
        if not isinstance(obs, dict):
            raise ValueError(f"observation must be a dict, got {type(obs).__name__}")
        images = obs.get("images")
        if not isinstance(images, dict):
            raise ValueError("observation['images'] must be a dict of camera images")
        missing = [k for k in VIEW_KEYS if k not in images]
        if missing:
            raise ValueError(f"missing cameras {missing}; got {sorted(images)}; expected {list(VIEW_KEYS)}")
        imgs = [to_model_image(images[k]) for k in VIEW_KEYS]

        if "state" not in obs:
            raise ValueError("observation['state'] is required (pi05 puts state in the prompt)")
        state = np.asarray(obs["state"])
        if state.ndim != 1 or state.shape[0] != len(self._state_q01):
            raise ValueError(f"state must have shape ({len(self._state_q01)},), got {state.shape}")
        if not np.all(np.isfinite(state)):
            raise ValueError(f"state contains NaN/Inf: {state}")
        state_norm = self._normalize_state(state)

        prompt = obs.get("prompt")
        if prompt is not None and not isinstance(prompt, str):
            prompt = np.asarray(prompt).item()
            prompt = prompt.decode() if isinstance(prompt, bytes) else str(prompt)
        if not prompt:
            prompt = self.config.default_prompt
        if not prompt:
            raise ValueError("observation has no prompt and no default prompt is configured")
        return imgs, state_norm, prompt

    def infer(self, obs: dict, *, noise_seed: int | None = None) -> dict[str, Any]:
        """Run one action chunk. ``noise_seed`` pins FlashRT's numpy noise (parity tests)."""
        t0 = time.perf_counter()
        imgs, state_norm, prompt = self._prepare(obs)
        prompt_len = self._tokenizer.prompt_len(prompt, state_norm)
        if prompt_len > self._tokenizer.max_len:
            raise ValueError(f"prompt is {prompt_len} tokens, over the limit {self._tokenizer.max_len} "
                             f"(state_prompt_mode={self.config.state_prompt_mode})")
        t1 = time.perf_counter()
        if noise_seed is not None:
            np.random.seed(noise_seed)  # FlashRT draws np.random.randn(Sa, 32) inside infer()
        actions = self._model.predict(images=imgs, prompt=prompt, state=state_norm)
        t2 = time.perf_counter()

        # The frontend must have built exactly the openpi prompt (R1).
        got = int(getattr(self._pipe, "current_prompt_len", -1))
        if got != prompt_len:
            raise RuntimeError(f"FlashRT built a {got}-token prompt, openpi-equivalent is {prompt_len}; "
                               "tokenizer hook is not effective")
        if self._pipe._odd_prompt_fix:  # noqa: SLF001  (B3: attended prefix must be exactly the prompt)
            valid = int(self._pipe._attn.enc_seqused.item())  # noqa: SLF001
            if valid != int(self._pipe.sig_S) + prompt_len:
                raise RuntimeError(f"attention valid length {valid} != {int(self._pipe.sig_S) + prompt_len}")
        actions = np.asarray(actions, dtype=np.float32)
        self.request_count += 1
        return {
            "actions": actions,
            "policy_timing": {
                "infer_ms": (t2 - t1) * 1e3,
                "prepare_ms": (t1 - t0) * 1e3,
                "prompt_tokens": prompt_len,
            },
        }

    # ---- info ------------------------------------------------------------
    @property
    def metadata(self) -> dict[str, Any]:
        cfg = self.config
        return {
            "server": "flashrt-pi05-openpi-agent",
            "backend": "flashrt",
            "frontend": self.frontend_class,
            "precision": cfg.precision,
            "action_horizon": cfg.action_horizon,
            "action_dim": MODEL_ACTION_DIM,
            "robot_action_dim": self.robot_dim,
            "cameras": list(VIEW_KEYS),
            "state_prompt_mode": cfg.state_prompt_mode,
            "state_prompt_fixed_max_len": cfg.state_prompt_fixed_max_len,
            "odd_prompt_fix": bool(self._pipe._odd_prompt_fix),  # noqa: SLF001
            "checkpoint": str(cfg.checkpoint),
            "asset_id": cfg.asset_id,
        }
