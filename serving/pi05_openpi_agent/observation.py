"""Client observation format, image conversion and observation files.

Client format (rollout/main.py ``_query_policy``)::

    {"state":  float64[9]            # joint degrees, motor order
     "images": {"cam_high":        uint8[3, 224, 224],   # CHW, RGB
                "cam_right_wrist": uint8[3, 224, 224]},
     "prompt": str}

Observation files hold a list of such dicts. ``.npz`` (no pickle) is the
native format written by tools/make_calib_obs.py; ``.pkl`` (openpi's
``warmup_obs.pkl`` style: one dict or a list of dicts) is accepted too.
"""

from __future__ import annotations

import pathlib
import pickle
from typing import Any

import numpy as np

# openpi slot order with the masked left-wrist slot removed:
#   base_0_rgb <- cam_high, right_wrist_0_rgb <- cam_right_wrist
VIEW_KEYS = ("cam_high", "cam_right_wrist")
IMAGE_HW = 224

DEFAULT_OBS_PATH = pathlib.Path(__file__).parent / "assets" / "default_obs.npz"


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------
def resize_with_pad(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Same as ``openpi_client.image_tools.resize_with_pad`` (PIL BILINEAR + zero pad), HWC uint8."""
    from PIL import Image

    if image.shape[:2] == (height, width):
        return image
    pil = Image.fromarray(image)
    cur_width, cur_height = pil.size
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized = pil.resize((resized_width, resized_height), resample=Image.BILINEAR)
    canvas = Image.new(resized.mode, (width, height), 0)
    canvas.paste(resized, (max(0, int((width - resized_width) / 2)), max(0, int((height - resized_height) / 2))))
    return np.asarray(canvas)


def to_model_image(img: Any) -> np.ndarray:
    """Client image -> HWC uint8 224x224, as openpi's input chain does it.

    openpi ``AlohaSoloInputs``: float images become ``(255 * img).astype(uint8)``
    and CHW becomes HWC. ``ResizeImages(224, 224)`` then pads/resizes.
    HWC input is accepted as well (channel axis detected by size 3).
    """
    arr = np.asarray(img)
    if arr.ndim != 3:
        raise ValueError(f"image must be 3-D (CHW or HWC), got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        arr = (255 * arr).astype(np.uint8)
    elif arr.dtype != np.uint8:
        raise ValueError(f"image dtype must be uint8 or float, got {arr.dtype}")
    if arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    elif arr.shape[-1] != 3:
        raise ValueError(f"cannot find a 3-channel axis in image shape {arr.shape}")
    arr = resize_with_pad(arr, IMAGE_HW, IMAGE_HW)
    return np.ascontiguousarray(arr)


def to_client_image(img_hwc: np.ndarray) -> np.ndarray:
    """HWC uint8 -> CHW uint8 (what rollout sends)."""
    return np.ascontiguousarray(np.transpose(np.asarray(img_hwc), (2, 0, 1)))


# --------------------------------------------------------------------------
# Observation files
# --------------------------------------------------------------------------
def save_obs_npz(path: str | pathlib.Path, obs_list: list[dict], **extra: np.ndarray) -> pathlib.Path:
    """Write client-format observations as a pickle-free npz.

    Arrays: ``state (N, D) float64``, ``<view> (N, 3, 224, 224) uint8`` per view,
    ``prompt (N,) str``, plus any ``extra`` arrays with leading dim N.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "state": np.stack([np.asarray(o["state"], dtype=np.float64) for o in obs_list]),
        "prompt": np.asarray([str(o["prompt"]) for o in obs_list]),
    }
    for k in VIEW_KEYS:
        arrays[k] = np.stack([np.asarray(o["images"][k], dtype=np.uint8) for o in obs_list])
    for k, v in extra.items():
        arrays[k] = np.asarray(v)
    np.savez_compressed(path, **arrays)
    return path


def load_obs_file(path: str | pathlib.Path) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Read observations. Returns (obs_list, extra_arrays)."""
    path = pathlib.Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"observation file not found: {path}")
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        n = len(arrays["state"])
        obs_list = [
            {"state": arrays["state"][i],
             "images": {k: arrays[k][i] for k in VIEW_KEYS},
             "prompt": str(arrays["prompt"][i])}
            for i in range(n)
        ]
        known = {"state", "prompt", *VIEW_KEYS}
        return obs_list, {k: v for k, v in arrays.items() if k not in known}
    if path.suffix in (".pkl", ".pickle"):
        data = pickle.loads(path.read_bytes())  # trusted local file only
        obs_list = list(data) if isinstance(data, (list, tuple)) else [data]
        if not obs_list or not all(isinstance(o, dict) for o in obs_list):
            raise ValueError(f"{path}: expected an obs dict or a list of obs dicts")
        return obs_list, {}
    raise ValueError(f"unsupported observation file type: {path.suffix} (use .npz or .pkl)")
