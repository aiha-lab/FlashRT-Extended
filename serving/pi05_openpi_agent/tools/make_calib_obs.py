#!/usr/bin/env python3
"""Extract client-format observations from the LeRobot training dataset.

Produces the ``.npz`` the server takes as ``--calib-obs`` and the parity tools
take as ``--obs``. Each frame goes through the same preprocessing as the
rollout client: RGB 640x480 -> resize_with_pad(224) -> CHW uint8, state in
degrees (float64), prompt from ``meta/tasks.jsonl``.

Also stored (for sanity checks, not used by the server):
  ``actions_gt``  (N, H, D) dataset actions t..t+H-1 (edge-padded at episode end)
  ``episode``, ``frame`` indices.

Needs pyarrow and the ``ffmpeg`` CLI (AV1 decode); no torch/openpi/av.

    python -m serving.pi05_openpi_agent.tools.make_calib_obs --num-frames 16
    python -m serving.pi05_openpi_agent.tools.make_calib_obs --num-frames 8 --seed 1 \
        --episode-offset 5 --output /root/.cache/flashrt_serving/eval_pick_and_place_N_v1.npz
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
    __package__ = "serving.pi05_openpi_agent.tools"  # noqa: A001

from ..observation import IMAGE_HW, resize_with_pad, save_obs_npz, to_client_image  # noqa: E402

DEFAULT_DATASET = "/root/.cache/huggingface/lerobot/sm-park/pick_and_place_N_v1"
DEFAULT_OUTPUT = "/root/.cache/flashrt_serving/calib_pick_and_place_N_v1.npz"
# dataset video key -> client camera key (rollout POLICY_CAMERA_MAP / training repack)
CAMERAS = {"observation.images.cam_top": "cam_high", "observation.images.cam_wrist": "cam_right_wrist"}


def decode_frames(video: pathlib.Path, indices: list[int], width: int, height: int) -> list[np.ndarray]:
    """Decode the given frame indices (0-based) as HxWx3 uint8 RGB via ffmpeg."""
    order = sorted(set(indices))
    select = "+".join(f"eq(n\\,{i})" for i in order)
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select='{select}'",
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    frame_bytes = width * height * 3
    if len(raw) != frame_bytes * len(order):
        raise RuntimeError(f"{video}: expected {len(order)} frames, ffmpeg returned {len(raw) / frame_bytes:.2f}")
    frames = {i: np.frombuffer(raw, np.uint8, frame_bytes, k * frame_bytes).reshape(height, width, 3)
              for k, i in enumerate(order)}
    return [frames[i] for i in indices]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", default=DEFAULT_DATASET)
    p.add_argument("--num-frames", type=int, default=16, help="one frame per episode, episodes spread evenly")
    p.add_argument("--episode-offset", type=int, default=0, help="shift the episode grid (disjoint eval sets)")
    p.add_argument("--seed", type=int, default=0, help="frame position within each episode")
    p.add_argument("--horizon", type=int, default=50, help="length of the stored ground-truth action chunk")
    p.add_argument("--output", default=DEFAULT_OUTPUT)
    args = p.parse_args(argv)

    import pyarrow.parquet as pq

    root = pathlib.Path(args.dataset_root)
    info = json.loads((root / "meta" / "info.json").read_text())
    tasks = [json.loads(line) for line in (root / "meta" / "tasks.jsonl").read_text().splitlines() if line.strip()]
    task_by_index = {t["task_index"]: t["task"] for t in tasks}
    n_ep = int(info["total_episodes"])
    chunks = int(info.get("chunks_size", 1000))
    if not 1 <= args.num_frames <= n_ep:
        p.error(f"--num-frames must be in [1, {n_ep}]")

    step = n_ep / args.num_frames
    episodes = sorted({(int(i * step) + args.episode_offset) % n_ep for i in range(args.num_frames)})
    rng = np.random.default_rng(args.seed)

    obs_list, actions_gt, ep_idx, fr_idx = [], [], [], []
    for ep in episodes:
        chunk = ep // chunks
        table = pq.read_table(root / info["data_path"].format(episode_chunk=chunk, episode_index=ep))
        state = np.stack(table.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float64)
        action = np.stack(table.column("action").to_numpy(zero_copy_only=False)).astype(np.float64)
        task_index = int(table.column("task_index")[0].as_py())
        t = int(rng.integers(0, len(state)))
        images = {}
        for vkey, ckey in CAMERAS.items():
            feat = info["features"][vkey]
            h, w = feat["shape"][1], feat["shape"][2]
            video = root / info["video_path"].format(episode_chunk=chunk, video_key=vkey, episode_index=ep)
            (frame,) = decode_frames(video, [t], w, h)
            images[ckey] = to_client_image(resize_with_pad(frame, IMAGE_HW, IMAGE_HW))
        idx = np.minimum(np.arange(t, t + args.horizon), len(action) - 1)
        obs_list.append({"state": state[t], "images": images, "prompt": task_by_index[task_index]})
        actions_gt.append(action[idx])
        ep_idx.append(ep)
        fr_idx.append(t)
        print(f"episode {ep:4d} frame {t:4d}  state {np.round(state[t], 1)}")

    out = save_obs_npz(args.output, obs_list, actions_gt=np.stack(actions_gt),
                       episode=np.asarray(ep_idx), frame=np.asarray(fr_idx))
    print(f"wrote {len(obs_list)} observations -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
