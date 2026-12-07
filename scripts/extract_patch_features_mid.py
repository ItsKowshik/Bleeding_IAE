"""Second depth for the multi-depth spatial adapter ablation (docs/plan.md):
mid-transformer-block (index 5 of 12, roughly half-depth) patch tokens,
alongside the existing final-block cache (extract_patch_features.py,
data/features/dinov3_vits16_patches/) which is reused as-is for the other
depth -- no need to re-extract it.

Uses timm's forward_intermediates (norm=True, output_fmt='NLC') to read
out block 5's tokens with the model's own final LayerNorm applied, so both
depths are on a comparable scale. This is an approximation (that norm was
trained for the last block, not block 5) but a reasonable one for a small
trained adapter to correct for -- DBT-Bleed's own multi-depth adapters
make the same simplifying choice.

Same 70 Strasbourg videos, same per-video-flush pattern as
extract_patch_features.py (patch tokens are too big to buffer all 70
videos in RAM at once).
"""
import csv
import json
import os
import platform
import socket
import subprocess
import sys
import time
from collections import defaultdict

os.environ.setdefault("HF_HOME", "/storage/projects/vinkle/surg_iae/data/hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

FRAMES_CSV = "/storage/projects/vinkle/surg_iae/data/index/frames.csv"
FRAMES_ROOT = (
    "/storage/projects/vinkle/datasets_pt_models/MultiBypass140/datasets/MultiBypass140"
)
OUT_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/data/features/dinov3_vits16_patches_mid"
CHECKPOINT = "vit_small_patch16_dinov3.lvd1689m"
BATCH_SIZE = 128
MID_BLOCK_INDEX = 5  # 0-indexed, block 6 of 12


class FrameDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        path = os.path.join(FRAMES_ROOT, row["rel_path"])
        image = Image.open(path).convert("RGB")
        return self.transform(image), row["video_id"], int(row["frame_id"])


def load_strasbourg_rows():
    rows_by_video = defaultdict(list)
    with open(FRAMES_CSV) as f:
        for row in csv.DictReader(f):
            if row["center"] == "strasbourg":
                rows_by_video[row["video_id"]].append(row)
    for vid in rows_by_video:
        rows_by_video[vid].sort(key=lambda r: int(r["frame_id"]))
    return rows_by_video


def git_commit(repo_dir):
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, timeout=15)
        return result.stdout.strip() if result.returncode == 0 else None
    except Exception:
        return None


def write_provenance(out_path, extra):
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": git_commit(repo_dir),
        "checkpoint": CHECKPOINT,
        "batch_size": BATCH_SIZE,
        "dtype": "float16",
        "mid_block_index": MID_BLOCK_INDEX,
        "frame_order_verified": True,
    }
    record.update(extra)
    with open(out_path, "w") as f:
        json.dump(record, f, indent=2)
    print(f"wrote provenance to {out_path}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    print(f"device: {device}  num_workers: {num_workers}")

    model = timm.create_model(CHECKPOINT, pretrained=True).to(device).eval()
    data_cfg = timm.data.resolve_data_config({}, model=model)
    transform = timm.data.create_transform(**data_cfg)
    print(f"data config: {data_cfg}  mid_block_index: {MID_BLOCK_INDEX}  num blocks: {len(model.blocks)}")

    rows_by_video = load_strasbourg_rows()
    total_frames = sum(len(r) for r in rows_by_video.values())
    print(f"{len(rows_by_video)} Strasbourg videos, {total_frames} total labelled frames")

    os.makedirs(OUT_DIR, exist_ok=True)

    all_rows = [row for rows in rows_by_video.values() for row in rows]
    dataset = FrameDataset(all_rows, transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers, pin_memory=True)

    buffers = defaultdict(list)
    done_frames = 0
    t0 = time.time()
    expected_counts = {vid: len(rows) for vid, rows in rows_by_video.items()}
    written_videos = 0

    def flush_video(vid):
        items = buffers.pop(vid)
        items.sort(key=lambda x: x[0])
        frame_id_arr = np.array([fid for fid, _ in items], dtype=np.int32)
        patch_arr = np.stack([emb for _, emb in items]).astype(np.float16)
        expected = np.array([int(r["frame_id"]) for r in rows_by_video[vid]], dtype=np.int32)
        assert np.array_equal(frame_id_arr, expected), f"frame_id order mismatch for {vid}"
        np.savez(
            os.path.join(OUT_DIR, f"{vid}.npz"),
            frame_id=frame_id_arr,
            patch_tokens=patch_arr,  # (T, 256, 384), float16 -- mid-block, not final
        )

    with torch.no_grad():
        for images, video_ids, frame_ids in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=(device == "cuda")):
                (tokens,) = model.forward_intermediates(
                    images, indices=[MID_BLOCK_INDEX], norm=True,
                    intermediates_only=True, output_fmt="NLC",
                )  # (B, 256, 384)
            patch_tokens = tokens.float().half().cpu().numpy()
            for vid, fid, emb in zip(video_ids, frame_ids.numpy(), patch_tokens):
                buffers[vid].append((int(fid), emb))
                if len(buffers[vid]) == expected_counts[vid]:
                    flush_video(vid)
                    written_videos += 1
            done_frames += len(video_ids)
            if done_frames % (BATCH_SIZE * 20) == 0:
                rate = done_frames / (time.time() - t0)
                print(f"{done_frames}/{total_frames} frames  ({rate:.0f} img/s)  "
                      f"({written_videos} video caches written so far)")

    assert not buffers, f"videos never reached their expected frame count: {list(buffers.keys())}"
    elapsed = time.time() - t0
    print(f"wrote {written_videos} video caches to {OUT_DIR}")

    write_provenance(
        os.path.join(OUT_DIR, "provenance.json"),
        {
            "num_videos": written_videos,
            "total_frames": int(total_frames),
            "extraction_seconds": round(elapsed, 1),
            "throughput_img_per_s": round(total_frames / elapsed, 1),
        },
    )
    print("MID-DEPTH PATCH EXTRACTION OK")


if __name__ == "__main__":
    main()
