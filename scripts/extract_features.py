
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
OUT_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/data/features/dinov3_vits16"
CHECKPOINT = "vit_small_patch16_dinov3.lvd1689m"
BATCH_SIZE = 256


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
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir,
            capture_output=True, text=True, timeout=15,
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except Exception:
        return None


def write_provenance(out_path, extra):
    """No loss/metrics here -- this is frozen-model inference, not training.
    What stands in for them: a record of what ran, on what data, how fast,
    and a note that per-video frame-order was verified against frames.csv
    (see the assert in main() -- this file only gets written if every one
    passed). Same spirit as surgiae's provenance.json, standalone here since
    this script doesn't use surgiae's config system.
    """
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_node": os.environ.get("SLURMD_NODENAME"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": git_commit(repo_dir),
        "checkpoint": CHECKPOINT,
        "batch_size": BATCH_SIZE,
        "frame_order_verified": True,  # only reached if every per-video assert passed
    }
    record.update(extra)
    with open(out_path, "w") as f:
        json.dump(record, f, indent=2)
    print(f"wrote provenance to {out_path}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    print(f"device: {device}  num_workers: {num_workers}")

    model = timm.create_model(CHECKPOINT, pretrained=True, num_classes=0).to(device).eval()
    data_cfg = timm.data.resolve_data_config({}, model=model)
    transform = timm.data.create_transform(**data_cfg)
    print(f"data config: {data_cfg}")

    rows_by_video = load_strasbourg_rows()
    total_frames = sum(len(r) for r in rows_by_video.values())
    print(f"{len(rows_by_video)} Strasbourg videos, {total_frames} total labelled frames")

    os.makedirs(OUT_DIR, exist_ok=True)

    all_rows = [row for rows in rows_by_video.values() for row in rows]
    dataset = FrameDataset(all_rows, transform)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    # accumulate embeddings per video, flush to disk once a video is complete
    buffers = defaultdict(list)
    done_frames = 0
    t0 = time.time()

    with torch.no_grad():
        for images, video_ids, frame_ids in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=(device == "cuda")):
                embeddings = model(images).float().cpu().numpy()
            for vid, fid, emb in zip(video_ids, frame_ids.numpy(), embeddings):
                buffers[vid].append((int(fid), emb))
            done_frames += len(video_ids)
            if done_frames % (BATCH_SIZE * 20) == 0:
                rate = done_frames / (time.time() - t0)
                print(f"{done_frames}/{total_frames} frames  ({rate:.0f} img/s)")

    print(f"extraction done in {time.time() - t0:.1f}s, writing per-video caches")
    for vid, items in buffers.items():
        items.sort(key=lambda x: x[0])
        frame_id_arr = np.array([fid for fid, _ in items], dtype=np.int32)
        embedding_arr = np.stack([emb for _, emb in items]).astype(np.float32)
        expected = np.array([int(r["frame_id"]) for r in rows_by_video[vid]], dtype=np.int32)
        assert np.array_equal(frame_id_arr, expected), f"frame_id order mismatch for {vid}"
        np.savez(
            os.path.join(OUT_DIR, f"{vid}.npz"),
            frame_id=frame_id_arr,
            embedding=embedding_arr,
        )

    elapsed = time.time() - t0
    print(f"wrote {len(buffers)} video caches to {OUT_DIR}")

    write_provenance(
        os.path.join(OUT_DIR, "provenance.json"),
        {
            "num_videos": len(buffers),
            "total_frames": int(total_frames),
            "embedding_dim": int(next(iter(buffers.values()))[0][1].shape[0]),
            "extraction_seconds": round(elapsed, 1),
            "throughput_img_per_s": round(total_frames / elapsed, 1),
        },
    )
    print("EXTRACTION OK")


if __name__ == "__main__":
    main()
