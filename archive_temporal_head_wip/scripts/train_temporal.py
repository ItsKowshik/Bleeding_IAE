"""Train the temporal detector (TriDet-style: DINOv3 features -> Conv1D
backbone -> Max/Avg pooling pyramid -> cls/reg heads) on cached features.

Hyperparameters are plain constants below (no layered config system --
docs/plan.md's "keep it simple" decision for this folder). Every run writes
its own run directory with a log, metrics history, checkpoints, and a
provenance record, same spirit as surg_iae's convention.

Usage:
    python scripts/train_temporal.py [--epochs N] [--run-name NAME]
"""
import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch

from kowshik_iae import data
from kowshik_iae.decode import decode_video
from kowshik_iae.losses import compute_loss
from kowshik_iae.metrics import mean_average_precision
from kowshik_iae.model import TemporalDetector

RUNS_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/runs"

# --- hyperparameters (paper's starting point, docs/plan.md sec 6/8) ---
HIDDEN_DIM = 256
NUM_LEVELS = 7
LEARNING_RATE = 1e-4
DEFAULT_EPOCHS = 40
SEED = 1234
SCORE_THRESH = 1e-3
NMS_SIGMA = 0.5


def git_commit(repo_dir):
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, timeout=15)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def evaluate(model, video_ids, rows_by_video, class_names, device):
    model.eval()
    predictions = {c: [] for c in class_names}
    ground_truths = {c: {} for c in class_names}
    for vid in video_ids:
        features = data.load_features(vid)
        x = torch.from_numpy(features).unsqueeze(0).float().to(device)
        outputs = model(x)
        decoded = decode_video(outputs, class_names, score_thresh=SCORE_THRESH, nms_sigma=NMS_SIGMA)
        for c in class_names:
            predictions[c] += [(vid, s, e, sc) for s, e, sc in decoded[c]]
            ground_truths[c][vid] = [
                (s, e) for s, e in data.events_from_rows(rows_by_video[vid])[c]
            ]
    result = {}
    for c in class_names:
        per_thresh, mean_ap = mean_average_precision(predictions[c], ground_truths[c])
        result[c] = {"per_threshold": per_thresh, "mean_ap": mean_ap}
    result["mean_ap_over_classes"] = float(
        np.mean([result[c]["mean_ap"] for c in class_names if not np.isnan(result[c]["mean_ap"])])
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--run-name", type=str, default="temporal_v1")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}  epochs: {args.epochs}  run_name: {args.run_name}")

    class_names = list(data.CLASS_NAMES)
    rows_by_video = data.load_rows_by_video()
    splits = data.load_splits()
    train_videos = splits["train"]
    val_videos = splits["val"]
    print(f"train videos: {len(train_videos)}  val videos: {len(val_videos)}")

    model = TemporalDetector(in_dim=384, hidden_dim=HIDDEN_DIM, num_levels=NUM_LEVELS, class_names=class_names).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    print(f"model params: {sum(p.numel() for p in model.parameters()):,}")

    run_dir = os.path.join(RUNS_DIR, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "log.txt")
    metrics_history = []
    best_map = -1.0
    rng = np.random.default_rng(SEED)

    t_start = time.time()
    with open(log_path, "w") as log_f:
        for epoch in range(args.epochs):
            model.train()
            order = rng.permutation(len(train_videos))
            running_loss = 0.0
            for idx in order:
                vid = train_videos[idx]
                features = data.load_features(vid)
                x = torch.from_numpy(features).unsqueeze(0).float().to(device)
                events = data.events_from_rows(rows_by_video[vid])

                outputs = model(x)
                loss, _diag = compute_loss(outputs, events, model.level_ranges, class_names, device)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                running_loss += loss.item()

            train_loss = running_loss / len(train_videos)
            val_result = evaluate(model, val_videos, rows_by_video, class_names, device)

            line = (
                f"epoch {epoch:3d}  train_loss {train_loss:.4f}  "
                f"val_mAP {val_result['mean_ap_over_classes']:.4f}  "
                + "  ".join(f"{c}_AP {val_result[c]['mean_ap']:.4f}" for c in class_names)
            )
            print(line)
            log_f.write(line + "\n")
            log_f.flush()

            metrics_history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val": val_result,
            })

            torch.save(model.state_dict(), os.path.join(run_dir, "checkpoint_last.pt"))
            if val_result["mean_ap_over_classes"] > best_map:
                best_map = val_result["mean_ap_over_classes"]
                torch.save(model.state_dict(), os.path.join(run_dir, "checkpoint_best.pt"))
                log_f.write(f"  -> new best (val_mAP {best_map:.4f}), checkpoint_best.pt saved\n")

    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics_history, f, indent=2)

    provenance = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "git_commit": git_commit(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "seed": SEED,
        "epochs": args.epochs,
        "hidden_dim": HIDDEN_DIM,
        "num_levels": NUM_LEVELS,
        "learning_rate": LEARNING_RATE,
        "best_val_mAP": best_map,
        "total_seconds": round(time.time() - t_start, 1),
        "command": " ".join(sys.argv),
    }
    with open(os.path.join(run_dir, "provenance.json"), "w") as f:
        json.dump(provenance, f, indent=2)

    print(f"TRAINING OK, best val mAP {best_map:.4f}, run dir: {run_dir}")


if __name__ == "__main__":
    main()
