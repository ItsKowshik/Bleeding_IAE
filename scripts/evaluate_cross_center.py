"""Cross-center generalization check: run the Strasbourg-trained temporal_v1
checkpoint on Bern, with no retraining, and compare its AP@tIoU there against
its own Strasbourg validation numbers.

Known confound, stated up front rather than after the fact (surg_iae R4):
Bern differs from Strasbourg in resolution (720x576 vs 854x480), base rate
(11.03% vs 7.88%), and procedure length (1:12:50 vs 1:50:40). A drop in
performance could be genuine failure to generalize, or one of these three
confounds, or some mix -- a single aggregate number cannot separate them.
This script reports the number; it does not diagnose which cause it is.

Uses the archived trained checkpoint (temporal_v1, epoch 30) -- see
docs/plan.md's repo layout note.
"""
import csv
import os
import sys
from collections import defaultdict

ARCHIVE_SRC = os.path.join(os.path.dirname(__file__), "..", "archive_temporal_head_wip", "src")
sys.path.insert(0, ARCHIVE_SRC)

import numpy as np
import torch

from kowshik_iae.decode import decode_video
from kowshik_iae.metrics import mean_average_precision
from kowshik_iae.model import TemporalDetector

FRAMES_CSV = "/storage/projects/vinkle/surg_iae/data/index/frames.csv"
BERN_FEATURES_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/data/features/dinov3_vits16_bern"
CHECKPOINT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "archive_temporal_head_wip",
    "runs", "temporal_v1", "checkpoint_best.pt",
)
OUT_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/runs/cross_center_bern"
CLASS_NAMES = ("bleeding", "mechanical")
SCORE_THRESH = 1e-3
NMS_SIGMA = 0.5

# Strasbourg validation numbers, same checkpoint, same metric -- from
# archive_temporal_head_wip/runs/temporal_v1/log.txt epoch 30 (best), not
# recomputed here, quoted as the reference point.
STRASBOURG_VAL_REFERENCE = {
    "bleeding": 0.1718,
    "mechanical": 0.0017,
    "mean_ap_over_classes": 0.0868,
}


def load_bern_rows():
    rows_by_video = defaultdict(list)
    with open(FRAMES_CSV) as f:
        for row in csv.DictReader(f):
            if row["center"] == "bern":
                rows_by_video[row["video_id"]].append(row)
    for vid in rows_by_video:
        rows_by_video[vid].sort(key=lambda r: int(r["frame_id"]))
    return rows_by_video


def events_from_rows(rows, class_names=CLASS_NAMES):
    """Same run-length scan as archive_temporal_head_wip/src/kowshik_iae/data.py,
    duplicated here rather than imported so this script works from a plain
    rows list built with the Bern-specific loader above."""
    events = {c: [] for c in class_names}
    for c in class_names:
        start = None
        for i, r in enumerate(rows):
            v = int(r[c])
            if v == 1 and start is None:
                start = i
            if v == 0 and start is not None:
                events[c].append((float(start), float(i)))
                start = None
        if start is not None:
            events[c].append((float(start), float(len(rows))))
    return events


def load_bern_features(video_id):
    data = np.load(os.path.join(BERN_FEATURES_DIR, f"{video_id}.npz"))
    return data["embedding"]


def main():
    device = "cpu"
    rows_by_video = load_bern_rows()
    bern_videos = sorted(rows_by_video.keys())
    print(f"Bern videos: {len(bern_videos)}")

    model = TemporalDetector(in_dim=384, hidden_dim=256, num_levels=7, class_names=list(CLASS_NAMES)).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()
    print(f"loaded checkpoint: {CHECKPOINT_PATH}")

    predictions = {c: [] for c in CLASS_NAMES}
    ground_truths = {c: {} for c in CLASS_NAMES}
    total_events = {c: 0 for c in CLASS_NAMES}

    with torch.no_grad():
        for vid in bern_videos:
            features = load_bern_features(vid)
            x = torch.from_numpy(features).unsqueeze(0).float().to(device)
            outputs = model(x)
            decoded = decode_video(outputs, list(CLASS_NAMES), score_thresh=SCORE_THRESH, nms_sigma=NMS_SIGMA)
            events = events_from_rows(rows_by_video[vid])
            for c in CLASS_NAMES:
                predictions[c] += [(vid, s, e, sc) for s, e, sc in decoded[c]]
                ground_truths[c][vid] = events[c]
                total_events[c] += len(events[c])

    print(f"Bern ground-truth events: { {c: total_events[c] for c in CLASS_NAMES} }")

    result = {}
    for c in CLASS_NAMES:
        per_thresh, mean_ap = mean_average_precision(predictions[c], ground_truths[c])
        result[c] = {"per_threshold": {str(k): v for k, v in per_thresh.items()}, "mean_ap": mean_ap}
        print(f"\n{c}: Bern AP@tIoU = {mean_ap:.4f}  "
              f"(Strasbourg val was {STRASBOURG_VAL_REFERENCE[c]:.4f})")
        for k, v in per_thresh.items():
            print(f"  tIoU {k}: {v:.4f}")

    mean_bern = float(np.mean([result[c]["mean_ap"] for c in CLASS_NAMES if not np.isnan(result[c]["mean_ap"])]))
    result["mean_ap_over_classes"] = mean_bern
    print(f"\nmean over classes: Bern {mean_bern:.4f}  "
          f"(Strasbourg val was {STRASBOURG_VAL_REFERENCE['mean_ap_over_classes']:.4f})")

    print("\nReminder -- confounds not separated by this number (R4): "
          "resolution (720x576 vs 854x480), base rate (11.03% vs 7.88%), "
          "procedure length (1:12:50 vs 1:50:40).")

    os.makedirs(OUT_DIR, exist_ok=True)
    import json
    with open(os.path.join(OUT_DIR, "result.json"), "w") as f:
        json.dump({"bern": result, "strasbourg_val_reference": STRASBOURG_VAL_REFERENCE}, f, indent=2)
    print(f"\nwrote {OUT_DIR}/result.json")
    print("CROSS-CENTER EVAL OK")


if __name__ == "__main__":
    main()
