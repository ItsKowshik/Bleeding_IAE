"""Cross-center zero-shot check (Strasbourg -> Bern, no retraining) for the
temporal adapter checkpoints -- both the 2-layer (temporal_temporal_adapter_v1)
and 5-layer (temporal_temporal_adapter_5layer_v1) variants, docs/plan.md's
"Temporal adapter ablation" section.

No new Bern feature cache needed: the temporal adapter consumes the same
pooled DINOv3 vectors the control model uses (dinov3_vits16_bern/), not
patch tokens.

Same confound caveat as every other cross-center script (surg_iae R4):
Bern differs from Strasbourg in resolution, base rate, and procedure
length -- this number alone can't separate genuine generalization
failure from those confounds.

Usage:
    python scripts/evaluate_cross_center_temporal_adapter.py --layers 2
    python scripts/evaluate_cross_center_temporal_adapter.py --layers 5
"""
import argparse
import csv
import json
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
CLASS_NAMES = ("bleeding", "mechanical")
SCORE_THRESH = 1e-3
NMS_SIGMA = 0.5
TEMPORAL_ADAPTER_HEADS = 6

VARIANTS = {
    2: {
        "checkpoint": "/storage/projects/vinkle/surg_iae/code/kowshik/runs/temporal_temporal_adapter_v1/checkpoint_best.pt",
        "out_dir": "/storage/projects/vinkle/surg_iae/code/kowshik/runs/cross_center_bern_temporal_adapter_2layer",
        # Strasbourg val numbers, same checkpoint, same metric -- from
        # runs/temporal_temporal_adapter_v1/log.txt epoch 38 (best).
        "strasbourg_val_reference": {"bleeding": 0.1675, "mechanical": 0.0082, "mean_ap_over_classes": 0.0879},
    },
    5: {
        "checkpoint": "/storage/projects/vinkle/surg_iae/code/kowshik/runs/temporal_temporal_adapter_5layer_v1/checkpoint_best.pt",
        "out_dir": "/storage/projects/vinkle/surg_iae/code/kowshik/runs/cross_center_bern_temporal_adapter_5layer",
        # from runs/temporal_temporal_adapter_5layer_v1/log.txt epoch 27 (best).
        "strasbourg_val_reference": {"bleeding": 0.1758, "mechanical": 0.0031, "mean_ap_over_classes": 0.0895},
    },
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, required=True, choices=[2, 5])
    args = parser.parse_args()
    variant = VARIANTS[args.layers]

    device = "cpu"
    rows_by_video = load_bern_rows()
    bern_videos = sorted(rows_by_video.keys())
    print(f"temporal adapter, {args.layers} layers")
    print(f"Bern videos: {len(bern_videos)}")

    model = TemporalDetector(
        in_dim=384, hidden_dim=256, num_levels=7, class_names=list(CLASS_NAMES),
        use_temporal_adapter=True, temporal_adapter_layers=args.layers,
        temporal_adapter_heads=TEMPORAL_ADAPTER_HEADS,
    ).to(device)
    model.load_state_dict(torch.load(variant["checkpoint"], map_location=device))
    model.eval()
    print(f"loaded checkpoint: {variant['checkpoint']}")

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
              f"(Strasbourg val was {variant['strasbourg_val_reference'][c]:.4f})")
        for k, v in per_thresh.items():
            print(f"  tIoU {k}: {v:.4f}")

    mean_bern = float(np.mean([result[c]["mean_ap"] for c in CLASS_NAMES if not np.isnan(result[c]["mean_ap"])]))
    result["mean_ap_over_classes"] = mean_bern
    print(f"\nmean over classes: Bern {mean_bern:.4f}  "
          f"(Strasbourg val was {variant['strasbourg_val_reference']['mean_ap_over_classes']:.4f})")

    print("\nReminder -- confounds not separated by this number (R4): "
          "resolution (720x576 vs 854x480), base rate (11.03% vs 7.88%), "
          "procedure length (1:12:50 vs 1:50:40).")

    os.makedirs(variant["out_dir"], exist_ok=True)
    with open(os.path.join(variant["out_dir"], "result.json"), "w") as f:
        json.dump({"bern": result, "strasbourg_val_reference": variant["strasbourg_val_reference"]}, f, indent=2)
    print(f"\nwrote {variant['out_dir']}/result.json")
    print("CROSS-CENTER EVAL OK")


if __name__ == "__main__":
    main()
