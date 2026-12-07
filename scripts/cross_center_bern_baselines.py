"""Two Bern-specific floors for the cross-center result in
evaluate_cross_center.py (model on Bern: bleeding 0.1307, mechanical 0.0181),
so that number has something fair to be judged against, not just Strasbourg's
own floor.

1. Random-init floor: same architecture, random (untrained) weights, run
   through the identical decode+eval pipeline on all 70 Bern videos. Answers:
   what does this AP@tIoU metric read as on Bern from an uninformative model,
   given Bern's own event geometry (fewer, shorter mechanical events, higher
   base rate)?

2. Step-prior floor: no image read, no Bern data used at all -- score every
   Bern frame by its operative step's STRASBOURG-training positive rate
   (reusing archive_temporal_head_wip/scripts/baseline_step_prior.py's own
   functions, not reimplemented). This is the fair "no-image" cross-center
   comparator: like the trained model, it never saw Bern; unlike the trained
   model, it never read a pixel either.

Both scored with the same AP@tIoU code as the real result.
"""
import csv
import os
import sys
from collections import defaultdict

ARCHIVE_SRC = os.path.join(os.path.dirname(__file__), "..", "archive_temporal_head_wip", "src")
ARCHIVE_SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "archive_temporal_head_wip", "scripts")
sys.path.insert(0, ARCHIVE_SRC)
sys.path.insert(0, ARCHIVE_SCRIPTS)

import numpy as np
import torch

from kowshik_iae import data
from kowshik_iae.decode import decode_video
from kowshik_iae.metrics import mean_average_precision
from kowshik_iae.model import TemporalDetector
from baseline_step_prior import compute_step_rates, step_segments

FRAMES_CSV = "/storage/projects/vinkle/surg_iae/data/index/frames.csv"
BERN_FEATURES_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/data/features/dinov3_vits16_bern"
CLASS_NAMES = ("bleeding", "mechanical")
SCORE_THRESH = 1e-3
NMS_SIGMA = 0.5
SEED = 1234

MODEL_ON_BERN = {"bleeding": 0.1307, "mechanical": 0.0181, "mean_ap_over_classes": 0.0744}
STRASBOURG_VAL_REFERENCE = {"bleeding": 0.1718, "mechanical": 0.0017, "mean_ap_over_classes": 0.0868}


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
    d = np.load(os.path.join(BERN_FEATURES_DIR, f"{video_id}.npz"))
    return d["embedding"]


def report(name, result, class_names=CLASS_NAMES):
    print(f"\n--- {name} ---")
    for c in class_names:
        print(f"  {c}: AP@tIoU = {result[c]['mean_ap']:.4f}")
    print(f"  mean over classes: {result['mean_ap_over_classes']:.4f}")


def random_init_floor(bern_rows_by_video, bern_videos):
    torch.manual_seed(SEED)
    model = TemporalDetector(in_dim=384, hidden_dim=256, num_levels=7, class_names=list(CLASS_NAMES))
    model.eval()

    predictions = {c: [] for c in CLASS_NAMES}
    ground_truths = {c: {} for c in CLASS_NAMES}
    with torch.no_grad():
        for vid in bern_videos:
            features = load_bern_features(vid)
            x = torch.from_numpy(features).unsqueeze(0).float()
            outputs = model(x)
            decoded = decode_video(outputs, list(CLASS_NAMES), score_thresh=SCORE_THRESH, nms_sigma=NMS_SIGMA)
            events = events_from_rows(bern_rows_by_video[vid])
            for c in CLASS_NAMES:
                predictions[c] += [(vid, s, e, sc) for s, e, sc in decoded[c]]
                ground_truths[c][vid] = events[c]

    result = {}
    for c in CLASS_NAMES:
        _per_thresh, mean_ap = mean_average_precision(predictions[c], ground_truths[c])
        result[c] = {"mean_ap": mean_ap}
    result["mean_ap_over_classes"] = float(np.mean([result[c]["mean_ap"] for c in CLASS_NAMES]))
    return result


def step_prior_floor(bern_rows_by_video, bern_videos):
    # rates come from Strasbourg's own fold-0 TRAIN split only -- same
    # numbers baseline_step_prior.py already computed for the Strasbourg
    # comparison, recomputed here so this script is self-contained.
    strasbourg_rows_by_video = data.load_rows_by_video()
    strasbourg_splits = data.load_splits()
    strasbourg_train_rows = [r for v in strasbourg_splits["train"] for r in strasbourg_rows_by_video[v]]
    rates, overall_rate = compute_step_rates(strasbourg_train_rows, list(CLASS_NAMES))
    print(f"Strasbourg-derived step rates: {len(rates)} distinct steps seen in Strasbourg training")

    predictions = {c: [] for c in CLASS_NAMES}
    ground_truths = {c: {} for c in CLASS_NAMES}
    n_unseen = 0
    for vid in bern_videos:
        rows = bern_rows_by_video[vid]
        segments = step_segments(rows)
        for c in CLASS_NAMES:
            for start, end, step in segments:
                score = rates[step][c] if step in rates else overall_rate[c]
                predictions[c].append((vid, start, end, score))
            if c == CLASS_NAMES[0]:
                for _start, _end, step in segments:
                    if step not in rates:
                        n_unseen += 1
        ground_truths_events = events_from_rows(rows)
        for c in CLASS_NAMES:
            ground_truths[c][vid] = ground_truths_events[c]

    print(f"Bern step-segments with a step unseen in Strasbourg training: {n_unseen}")

    result = {}
    for c in CLASS_NAMES:
        _per_thresh, mean_ap = mean_average_precision(predictions[c], ground_truths[c])
        result[c] = {"mean_ap": mean_ap}
    result["mean_ap_over_classes"] = float(np.mean([result[c]["mean_ap"] for c in CLASS_NAMES]))
    return result


def main():
    bern_rows_by_video = load_bern_rows()
    bern_videos = sorted(bern_rows_by_video.keys())
    print(f"Bern videos: {len(bern_videos)}")

    random_result = random_init_floor(bern_rows_by_video, bern_videos)
    report("Bern random-init floor (untrained model)", random_result)

    step_result = step_prior_floor(bern_rows_by_video, bern_videos)
    report("Bern step-prior floor (Strasbourg-derived rates, no image)", step_result)

    print("\n=== Full comparison table ===")
    print(f"{'':30s}{'bleeding':>10s}{'mechanical':>12s}{'mean':>8s}")
    def flat(r):
        return {
            "bleeding": r["bleeding"]["mean_ap"] if isinstance(r["bleeding"], dict) else r["bleeding"],
            "mechanical": r["mechanical"]["mean_ap"] if isinstance(r["mechanical"], dict) else r["mechanical"],
            "mean_ap_over_classes": r["mean_ap_over_classes"],
        }

    rows = [
        ("Strasbourg val (model)", STRASBOURG_VAL_REFERENCE),
        ("Bern random-init floor", random_result),
        ("Bern step-prior floor", step_result),
        ("Bern (model, zero-shot)", MODEL_ON_BERN),
    ]
    for name, r in rows:
        rf = flat(r)
        print(f"{name:30s}{rf['bleeding']:>10.4f}{rf['mechanical']:>12.4f}{rf['mean_ap_over_classes']:>8.4f}")

    print("\nCROSS-CENTER BASELINES OK")


if __name__ == "__main__":
    main()
