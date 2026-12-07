"""No-image baseline for AP@tIoU, translating the parent project's R8
finding (surg_iae docs/dataset.md sec 9, findings.md sec 12.2) into this
project's metric: score every frame by its operative step's TRAINING-set
positive rate for a class -- no pixel is ever read. Contiguous same-step
runs become proposal intervals, scored by that step's rate, evaluated with
the exact same AP@tIoU code as the trained model for a fair comparison.

Answers: how much of the trained model's AP is free (the operative
schedule), vs how much required the temporal head to actually learn.
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from kowshik_iae import data
from kowshik_iae.metrics import mean_average_precision

RUNS_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/runs"


def compute_step_rates(train_rows, class_names):
    counts = defaultdict(lambda: defaultdict(int))
    totals = defaultdict(int)
    overall_pos = defaultdict(int)
    n_total = 0
    for row in train_rows:
        step = row["step"]
        totals[step] += 1
        n_total += 1
        for c in class_names:
            v = int(row[c])
            counts[step][c] += v
            overall_pos[c] += v
    rates = {step: {c: counts[step][c] / totals[step] for c in class_names} for step in totals}
    overall_rate = {c: overall_pos[c] / n_total for c in class_names}
    return rates, overall_rate


def step_segments(rows):
    """Contiguous runs of the same 'step' value -> (start_idx, end_idx, step)."""
    segments = []
    start = 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i]["step"] != rows[start]["step"]:
            segments.append((float(start), float(i), rows[start]["step"]))
            start = i
    return segments


def main():
    class_names = list(data.CLASS_NAMES)
    rows_by_video = data.load_rows_by_video()
    splits = data.load_splits()
    train_videos, val_videos = splits["train"], splits["val"]

    train_rows = [r for v in train_videos for r in rows_by_video[v]]
    rates, overall_rate = compute_step_rates(train_rows, class_names)
    n_unseen_steps = 0

    predictions = {c: [] for c in class_names}
    ground_truths = {c: {} for c in class_names}

    for vid in val_videos:
        rows = rows_by_video[vid]
        segments = step_segments(rows)
        for c in class_names:
            for start, end, step in segments:
                if step in rates:
                    score = rates[step][c]
                else:
                    score = overall_rate[c]
                predictions[c].append((vid, start, end, score))
            ground_truths[c][vid] = data.events_from_rows(rows)[c]

    for start, end, step in [seg for vid in val_videos for seg in step_segments(rows_by_video[vid])]:
        if step not in rates:
            n_unseen_steps += 1

    print(f"train frames: {len(train_rows)}  distinct steps seen in training: {len(rates)}")
    print(f"val segments with an unseen step (scored with overall train rate): {n_unseen_steps}")
    print(f"overall train positive rate: { {c: round(overall_rate[c], 4) for c in class_names} }")

    result = {}
    for c in class_names:
        per_thresh, mean_ap = mean_average_precision(predictions[c], ground_truths[c])
        result[c] = {"per_threshold": {str(k): v for k, v in per_thresh.items()}, "mean_ap": mean_ap}
        print(f"{c}: mean AP@tIoU = {mean_ap:.4f}  (per-threshold: "
              + ", ".join(f"{k}:{v:.4f}" for k, v in per_thresh.items()) + ")")

    mean_over_classes = sum(result[c]["mean_ap"] for c in class_names) / len(class_names)
    result["mean_ap_over_classes"] = mean_over_classes
    print(f"mean over classes: {mean_over_classes:.4f}")

    out_dir = os.path.join(RUNS_DIR, "step_prior_baseline")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"BASELINE OK, wrote {out_dir}/result.json")


if __name__ == "__main__":
    main()
