"""AP @ tIoU, standard temporal action detection protocol (VOC/ActivityNet-
style interpolated average precision), and the average over thresholds
{0.1, 0.2, 0.3, 0.4, 0.5} confirmed from the reference paper -- this is
what "temporal_iou" resolves to as an actual metric (docs/plan.md sec 6b).
"""
import numpy as np

IOU_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5)


def temporal_iou(s1, e1, s2, e2):
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = (e1 - s1) + (e2 - s2) - inter
    return inter / union if union > 0 else 0.0


def average_precision_at_iou(predictions, ground_truths, iou_threshold):
    """predictions: list of (video_id, start, end, score).
    ground_truths: dict video_id -> list of (start, end).
    Each ground-truth event can be matched by at most one prediction.
    """
    total_gt = sum(len(v) for v in ground_truths.values())
    if total_gt == 0:
        return float("nan")
    if len(predictions) == 0:
        return 0.0

    predictions = sorted(predictions, key=lambda p: -p[3])
    matched = {vid: [False] * len(evs) for vid, evs in ground_truths.items()}
    tp = np.zeros(len(predictions))
    fp = np.zeros(len(predictions))

    for i, (vid, s, e, _score) in enumerate(predictions):
        evs = ground_truths.get(vid, [])
        if not evs:
            fp[i] = 1
            continue
        ious = [temporal_iou(s, e, gs, ge) for gs, ge in evs]
        best_j = int(np.argmax(ious))
        if ious[best_j] >= iou_threshold and not matched[vid][best_j]:
            tp[i] = 1
            matched[vid][best_j] = True
        else:
            fp[i] = 1

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / total_gt
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

    # VOC-style: envelope precision, then integrate over recall
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap


def mean_average_precision(predictions, ground_truths, thresholds=IOU_THRESHOLDS):
    """Returns (per_threshold_dict, mean_ap)."""
    per_thresh = {t: average_precision_at_iou(predictions, ground_truths, t) for t in thresholds}
    valid = [v for v in per_thresh.values() if not np.isnan(v)]
    mean_ap = float(np.mean(valid)) if valid else float("nan")
    return per_thresh, mean_ap
