"""Soft-NMS for 1D temporal proposals (Gaussian decay). Inference-time only.

Not vectorized -- candidate counts after score thresholding are small
(hundreds, not tens of thousands), so a plain Python loop is fine and easy
to follow. Default sigma/threshold are standard Soft-NMS defaults (Bodla
et al.); the paper doesn't specify its own (docs/plan.md sec 6a).
"""
import numpy as np


def soft_nms_1d(starts, ends, scores, sigma=0.5, score_thresh=0.001, top_k=1000):
    """starts, ends, scores: 1D numpy arrays, same length.
    Returns (kept_starts, kept_ends, kept_scores), sorted by score descending.
    """
    starts = starts.copy()
    ends = ends.copy()
    scores = scores.copy()

    order = np.argsort(-scores)
    starts, ends, scores = starts[order], ends[order], scores[order]

    keep_starts, keep_ends, keep_scores = [], [], []
    while len(scores) > 0 and len(keep_scores) < top_k:
        i = np.argmax(scores)
        s_i, e_i, sc_i = starts[i], ends[i], scores[i]
        if sc_i < score_thresh:
            break
        keep_starts.append(s_i)
        keep_ends.append(e_i)
        keep_scores.append(sc_i)

        starts = np.delete(starts, i)
        ends = np.delete(ends, i)
        scores = np.delete(scores, i)

        if len(scores) == 0:
            break

        inter = np.clip(np.minimum(ends, e_i) - np.maximum(starts, s_i), 0, None)
        union = (ends - starts) + (e_i - s_i) - inter
        iou = inter / np.clip(union, 1e-6, None)
        scores = scores * np.exp(-(iou ** 2) / sigma)

    return np.array(keep_starts), np.array(keep_ends), np.array(keep_scores)
