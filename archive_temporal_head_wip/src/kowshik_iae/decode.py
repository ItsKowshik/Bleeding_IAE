"""Turn one video's raw pyramid outputs into per-class (start, end, score)
proposals: gather candidates from every level, then Soft-NMS.
"""
import numpy as np
import torch

from .nms import soft_nms_1d


def decode_video(outputs, class_names, score_thresh=1e-3, nms_sigma=0.5, max_per_class=200):
    """outputs: the list returned by TemporalDetector.forward (batch size 1).
    Returns dict[class_name] -> list of (start, end, score).
    """
    results = {c: [] for c in class_names}
    with torch.no_grad():
        for ci, c in enumerate(class_names):
            all_starts, all_ends, all_scores = [], [], []
            for level_out in outputs:
                scores = torch.sigmoid(level_out["cls_logits"][0, ci])
                keep = scores > score_thresh
                if not keep.any():
                    continue
                center = level_out["center_time"][keep]
                left = level_out["reg"][0, 0][keep]
                right = level_out["reg"][0, 1][keep]
                all_starts.append((center - left).cpu().numpy())
                all_ends.append((center + right).cpu().numpy())
                all_scores.append(scores[keep].cpu().numpy())

            if not all_scores:
                continue
            starts = np.concatenate(all_starts)
            ends = np.concatenate(all_ends)
            scores = np.concatenate(all_scores)

            kept_s, kept_e, kept_sc = soft_nms_1d(
                starts, ends, scores, sigma=nms_sigma, score_thresh=score_thresh, top_k=max_per_class
            )
            results[c] = list(zip(kept_s.tolist(), kept_e.tolist(), kept_sc.tolist()))
    return results
