"""Smoke test for the temporal head: forward pass, target assignment, loss,
backward, and decode+NMS -- all on one real cached video. No GPU needed
(tiny model, one video). Not a training run.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch

from kowshik_iae import data
from kowshik_iae.losses import compute_loss
from kowshik_iae.model import TemporalDetector
from kowshik_iae.nms import soft_nms_1d


def main():
    torch.manual_seed(1234)
    device = "cpu"

    rows_by_video = data.load_rows_by_video()
    splits = data.load_splits()
    train_videos = splits["train"]

    # pick a training video with events in both classes, for a meaningful check
    vid = None
    for v in train_videos:
        ev = data.events_from_rows(rows_by_video[v])
        if len(ev["bleeding"]) > 0 and len(ev["mechanical"]) > 0:
            vid = v
            break
    print(f"test video: {vid}")

    events = data.events_from_rows(rows_by_video[vid])
    for c, evs in events.items():
        print(f"  {c}: {len(evs)} events, durations {[e - s for s, e in evs][:5]}{'...' if len(evs) > 5 else ''}")

    features = data.load_features(vid)  # (T, 384)
    print(f"features: {features.shape}")
    x = torch.from_numpy(features).unsqueeze(0).float()  # (1, T, 384)

    model = TemporalDetector(in_dim=384, hidden_dim=256, num_levels=7, class_names=data.CLASS_NAMES)
    print(f"model params: {sum(p.numel() for p in model.parameters()):,}")

    outputs = model(x)
    print(f"pyramid levels: {[(o['level'], o['stride'], o['cls_logits'].shape[-1]) for o in outputs]}")

    loss, diagnostics = compute_loss(outputs, events, model.level_ranges, list(data.CLASS_NAMES), device)
    print(f"loss: {loss.item():.4f}")
    print(f"diagnostics: {diagnostics}")

    assert not torch.isnan(loss), "loss is NaN"
    for c, d in diagnostics.items():
        assert d["n_pos"] > 0, f"class {c} got zero positive assignments -- assignment logic is broken"

    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    print(f"backward OK, {len(grad_norms)} params got gradients, mean grad norm {np.mean(grad_norms):.4f}")
    assert len(grad_norms) == sum(1 for _ in model.parameters()), "some parameters got no gradient"
    assert not any(np.isnan(g) for g in grad_norms), "NaN gradient"

    # decode: for one level, turn (cls_logits, reg) into candidate intervals and run soft-NMS
    level_out = outputs[2]  # an arbitrary mid-pyramid level, stride 4
    ci = 0  # bleeding
    with torch.no_grad():
        scores = torch.sigmoid(level_out["cls_logits"][0, ci]).numpy()
        center = level_out["center_time"].numpy()
        left = level_out["reg"][0, 0].numpy()
        right = level_out["reg"][0, 1].numpy()
        starts, ends = center - left, center + right

    kept_s, kept_e, kept_sc = soft_nms_1d(starts, ends, scores, score_thresh=1e-6)
    print(f"level {level_out['level']} (stride {level_out['stride']}): "
          f"{len(scores)} candidates -> {len(kept_sc)} after soft-NMS "
          f"(untrained model, scores are meaningless -- this only checks the mechanics run)")

    print("SMOKE TEST OK")


if __name__ == "__main__":
    main()
