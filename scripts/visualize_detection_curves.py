
import os
import sys

ARCHIVE_SRC = os.path.join(os.path.dirname(__file__), "..", "archive_temporal_head_wip", "src")
sys.path.insert(0, ARCHIVE_SRC)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from kowshik_iae import data
from kowshik_iae.model import TemporalDetector

CHECKPOINT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "archive_temporal_head_wip",
    "runs", "temporal_v1", "checkpoint_best.pt",
)
OUT_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/docs/figures"
VIDEO_ID = "SBP60"  # has both bleeding (7) and mechanical (7) events, good unified example
FINE_LEVEL = 0   # 1s/cell
COARSE_LEVEL = 6  # 64s/cell


def main():
    device = "cpu"
    class_names = list(data.CLASS_NAMES)
    rows_by_video = data.load_rows_by_video()
    events = data.events_from_rows(rows_by_video[VIDEO_ID])

    model = TemporalDetector(in_dim=384, hidden_dim=256, num_levels=7, class_names=class_names).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()

    features = data.load_features(VIDEO_ID)
    x = torch.from_numpy(features).unsqueeze(0).float()
    with torch.no_grad():
        outputs = model(x)

    fig, axes = plt.subplots(len(class_names), 1, figsize=(14, 4 * len(class_names)), sharex=True)

    for ci, (ax, cname) in enumerate(zip(axes, class_names)):
        for level, style in [(FINE_LEVEL, {"color": "#1f77b4", "alpha": 0.5, "lw": 0.8}),
                              (COARSE_LEVEL, {"color": "#d62728", "alpha": 0.9, "lw": 1.6})]:
            level_out = outputs[level]
            scores = torch.sigmoid(level_out["cls_logits"][0, ci]).numpy()
            centers = level_out["center_time"].numpy()
            ax.plot(centers, scores, label=f"level {level} ({2**level}s/cell)", **style)

        for start, end in events[cname]:
            ax.axvspan(start, end, color="green", alpha=0.15, label="_nolegend_")

        ax.set_ylabel(f"{cname}\npredicted score")
        ax.set_ylim(0, 1)
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("time (s) since first labelled frame")
    fig.suptitle(f"{VIDEO_ID} — predicted score over time, fine vs coarse pyramid level "
                 f"(green = ground-truth event span)")
    fig.tight_layout()

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"detection_curve_{VIDEO_ID}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")
    print("DETECTION CURVE OK")


if __name__ == "__main__":
    main()
