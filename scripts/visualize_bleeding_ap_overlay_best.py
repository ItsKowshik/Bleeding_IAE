"""Same overlay as visualize_bleeding_ap_overlay.py (bleeding AP@tIoU
across all 40 epochs for control / single-depth v2 / multi-depth v2), but
marking and labeling each run's BEST checkpoint (the epoch actually used
everywhere else in docs/plan.md's comparisons -- selected by val_mAP
during training, not the final epoch) instead of labeling the final
epoch's value, which can differ from the reported "best" number.

Best epochs (from each run's own log.txt, first "-> new best" match at
the highest val_mAP): control epoch 30, single-depth v2 epoch 36,
multi-depth v2 epoch 25.
"""
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/docs/figures"

RUNS = {
    "DINOv3 original": {
        "log": "/storage/projects/vinkle/surg_iae/code/kowshik/archive_temporal_head_wip/runs/temporal_v1/log.txt",
        "color": "#2a78d6",
    },
    "DINOv3 + single_depth": {
        "log": "/storage/projects/vinkle/surg_iae/code/kowshik/runs/temporal_spatial_adapter_v2/log.txt",
        "color": "#eb6834",
    },
    "DINOv3 + multi_depth": {
        "log": "/storage/projects/vinkle/surg_iae/code/kowshik/runs/temporal_multidepth_adapter_v2/log.txt",
        "color": "#1baf7a",
    },
}

LINE_RE = re.compile(r"^epoch\s+(\d+)\s+train_loss\s+[\d.]+\s+val_mAP\s+([\d.]+)\s+bleeding_AP\s+([\d.]+)")


def parse_log(log_path):
    """Returns (epochs, bleeding_aps, best_epoch, best_bleeding_ap) --
    "best" tracked the same way training itself selects checkpoint_best.pt:
    highest val_mAP, not highest bleeding_AP (the two usually agree on
    which epoch wins, but val_mAP is the actual selection criterion)."""
    epochs, bleeding_aps = [], []
    best_val_map = -1.0
    best_epoch, best_bleeding_ap = None, None
    with open(log_path) as f:
        for line in f:
            m = LINE_RE.match(line)
            if not m:
                continue
            epoch, val_map, bleeding_ap = int(m.group(1)), float(m.group(2)), float(m.group(3))
            epochs.append(epoch)
            bleeding_aps.append(bleeding_ap)
            if val_map > best_val_map:
                best_val_map, best_epoch, best_bleeding_ap = val_map, epoch, bleeding_ap
    return epochs, bleeding_aps, best_epoch, best_bleeding_ap


def main():
    TEXT_PRIMARY = "#0b0b0b"
    TEXT_SECONDARY = "#52514e"
    SURFACE = "#fcfcfb"
    GRID = "#e3e2dc"

    fig, ax = plt.subplots(figsize=(10.5, 6.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    bests = []  # (label, color, best_epoch, best_bleeding_ap)
    for label, spec in RUNS.items():
        epochs, bleeding_aps, best_epoch, best_bleeding_ap = parse_log(spec["log"])
        assert epochs, f"no epoch lines parsed from {spec['log']}"
        ax.plot(
            epochs, bleeding_aps,
            color=spec["color"], linewidth=2, solid_capstyle="round",
            label=label, zorder=3, alpha=0.9,
        )
        bests.append((label, spec["color"], best_epoch, best_bleeding_ap))

    # mark the best-checkpoint point on each line: a ring (surface-colored
    # center, series-colored edge) so it reads as "the selected point" on
    # top of the line, >=8px per the dataviz mark spec
    for label, color, best_epoch, best_val in bests:
        ax.scatter(
            [best_epoch], [best_val], s=90, facecolor=SURFACE, edgecolor=color,
            linewidth=2.2, zorder=5,
        )

    # collision-aware direct labels for the best points, in text ink
    MIN_GAP = 0.018
    bests_sorted = sorted(bests, key=lambda b: b[3])
    label_ys = []
    for *_ , val in bests_sorted:
        y = max(val, label_ys[-1] + MIN_GAP) if label_ys else val
        label_ys.append(y)

    for (label, color, best_epoch, best_val), label_y in zip(bests_sorted, label_ys):
        short = label.replace("DINOv3 + ", "").replace("DINOv3 original", "control")
        ax.annotate(
            f"best: {best_val:.4f} (epoch {best_epoch}) -- {short}",
            xy=(best_epoch, best_val), xycoords="data",
            xytext=(best_epoch + 1, label_y), textcoords="data",
            fontsize=9.5, color=TEXT_PRIMARY, va="center", fontweight="medium",
        )

    ax.set_xlabel("epoch", fontsize=11, color=TEXT_SECONDARY)
    ax.set_ylabel("bleeding AP@tIoU (validation)", fontsize=11, color=TEXT_SECONDARY)
    ax.set_title(
        "Bleeding AP@tIoU over training, best checkpoint per run marked",
        fontsize=13, color=TEXT_PRIMARY, fontweight="bold", pad=14,
    )

    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9.5)
    ax.set_xlim(0, 48)
    ax.set_ylim(0, None)

    ax.legend(
        loc="upper left", frameon=False, fontsize=10.5, labelcolor=TEXT_PRIMARY,
        handlelength=1.8, handletextpad=0.6,
    )

    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "bleeding_ap_tiou_overlay_best.png")
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"saved {out_path}")
    for label, color, best_epoch, best_val in bests:
        print(f"  {label}: best epoch {best_epoch}, bleeding_AP {best_val:.4f}")


if __name__ == "__main__":
    main()
