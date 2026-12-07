"""Overlay of bleeding AP@tIoU across all 40 training epochs for three
runs: the control model (DINOv3 pooled features, no adapter), the
single-depth spatial adapter (final/fixed v2), and the multi-depth
spatial adapter (also v2, fixed init -- see docs/plan.md's "Multi-depth
v2 result" section; v1 regressed below control due to a since-fixed
missing-residual init bug, so v2 is the fair, apples-to-apples version).

Colors: first three slots of the validated categorical palette (dataviz
skill, references/palette.md) -- blue/orange/aqua, which validate
all-pairs (not just adjacent) in both light and dark mode, the right
choice for a 3-line overlay where every pair of lines can cross.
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

LINE_RE = re.compile(r"^epoch\s+(\d+)\s+train_loss\s+[\d.]+\s+val_mAP\s+[\d.]+\s+bleeding_AP\s+([\d.]+)")


def parse_bleeding_ap(log_path):
    epochs, values = [], []
    with open(log_path) as f:
        for line in f:
            m = LINE_RE.match(line)
            if m:
                epochs.append(int(m.group(1)))
                values.append(float(m.group(2)))
    return epochs, values


def main():
    TEXT_PRIMARY = "#0b0b0b"
    TEXT_SECONDARY = "#52514e"
    SURFACE = "#fcfcfb"
    GRID = "#e3e2dc"

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    endpoints = []  # (label, final_epoch, final_value) for collision-aware label placement
    for label, spec in RUNS.items():
        epochs, values = parse_bleeding_ap(spec["log"])
        assert epochs, f"no epoch lines parsed from {spec['log']}"
        ax.plot(
            epochs, values,
            color=spec["color"], linewidth=2, solid_capstyle="round",
            label=label, zorder=3,
        )
        endpoints.append((label, epochs[-1], values[-1]))

    # direct labels at each line's final point, in text ink (not series color)
    # per dataviz skill: "text wears text tokens, never the series color".
    # Two endpoints here land within ~0.003 of each other (control vs.
    # multi-depth), which collides at this font size -- enforce a minimum
    # vertical gap between label y-positions, nudging from the bottom up,
    # before drawing them (data itself is untouched, only where the text sits).
    MIN_GAP = 0.012
    endpoints.sort(key=lambda e: e[2])
    label_ys = []
    for _, _, v in endpoints:
        y = max(v, label_ys[-1] + MIN_GAP) if label_ys else v
        label_ys.append(y)

    for (label, ep, val), label_y in zip(endpoints, label_ys):
        ax.annotate(
            f"{val:.4f}",
            xy=(ep, val), xycoords="data",
            xytext=(ep + 0.6, label_y), textcoords="data",
            fontsize=9.5, color=TEXT_PRIMARY, va="center", fontweight="medium",
        )

    ax.set_xlabel("epoch", fontsize=11, color=TEXT_SECONDARY)
    ax.set_ylabel("bleeding AP@tIoU (validation)", fontsize=11, color=TEXT_SECONDARY)
    ax.set_title(
        "Bleeding AP@tIoU over training -- control vs. spatial adapter variants",
        fontsize=13, color=TEXT_PRIMARY, fontweight="bold", pad=14,
    )

    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9.5)
    ax.set_xlim(0, 41.5)
    ax.set_ylim(0, None)

    legend = ax.legend(
        loc="upper left", frameon=False, fontsize=10.5, labelcolor=TEXT_PRIMARY,
        handlelength=1.8, handletextpad=0.6,
    )

    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "bleeding_ap_tiou_overlay.png")
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
