"""Report figures (docs/report.md, Sections 7.9-7.10).

Figure 1 (training_curves_bleeding_ap.png): validation bleeding AP@tIoU per epoch, one panel per
variant (small multiples), the control drawn in grey in every panel for reference. The selected
epoch (best val mAP over both classes) is marked; the dashed segment is the mean over epochs 30-39.
The last panel is DBT-Bleed's AP@tIoU per epoch (parsed from its Slurm log).

Figure 2 (selected_vs_stable_vs_bern.png): per variant, bleeding AP@tIoU at the selected epoch,
the last-10-epoch mean (+- s.d.), and the Bern zero-shot score.

    python scripts/plot_training_curves.py
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures")

RUNS = [
    ("control", "archive_temporal_head_wip/runs/temporal_v1", None),
    ("spatial adapter v1", "runs/temporal_spatial_adapter_v1", "runs/cross_center_bern_spatial_adapter"),
    ("spatial adapter v2", "runs/temporal_spatial_adapter_v2", "runs/cross_center_bern_spatial_adapter_v2"),
    ("multi-depth v1", "runs/temporal_multidepth_adapter_v1", None),
    ("multi-depth v2", "runs/temporal_multidepth_adapter_v2", None),
    ("temporal adapter, 2 layers", "runs/temporal_temporal_adapter_v1", "runs/cross_center_bern_temporal_adapter_2layer"),
    ("temporal adapter, 5 layers", "runs/temporal_temporal_adapter_5layer_v1", "runs/cross_center_bern_temporal_adapter_5layer"),
]
CONTROL_BERN = "runs/cross_center_bern"
DBT_LOG = "runs/slurm/dbt_bleed_epoch40_3080.out"

# reference palette (dataviz skill, references/palette.md), light mode
SURFACE = "#fcfcfb"
TEXT = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BLUE = "#2a78d6"     # categorical slot 1
ORANGE = "#eb6834"   # categorical slot 2
AQUA = "#1baf7a"     # categorical slot 3


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load_curve(run_dir):
    rows = json.load(open(os.path.join(ROOT, run_dir, "metrics.json")))
    bleeding = np.array([r["val"]["bleeding"]["mean_ap"] for r in rows])
    selection = np.array([r["val"]["mean_ap_over_classes"] for r in rows])
    return bleeding, int(np.argmax(selection))


def load_dbt_curve():
    values = []
    for line in open(os.path.join(ROOT, DBT_LOG)):
        m = re.search(r"Val metrics: .*AP_tIoU=([0-9.]+)", line)
        if m:
            values.append(float(m.group(1)))
    return np.array(values)


def bern_score(result_dir):
    return json.load(open(os.path.join(ROOT, result_dir, "result.json")))["bern"]["bleeding"]["mean_ap"]


def figure_curves():
    control, control_sel = load_curve(RUNS[0][1])
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    epochs = np.arange(40)
    panels = RUNS + [("DBT-Bleed (reproduced)", None, None)]
    for ax, (name, run_dir, _) in zip(axes.ravel(), panels):
        style(ax)
        if run_dir is None:
            curve = load_dbt_curve()
            sel = int(np.argmax(curve))  # its own best-AP@tIoU checkpoint, chosen on validation
        else:
            curve, sel = load_curve(run_dir)
        if name != "control":
            ax.plot(epochs, control, color=MUTED, linewidth=1.5, label="control")
        ax.plot(np.arange(len(curve)), curve, color=BLUE, linewidth=2, label=name)
        stable = curve[30:40].mean()
        ax.plot([30, 39], [stable, stable], color=TEXT, linewidth=1.5, linestyle=(0, (3, 2)))
        ax.scatter([sel], [curve[sel]], s=40, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.text(0.97, 0.05, "selected: %.3f (epoch %d)\nmean of epochs 30-39: %.3f" % (curve[sel], sel, stable),
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=TEXT, linespacing=1.4)
        ax.set_title(name, fontsize=9.5, color=TEXT, loc="left")
        ax.set_ylim(0, 0.24)
        ax.set_xlim(-1, 40)
    for ax in axes[1]:
        ax.set_xlabel("epoch", fontsize=8.5, color=TEXT)
    for ax in axes[:, 0]:
        ax.set_ylabel("val bleeding AP@tIoU", fontsize=8.5, color=TEXT)
    handles = [plt.Line2D([], [], color=BLUE, linewidth=2, label="this variant"),
               plt.Line2D([], [], color=MUTED, linewidth=1.5, label="control (reference)"),
               plt.Line2D([], [], color=TEXT, linewidth=1.5, linestyle=(0, (3, 2)), label="mean of epochs 30-39"),
               plt.Line2D([], [], marker="o", color=BLUE, linestyle="none", markersize=6, label="selected epoch")]
    fig.legend(handles=handles, loc="upper right", ncol=4, frameon=False, fontsize=8.5, labelcolor=TEXT)
    fig.suptitle("Validation bleeding AP@tIoU per epoch (Strasbourg fold 0, one run each, seed 1234)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = os.path.join(OUT, "training_curves_bleeding_ap.png")
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    print("wrote", path)


def figure_dots():
    names, selected, stable, spread, bern = [], [], [], [], []
    for name, run_dir, bern_dir in RUNS:
        curve, sel = load_curve(run_dir)
        names.append(name)
        selected.append(curve[sel])
        stable.append(curve[30:40].mean())
        spread.append(curve[30:40].std())
        if name == "control":
            bern.append(bern_score(CONTROL_BERN))
        else:
            bern.append(bern_score(bern_dir) if bern_dir else np.nan)
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    y = np.arange(len(names))[::-1]
    control_stable = stable[0]
    ax.axvline(control_stable, color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
    ax.annotate("control, last-10 mean", (control_stable, y[0] + 0.45), fontsize=7.5, color=MUTED, ha="left",
                xytext=(3, 0), textcoords="offset points")
    for k in range(len(names)):
        ax.plot([stable[k] - spread[k], stable[k] + spread[k]], [y[k], y[k]], color=BLUE, linewidth=2,
                solid_capstyle="round")
        ax.scatter(stable[k], y[k], s=60, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.scatter(selected[k], y[k] + 0.18, s=55, color=ORANGE, marker="D", edgecolor=SURFACE, linewidth=1.5, zorder=3)
        if not np.isnan(bern[k]):
            ax.scatter(bern[k], y[k] - 0.18, s=60, color=AQUA, marker="s", edgecolor=SURFACE, linewidth=1.5, zorder=3)
        else:
            ax.annotate("Bern not measured", (0.235, y[k] - 0.18), fontsize=7, color=MUTED, ha="right", va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5, color=TEXT)
    ax.set_xlim(0.08, 0.24)
    ax.set_xlabel("bleeding AP@tIoU", fontsize=8.5, color=TEXT)
    handles = [plt.Line2D([], [], marker="D", color=ORANGE, linestyle="none", markersize=6, label="Strasbourg val, selected epoch"),
               plt.Line2D([], [], marker="o", color=BLUE, linewidth=2, markersize=6, label="Strasbourg val, mean ± s.d. of epochs 30-39"),
               plt.Line2D([], [], marker="s", color=AQUA, linestyle="none", markersize=6, label="Bern zero-shot (selected checkpoint)")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=7.5,
              labelcolor=TEXT)
    fig.tight_layout()
    path = os.path.join(OUT, "selected_vs_stable_vs_bern.png")
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    print("wrote", path)
    for k in range(len(names)):
        print("%-28s selected %.4f  last10 %.4f +- %.4f  bern %s" % (names[k], selected[k], stable[k], spread[k],
                                                                  "%.4f" % bern[k] if not np.isnan(bern[k]) else "-"))


if __name__ == "__main__":
    figure_curves()
    figure_dots()
