
import csv
import os
import sys
from collections import defaultdict

ARCHIVE_SRC = os.path.join(
    os.path.dirname(__file__), "..", "archive_temporal_head_wip", "src"
)
sys.path.insert(0, ARCHIVE_SRC)

import numpy as np
import torch

from kowshik_iae import data
from kowshik_iae.model import TemporalDetector

CHECKPOINT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "archive_temporal_head_wip",
    "runs", "temporal_v1", "checkpoint_best.pt",
)
LEVELS_TO_CHECK = (0, 3, 6)  # base (1s/cell), mid (8s/cell), coarse (64s/cell)
TOP_K = 10
SEED = 1234

RAW_DINOV3_REFERENCE = {
    "bleeding": {"bleeding": 0.1364, "mechanical": 0.0044, "negative": 0.8592},
    "mechanical": {"bleeding": 0.0540, "mechanical": 0.0060, "negative": 0.9400},
}


def cell_labels(events_per_class, stride, num_cells, class_names):
    """A cell (downsampled timestep) is labelled by which class's event its
    center falls inside (same center-time convention as losses.py's
    assignment), 'negative' if none, first-match if somehow both (rare)."""
    labels = np.full(num_cells, "negative", dtype=object)
    centers = (np.arange(num_cells) + 0.5) * stride
    for c in class_names:
        for start, end in events_per_class.get(c, []):
            mask = (centers >= start) & (centers < end)
            labels[mask] = c
    return labels


def main():
    device = "cpu"
    class_names = list(data.CLASS_NAMES)
    rows_by_video = data.load_rows_by_video()
    splits = data.load_splits()
    all_videos = splits["train"] + splits["val"] + splits["test"]

    model = TemporalDetector(in_dim=384, hidden_dim=256, num_levels=7, class_names=class_names).to(device)
    state = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"loaded checkpoint: {CHECKPOINT_PATH}")

    # per level: collect pyramid features (post backbone+pool, pre-head) and cell labels
    level_feats = {l: [] for l in LEVELS_TO_CHECK}
    level_labels = {l: [] for l in LEVELS_TO_CHECK}
    level_videos = {l: [] for l in LEVELS_TO_CHECK}

    with torch.no_grad():
        for vid in all_videos:
            feats = data.load_features(vid)
            x = torch.from_numpy(feats).unsqueeze(0).float().to(device)
            events = data.events_from_rows(rows_by_video[vid])

            z1 = model.backbone(x.transpose(1, 2))  # (1, 256, T)
            levels = model.pyramid(z1)  # list of (1, 256, T_l)

            for l in LEVELS_TO_CHECK:
                feat_l = levels[l][0].transpose(0, 1).numpy()  # (T_l, 256)
                stride = 2 ** l
                labels_l = cell_labels(events, stride, feat_l.shape[0], class_names)
                level_feats[l].append(feat_l)
                level_labels[l].append(labels_l)
                level_videos[l].append(np.full(feat_l.shape[0], vid))

    print("\n--- nearest-neighbor self-enrichment, trained backbone+pyramid features ---")
    print("(pooling coarsens cells, which shifts each level's own base rate -- "
          "enrichment = neighbor%% / that level's own base rate, not raw %% alone)")
    print(f"{'level':>6}{'stride(s)':>11}{'query':>12}{'n':>8}{'bleed nbr%':>12}{'(x base)':>9}"
          f"{'mech nbr%':>11}{'(x base)':>9}{'neg nbr%':>10}")

    rng = np.random.default_rng(SEED)
    results = {}
    for l in LEVELS_TO_CHECK:
        X = np.concatenate(level_feats[l], axis=0)
        labels = np.concatenate(level_labels[l], axis=0)
        videos_arr = np.concatenate(level_videos[l], axis=0)
        X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

        base_rate = {c: (labels == c).sum() / len(labels) for c in ("bleeding", "mechanical", "negative")}

        for query_class in ("bleeding", "mechanical"):
            idx = np.where(labels == query_class)[0]
            if len(idx) == 0:
                continue
            if len(idx) > 500:  # cap for compute; still a solid sample
                idx = rng.choice(idx, size=500, replace=False)

            sims = X_norm[idx] @ X_norm.T
            own_video_mask = videos_arr[None, :] == videos_arr[idx][:, None]
            sims[own_video_mask] = -np.inf
            k = min(TOP_K, X_norm.shape[0] - 1)
            part = np.argpartition(-sims, k, axis=1)[:, :k]

            neighbor_labels = labels[part]  # (n_query, k)
            comp = {c: (neighbor_labels == c).mean() for c in ("bleeding", "mechanical", "negative")}
            enrich = {c: (comp[c] / base_rate[c] if base_rate[c] > 0 else float("nan")) for c in comp}
            results[(l, query_class)] = comp
            results[(l, query_class, "base_rate")] = base_rate
            results[(l, query_class, "enrichment")] = enrich

            print(f"{l:>6}{2**l:>10}s{query_class:>12}{len(idx):>8}"
                  f"{comp['bleeding']:>12.2%}{enrich['bleeding']:>8.2f}x"
                  f"{comp['mechanical']:>11.2%}{enrich['mechanical']:>8.2f}x"
                  f"{comp['negative']:>10.2%}")

    print("\n--- comparison to raw DINOv3 (from visualize_nearest_neighbors.py), enrichment (x base rate) ---")
    raw_base = {"bleeding": 0.0724, "mechanical": 0.0050, "negative": 0.9227}  # per-frame corpus rates
    for query_class in ("bleeding", "mechanical"):
        raw = RAW_DINOV3_REFERENCE[query_class]
        same_class = query_class  # self-enrichment: does the query class find itself?
        print(f"\n{query_class} query -> {same_class}-neighbor rate (self-enrichment):")
        print(f"  raw DINOv3 (per-frame)       : {raw[same_class]:.2%}  ({raw[same_class]/raw_base[same_class]:.2f}x)")
        for l in LEVELS_TO_CHECK:
            key = (l, query_class)
            if key in results:
                comp, enrich = results[key], results[(l, query_class, "enrichment")]
                print(f"  trained, level {l} ({2**l:>3}s/cell) : {comp[same_class]:.2%}  ({enrich[same_class]:.2f}x)")

    print("\nPYRAMID FEATURE ANALYSIS OK")


if __name__ == "__main__":
    main()
