
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

FRAMES_CSV = "/storage/projects/vinkle/surg_iae/data/index/frames.csv"
FRAMES_ROOT = (
    "/storage/projects/vinkle/datasets_pt_models/MultiBypass140/datasets/MultiBypass140"
)
FEATURES_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/data/features/dinov3_vits16"
OUT_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/docs/figures"
TOP_K = 10
VISUAL_TOP_K = 5
SEED = 1234


def load_labels():
    labels_by_video = defaultdict(dict)
    with open(FRAMES_CSV) as f:
        for row in csv.DictReader(f):
            if row["center"] != "strasbourg":
                continue
            fid = int(row["frame_id"])
            if int(row["bleeding"]) == 1:
                label = "bleeding"
            elif int(row["mechanical"]) == 1:
                label = "mechanical"
            else:
                label = "negative"
            labels_by_video[row["video_id"]][fid] = (label, row["rel_path"])
    return labels_by_video


def load_all(labels_by_video):
    all_emb, all_label, all_video, all_frame, all_path = [], [], [], [], []
    for fname in sorted(os.listdir(FEATURES_DIR)):
        if not fname.endswith(".npz"):
            continue
        vid = fname[:-4]
        d = np.load(os.path.join(FEATURES_DIR, fname))
        for fid, emb in zip(d["frame_id"], d["embedding"]):
            label, rel_path = labels_by_video[vid][int(fid)]
            all_emb.append(emb)
            all_label.append(label)
            all_video.append(vid)
            all_frame.append(int(fid))
            all_path.append(rel_path)
    return (
        np.stack(all_emb).astype(np.float32),
        np.array(all_label),
        np.array(all_video),
        np.array(all_frame),
        np.array(all_path),
    )


def top_k_neighbors_batch(query_idx, X_norm, videos, k, exclude_own_video=True, batch_size=200):
    """Returns, for each query index, an array of the top-k neighbor indices
    (own-video candidates masked out)."""
    all_topk = []
    for start in range(0, len(query_idx), batch_size):
        batch = query_idx[start:start + batch_size]
        sims = X_norm[batch] @ X_norm.T  # (batch, N)
        if exclude_own_video:
            own_video_mask = videos[None, :] == videos[batch][:, None]
            sims[own_video_mask] = -np.inf
        # exclude self trivially (own video mask already covers this)
        part = np.argpartition(-sims, k, axis=1)[:, :k]
        for row_sims, row_idx in zip(sims, part):
            order = row_idx[np.argsort(-row_sims[row_idx])]
            all_topk.append(order)
    return all_topk


def composition(indices_list, labels, classes=("bleeding", "mechanical", "negative")):
    counts = {c: 0 for c in classes}
    total = 0
    for idx_list in indices_list:
        for idx in idx_list:
            counts[labels[idx]] += 1
            total += 1
    return {c: counts[c] / total for c in classes}, total


def main():
    labels_by_video = load_labels()
    print("loading all cached embeddings...")
    X, labels, videos, frames, paths = load_all(labels_by_video)
    n = len(labels)
    base_rate = {c: (labels == c).sum() / n for c in ("bleeding", "mechanical", "negative")}
    print(f"loaded {n} embeddings")
    print(f"corpus base rate: { {c: f'{v:.4%}' for c, v in base_rate.items()} }")

    X_norm = X / np.linalg.norm(X, axis=1, keepdims=True)

    rng = np.random.default_rng(SEED)
    mech_idx = np.where(labels == "mechanical")[0]
    bleed_idx = rng.choice(np.where(labels == "bleeding")[0], size=len(mech_idx), replace=False)
    neg_idx = rng.choice(np.where(labels == "negative")[0], size=len(mech_idx), replace=False)

    print(f"\ncomputing top-{TOP_K} own-video-excluded neighbors for "
          f"{len(mech_idx)} mechanical, {len(bleed_idx)} bleeding (sample), "
          f"{len(neg_idx)} negative (sample) query frames...")

    results = {}
    for name, idx in [("mechanical", mech_idx), ("bleeding (control)", bleed_idx), ("negative (control)", neg_idx)]:
        topk = top_k_neighbors_batch(idx, X_norm, videos, TOP_K)
        comp, total = composition(topk, labels)
        enrichment = {c: (comp[c] / base_rate[c] if base_rate[c] > 0 else float("nan")) for c in comp}
        results[name] = (comp, enrichment)
        print(f"\n{name} queries (n={len(idx)}, {total} total neighbor slots):")
        for c in comp:
            print(f"  neighbor is {c:10s}: {comp[c]:7.2%}   (corpus base rate {base_rate[c]:7.2%}, "
                  f"enrichment {enrichment[c]:.2f}x)")

    # --- visual: 3 queries, top-5 neighbors each, own-video excluded ---
    os.makedirs(OUT_DIR, exist_ok=True)
    for query_class, query_pool in [("mechanical", mech_idx), ("bleeding", bleed_idx)]:
        make_visual_figure(query_class, query_pool, X_norm, videos, frames, paths, labels)

    print("NEAREST NEIGHBOR CHECK OK")


def make_visual_figure(query_class, query_pool, X_norm, videos, frames, paths, labels, seed=SEED):
    rng = np.random.default_rng(seed)
    vis_queries = rng.choice(query_pool, size=3, replace=False)
    vis_topk = top_k_neighbors_batch(vis_queries, X_norm, videos, VISUAL_TOP_K)

    fig, axes = plt.subplots(3, VISUAL_TOP_K + 1, figsize=(3 * (VISUAL_TOP_K + 1), 9.5))
    for row, (qi, neighbors) in enumerate(zip(vis_queries, vis_topk)):
        img = Image.open(os.path.join(FRAMES_ROOT, paths[qi])).convert("RGB")
        axes[row, 0].imshow(img)
        axes[row, 0].set_title(f"QUERY ({query_class})\n{videos[qi]} f{frames[qi]:08d}", fontsize=9)
        axes[row, 0].axis("off")
        for col, ni in enumerate(neighbors):
            sim = float(X_norm[qi] @ X_norm[ni])
            nimg = Image.open(os.path.join(FRAMES_ROOT, paths[ni])).convert("RGB")
            axes[row, col + 1].imshow(nimg)
            axes[row, col + 1].set_title(
                f"#{col+1}: {labels[ni]}\n{videos[ni]} f{frames[ni]:08d}\ncos={sim:.3f}", fontsize=8
            )
            axes[row, col + 1].axis("off")

    fig.suptitle(f"Nearest neighbors of {query_class} query frames (own video excluded)", fontsize=12)
    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, f"nearest_neighbors_{query_class}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
