
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.manifold import TSNE

FRAMES_CSV = "/storage/projects/vinkle/surg_iae/data/index/frames.csv"
FRAMES_ROOT = (
    "/storage/projects/vinkle/datasets_pt_models/MultiBypass140/datasets/MultiBypass140"
)
FEATURES_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/data/features/dinov3_vits16"
OUT_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/docs/figures"
WINDOW = 15  # +-15 frames = 31s window, matches the flat 31-61s optimum found earlier (surg_iae R10)
SEED = 1234
N_PER_CLASS_TSNE = 300

# confused pair: from nearest_neighbors_bleeding.png row 3 -- real result, not cherry-picked for this script
CONFUSED = {"anchor": ("SBP34", 2318, "bleeding"), "other": ("SBP31", 3318, "negative")}
# control pair: same bleeding anchor, paired with a genuinely dissimilar negative frame
# (found by searching all 69 other videos for the lowest-similarity negative -- see conversation)
CONTROL = {"anchor": ("SBP34", 2318, "bleeding"), "other": ("SBP35", 9704, "negative")}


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


_video_cache = {}


def load_video(vid):
    if vid not in _video_cache:
        d = np.load(os.path.join(FEATURES_DIR, f"{vid}.npz"))
        _video_cache[vid] = (d["frame_id"], d["embedding"])
    return _video_cache[vid]


def single_frame_embedding(vid, fid):
    frame_ids, embs = load_video(vid)
    idx = np.where(frame_ids == fid)[0][0]
    return embs[idx]


def pooled_window_embedding(vid, fid, window=WINDOW):
    frame_ids, embs = load_video(vid)
    idx = np.where(frame_ids == fid)[0][0]
    lo, hi = max(0, idx - window), min(len(frame_ids), idx + window + 1)
    w = embs[lo:hi]
    z_max = w.max(axis=0)
    z_avg = w.mean(axis=0)
    return z_max + z_avg 


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def part_a():
    print("=== Part A: confused pair vs control pair, single-frame vs pooled ===\n")
    for name, pair in [("CONFUSED", CONFUSED), ("CONTROL", CONTROL)]:
        (v1, f1, l1), (v2, f2, l2) = pair["anchor"], pair["other"]
        e1s, e2s = single_frame_embedding(v1, f1), single_frame_embedding(v2, f2)
        e1p, e2p = pooled_window_embedding(v1, f1), pooled_window_embedding(v2, f2)
        sim_single = cos(e1s, e2s)
        sim_pooled = cos(e1p, e2p)
        delta = sim_pooled - sim_single
        print(f"{name}: {v1} f{f1:08d} ({l1})  vs  {v2} f{f2:08d} ({l2})")
        print(f"  single-frame cosine sim : {sim_single:.4f}")
        print(f"  pooled-window cosine sim: {sim_pooled:.4f}  (window=+-{WINDOW}f, {2*WINDOW+1}s)")
        print(f"  change from pooling     : {delta:+.4f}\n")


def part_b():
    print("=== Part B: t-SNE, single-frame vs pooled-window, sample per class ===\n")
    labels_by_video = load_labels()
    rows_by_video = defaultdict(list)
    with open(FRAMES_CSV) as f:
        for row in csv.DictReader(f):
            if row["center"] == "strasbourg":
                rows_by_video[row["video_id"]].append(row)

    rng = np.random.default_rng(SEED)
    samples = []  # (video_id, frame_id, label)
    for cls in ("bleeding", "mechanical", "negative"):
        pool = [(vid, int(r["frame_id"])) for vid, rows in rows_by_video.items() for r in rows
                if (r["bleeding"] == "1" if cls == "bleeding" else
                    r["mechanical"] == "1" if cls == "mechanical" else
                    r["overall"] == "0")]
        chosen = rng.choice(len(pool), size=min(N_PER_CLASS_TSNE, len(pool)), replace=False)
        samples += [(pool[i][0], pool[i][1], cls) for i in chosen]

    print(f"sampled {len(samples)} frames total")

    single_emb = np.stack([single_frame_embedding(v, f) for v, f, _ in samples])
    pooled_emb = np.stack([pooled_window_embedding(v, f) for v, f, _ in samples])
    labels = np.array([c for _, _, c in samples])

    print("running t-SNE on single-frame embeddings...")
    tsne_single = TSNE(n_components=2, random_state=SEED, init="pca", perplexity=30).fit_transform(single_emb)
    print("running t-SNE on pooled-window embeddings...")
    tsne_pooled = TSNE(n_components=2, random_state=SEED, init="pca", perplexity=30).fit_transform(pooled_emb)

    colors = {"negative": "#c9c9c9", "bleeding": "#d62728", "mechanical": "#1f77b4"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    for ax, coords, title in [(ax1, tsne_single, "single-frame embeddings"),
                               (ax2, tsne_pooled, f"pooled-window embeddings (+-{WINDOW}f)")]:
        for cls in ("negative", "mechanical", "bleeding"):  # draw rare classes on top
            mask = labels == cls
            ax.scatter(coords[mask, 0], coords[mask, 1], s=10, alpha=0.6,
                       c=colors[cls], label=f"{cls} (n={mask.sum()})")
        ax.set_title(title)
        ax.legend(fontsize=8, markerscale=1.5)

    fig.suptitle("t-SNE: single-frame vs pooled-window DINOv3 embeddings, by class")
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "tsne_single_vs_pooled.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def main():
    part_a()
    part_b()
    print("\nPOOLING DISAMBIGUATION ANALYSIS OK")


if __name__ == "__main__":
    main()
