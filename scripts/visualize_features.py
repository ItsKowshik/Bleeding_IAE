
import csv
import os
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

# chosen by scripts/ (see conversation): SBP01, mid-event bleeding frame (69s
# event) and a frame >=30s clear of any positive on either side, same video
EXAMPLES = {
    "bleeding": {"video_id": "SBP01", "frame_id": 3059, "label": "IAE frame (bleeding)"},
    "negative": {"video_id": "SBP01", "frame_id": 1, "label": "non-IAE frame"},
}


def load_labels():
    """frame_id -> label ('bleeding' / 'mechanical' / 'negative') per video."""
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


def load_all_embeddings(labels_by_video):
    all_emb, all_label, all_video, all_frame = [], [], [], []
    for fname in sorted(os.listdir(FEATURES_DIR)):
        if not fname.endswith(".npz"):
            continue
        vid = fname[:-4]
        data = np.load(os.path.join(FEATURES_DIR, fname))
        frame_ids = data["frame_id"]
        embeddings = data["embedding"]
        video_labels = labels_by_video[vid]
        for fid, emb in zip(frame_ids, embeddings):
            label, _ = video_labels[int(fid)]
            all_emb.append(emb)
            all_label.append(label)
            all_video.append(vid)
            all_frame.append(int(fid))
    return (
        np.stack(all_emb).astype(np.float32),
        np.array(all_label),
        np.array(all_video),
        np.array(all_frame),
    )


def pca_2d(X):
    """Plain-numpy PCA via the covariance matrix (384x384 is cheap to
    eigendecompose; avoids an SVD over the full N x 384 matrix)."""
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = (Xc.T @ Xc) / (Xc.shape[0] - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)  # ascending order
    top2 = eigvecs[:, -2:][:, ::-1]  # 2 largest components, descending
    explained = (eigvals[-2:][::-1]) / eigvals.sum()
    return Xc @ top2, explained


def make_figure(example_key, example, coords_2d, labels, videos, frames, labels_by_video):
    vid, fid = example["video_id"], example["frame_id"]
    label, rel_path = labels_by_video[vid][fid]

    match = (videos == vid) & (frames == fid)
    assert match.sum() == 1, f"expected exactly one match for {vid}/{fid}, got {match.sum()}"
    my_point = coords_2d[match][0]

    fig, (ax_img, ax_scatter) = plt.subplots(1, 2, figsize=(12, 5.5))

    # left: the actual frame
    image = Image.open(os.path.join(FRAMES_ROOT, rel_path)).convert("RGB")
    ax_img.imshow(image)
    ax_img.set_title(f"{example['label']}\n{vid} frame {fid:08d} (label: {label})")
    ax_img.axis("off")

    # right: PCA scatter, colored by label, this point highlighted
    colors = {"negative": "#c9c9c9", "bleeding": "#d62728", "mechanical": "#1f77b4"}
    # subsample negatives for a readable plot; keep all bleeding/mechanical (rarer)
    rng = np.random.default_rng(1234)
    neg_idx = np.where(labels == "negative")[0]
    neg_sample = rng.choice(neg_idx, size=min(20000, len(neg_idx)), replace=False)
    keep = np.concatenate([neg_sample, np.where(labels == "bleeding")[0],
                            np.where(labels == "mechanical")[0]])

    for cat in ["negative", "mechanical", "bleeding"]:  # draw rare classes on top
        idx = keep[labels[keep] == cat]
        ax_scatter.scatter(
            coords_2d[idx, 0], coords_2d[idx, 1],
            s=3, alpha=0.35 if cat == "negative" else 0.6,
            c=colors[cat], label=f"{cat} (n={ (labels == cat).sum() })",
        )

    ax_scatter.scatter(
        [my_point[0]], [my_point[1]], s=260, marker="*",
        c="black", edgecolors="white", linewidths=1.2, zorder=5,
        label="this frame",
    )
    ax_scatter.set_title("DINOv3 embedding space (PCA, all Strasbourg frames)")
    ax_scatter.set_xlabel("PC1")
    ax_scatter.set_ylabel("PC2")
    ax_scatter.legend(loc="best", fontsize=8, markerscale=2)

    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{example_key}_frame.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def main():
    labels_by_video = load_labels()
    print("loading all cached embeddings...")
    X, labels, videos, frames = load_all_embeddings(labels_by_video)
    print(f"loaded {X.shape[0]} embeddings, dim={X.shape[1]}")
    print("label counts:", {c: int((labels == c).sum()) for c in np.unique(labels)})

    coords_2d, explained = pca_2d(X)
    print(f"PCA explained variance (top 2 PCs): {explained[0]:.3f}, {explained[1]:.3f}")

    for key, example in EXAMPLES.items():
        make_figure(key, example, coords_2d, labels, videos, frames, labels_by_video)

    print("VISUALIZATION OK")


if __name__ == "__main__":
    main()
