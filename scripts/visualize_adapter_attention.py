"""Visualizes what the trained spatial adapters actually learned to attend
to, on the same two example frames as visualize_attention.py (one bleeding
event frame, one negative frame) -- lets us check the motivating
hypothesis directly: did the adapter move weight onto injury-relevant
patches, away from DINOv3's own generic (CLS-similarity) salience map?

Also the natural place to look for *why* the multi-depth adapter
regressed (docs/plan.md): if its mid-depth attention head is landing
somewhere uninformative (uniform, or off on unrelated texture) compared
to its final-depth head, that's a plausible mechanism.

Five panels per frame: original, DINOv3's own CLS-similarity (reference,
from last week), single-depth adapter's learned attention,
multi-depth adapter's mid-depth attention, multi-depth adapter's
final-depth attention.
"""
import os

os.environ.setdefault("HF_HOME", "/storage/projects/vinkle/surg_iae/data/hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import sys

ARCHIVE_SRC = os.path.join(os.path.dirname(__file__), "..", "archive_temporal_head_wip", "src")
sys.path.insert(0, ARCHIVE_SRC)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from PIL import Image

from kowshik_iae.model import TemporalDetector

FRAMES_ROOT = (
    "/storage/projects/vinkle/datasets_pt_models/MultiBypass140/datasets/MultiBypass140"
)
OUT_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/docs/figures"
CHECKPOINT = "vit_small_patch16_dinov3.lvd1689m"
SINGLE_DEPTH_CKPT = "/storage/projects/vinkle/surg_iae/code/kowshik/runs/temporal_spatial_adapter_v1/checkpoint_best.pt"
MULTI_DEPTH_CKPT = "/storage/projects/vinkle/surg_iae/code/kowshik/runs/temporal_multidepth_adapter_v1/checkpoint_best.pt"
MID_BLOCK_INDEX = 5  # matches extract_patch_features_mid.py
CLASS_NAMES = ("bleeding", "mechanical")

# same two frames as visualize_features.py / visualize_attention.py
EXAMPLES = {
    "bleeding": {
        "rel_path": "StrasBypass70/frames/SBP01/SBP01_00003059.jpg",
        "title": "IAE frame (bleeding)\nSBP01 frame 00003059",
    },
    "negative": {
        "rel_path": "StrasBypass70/frames/SBP01/SBP01_00000001.jpg",
        "title": "non-IAE frame\nSBP01 frame 00000001",
    },
}


def load_adapters(device):
    single = TemporalDetector(
        in_dim=384, class_names=list(CLASS_NAMES),
        use_spatial_adapter=True, spatial_adapter_hidden=128,
    ).to(device)
    single.load_state_dict(torch.load(SINGLE_DEPTH_CKPT, map_location=device))
    single.eval()

    multi = TemporalDetector(
        in_dim=384, class_names=list(CLASS_NAMES),
        use_multidepth_adapter=True, spatial_adapter_hidden=128, multidepth_num_depths=2,
    ).to(device)
    multi.load_state_dict(torch.load(MULTI_DEPTH_CKPT, map_location=device))
    multi.eval()

    return single.spatial_adapter, multi.spatial_adapter


def attn_weight_grid(attn_score_linear, patch_tokens, grid_size):
    """patch_tokens: (1, P, C). Returns (h, w) softmax weights, same
    normalization the adapter itself uses (softmax over the patch axis)."""
    with torch.no_grad():
        logits = attn_score_linear(patch_tokens)  # (1, P, 1)
        weights = torch.softmax(logits, dim=1)[0, :, 0]  # (P,)
    h, w = grid_size
    return weights.cpu().numpy().reshape(h, w)


def cls_similarity_grid(model, patch_tokens, cls_token, grid_size):
    cls_n = cls_token / cls_token.norm()
    patch_n = patch_tokens[0] / patch_tokens[0].norm(dim=-1, keepdim=True)
    sim = (patch_n @ cls_n).cpu().numpy()
    h, w = grid_size
    return sim.reshape(h, w)


def upsample_to_image(grid, image_size):
    lo, hi = grid.min(), grid.max()
    normed = (grid - lo) / (hi - lo + 1e-8)
    img = Image.fromarray((normed * 255).astype(np.uint8)).resize(image_size, resample=Image.BILINEAR)
    return np.asarray(img).astype(np.float32) / 255.0


def make_figure(key, example, dinov3, transform, grid_size, num_prefix_tokens,
                 single_adapter, multi_adapter, device):
    path = os.path.join(FRAMES_ROOT, example["rel_path"])
    image = Image.open(path).convert("RGB")
    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        final_tokens_full = dinov3.forward_features(x)  # (1, prefix+P, C)
        (mid_tokens,) = dinov3.forward_intermediates(
            x, indices=[MID_BLOCK_INDEX], norm=True, intermediates_only=True, output_fmt="NLC",
        )  # (1, P, C)
    cls_token = final_tokens_full[0, 0]
    final_tokens = final_tokens_full[:, num_prefix_tokens:]  # (1, P, C)

    panels = [
        ("original", None, example["title"]),
        ("DINOv3 own\n(CLS similarity)",
         cls_similarity_grid(dinov3, final_tokens, cls_token, grid_size),
         "reference: what DINOv3's own\npooling already emphasizes"),
        ("single-depth adapter\n(learned attention)",
         attn_weight_grid(single_adapter.attn_score, final_tokens, grid_size),
         "bleeding AP@tIoU val 0.1836\n(best of the three)"),
        ("multi-depth adapter\nmid-block (5/12) attention",
         attn_weight_grid(multi_adapter.attn_scores[0], mid_tokens, grid_size),
         "bleeding AP@tIoU val 0.1415\n(regressed vs control)"),
        ("multi-depth adapter\nfinal-block attention",
         attn_weight_grid(multi_adapter.attn_scores[1], final_tokens, grid_size),
         ""),
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 5))
    for ax, (title, grid, subtitle) in zip(axes, panels):
        ax.imshow(image)
        if grid is not None:
            heat = upsample_to_image(grid, image.size)
            im = ax.imshow(heat, cmap="inferno", alpha=0.55, vmin=0, vmax=1)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(f"{title}\n{subtitle}", fontsize=9)
        ax.axis("off")

    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{key}_adapter_attention.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    dinov3 = timm.create_model(CHECKPOINT, pretrained=True).to(device).eval()
    data_cfg = timm.data.resolve_data_config({}, model=dinov3)
    transform = timm.data.create_transform(**data_cfg)
    grid_size = dinov3.patch_embed.grid_size
    num_prefix_tokens = dinov3.num_prefix_tokens
    print(f"grid_size: {grid_size}  num_prefix_tokens: {num_prefix_tokens}")

    single_adapter, multi_adapter = load_adapters(device)
    print("loaded single-depth and multi-depth adapter checkpoints")

    for key, example in EXAMPLES.items():
        make_figure(key, example, dinov3, transform, grid_size, num_prefix_tokens,
                    single_adapter, multi_adapter, device)

    print("ADAPTER ATTENTION VIZ OK")


if __name__ == "__main__":
    main()
