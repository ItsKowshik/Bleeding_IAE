
import os

os.environ.setdefault("HF_HOME", "/storage/projects/vinkle/surg_iae/data/hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from PIL import Image

FRAMES_ROOT = (
    "/storage/projects/vinkle/datasets_pt_models/MultiBypass140/datasets/MultiBypass140"
)
OUT_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/docs/figures"
CHECKPOINT = "vit_small_patch16_dinov3.lvd1689m"

# same two frames as visualize_features.py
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


def similarity_map(model, transform, image, grid_size, num_prefix_tokens, device):
    x = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        tokens = model.forward_features(x)  # (1, num_prefix_tokens + num_patches, C)
    tokens = tokens[0]
    cls_token = tokens[0]  # first prefix token
    patch_tokens = tokens[num_prefix_tokens:]  # drop CLS + register tokens
    cls_n = cls_token / cls_token.norm()
    patch_n = patch_tokens / patch_tokens.norm(dim=-1, keepdim=True)
    sim = (patch_n @ cls_n).cpu().numpy()  # (num_patches,)
    h, w = grid_size
    assert sim.shape[0] == h * w, f"{sim.shape[0]} patches != {h}x{w} grid"
    return sim.reshape(h, w)


def make_figure(key, example, model, transform, grid_size, num_prefix_tokens, device):
    path = os.path.join(FRAMES_ROOT, example["rel_path"])
    image = Image.open(path).convert("RGB")

    sim_grid = similarity_map(model, transform, image, grid_size, num_prefix_tokens, device)

    # upsample the low-res similarity grid to the image's own resolution for overlay
    sim_img = Image.fromarray((sim_grid * 255).astype(np.uint8)).resize(
        image.size, resample=Image.BILINEAR
    )
    sim_upsampled = np.asarray(sim_img).astype(np.float32) / 255.0

    fig, (ax_orig, ax_overlay) = plt.subplots(1, 2, figsize=(12, 5.5))

    ax_orig.imshow(image)
    ax_orig.set_title(example["title"])
    ax_orig.axis("off")

    ax_overlay.imshow(image)
    im = ax_overlay.imshow(sim_upsampled, cmap="inferno", alpha=0.55, vmin=0, vmax=1)
    ax_overlay.set_title("patch <-> CLS-token cosine similarity\n(NOT literal attention weights -- see script docstring)")
    ax_overlay.axis("off")
    fig.colorbar(im, ax=ax_overlay, fraction=0.046, pad=0.04)

    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{key}_similarity.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    model = timm.create_model(CHECKPOINT, pretrained=True).to(device).eval()
    data_cfg = timm.data.resolve_data_config({}, model=model)
    transform = timm.data.create_transform(**data_cfg)
    grid_size = model.patch_embed.grid_size
    num_prefix_tokens = model.num_prefix_tokens
    print(f"grid_size: {grid_size}  num_prefix_tokens: {num_prefix_tokens}")

    for key, example in EXAMPLES.items():
        make_figure(key, example, model, transform, grid_size, num_prefix_tokens, device)

    print("ATTENTION VIZ OK")


if __name__ == "__main__":
    main()
