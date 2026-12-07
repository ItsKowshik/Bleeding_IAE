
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

EXAMPLES = {
    "bleeding": {
        "rel_path": "StrasBypass70/frames/SBP01/SBP01_00003059.jpg",
        "title": "bleeding\nSBP01 frame 00003059",
    },
    "mechanical": {
        "rel_path": "StrasBypass70/frames/SBP01/SBP01_00002377.jpg",
        "title": "mechanical\nSBP01 frame 00002377",
    },
    "background": {
        "rel_path": "StrasBypass70/frames/SBP01/SBP01_00000001.jpg",
        "title": "background\nSBP01 frame 00000001",
    },
}


def get_attention_hook(storage):
    def hook(module, inputs, output):
        storage["attn"] = inputs[0].detach()  # (B, num_heads, N, N), pre-dropout = post-softmax
    return hook


def forward_with_attention(model, transform, image, device):
    """Returns (tokens (N,C), attn_weights (num_heads, N, N)) for one image."""
    x = transform(image).unsqueeze(0).to(device)
    storage = {}
    last_attn_module = model.blocks[-1].attn
    last_attn_module.fused_attn = False 
    handle = last_attn_module.attn_drop.register_forward_hook(get_attention_hook(storage))
    try:
        with torch.no_grad():
            tokens = model.forward_features(x)[0]  
    finally:
        handle.remove()
    attn = storage["attn"][0]  
    return tokens, attn


def attention_figure(model, transform, grid_size, num_prefix_tokens, device):
    h, w = grid_size
    fig, axes = plt.subplots(2, len(EXAMPLES), figsize=(6 * len(EXAMPLES), 10.5))

    for col, (key, ex) in enumerate(EXAMPLES.items()):
        image = Image.open(os.path.join(FRAMES_ROOT, ex["rel_path"])).convert("RGB")
        _tokens, attn = forward_with_attention(model, transform, image, device)

        # CLS token's row (query=CLS, keys=all patches), averaged over heads
        cls_to_patches = attn[:, 0, num_prefix_tokens:].mean(dim=0).cpu().numpy()  # (num_patches,)
        att_grid = cls_to_patches.reshape(h, w)
        att_grid = (att_grid - att_grid.min()) / (att_grid.max() - att_grid.min() + 1e-8)

        att_img = Image.fromarray((att_grid * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)
        att_upsampled = np.asarray(att_img).astype(np.float32) / 255.0

        axes[0, col].imshow(image)
        axes[0, col].set_title(ex["title"])
        axes[0, col].axis("off")

        axes[1, col].imshow(image)
        im = axes[1, col].imshow(att_upsampled, cmap="inferno", alpha=0.55, vmin=0, vmax=1)
        axes[1, col].set_title(f"last-layer CLS->patch attention (avg over {attn.shape[0]} heads)")
        axes[1, col].axis("off")

    fig.colorbar(im, ax=axes[1, :], fraction=0.02, pad=0.02)
    out_path = os.path.join(OUT_DIR, "attention_maps_bleeding_mechanical_background.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


def pca_rgb_figure(model, transform, grid_size, num_prefix_tokens, device):
    h, w = grid_size
    keys = ["bleeding", "mechanical"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 11))

    for row, key in enumerate(keys):
        ex = EXAMPLES[key]
        image = Image.open(os.path.join(FRAMES_ROOT, ex["rel_path"])).convert("RGB")
        tokens, _attn = forward_with_attention(model, transform, image, device)
        
        patch_tokens = tokens[num_prefix_tokens:].cpu().numpy()
        mean = patch_tokens.mean(axis=0)
        centered = patch_tokens - mean
        cov = centered.T @ centered / (centered.shape[0] - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        top3 = eigvecs[:, -3:][:, ::-1]
        proj = centered @ top3 
        proj = (proj - proj.min(axis=0)) / (proj.max(axis=0) - proj.min(axis=0))
        rgb_grid = proj.reshape(h, w, 3)
        rgb_img = Image.fromarray((rgb_grid * 255)).resize(image.size)

        axes[row, 0].imshow(image)
        axes[row, 0].set_title(ex["title"])
        axes[row, 0].axis("off")

        axes[row, 1].imshow(rgb_img)
        axes[row, 1].set_title("patch tokens, PCA(3) -> RGB\n(known DINO trick: color = feature cluster)")
        axes[row, 1].axis("off")

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "pca_rgb_bleeding_vs_mechanical.png")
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

    os.makedirs(OUT_DIR, exist_ok=True)
    attention_figure(model, transform, grid_size, num_prefix_tokens, device)
    pca_rgb_figure(model, transform, grid_size, num_prefix_tokens, device)

    print("PATCH STRUCTURE VIZ OK")


if __name__ == "__main__":
    main()
