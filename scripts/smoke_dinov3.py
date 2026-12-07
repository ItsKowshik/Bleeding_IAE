
import os
import time

os.environ.setdefault("HF_HOME", "/storage/projects/vinkle/surg_iae/data/hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import timm
import torch
from PIL import Image

CHECKPOINT = "vit_small_patch16_dinov3.lvd1689m"
FRAME_PATH = (
    "/storage/projects/vinkle/datasets_pt_models/MultiBypass140/datasets/"
    "MultiBypass140/BernBypass70/frames/BBP01/BBP01_00000014.jpg"
)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    print(f"HF_HOME: {os.environ['HF_HOME']}  HF_HUB_OFFLINE: {os.environ['HF_HUB_OFFLINE']}")

    t0 = time.time()
    model = timm.create_model(CHECKPOINT, pretrained=True, num_classes=0).to(device).eval()
    data_cfg = timm.data.resolve_data_config({}, model=model)
    transform = timm.data.create_transform(**data_cfg)
    t1 = time.time()
    print(f"load (from local cache, offline): {t1 - t0:.1f}s")
    print(f"data config (input size, mean/std, etc): {data_cfg}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params:,}")

    image = Image.open(FRAME_PATH).convert("RGB")
    print(f"input image: {FRAME_PATH} size={image.size}")

    inputs = transform(image).unsqueeze(0).to(device)
    t2 = time.time()
    with torch.no_grad():
        embedding = model(inputs)  # pooled feature, num_classes=0 -> forward_features + pool
    if device == "cuda":
        torch.cuda.synchronize()
    t3 = time.time()

    print(f"pooled embedding shape: {tuple(embedding.shape)} dtype={embedding.dtype}")
    print(f"forward pass: {t3 - t2:.3f}s")

    if device == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    print("SMOKE TEST OK")


if __name__ == "__main__":
    main()
