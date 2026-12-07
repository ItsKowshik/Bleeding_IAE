# Notices

## Dataset
MultiBypass140 (laparoscopic gastric bypass videos from Strasbourg and Bern with per-second IAE, phase and step labels) is licensed CC BY-NC-SA. No videos, frames, labels or features are redistributed here. Figures in `docs/figures/` contain individual frames from the dataset (attention maps, nearest-neighbour panels) and are shared under CC BY-NC-SA 4.0: attribute the dataset, non-commercial use only, share adaptations under the same licence.

## DBT-Bleed
`patches/dbt_bleed_tiou_metric.patch` is a diff against `train.py` and `test.py` of DBT-Bleed (https://github.com/jinlab-imvr/DBT-Bleed, commit recorded in `patches/.upstream_commit`), which is released under the MIT licence (Copyright (c) 2024 MediaBrain-SJTU). The patch adds our AP@tIoU computation. The DBT-Bleed code itself is not included; clone it and apply the patch with `git apply`. Quotations of that code in `docs/` are for analysis.

## Models
DINOv3 ViT-S/16 weights (`timm/vit_small_patch16_dinov3.lvd1689m`) are used under their own licence and are not included.

## Other
The report refers to results from a separate localisation workstream of the same project (BlooDet zero-shot tests, a localiser, annotation labels). That code and its data are not part of this repository. BlooDet and SurgBlood are research-only and are not redistributed.
