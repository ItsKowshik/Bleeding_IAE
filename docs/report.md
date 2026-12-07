# Temporal Detection of Bleeding Adverse Events in Laparoscopic Gastric Bypass Video with Frozen DINOv3 Features and a Max/Avg Pooling Pyramid

*Technical report — work in `code/kowshik/`, 2026-08-25 to 2026-10-07. Written so that each section maps onto a section of a CVPR-style paper. All numbers come from files in this repository (paths are given). Where a number was computed for this report rather than during the work, that is stated.*

---

## Abstract

We study the temporal detection of intraoperative adverse events (IAEs) — the start and end time of each event — in laparoscopic Roux-en-Y gastric bypass videos from MultiBypass140. We build a lightweight detector: a frozen DINOv3 ViT-S/16 image encoder gives one 384-d embedding per second of video; a two-layer 1-D convolutional backbone, a parameter-free Max/Avg pooling pyramid with 8 levels (adapted from the "When do they StOP?" TriDet-based detector), and shared anchor-free classification and regression heads produce event proposals, which are de-duplicated with Soft-NMS. The model has 0.89 M trainable parameters and trains in 14 minutes on a CPU. On the Strasbourg fold-0 validation split it reaches a bleeding AP@tIoU of 0.172 (mean of AP at tIoU 0.1–0.5), 2.3× a no-image operative-step prior (0.075) and 90× a randomly initialised network (0.0019); mechanical injury is not learned (0.0017). Before training, four feature-space analyses (attention maps, PCA-to-RGB, cross-video nearest neighbours, untrained temporal pooling) show that frozen DINOv3 features organise frames by tissue type, glare, instruments and surgical activity rather than by injury; bleeding frames are 1.89× enriched among each other's neighbours, mechanical-injury frames are not enriched at all (1.21× for their own class, 1.02× for negatives). We then test, as single-variable ablations, the two components of the recent DBT-Bleed bleeding classifier: a learned spatial adapter over DINOv3 patch tokens (single-depth and two-depth) and a self-attention temporal adapter (2 and 5 layers). A systematic bug hunt found that the adapters' residual paths were not initialised to identity; fixing this raised the single-depth spatial adapter from 0.184 to **0.216** bleeding AP@tIoU (+25% over the control) and reversed an apparent negative result for the two-depth adapter (0.142 → 0.181). Zero-shot transfer to the second centre (Bern, 70 unseen videos, 291 bleeds) shows the opposite ranking: the plain control keeps 76% of its in-domain score (0.131), while the best in-domain adapter keeps 43% (0.092). A post-hoc stability analysis (mean over the last 10 epochs instead of the best epoch) confirms that the fixed single-depth spatial adapter is the best in-domain variant, but shows that the reported gains of the other variants (the unfixed single-depth adapter, the two-depth adapter and the 5-layer temporal adapter) over the control are within epoch-to-epoch noise. We also reproduce DBT-Bleed itself on the same split and score its clip predictions with our metric: 0.103, structurally limited because it has no boundary regression. The main lessons are that (i) the per-epoch noise of a single run (±0.01–0.03) is as large as most architectural effects at this data scale (194 training bleeds), (ii) capacity that improves in-domain fit tends to cost cross-centre robustness, and (iii) initialising every residual adapter at exact identity is necessary for a fair ablation.

---

## 1. Introduction

**Problem.** Intraoperative adverse events (bleeding, mechanical, thermal or ischaemic injury, insufficient closure) are clinically important and are annotated in MultiBypass140 at 1 frame per second. Frame-level classifiers built earlier in the group project (`code/surg_iae`, Section 2.1) reached a validation AUPRC of about 0.30 and were shown to be largely explained by the operative schedule. A clinically useful system must say *when* an event starts and ends, so this work moves from per-frame classification to **temporal event detection**, scored with average precision at temporal IoU thresholds.

**Approach.** We keep the image encoder frozen (DINOv3 ViT-S/16), extract features once, and train only a small temporal detector. The detector follows the design of Kayhan et al. ("When do they StOP?", arXiv:2502.08299), who added a parameter-free Max/Avg pooling pyramid to TriDet for operating-room event detection; we reuse its core idea and its metric but adapt the input (one image embedding per second, no skeleton branch) and the pyramid depth to our measured event durations.

**Contributions of this work.**
1. A complete, reproducible temporal-detection pipeline for IAEs on MultiBypass140 (feature caches for all 140 videos; detector; metric; floors), with an honest set of floors (random-initialised network, no-image operative-step prior) reported next to every result.
2. A feature-space study of frozen DINOv3 on surgical frames, showing *before any training* that the representation is organised by visual and operative context, not injury status, and that mechanical injury has no visual signature in it.
3. A controlled ablation of the DBT-Bleed components (spatial adapter, multi-depth spatial adapter, temporal adapter) inside our detector, including the discovery and fix of a residual-initialisation bug that had reversed one conclusion.
4. A zero-shot cross-centre evaluation (Strasbourg → Bern) of every variant, showing a consistent trade-off between in-domain fit and cross-centre robustness.
5. A reproduction of DBT-Bleed on the same split, scored with our temporal metric, and an analysis of why clip-level classification is structurally limited for localisation.
6. A record of the engineering problems found and fixed (Section 8), and a post-hoc stability analysis that tempers the single-run conclusions (Section 7.9).
7. A plan for the next phase (Section 13): a blinded source-point dataset built from a few clicks per bleed (186 training items extracted so far), and a coupled temporal–mask–point model whose couplings are each tied to a problem measured in this report.

---

## 2. Related Work and Inherited Baselines

### 2.1 Inherited frame-level baselines (group project `code/surg_iae`)
These are not part of this work; they are the floors it had to beat, taken from `code/surg_iae/docs/findings.md` (Strasbourg, fold 0, binary "overall" IAE label, validation):

| baseline | val AUPRC | source |
|---|---:|---|
| chance (positive rate) | 0.0761 | findings R6 |
| operative-step prior (no image) | 0.1475 | findings R8 |
| ResNet-50 single frame (exp001, best epoch 4) | 0.3022 | findings §7.4 |
| free temporal smoothing of frame scores, symmetric | 0.3994 | findings R10 |
| free temporal smoothing, causal | 0.3598 | findings R10 |
| oracle pooling ceiling (frozen per-frame scores) | ~0.559 | findings §12.4 |

Two findings from that project shaped this one: (i) exp001's full fine-tune memorised (training loss → 0.0012 by epoch 4); (ii) frame classifiers fired on mechanical-injury frames no more often than on negatives (exp001: 6.20% recall on mechanical vs 5.17% false-positive rate on negatives).

### 2.2 Temporal action detection
- **TriDet** (Shi et al., CVPR 2023): anchor-free one-stage temporal action detector with a feature pyramid and boundary regression.
- **"When do they StOP?"** (Kayhan et al., arXiv:2502.08299): TriDet plus a parameter-free Max/Avg pooling pyramid (their Eq. 4, $Z_l = \mathrm{MaxPool}(Z_{l-1}) + \mathrm{AvgPool}(Z_{l-1})$) and a skeleton branch, for detecting Time-out and StOP? communication events in OR video. Metric: AP averaged over tIoU {0.1, 0.2, 0.3, 0.4, 0.5}. Their Table 3: Time-out 65.63% → 99.45% AP@0.5; StOP? 13.06% → 22.68% average AP. StOP? (22 events in total, variable duration) is the closer analogue of our task.
- Building blocks: focal loss (Lin et al., ICCV 2017), DIoU loss (Zheng et al., AAAI 2020), FCOS-style anchor-free assignment (Tian et al., ICCV 2019), Soft-NMS (Bodla et al., ICCV 2017).

### 2.3 Bleeding detection: DBT-Bleed
**DBT-Bleed** (Mishra et al., arXiv:2606.22829; code `github.com/jinlab-imvr/DBT-Bleed`) classifies ~300-frame clips of MultiBypass140 as bleeding / non-bleeding with a frozen CLIP ViT-L/14-336, dual-branch (normal / abnormal) spatial adapters at CLIP depths {6, 12, 18, 24}, a per-depth self-attention temporal adapter (MTA), CoOp-style learnable prompts and a dual-contrast log-sigmoid loss; HiRED selects 16 of 300 frames by red-channel entropy. Our code reading (`docs/dbt_bleed_analysis.md`) established that: the reported configuration uses the simplest adapter (`MFCFC`, of five implemented); the surgical-domain prompts are present but disabled; HiRED and the per-depth temporal adapter are the genuinely new parts; and **`test.py` chooses the F1 threshold on the test set itself**, so the paper's F1/MCC are optimistic (AUC and AP are unaffected). It has no boundary regression.

### 2.4 Foundation encoders
- **DINOv3** (Meta, 2025): self-supervised ViT; we use ViT-S/16 pretrained on LVD-1689M, via the ungated timm mirror `timm/vit_small_patch16_dinov3.lvd1689m` (identical weights; the Hugging Face original is access-gated).
- **CLIP** (Radford et al., ICML 2021) and **CoOp** (Zhou et al., IJCV 2022) underlie DBT-Bleed.

*References should be checked against the final bibliography before submission; the arXiv identifiers above are as recorded in `docs/plan.md` and `docs/dbt_bleed_analysis.md`.*

---

## 3. Dataset and Protocol

### 3.1 MultiBypass140
140 laparoscopic gastric bypass videos from two centres, Strasbourg (SBP, 70 videos, 854×480) and Bern (BBP, 70 videos, 720×576), with per-second labels for IAE categories, operative phase and step. Centre differences recorded in the group audit: base rate of IAE seconds 7.88% (Strasbourg) vs 11.03% (Bern); median procedure length 1:50:40 vs 1:12:50.

### 3.2 Split and class scope
- **Official video-level split, Strasbourg fold 0:** 40 train / 10 validation / 20 test videos. Never split at frame level (adjacent seconds are near-duplicates). The test split was never used in this work.
- **Classes: bleeding and mechanical injury.** Thermal injury was the originally requested second class and was dropped: it has **zero validation events on every Strasbourg fold (0–4)** (checked in `data/index/`), and only one in Bern folds 3–4, so no model selection is possible for it. Ischaemic injury and insufficient closure are out of scope.

**Table 1. Data used (Strasbourg fold 0; events = contiguous runs of positive seconds).**

| split | videos | seconds (frames) | bleeding seconds / events | mechanical seconds / events |
|---|---:|---:|---:|---:|
| train | 40 | 253,912 | 17,605 / 194 | 1,869 / 36 |
| val | 10 | 72,553 | 5,120 / 63 | 403 / 8 |
| test (unused) | 20 | 138,324 | 10,909 / 100 | 1,402 / 16 |
| **Bern (zero-shot)** | 70 | 305,907 | – / 291 | – / 57 |

**Table 2. Event durations (all Strasbourg splits) — used to choose the pyramid levels.**

| class | events | median | p25–p75 | min–max |
|---|---:|---:|---:|---:|
| bleeding | 357 | 62 s | 31–126 s | 3–504 s |
| mechanical | 60 | 18 s | 8–95 s | 4–374 s |

### 3.3 Evaluation metric
- **Events:** contiguous runs of positive labelled seconds per class (`data.events_from_rows`), as half-open index intervals. Overlapping or touching annotations of the same class therefore merge into one event (see Appendix E for the effect of this choice).
- **Matching:** predictions sorted by score; each is compared with the ground-truth event of highest tIoU in its video; it is a true positive if that tIoU ≥ τ and the event is not yet matched; otherwise a false positive.
- **AP:** VOC-style (precision envelope integrated over recall).
- **Primary metric:** per-class AP averaged over τ ∈ {0.1, 0.2, 0.3, 0.4, 0.5} ("AP@tIoU" below), the StOP? paper's metric. Model selection uses the mean of this over the two classes ("val mAP").
- **Floors reported with every result:** the same architecture with random weights (epoch-0 evaluation), and an operative-step prior that scores each second by its step's training positive rate without reading the image.

### 3.4 Data preparation and cleaning

**Stage 1 — the label index (built in the group data audit, `code/surg_iae/scripts/build_index.py`, and used unchanged here).** All 30 official `*_with_iae.pickle` label files were read read-only; every one of the 770,701 label rows was read (no sampling), and a second, independently written scan agreed on every statistic. The audit produced:
- `data/index/frames.csv`: one row per labelled second (centre, video, frame id, relative image path, 6 IAE flags, phase, step);
- `data/index/splits.json`: the official folds as **video ids only**, so a frame can never be assigned to a split on its own (frame-level leakage is structurally impossible);
- `index_summary.json`: all statistics and the list of dropped rows.

Cleaning and verification decisions recorded by that audit, which this work inherits:

| finding | evidence | decision |
|---|---|---|
| severity format ambiguous (README: integer 0–5; notebook: binary flags) | field values inspected | event flags are binary; severity is one-hot per level; absent severity ≠ severity 0 |
| `Overall` = union of the 5 event flags | 0 disagreements in 770,701 rows | consistent; no fix needed |
| `Event_ID` non-empty ⟺ `Overall` = 1; severity set ⟺ parent flag set | 0 disagreements | consistent |
| 20 frames with two bleeding severities at once | counted | left as-is and recorded (not silently "fixed") |
| always-zero columns (`Thermal injury - 2/5`, `Ischemic injury - 0`, `Bleeding - rectified`) | counted | not used |
| upstream loader builds `FRAMEID.jpg`, files are `VIDEO_FRAMEID.jpg` | file listing | index stores the correct relative path |
| 5 label rows without an image (last frame of SBP50/59/60/65/70) | file check | dropped and listed: 770,701 → 770,696 rows |
| 10,897 images on disk without labels (outside the annotated range) | count | always index from the labels, never from the frame folder |
| frame ids contiguous in every video | 0 non-unit steps | at 1 fps, a row count is a duration in seconds |
| labels identical in every fold; zero video overlap between splits in all 10 centre × fold combinations | checked | use official folds; never re-split |
| thermal: 0 validation positives in every Strasbourg fold; ischaemic: 0 training positives in fold 0; insufficient closure: 1 training event | counted | only bleeding (and, arguably, mechanical) is supported |

The audit also records one assumption that matters for every result: a second is positive when it lies **inside an annotated interval**, whether or not the event is visible in that frame (camera away, smoke, occlusion). This is unquantified label noise.

**Stage 2 — data handling added in this work.**
1. **Centre and order.** Only Strasbourg rows are used for training and validation (`data.load_rows_by_video`), sorted by frame id per video. Time is the index position = seconds since the video's first labelled frame (the label range does not always start at video second 1).
2. **Feature caches aligned to the index.** Extraction iterates the index rows (not the frame folder), so unlabelled images are never encoded; each per-video cache stores its frame ids, and the script **asserts** that they equal the index's frame-id order before writing (`extract_features.py`, `frame_order_verified: true` in the cache provenance). Pooled features were computed under fp16 autocast on the GPU and stored as float32; patch tokens are stored as float16.
3. **Events.** For each class, contiguous runs of positive seconds become half-open intervals [start, end) (`data.events_from_rows`); a run touching the end of the video is closed at the last second.
4. **Class scope.** Bleeding and mechanical injury only, decided from the fold-0 counts in Table 1 and the thermal check (Section 3.2). Classes are separate sigmoid outputs, so a second can be positive for both.
5. **Overlap of the two classes (computed for this report).** Of the 3,674 Strasbourg mechanical-injury seconds, **1,363 (37%) are also bleeding seconds**; 2,311 are mechanical only. The detector treats the classes independently, so this does not affect training. The nearest-neighbour analysis (Section 6.3) assigns one label per frame with bleeding taking precedence, so its "mechanical" queries are the 2,311 mechanical-only frames; the code comment claiming the two classes do not overlap is incorrect, although the analysis itself is valid for mechanical-only frames.
6. **Durations before architecture.** Event-duration statistics (Table 2) were computed before choosing the pyramid depth (Section 4.3), mirroring the reference paper's duration histogram.
7. **Bern.** All 70 Bern videos (305,907 seconds, 291 bleeding and 57 mechanical events) are used only for zero-shot evaluation, with their own pooled and patch caches built the same way.
8. **DBT-Bleed inputs.** Clip manifests were built from the same official fold-0 split (Section 7.5), with clip ids that encode (video, start, end) so predictions can be mapped back to time without a lookup table.
9. **No class re-weighting or re-sampling.** Unlike DBT-Bleed (weighted random sampler), imbalance is handled only by the focal loss and the 1/N_pos, 1/N_neg normalisation of Eq. 5, following the group finding that exp001's problem was memorisation rather than imbalance.

---

## 4. Method

### 4.1 Overview
$$\text{frame } I_t \xrightarrow{\text{DINOv3 (frozen)}} f_t \in \mathbb{R}^{384} \;\rightarrow\; \text{ConvBackbone} \;\rightarrow\; \text{Max/Avg pyramid (8 levels)} \;\rightarrow\; \text{shared heads} \;\rightarrow\; \text{Soft-NMS} \;\rightarrow\; \{(s_k, e_k, p_k)\}$$

### 4.2 Frozen encoder and feature caches
- DINOv3 ViT-S/16 (21.6 M parameters, frozen), timm data config: input 256×256, bicubic resize, ImageNet normalisation, crop_pct 1.0. One embedding per labelled second (the dataset is already 1 fps), so no clip windowing is needed (unlike VideoMAEv2 in StOP?).
- **Pooled cache:** timm's pooled output (`num_classes=0`), 384-d, used by the control and the temporal adapter.
- **Patch-token caches:** the 16×16 = 256 final-block patch tokens (384-d, float16) for the spatial adapters, and block-5 (of 12) tokens via `forward_intermediates(..., norm=True)` for the multi-depth adapter.
- Caches are keyed by (video, frame id), built once for all 70 videos of a centre and reused across folds.

### 4.3 Temporal detector (control, `TemporalDetector`)
1. **Backbone:** two Conv1d layers (kernel 3, padding 1) with channel LayerNorm, 384 → 256 → 256.
2. **Pyramid:** $Z_0$ = backbone output; $Z_l = \mathrm{MaxPool}_{2}(Z_{l-1}) + \mathrm{AvgPool}_{2}(Z_{l-1})$, kernel 2, stride 2, `ceil_mode=True`, for l = 1…7 → 8 levels with cells of $2^l$ s. Parameter-free.
3. **Heads (shared across levels):** classification = Conv1d(256,256,3) → Conv1d(256, 2, 3), one independent sigmoid per class (bleeding, mechanical); regression = Conv1d(256,256,3) → Conv1d(256, 2, 3), class-agnostic distances to the start and end.
4. **Assignment:** level l is responsible for events whose duration lies in $[2^l, 2^{l+1})$ s (level 0: [0, 2) s; level 7: ≥ 128 s). A level-l position is positive for an event when its centre time falls inside the event (the whole interval, not a central sub-region), with regression targets = distances from the position centre to the event start and end.
5. **Loss** (StOP? Eq. 5), per class, summed over classes:
$$\mathcal{L} = \frac{1}{N_{pos}}\sum_{i \in pos}\left(\sigma^{IoU}_i\,\mathcal{L}_{focal}(p_i,1) + \mathcal{L}_{DIoU}(\hat b_i, b_i)\right) + \frac{1}{N_{neg}}\sum_{j \in neg}\mathcal{L}_{focal}(p_j,0)$$
with focal α = 0.25, γ = 2; $\sigma^{IoU}_i$ = tIoU between the predicted and the target interval (soft weight on the positive classification term); 1-D DIoU on (start, end).
6. **Inference:** per class, all positions of all levels with sigmoid score > 10⁻³ become proposals (centre − left, centre + right); Gaussian Soft-NMS (σ = 0.5, score threshold 10⁻³), at most 200 proposals per class and video.

**Parameters:** 889,860.

### 4.4 Spatial adapter (single-depth, `SpatialAdapter`)
Replaces DINOv3's own pooling with a learned one over the 256 patch tokens $\{x_{t,p}\}$ of second t:
$$a_{t,p} = \mathrm{softmax}_p\big(w^\top \phi(x_{t,p})\big),\quad \bar x_t = \sum_p a_{t,p}\,x_{t,p},\quad f_t = \bar x_t + R(\bar x_t)$$
where R is a small residual MLP (LayerNorm → Linear(384,128) → GELU → Linear(128,384)). +99,969 parameters (total 989,829). At initialisation the softmax is close to uniform, so $\bar x_t$ ≈ average pooling. **v2** zero-initialises the last Linear of R (weight and bias), so $f_t = \bar x_t$ exactly at initialisation.

### 4.5 Multi-depth spatial adapter (`MultiDepthSpatialAdapter`)
DBT-Bleed adapts several CLIP depths. Our version pools block 5 and block 11 (final) tokens with one attention head each, concatenates the two 384-d vectors and fuses them with LayerNorm → Linear → GELU → Linear back to 384-d. +150,274 parameters (total 1,040,134).
- **v1:** $f_t = \mathrm{fuse}([\bar x^{(5)}_t; \bar x^{(11)}_t])$ — **no residual**.
- **v2:** $f_t = \tfrac12(\bar x^{(5)}_t + \bar x^{(11)}_t) + \mathrm{fuse}([\cdot;\cdot])$, last Linear of `fuse` zero-initialised, so $f_t$ equals the mean of the per-depth pooled vectors at initialisation.

### 4.6 Temporal adapter (`TemporalAdapter`)
Mirrors DBT-Bleed's MTA (learned position embeddings + pre-norm self-attention Transformer, residual), applied to the pooled sequence before the ConvBackbone, with two changes forced by the task:
1. **No pooling over time** (DBT-Bleed collapses a clip to one vector; a detector needs every second).
2. **Windowed attention**, non-overlapping windows of 512 s, because videos reach 10,705 s and full O(T²) attention with a full-length position table is neither tractable nor trainable.

The residual is scaled by a learned, zero-initialised gate, $f'_t = f_t + \gamma\,\mathrm{Transf}(f + E_{pos})_t$ with γ = 0, so the adapter is an exact identity at initialisation. 6 heads; 2 layers (+3,745,537 → 4,635,397 total) or 5 layers (9,958,789 total). It needs no new cache.

---

## 5. Implementation Details and Resources

### 5.1 Training configuration (all detector runs)
| setting | value |
|---|---|
| optimiser | AdamW, lr 1e-4, default weight decay, one parameter group, no warm-up, no schedule |
| epochs | 40, evaluation on validation after every epoch |
| batch | 1 video per step (whole video, no cropping or padding) |
| regularisation | none beyond weight decay (no dropout, no augmentation) |
| seed | 1234 (one run per configuration) |
| checkpoint selection | best epoch by val mAP (mean of bleeding and mechanical AP@tIoU) |
| precision | fp32 |

### 5.2 Software and hardware
- Python 3.10.21, PyTorch 2.7.1+cu118, timm, transformers, huggingface_hub; environment `envs/kowshik_dino` (a clone of the group's `pt27cu118` env). DBT-Bleed ran in its own env `envs/dbt_bleed` (Python 3.9, their `environment.yml`).
- Cluster: Slurm, partition `public`. GPU node WSAI-04 (Tesla V100-SXM2-32GB); CPU node wsai-worker01 for the control run. GPU nodes have no internet: weights were downloaded on the login node into a shared `HF_HOME` (IPv4 forced; IPv6 is unrouted) and read offline (`HF_HUB_OFFLINE=1`).

### 5.3 Compute and storage (from Slurm logs and `provenance.json`)

**Table 3. Feature extraction.**

| cache | videos | frames | throughput | wall time | size |
|---|---:|---:|---:|---:|---:|
| pooled, Strasbourg (job 1986) | 70 | 464,789 | ~970 img/s | 477 s | 683 MB |
| pooled, Bern (job 2853) | 70 | 305,907 | ~1,115 img/s | 273 s | 450 MB |
| final-block patches, Strasbourg (3086) | 70 | 464,789 | ~485 img/s | ~16 min | 86 GB |
| final-block patches, Bern (3103) | 70 | 305,907 | ~525 img/s | ~10 min | 57 GB |
| block-5 patches, Strasbourg (3112) | 70 | 464,789 | ~465 img/s | ~17 min | 86 GB |
| block-5 patches, Bern (3376) | 70 | 305,907 | ~385 img/s | ~13 min | 57 GB |

Total feature storage ≈ 287 GB. DINOv3 smoke test (job 1975): offline load 1.9 s, 0.10 GB peak GPU memory.

**Table 4. Detector training runs.**

| run | job | device | params | wall time |
|---|---|---|---:|---:|
| control `temporal_v1` | 1989 | CPU | 889,860 | 827 s |
| spatial adapter v1 | 3098 | V100 | 989,829 | 9,148 s |
| spatial adapter v2 | 3185 | V100 | 989,829 | 6,487 s |
| multi-depth adapter v1 | 3119 | V100 | 1,040,134 | 16,753 s |
| multi-depth adapter v2 | 3182 | V100 | 1,040,134 | 16,610 s |
| temporal adapter, 2 layers | 4230 | V100 | 4,635,397 | 214 s |
| temporal adapter, 5 layers | 4231 | V100 | 9,958,789 | 272 s |
| DBT-Bleed reproduction | 3080 | V100 | (CLIP ViT-L frozen; adapters + prompts trained) | ~7.6 h (12:12–19:49) |

The spatial adapters are slow because each training step reads 256 × 384 float16 tokens per second of video from NFS storage; the temporal adapter is fast because it reads only the 384-d pooled cache.

---

## 6. Feature-Space Analysis of Frozen DINOv3 (before any training)

Run on Strasbourg frames with the pooled and patch caches (`scripts/visualize_*.py`, `scripts/analyze_pooling_disambiguation.py`, `scripts/analyze_pyramid_features.py`; figures in `docs/figures/`).

### 6.1 Attention maps
Last-block CLS→patch attention averaged over 6 heads (eager attention forced on the last block, because the default fused kernel does not expose weights), on a bleeding, a mechanical and a background frame (`attention_maps_bleeding_mechanical_background.png`). In all three, attention concentrates on **specular glare and instrument surfaces**, not on the injury site; in the bleeding frame the brightest patches are reflections, not the bleeding point at the grasper tip.

### 6.2 PCA-to-RGB of patch tokens
Per frame, the 256 patch tokens are projected to 3 principal components and shown as colours (`pca_rgb_bleeding_vs_mechanical.png`). Clusters are spatially coherent but follow **tissue type and material** (red vascular tissue, yellow fat, metal); the injury site shares its colour with ordinary neighbouring tissue.

### 6.3 Cross-video nearest neighbours
Top-10 neighbours by cosine similarity, **same-video candidates excluded** (adjacent seconds are near-duplicates). Corpus base rates: bleeding 7.24%, mechanical 0.50%, negative 92.27%.

**Table 5. Neighbour composition (enrichment = rate / base rate).**

| query | bleeding neighbours | mechanical neighbours | negative neighbours |
|---|---|---|---|
| bleeding | 13.64% (**1.89×**) | 0.44% (0.88×) | 85.92% (0.93×) |
| mechanical | 5.40% (0.75×) | 0.60% (1.21×) | 94.00% (1.02×) |

Bleeding frames self-cluster (positive control). Mechanical frames are neither confused with bleeding nor self-clustered: their neighbourhood is that of a negative frame. Visually, neighbours share the same activity (e.g. suturing), not the same injury status (`nearest_neighbors_{bleeding,mechanical}.png`). Vivid bleeding retrieves blood-like frames, some labelled negative (plausibly blood visible just outside an annotated interval).

### 6.4 Does untrained temporal pooling separate classes?
StOP?-style pooling (MaxPool + AvgPool over a ±15 s window, no training), on a confused pair (SBP34 bleeding second vs its nearest negative neighbour) and a control pair (same anchor vs a dissimilar negative):

| pair | single-second cosine | pooled-window cosine | change |
|---|---:|---:|---:|
| confused | 0.9375 | 0.9556 | +0.018 |
| control | 0.6605 | 0.7870 | +0.127 |

Pooling pulls both pairs **together**, the easy pair more than the confused one: it averages shared surrounding activity instead of isolating the injury (`tsne_single_vs_pooled.png`). Pooling is necessary machinery, but separation must be learned.

### 6.5 After training: does the detector's own pyramid separate the classes?
`scripts/analyze_pyramid_features.py` repeats the nearest-neighbour test on the **trained** control detector's features at pyramid levels 0, 3 and 6 (1-, 8- and 64-s cells), with each cell labelled by the event it lies in and enrichment measured against that level's own base rate. The script only printed its results; it was re-run for this report on the saved `temporal_v1` checkpoint.

| query → own-class neighbours | raw DINOv3 (per second) | level 0 (1 s) | level 3 (8 s) | level 6 (64 s) |
|---|---:|---:|---:|---:|
| bleeding (n = 500 per level) | 13.64% (1.88×) | 10.82% (1.56×) | 13.04% (1.89×) | **16.04% (2.34×)** |
| mechanical (n = 500 / 455 / 60) | 0.60% (1.20×) | 1.04% (1.32×) | 0.92% (1.18×) | 1.83% (2.23×) |

Bleeding self-enrichment grows with the cell size (1.56× → 2.34×): the trained pyramid concentrates bleeding information at the coarse levels, consistent with the detection curve (Section 7.1). Mechanical enrichment stays near chance at levels 0 and 3; the level-6 value rests on 60 queries. **Caveat:** the corpus is all 70 Strasbourg videos, including the 40 training videos the detector was fitted on, so this measures what the features encode, not held-out separability.

**Summary.** Frozen DINOv3 organises frames by visual and operative context. Bleeding has a partial signature; mechanical injury has none. This predicted the training results below before they were run.

---

## 7. Experiments

All numbers are Strasbourg fold-0 validation (10 videos, 63 bleeding / 8 mechanical events) unless marked Bern. Per-threshold values are in Appendix A.

### 7.1 Control detector (`temporal_v1`)

**Table 6. Training trajectory (from `archive_temporal_head_wip/runs/temporal_v1/log.txt`).**

| epoch | train loss | val mAP | bleeding AP@tIoU | mechanical AP@tIoU |
|---:|---:|---:|---:|---:|
| 0 | 1.459 | 0.0025 | 0.0019 | 0.0031 |
| 10 | 0.864 | 0.0588 | 0.1144 | 0.0032 |
| 22 | 0.737 | 0.0809 | 0.1584 | 0.0034 |
| **30 (selected)** | 0.668 | **0.0868** | **0.1718** | 0.0017 |
| 39 (last) | 0.566 | 0.0837 | 0.1669 | 0.0005 |

Training loss falls throughout; validation peaks at epoch 30 and declines slightly (mild overfitting, far milder than exp001). Bleeding at the selected epoch: AP@tIoU 0.1 / 0.2 / 0.3 / 0.4 / 0.5 = 0.303 / 0.225 / 0.173 / 0.100 / 0.058. AP falls quickly with the tIoU threshold: the detector finds roughly where bleeds are, but its boundaries are loose.

**Qualitative check (`docs/figures/detection_curve_SBP60.png`).** On one validation video with both classes, the finest pyramid level's score stays flat and low, while the coarsest level is clearly structured and rises around bleeds — but it is also raised in stretches with no annotated event. Pooling adds real signal, but the detector is not yet a clean standalone alarm, consistent with the modest AP.

### 7.2 Comparison with floors

**Table 7. Same metric, same videos.**

| | bleeding | mechanical | mean |
|---|---:|---:|---:|
| random-initialised network (epoch 0) | 0.0019 | 0.0031 | 0.0025 |
| operative-step prior (no image) | 0.0754 | 0.0034 | 0.0394 |
| **control detector** | **0.1718** | 0.0017 | 0.0868 |

Bleeding is 2.28× the step prior: the model uses image information beyond the operative schedule, the same order as the frame-level "beyond-schedule" lift of the group baseline (2.05×). Mechanical is **below both floors**: not learned.

### 7.3 Placement against the StOP? reference

| | StOP? baseline (TriDet) | StOP? full model | ours, bleeding |
|---|---:|---:|---:|
| average AP over tIoU 0.1–0.5 | 13.06% | 22.68% | 17.18% |

Our bleeding result lies inside the StOP? range with a single modality and no tuning. Note that StOP? has 22 events in total and reaches 13–23%, while our mechanical class has 36 training events and reaches ~0%: event count alone does not explain the failure; the visual-signature result (Section 6.3) does. This comparison is across datasets and is only indicative.

### 7.4 Zero-shot cross-centre transfer (Strasbourg → Bern)
The Strasbourg-trained checkpoint is applied to all 70 Bern videos without retraining (`scripts/evaluate_cross_center.py`, Bern pooled cache).

| | Strasbourg val | Bern zero-shot | relative |
|---|---:|---:|---:|
| bleeding AP@tIoU | 0.1718 | 0.1307 | −24% |
| mechanical AP@tIoU | 0.0017 | 0.0181 | noise (57 events) |
| step prior (Strasbourg rates, no image) | 0.0754 | 0.0765 | – |
| lift over step prior | 2.28× | 1.71× | – |

Bleeding transfers with a real but partial drop; the schedule prior transfers almost unchanged. Confounds not separated: resolution, base rate and procedure length differ between centres. (The Bern step-prior value is from the work notes, `docs/week_checklist_5day.md`; the Bern random-init floor computed by `scripts/cross_center_bern_baselines.py` was not saved to a result file.)

### 7.5 Reproducing DBT-Bleed and scoring it with AP@tIoU
**Setup.** Their code, trained from scratch on **our** Strasbourg fold-0 split (`scripts/build_dbt_bleed_csvs.py`): 300-frame windows, stride 200, label = 1 if any second in the window is bleeding. Train 1,269 clips (26.4% positive), val 363 (28.9%), test 691 (not used). Configuration as logged (job 3080): CLIP ViT-L/14-336 (OpenAI), image size 240, `MFCFC` adapters at layers [6, 12, 18, 24], 16 frames by HiRED-J (`entropy_segment_jitter`), per-layer 6-layer temporal transformer, CoOp prompts (`learnable_all`, default prompt style), dual-contrast sigmoid loss, batch 16, lr 1e-3, 40 epochs, seed 111, V100, ~7.6 h. Their `train.py`/`test.py` were patched to call our AP@tIoU code (`scripts/dbt_bleed_tiou_metric.py`) on the same predictions: each scored window becomes a candidate interval (window start, window end, score).

**Result (validation).**

| epoch | AUC | clip AP | F1 | AP@tIoU |
|---:|---:|---:|---:|---:|
| 38 (best AP@tIoU) | 0.7653 | 0.5814 | 0.5200 | **0.1027** |
| 39 (last) | 0.7593 | 0.5483 | 0.5761 | 0.0961 |

AP@tIoU rose from 0.047 (epoch 0) to 0.103 and stays below the control (0.172). **Why:** DBT-Bleed has no regression head; its "detection" reuses the whole window as the event boundary. A short event inside a long window cannot reach a high tIoU (an 18-s event in a 300-s window has tIoU ≈ 0.06, already below the lowest threshold). This is a structural ceiling, not a training deficiency.

**Caveat.** Our frames are 1 fps, so a 300-frame window spans 300 s here; the paper's clips are much shorter in time (`docs/dbt_bleed_analysis.md` describes them as ~10-s clips). This run is therefore a reproduction of their *code and training recipe* on our split, not of their *temporal scale*; it supports the structural argument but is not a faithful replication of their published numbers.

**Reframing.** A whole-architecture comparison is unfair for localisation, so the real question became: *do DBT-Bleed's ideas help our detector as single-variable ablations?*

### 7.6 Spatial adapters (single-depth and multi-depth)

**Table 8. In-domain results at the selected epoch.**

| variant | params | sel. epoch | bleeding AP@tIoU | mechanical | vs control |
|---|---:|---:|---:|---:|---:|
| control (DINOv3 pooling) | 889,860 | 30 | 0.1718 | 0.0017 | – |
| single-depth v1 (refine not zero-init) | 989,829 | 38 | 0.1836 | 0.0022 | +6.9% |
| multi-depth v1 (no residual) | 1,040,134 | 30 | 0.1415 | 0.0022 | −17.6% |
| **single-depth v2 (zero-init residual)** | 989,829 | 36 | **0.2155** | 0.0036 | **+25.4%** |
| multi-depth v2 (zero-init residual) | 1,040,134 | 25 | 0.1806 | 0.0031 | +5.1% |

**Diagnosis of the multi-depth v1 regression (Section 8, problem 3).** Visual check (`visualize_adapter_attention.py`, `{bleeding,negative}_adapter_attention.png`, v1 checkpoints): single-depth attention and the multi-depth final-block head resemble DINOv3's own salience (tissue folds, instrument shaft near the source, slightly sharper); the block-5 head is speckled with no coherent hotspot. A five-point checklist then found the cause:
1. checkpoint selection — identical in both scripts;
2. LR / regularisation — identical (one AdamW group, lr 1e-4);
3. train vs val loss — multi-depth's **training** loss is *higher* than single-depth's at matched epochs (epoch 30: 0.6856 vs 0.6247; epoch 39: 0.6303 vs 0.5312) while validation is also worse: an optimisation (underfitting) signature, not overfitting;
4. **initialisation — the bug:** v1 multi-depth returned `fuse(concat)` with no residual, so at initialisation the downstream detector saw the output of an untrained MLP;
5. the single-depth adapter had a milder version (residual present, but `refine` not zero-initialised).

**Fix and checks.** Zero-initialised residual branches (Sections 4.4–4.5); verified before retraining that the output equals the pooled (or mean-pooled) vector exactly at initialisation (max abs difference 0.0) and that gradients reach the zeroed layer. Epoch-0 val mAP after the fix: 0.0013 (single-depth v2) and 0.0027 (multi-depth v2), in the range of the control's 0.0025.

**Effect.** The fix raised single-depth from 0.1836 to 0.2155 and **reversed the multi-depth verdict** (0.1415 → 0.1806, now above the control at the selected epoch). See Section 7.9 for how much of this survives a stability check.

### 7.7 Temporal adapters

| variant | params | sel. epoch | bleeding AP@tIoU | mechanical | vs control |
|---|---:|---:|---:|---:|---:|
| control | 889,860 | 30 | 0.1718 | 0.0017 | – |
| temporal adapter, 2 layers | 4,635,397 | 38 | 0.1675 | 0.0082 | −2.5% |
| temporal adapter, 5 layers | 9,958,789 | 27 | 0.1758 | 0.0031 | +2.3% |

Checks before training: identity at initialisation (max abs difference 0.0 on a short video and on the longest Strasbourg video, 10,705 s); gradients flow; forward pass on 10,705 s ≈ 2.2 s on CPU; smoke run (job 4228). Windowed self-attention over 512 s adds nothing measurable over the backbone's kernel-3 context at this data scale, despite 5–11× the parameters; the 5-layer curve is noisier (loss spike at epoch 26: 0.95 vs ~0.7 around it).

### 7.8 Cross-centre transfer of every variant

**Table 9. Bleeding AP@tIoU, Strasbourg-trained, Bern zero-shot (70 videos, 291 bleeds).**

| variant | Strasbourg val | Bern | Bern / Strasbourg |
|---|---:|---:|---:|
| **control** | 0.1718 | **0.1307** | **0.76** |
| spatial adapter v1 | 0.1836 | 0.1251 | 0.68 |
| spatial adapter v2 | **0.2155** | 0.0925 | 0.43 |
| temporal adapter, 2 layers | 0.1675 | 0.1265 | 0.76 |
| temporal adapter, 5 layers | 0.1758 | 0.1173 | 0.67 |
| multi-depth v2 | 0.1806 | not measured | – |

The in-domain and cross-centre rankings are inverted. The best in-domain model (spatial v2) is the worst on Bern; the control and the 2-layer temporal adapter, which fit Strasbourg least, transfer best. Before accepting the spatial-v2 Bern number, the evaluation was audited: checkpoint timestamp matches job completion; trained `refine` weight norm 1.21 (not an initialisation-time save); identical architecture and config in the training and evaluation scripts; `load_state_dict(strict=True)` succeeded; the event extraction is character-identical to the shared `data.py`. Mechanical on Bern stays near noise for every variant (0.004–0.018).

### 7.9 Post-hoc stability analysis (computed for this report)
Every result above is a single run (seed 1234) at the best validation epoch, chosen on the same validation set it is reported on. To see how much of each difference is selection noise, we recomputed, from each run's `metrics.json`, the **mean and s.d. of bleeding AP@tIoU over the last 10 epochs (30–39)** and the median absolute change between consecutive epochs.

![Validation bleeding AP@tIoU per epoch for every variant](figures/training_curves_bleeding_ap.png)

**Figure 1.** Validation bleeding AP@tIoU per epoch, one panel per variant (blue), with the control in grey for reference. The dot marks the selected epoch (best two-class val mAP); the dashed segment is the mean of epochs 30–39. Last panel: DBT-Bleed's AP@tIoU per epoch, parsed from its Slurm log. One run per variant (seed 1234). Made by `scripts/plot_training_curves.py`.

What Figure 1 shows:
- **Epoch-to-epoch noise is large.** Late in training the median change between neighbouring epochs is 0.006–0.026 (Table 10) and single jumps reach 0.04–0.05, so a single selected epoch sits on a noise peak (most clearly multi-depth v2 at epoch 25 and the 5-layer temporal adapter at epoch 27, both isolated spikes).
- **Spatial adapter v2 is the only variant that stays above the control** for most of epochs 25–39.
- **Multi-depth v1 lags the control throughout training** — the optimisation signature of the missing residual (Section 7.6); v2 tracks the control instead.
- **The temporal adapters overlap the control** from about epoch 8 onwards; both start slower than the control (epochs 2–6), plausibly because the zero-initialised gate must open before the attention branch contributes.
- **DBT-Bleed stays at 0.05–0.07 for 30 epochs** and climbs to 0.10 only at the end; its curve never approaches the detectors'.
- **Spatial v2 and multi-depth v1 are still rising at epoch 40**, while the control is roughly flat after epoch 25, so a longer schedule with a fixed (not best-epoch) checkpoint would be the cleaner protocol.

![Selected epoch vs stable mean vs Bern, per variant](figures/selected_vs_stable_vs_bern.png)

**Figure 2.** Per variant: Strasbourg validation bleeding AP@tIoU at the selected epoch (orange diamond), the mean ± s.d. of epochs 30–39 (blue), and Bern zero-shot at the selected checkpoint (green square). The dotted line is the control's last-10 mean. Made by `scripts/plot_training_curves.py`.

What Figure 2 shows: the orange diamonds sit to the right of the blue means for every variant (selection bias); only spatial v2's blue interval lies clearly right of the control line; and the green Bern squares order the variants differently from the orange diamonds (in-domain fit vs cross-centre transfer, Section 7.8).

**Table 10. Selected epoch vs last-10-epoch mean (bleeding AP@tIoU, Strasbourg val).**

| variant | selected (epoch) | last-10 mean ± s.d. | median epoch-to-epoch change | vs control (last-10) |
|---|---|---:|---:|---:|
| control | 0.1718 (30) | 0.1575 ± 0.0150 | 0.023 | – |
| spatial v1 | 0.1836 (38) | 0.1624 ± 0.0119 | 0.009 | +0.005 |
| **spatial v2** | **0.2155 (36)** | **0.1867 ± 0.0159** | 0.026 | **+0.029** |
| multi-depth v1 | 0.1415 (30) | 0.1098 ± 0.0163 | 0.012 | −0.048 |
| multi-depth v2 | 0.1806 (25) | 0.1459 ± 0.0118 | 0.006 | −0.012 |
| temporal, 2 layers | 0.1675 (38) | 0.1507 ± 0.0139 | 0.026 | −0.007 |
| temporal, 5 layers | 0.1758 (27) | 0.1554 ± 0.0093 | 0.008 | −0.002 |

Readings:
1. **The selected epoch overstates every model by 0.014–0.035**, because it picks the luckiest of 40 noisy evaluations.
2. **Spatial v2 remains the best in-domain variant** (+0.029 over the control on the last-10 mean, about 2 s.d. of the control's epoch noise). Spatial v1's +6.9% shrinks to +0.005, within noise.
3. **Multi-depth v2 does not beat the control** on the last-10 mean (0.146 vs 0.158); its "+5.1%" at the selected epoch is within noise. The init fix still helped multi-depth (0.110 → 0.146).
4. **Neither temporal adapter beats the control**; the 5-layer "+2.3%" is within noise.
5. For the 2-layer temporal adapter the selected epoch (38, 0.1675) is not its bleeding maximum (epoch 35, 0.1722), because selection uses the two-class mean, into which the noisy mechanical AP enters.

These are still single runs; seeds would be needed for confidence intervals.

### 7.10 Consolidated results

**Table 11. All detector variants, bleeding AP@tIoU.**

| variant | params | Stras val (selected) | Stras val (last-10 mean) | Bern zero-shot | train time |
|---|---:|---:|---:|---:|---:|
| random init | 889,860 | 0.0019 | – | – | – |
| step prior (no image) | 0 | 0.0754 | – | 0.0765 | – |
| DBT-Bleed (reproduced, clip windows) | ViT-L frozen | 0.1027 | – | – | ~7.6 h |
| **control** | 889,860 | 0.1718 | 0.1575 | **0.1307** | 14 min (CPU) |
| spatial v1 | 989,829 | 0.1836 | 0.1624 | 0.1251 | 2.5 h |
| **spatial v2** | 989,829 | **0.2155** | **0.1867** | 0.0925 | 1.8 h |
| multi-depth v1 | 1,040,134 | 0.1415 | 0.1098 | – | 4.7 h |
| multi-depth v2 | 1,040,134 | 0.1806 | 0.1459 | – | 4.6 h |
| temporal, 2 layers | 4,635,397 | 0.1675 | 0.1507 | 0.1265 | 3.6 min |
| temporal, 5 layers | 9,958,789 | 0.1758 | 0.1554 | 0.1173 | 4.5 min |

---

## 8. Engineering Problems Found and Solved

| # | problem | how it showed | cause | fix | effect on results |
|---|---|---|---|---|---|
| 1 | DINOv3 weights inaccessible | Hugging Face `facebook/dinov3-vits16-pretrain-lvd1689m` gated; request never resolved | access gate | ungated timm mirror with identical weights | none |
| 2 | no internet on GPU nodes | downloads hung on WSAI-04 | cluster network; IPv6 unrouted | download on login node with IPv4 into shared `HF_HOME`, run offline | none |
| 3 | multi-depth adapter regressed below control | 0.1415 vs 0.1718; higher training loss | no residual; adapter output = untrained MLP at init | residual against mean-pooled vector + zero-init last layer | 0.1415 → 0.1806 (selected); 0.110 → 0.146 (last-10) |
| 4 | single-depth adapter not identity at init | found by the same audit | residual present, `refine` not zero-initialised | zero-init `refine`'s last layer | 0.1836 → 0.2155 (selected); 0.162 → 0.187 (last-10) |
| 5 | crash when moving to GPU | `.numpy()` on CUDA tensors in `decode.py` | latent; control ran on CPU | `.cpu()` before `.numpy()` (no-op on CPU) | none on control |
| 6 | CUDA OOM at epoch 8 validation (job 3115) | multi-depth only | evaluation without `torch.no_grad()` built an autograd graph; two depths doubled memory | wrap evaluation in `no_grad` | memory only; earlier runs unaffected |
| 7 | multi-depth smoke run hit its time limit (job 3113) | 1 epoch in 15 min | two 86-GB caches read from NFS | budgeted in the full run | none |
| 8 | full attention intractable on long videos | 10,705-s sequences | O(T²) and untrainable position table | 512-s windowed attention, zero-init gate | enabled the temporal ablation |
| 9 | DBT-Bleed threshold tuned on test | code reading of `test.py` | their protocol | report AUC/AP and our AP@tIoU; note F1 optimism | affects interpretation of their paper |
| 10 | DBT-Bleed frame paths / naming | risk of a known upstream naming bug | – | clip ids encode (video, start, end); checked parsing | none |

---

## 9. Discussion and Lessons Learned

1. **Measure the noise before reading a difference.** With 194 training and 63 validation bleeds, bleeding AP@tIoU moves by ±0.01–0.03 between consecutive epochs of one run. Best-epoch selection on the reporting set adds an optimistic bias of 0.014–0.035. Of the four variants reported as gains over the control during the work, only the single-depth spatial adapter v2 stays clearly ahead under a last-10-epoch mean; spatial v1 (+0.005) and multi-depth v2 and the 5-layer temporal adapter (both slightly below the control) are within noise. Future comparisons need several seeds, a last-k-epoch summary and a video-level bootstrap.
2. **Initialise adapters at identity.** A residual adapter that does not start as the identity is not a single-variable ablation: it changes the input distribution of the detector at step 0. The missing residual reversed a conclusion. Zero-initialising the last layer of every residual branch (as in `MFCFC_v2` in the DBT-Bleed repo) should be the default.
3. **In-domain fit and cross-centre robustness trade off.** Every variant that fitted Strasbourg better transferred worse to Bern (Table 9). Learned pooling over patch tokens appears to pick up centre-specific appearance. A model selected on one centre's validation set should be checked on the other centre before being called better.
4. **Look at the features before training.** The nearest-neighbour study predicted that mechanical injury would not be learned (no visual signature in the frozen features), and it was not, even though the class has more training events than the StOP? class that was learned. Event count is not the limiting factor; visual distinctiveness is.
5. **Untrained pooling homogenises.** Max/Avg pooling of frozen features blends shared context; it helps only once the features below it are trained against the detection loss.
6. **Classification models cannot be compared on localisation without boundaries.** DBT-Bleed's clip classifier is capped by its window length; the right comparison is component-wise, not whole-architecture.
7. **Read the evaluation code of every baseline.** DBT-Bleed's test-set threshold is invisible in the paper and changes how its F1/MCC should be read.
8. **Record provenance automatically.** Every run wrote host, job id, versions, seed and wall time (`provenance.json`), which made this report and the audits in Sections 7.8–7.9 possible.

---

## 10. Limitations

- **Single seed, single fold, single centre for training.** No confidence intervals; differences below ~0.03 are not resolved (Section 7.9).
- **Selection and reporting on the same validation set.** The test split (20 videos) is untouched, so the final numbers are optimistic.
- **Exploratory analyses used all 70 Strasbourg videos**, including the 20 test videos (Sections 6.3–6.5). They informed design choices but no model was selected or tuned on them; still, the test split is not entirely unseen at the level of feature statistics.
- **Repeated looks at Bern.** All variants were evaluated on the same 70 Bern videos; Bern has become a development set for the cross-centre question and is no longer a clean held-out test.
- **Metric choices.** Events are contiguous runs, which merge overlapping annotations; matching uses the best-IoU ground truth only; AP is averaged over tIoU 0.1–0.5, which rewards loose localisation. Appendix E shows that a stricter protocol lowers the numbers.
- **Square centre crop.** timm's transform resizes the shorter side to 256 and centre-crops 256×256; for 854×480 Strasbourg frames this removes about 22% of the width on each side (derived from the transform settings, not checked on cached frames), so events at the image edges may be invisible to the encoder. This matters most for any future spatial (source-point) task.
- **DBT-Bleed reproduction** uses 300-s windows at 1 fps, not the paper's temporal scale (Section 7.5).
- **Mechanical injury** is not learned by any variant; all mechanical numbers are noise.
- **No hyperparameter tuning** (pyramid depth, Soft-NMS, loss weights, learning rate, regularisation are first-pass choices).

---

## 11. Future Work

1. Seeds (≥ 3) for the control and the single-depth spatial adapter v2, with last-k-epoch summaries and a video bootstrap.
2. Cross-centre training (both centres) and the multi-depth v2 Bern check.
3. Regularisation for the spatial adapter (dropout, weight decay, augmentation) aimed at the Bern gap.
4. Attention maps of the v2 checkpoints (the existing figures are from v1).
5. Full-frame (non-cropped) patch features before any spatial or source-point work.
6. A stricter event definition (one event per annotation) and boundary-aware metrics (start/end error, recall at a fixed false-alarm rate).
7. A single final test-set evaluation, once the method is fixed.
8. The next phase of the work, the onset and source-point task, is planned in detail in Section 13.

---

## 12. Narrowing the Problem: From "Detect Any IAE" to "When and Where Does a Bleed Start"

The work moved through a sequence of increasingly specific questions. Each step was forced by a measurement, not by preference. This section records that path, what was dropped at each step, and why the final direction (onset and source point, Section 13) is more promising than continuing to tune the detector of Sections 4–7.

### 12.1 The path in one table

| stage | question | evidence that ended the stage | what was narrowed or changed |
|---|---|---|---|
| A (group project, before this work) | does a frame contain any IAE? (binary `overall`, per frame) | AUPRC 0.302, of which a no-image step prior already gives 0.148; 87.7% of positive frames are bleeding; the fine-tuned ResNet memorised | "any IAE" is in practice "bleeding"; per-frame presence is not what a clinician needs |
| B (this work, from 2026-08-25) | *when* do bleeding and mechanical injury occur? (temporal event detection, AP@tIoU) | thermal has 0 validation events in every fold; ischaemic and insufficient closure have almost no training events | five categories → two; frames → events with start and end |
| C | does the frozen encoder see injuries at all? | nearest neighbours: bleeding 1.89×, mechanical at chance; attention on glare and instruments; untrained pooling homogenises (Section 6) | mechanical predicted, then measured, to be unlearnable → effectively **bleeding-only**; pooling must be trained |
| D | is a published bleeding model better? (DBT-Bleed) | 0.103 AP@tIoU, capped by having no boundary regression (Section 7.5) | whole-architecture comparison → **component** ablations |
| E | do DBT-Bleed's components help our detector? | spatial v2 +0.029 in-domain but −57% on Bern; other gains within epoch noise (Sections 7.6–7.9) | architecture tweaks on frozen features give effects of the size of the noise; the limit is what the input and the labels encode |
| F (professor, 2026-10-12) | when does a bleed start, and where in the image? | see 12.3 | whole-segment localisation → **onset + source point**; generic features → **spatially supervised** features; dataset labels → **our own labels** |

### 12.2 Why tuning the detector further was not promising
By the end of Stage E the evidence pointed away from the detector head:
1. **Effects were the size of the noise.** Of the four final variants (the two runs with the initialisation bug set aside), three ended within ±0.012 of the control on the last-10-epoch mean (Table 10); only the spatial adapter v2 was clearly ahead, and it lost the most on Bern.
2. **Capacity bought in-domain fit, not understanding.** Every variant that fitted Strasbourg better transferred worse (Table 9); the learned spatial attention stayed close to DINOv3's generic salience (Section 7.6).
3. **The features do not separate the hard cases.** The frozen representation clusters by operative context (Section 6); the trained pyramid only sharpens bleeding at coarse time scales (Section 6.5).
4. **The project's localisation workstream (`code/localiser`, both centres) reached the same conclusion independently with a stronger detector** (mean AP@tIoU ≈ 0.25–0.28 under the stricter protocol of Appendix E): larger and surgical encoders (DINOv3 ViT-L, SurgMotion-L) localise no better than DINOv3 ViT-S; the localiser fits its training videos far better than validation (per-second AUPRC 0.70 vs 0.44); most false alarms are visible blood that is not annotated as an adverse event; and the end of a bleed is fuzzy (blood stays visible after it).

Together these say: with frozen generic features and binary "inside an interval" labels, the remaining errors come from what the inputs and labels can express — which a different head or pooling layer cannot fix.

### 12.3 Why onset + source point is the more promising problem
1. **It is the clinically actionable part.** The moment a bleed starts and the place it comes from are what a surgeon or an alerting system needs; the exact end of a bleed matters much less.
2. **The start is better defined than the end.** In the project localiser, median start errors were 9–16 s against 31–54 s for the end. On the first 19 blinded items, the user's own onset fell within 2 s of the dataset's start in 14 cases. A target that two independent annotations agree on to within seconds is learnable; the end is not.
3. **Spatial evidence pays off exactly there.** Zero-shot bleeding-area evidence raised onset-AP from 0.162 to 0.195 but did not improve whole-segment ranking (Section 13.2 (3)). The problem where spatial information helps is the onset.
4. **It supplies the missing supervision.** Every earlier failure traced back to features that are not tied to the injury (Stages C and E). A source-point label is tied to the injury by definition, and the change of blood over time around the onset is a signal that separates new from old blood, the distinction no single-frame model managed.
5. **It is concrete and measurable.** The outputs are sparse (a time and a point), with a joint primary metric (onset within ±5 s *and* point within 10%), a measurable annotator noise floor (blind repeat), simple baselines that must be beaten (image centre, BlooDet zero-shot, patch-change peak), and stop rules fixed before any result (Section 13.8).

### 12.4 What was stopped, and why

| stopped | reason |
|---|---|
| thermal, ischaemic, insufficient-closure classes | no validation or training events (Section 3.2) |
| mechanical injury | no visual signature in the features; below all floors (Sections 6.3, 7.2) |
| further adapter variants on the old detector | effects within noise; cross-centre cost (Section 7.9) |
| larger or surgical frozen encoders | no localisation gain in the project localiser (12.2 (4)) |
| coupling extra heads of the old detector | the project localiser already has them; no new information (Section 13.2 (2)) |
| re-scoring whole segments with a blood detector | no gain over a misaligned control (Section 13.2 (3)) |
| BlooDet's zero-shot point as the answer | agrees with the user no more often than the image centre (Section 13.2 (4)) |

### 12.5 What carries over into the new direction
- **Infrastructure:** the DINOv3 patch-token caches and extraction pipeline (to be re-run on the full frame), the temporal backbone with long context, the evaluation discipline of floors next to every number.
- **Lessons:** zero-initialised residual branches (Section 7.6); several seeds and fixed checkpoints instead of best-epoch selection (Section 7.9); Strasbourg and Bern reported separately for every change (Section 7.8); blinded labels and pre-fixed metrics, so that results cannot be shaped after the fact.

---

## 13. Next Phase (planned, partly started): a Source-Point Dataset and a Coupled Temporal–Mask–Point Model

*Status as of 2026-11-13: the plan is fixed; dataset steps 0–1 are done (Section 13.4); nothing in the model has been trained. Everything in 13.5–13.8 is a design and a hypothesis, not a result.*

### 13.1 The new task
After the work above, the professor added two outputs to bleeding detection (2026-10-12): the **onset** of a bleeding IAE (when it starts) and the **bleeding source point** in the image (where it starts). Both are sparse ("a point in time", "a point in space"), and neither is supervised by MultiBypass140, which has start and end times but no spatial labels at all.

### 13.2 How the coupled design was arrived at
The design came out of a sequence of tests and dead ends, each of which removed one option.

1. **Inspiration: BlooDet** (CVPR 2026, a bleeding region-and-point detector built on SAM2), whose mask branch and point branch guide each other. The question was whether the same *mutual guidance* could be built between our temporal branch and a spatial branch.
2. **First idea, rejected after review: couple heads of the old detector.** A first plan added actionness and boundary heads to the detector of this report and coupled them (dense actionness ↔ sparse boundaries). Reviewing it against the project's later, stronger localiser showed that these heads already exist there (a per-second state head, boundary heads, a second-stage re-scorer), so the coupling would add no new information. The same review noted that the limiting factor measured so far is what the features show, not the head (Sections 6, 7.9).
3. **Second idea, tested: an external spatial signal without training.** In the project's localisation workstream (`code/localiser`, fold 0, both centres, 107 validation bleeds), BlooDet was run zero-shot and its per-second bleeding area was fused with existing predictions:
   - fused with **onset** candidates, mean onset-AP rose from 0.162 to 0.195 (paired video bootstrap interval of the gain [+0.018, +0.051]; every seed improved);
   - fused with **whole start–end segments**, mean AP@tIoU went from 0.254 to 0.259, interval [−0.001, +0.012], no better than a time-shifted (misaligned) copy of the same signal.
   
   Reading: spatial blood evidence helps decide **when a bleed starts**, but not which whole segments are real; most false alarms contain blood that the annotators did not count as an adverse event, which a blood detector also marks.
4. **Third observation: zero-shot points are not good enough.** On the user's own first labels (27 blinded clips, 60 source points, Section 13.4), BlooDet's point agreed with the user within 10% of the image size in 17 of 60 cases; **the image centre also agreed in 17 of 60** (random placement ≈ 3%). A useful source-point model must therefore be trained on our own data.
5. **Hence our own labels, and a model that uses time.** Since no spatial labels exist, we create them (points only, see 13.4). Since a single frame cannot tell new blood from old blood — the failure behind Sections 6 and 7.6 and behind the zero-shot result above — the model must use the temporal context that BlooDet does not have. This is what makes the coupling *genuine*: each branch receives information the others cannot compute themselves.

### 13.3 What each previous problem requires
| # | problem measured earlier | where measured | what a solution must supply |
|---|---|---|---|
| P1 | frozen features organise by context (tissue, glare, instruments, activity), not injury | Sections 6.1–6.3 | a signal tied to the injury itself |
| P2 | learned spatial pooling follows generic salience | Section 7.6 (adapter attention) | spatial supervision that says where the injury is |
| P3 | untrained pooling homogenises; a small new bleed is diluted in a whole-frame summary | Section 6.4 | pooling restricted to the relevant region |
| P4 | in one frame, new and old blood look alike | Section 6.3; a later frame-level probe in the project's localisation workstream could not separate adverse-event blood from other blood | evidence of change over time |
| P5 | loose boundaries: AP falls steeply with tIoU; onset is the clinically important edge | Sections 7.1, App. A, App. E | a dedicated onset objective with spatial evidence |
| P6 | in-domain gains cost cross-centre robustness | Sections 7.8–7.9 | supervision that is centre-independent, and per-centre reporting |
| P7 | single-run, best-epoch results are within noise | Section 7.9 | seeds, fixed checkpoints, bootstrap, pre-fixed metrics |
| P8 | no spatial labels; zero-shot points ≈ image centre | 13.2 (4) | our own labels |
| P9 | the square centre crop drops ~22% of each side of Strasbourg frames | Section 10 | full-frame features before any spatial training |
| P10 | a positive second means "inside an annotated interval", not "visible" | Section 3.4 | onset and point labelled on the frame where blood is seen |
| P11 | clip classifiers cannot localise (DBT-Bleed) | Section 7.5 | dense per-second output plus explicit onset |

### 13.4 Building the source-point dataset

**Principle:** a few clicks per bleed, never per frame.

**Facts the plan rests on** (checked 2026-11-11): fold-0 training split, 80 videos (40 per centre), 367 bleeds; validation, 20 videos, 107 bleeds; bleed duration median 51 s (middle half 23–115 s, 90th percentile 214 s, max 855 s); videos are 25 fps (Strasbourg 854×480, Bern 720×576). These counts use one event per annotation, which differs from the contiguous runs of Section 3.3.

**Decisions.**
1. **Official fold 0, both centres.** Training labels come from training-video bleeds; validation keeps **all 107** bleeds (no cap, so the evaluation set is not biased); test videos are not labelled.
2. **At most 2 bleeds per training video, drawn with a fixed seed (63), not chosen by hand** → 156 bleeds; the item order is shuffled and fixed, so any first N labelled items form a random subset (needed for a learning curve).
3. **Blinded labelling, the same protocol for training and validation:** items named `train_001`…, 90-s windows with a random shift of up to ±20 s (so the bleed is not always in the middle), 4 frames per second at 640 px width, and **decoys** mixed in. The labeller never sees the video id, the time in the surgery, or the dataset's start. This makes the user's onset an independent second opinion on the dataset's start.
4. **Decoys (training):** 30 stretches where an out-of-fold localiser fires for ≥ 5 s, at least 180 s from any adverse event of any category (from 340 candidates). These are exactly the confusing "visible but not an adverse event" cases.
5. **Points only, masks from the points.** The user clicks the source point; masks are generated (13.5), never hand-drawn except for a small gold set.
6. **Two labelling passes**, because SAM2 cannot run live on the login node:
   - **Pass A** (web portal): onset (key O); source click (P) on the frame where the source is clearest; 1–2 positive clicks on the blood pool and 1 negative click on an instrument at a mid-event frame.
   - **Batch GPU job:** SAM2 propagates a mask forwards and backwards from the pool frame (prompting at a mid-event frame, where the pool is clearly visible, then propagating backwards to the onset, where blood is tiny and hard to prompt); a point tracker (CoTracker3, licence to be checked) follows the source click through the window.
   - **Pass B** (portal): overlays shown; accept / redo / skip.
7. **Targets on decoys and random negatives:** point = "no source"; mask = not labelled (ignored), because non-IAE blood may be visible there.
8. **One time axis:** every time stored as a video frame number at 25 fps.

**Output per item:** hidden fields (video, centre, split, event id, dataset start and end, grade); image size; onset frame and flags (already bleeding / no onset); source point (normalised to the full frame), its frame, hidden flag; pool clicks; tracked points per frame (position, visibility); masks per frame (run-length encoded, SAM2 score); review status, confidence 1–3, note; labeller, time, tool version.

**Progress.**
- **Validation items (portal, earlier):** 127 items = 107 bleeds + 20 decoys; **27 labelled** so far. First comparison: 14 of 19 onsets within 2 s of the dataset start, 2 at 2–5 s, 2 at 5–10 s, 1 beyond 10 s; 3 items "already bleeding" at the window start.
- **Step 0 done (2026-11-11):** 186 training items = 156 bleeds (78 Strasbourg, 78 Bern; 79 videos) + 30 decoys (22 videos). Grade mix matches the training population (grade 1: 37% sampled vs 38% overall). Independent check passed: training videos only, ≤ 2 bleeds per video, every start inside its window, every decoy ≥ 180 s from any adverse event, no duplicate items.
- **Step 1 done (2026-11-12, CPU job 7168, 17 min):** 66,900 frames (4 fps, 640 px; 2.9 GB) and 186 clips (2.2 GB); every item has exactly 4 frames and 25 clip frames per second of its window.

**Remaining steps.**

| step | work | estimate |
|---|---|---|
| 2 | SAM2 + CoTracker3 end to end on 3 items; tracker vs the user's hand clicks at +2 / +5 s on the 27 labelled items | ~½ day, ~1 GPU-hour |
| 3 | portal: pass-A fields, pass-B review screen, train/val item sets | 3–4 h |
| 4 | pilot: 20 training items through A → batch → B; time per item; mask failure rate | 1–2 h |
| 5 | label the rest: 136 training + 80 validation bleeds + decoys | ~8 h labelling + ~1.5 h review |
| 6 | QA; freeze dataset v1 | 2 h |

**Quality checks, thresholds fixed in advance.**
- Pilot: more than 25% bad masks → stop; add clicks or switch to points only.
- Tracker: median error ≤ 5% of the image against the hand clicks, otherwise those frames are clicked by hand.
- Blind repeat of 10% of items at least 3 days later: onset difference (s) and source distance (% of image) = the annotator noise floor.
- 15–20 hand-drawn gold masks: SAM2 IoU reported; masks are weak region supervision only.

**Licence:** MultiBypass140 is CC-BY-NC-SA, so labels derived from it likely carry the same terms if published. SAM2 is Apache 2.0. BlooDet (research-only) is used only as a baseline and a cross-check, never as a training label.

### 13.5 Masks from points
Strongest to weakest, as planned:
1. **SAM2 prompted with the user's clicks**, with video propagation through the bleed's first seconds, keeping the best of SAM2's three candidate masks by its own score and rejecting masks above a fixed size.
2. **Two cheap gates:** keep only dark-red pixels (colour) and pixels that changed from before to after the onset (new blood appears there); if almost nothing remains, fall back to a Gaussian around the click.
3. **BlooDet's region touching the click** as a second opinion only; pixels where SAM2 and BlooDet disagree are ignored in the mask loss.
4. **Fallback without any external model:** point-supervised segmentation (the clicked patch positive, others weakly negative, plus a colour-affinity regulariser).

The mask branch works on the 16×16 DINOv3 patch grid, so a pseudo-mask only needs to be right at that scale.

### 13.6 The coupled model

**Input:** frozen DINOv3 ViT-S/16 patch tokens, 16×16 × 384 per second — re-extracted on the **full frame** (no square crop) before training (P9).

**Three branches.**

| branch | predicts | trained on | brings alone | blind spot alone |
|---|---|---|---|---|
| **Temporal** | onset curve $o(t)$; state per second (background / active / residual) | dataset start/end times, every second of every training video | *when*; ±127 s of context (phase, what happened before) | not *where*; small new bleeds diluted in whole-frame features; fires on non-IAE blood |
| **Mask** | per-patch blood probability $m_t \in [0,1]^{16\times16}$ | SAM2 masks from the clicks | *where blood is* in a frame | marks all blood, old and new; pseudo-labels |
| **Point** | source heatmap over patches $h_t$; source = $\arg\max h_t$ | the user's clicks | *where it starts* | few labels; in one frame the source looks like the rest of the blood; centre bias |

**Four couplings (plus one optional).**

1. **Mask → temporal (blood-focused summary).** The temporal branch receives, per second, the mask-weighted pooling of patch tokens $\tilde f_t = \sum_p m_{t,p} x_{t,p} / \sum_p m_{t,p}$ and the blood area $A_t = \tfrac{1}{256}\sum_p m_{t,p}$ with its growth $A_t - A_{t-k}$.
2. **Temporal → mask and point (when, and what is new).** The spatial heads receive the patch change around $t$, $\Delta_{t,p} = x_{t+k,p} - x_{t-k,p}$, and the temporal state at $t$ (active vs residual).
3. **Mask → point (search inside the blood).** The point head receives $m_t$ as an input channel, and its heatmap is pushed towards mask patches (BlooDet's mask → point guidance).
4. **Point → mask (the region grows from the source).** The mask head receives $h_t$, with a consistency term that the mask must contain the point (BlooDet's point → mask guidance).
5. *(Optional, last)* **Point → temporal:** the stability of the source over time (a source stays put while a bleed is active, then disappears while blood remains visible).

**Training.** Temporal loss on every second of every training video; mask and point losses only on labelled frames (onset, +2 s, +5 s). Cross-inputs are **detached** at first, so one branch's errors cannot train another; removing the detach is an ablation. **Two rounds:** round 1 without cross-inputs, round 2 with the round-1 outputs as inputs (as in BlooDet, and as in the project localiser's second-stage re-scorer). All residual and gating branches are **zero-initialised** (lesson of Section 7.6).

**Prediction.** The temporal branch proposes onsets $t^*$; at $t^*$, $t^*+2$ s and $t^*+5$ s the mask and point branches run with the temporal inputs → (onset time, source point, region). Optionally, each onset is re-scored by the confidence of its point and the growth of its mask.

### 13.7 How the design addresses each problem (hypotheses, to be tested)

| problem | component | mechanism | test that would confirm it | what it does **not** solve |
|---|---|---|---|---|
| P1 context, not injury | point + mask supervision | the spatial heads are trained on where the injury is, not on generic salience | point PCK above the image-centre baseline; adapter-style attention maps now on the source | the frozen encoder itself is unchanged |
| P2 salience-following pooling | coupling 1 | pooling weights come from a supervised blood mask, not from an attention head trained only by a temporal loss | mask IoU on gold masks; onset-AP of run P1+1 vs P1 | mask quality is bounded by SAM2's pseudo-labels |
| P3 dilution of small bleeds | coupling 1 (area and growth) | a small new bleed is a large share of a blood-only summary; growth in blood area marks an onset (the evidence that helped onsets in 13.2 (3), now learned instead of fixed by hand) | onset-AP, especially at ±5 s, vs the onset model without it | does not help whole-segment ranking by itself (13.2 (3)) |
| P4 new vs old blood | coupling 2 (patch change, temporal state) | across time the source is where blood *appears*; residual blood is static | point PCK of run P1+2 vs P1; fewer points on old pools; a no-training baseline (peak of patch change) must first beat the image centre | if the source is not visible in DINOv3 patches at all, no coupling can recover it |
| P5 loose boundaries | temporal onset objective + couplings 1 and 2 | a heatmap objective puts the whole loss on the start, with spatial evidence that changes exactly at the start | onset error (s) and onset-AP at ±5 s; joint metric below | the end of a bleed (only coupling 5 targets it) |
| P6 centre overfit | point/mask supervision on both centres; per-centre reporting | supervision about the bleed itself rather than centre texture; training data from both centres | Strasbourg and Bern reported separately for every run | a learned spatial branch can still pick up centre-specific appearance; must be checked, not assumed |
| P7 noise | protocol | 3 seeds, last-epoch or fixed checkpoints, paired video bootstrap, metrics fixed before results | – | – |
| P8 no spatial labels | dataset (13.4) | 263 bleeds labelled with onset + source (156 train, 107 val) | learning curve over 50 / 100 / 200 / all labelled bleeds | label noise of one annotator (blind repeat measures it) |
| P9 crop | full-frame patch tokens | sources near the frame edges stay visible | point PCK by distance from the image centre | – |
| P10 "inside interval" labels | user's onset and point labelled on the frame where blood is seen | the spatial targets are visual by construction | onset agreement between the user and the dataset (already 14/19 within 2 s) | the temporal targets still come from the dataset |
| P11 clip classifiers | dense per-second output + explicit onset | no window ceiling | – | – |

Coupling 2 is the core idea: it is the one thing a single-image detector such as BlooDet cannot do and our temporal model can. Coupling 3 matters most when labels are few; coupling 1 has the strongest prior evidence; coupling 4 is the riskiest, because SAM2's errors can propagate into the mask branch.

### 13.8 Experiments, metrics and stop rules

| ID | arrows | question | must improve |
|---|---|---|---|
| P0 | – (no training) | baselines: image centre; BlooDet zero-shot point; peak of the DINOv3 patch change from 5 s before to 5 s after the onset | – |
| P1 | none (separate onset model, mask head, point head) | reference | – |
| P1+1 / +2 / +3 / +4 | one coupling each | does each coupling help its own metric? | onset-AP / point PCK / point PCK at few labels / mask IoU |
| P2 | 1–4 | does full coupling beat the best single coupling? | joint metric |
| P3 | P2 on 50 / 100 / 200 / all labelled bleeds | how many labels are worth it? | learning curve |
| P4 | P2 without detach; without the mask branch; one round only | ablations | – |
| P5 | P2 + coupling 5 | the end of a bleed (only if P2 works) | state AUROC, end error |

**Metrics, fixed now.**
- Onset: mean onset-AP over ±5 / 10 / 30 s; recall at 1 false alarm per hour.
- Point: PCK at 5% and 10% of the image size at the onset frame and at +2 / +5 s.
- Mask: IoU on the gold masks; IoU with the reviewed SAM2 masks on validation.
- **Joint (primary): the share of bleeds with an onset within ±5 s *and* a source point within 10%, at 1 false alarm per hour.**
- Next to every number: chance and simple baselines (image centre, BlooDet), 3 seeds, a paired video bootstrap, Strasbourg and Bern separately. Models chosen on validation; the test split untouched.

**Stop rules.**
- If the P0 patch-change peak does not beat the image centre, report that before training anything: coupling 2 would have nothing to work with.
- If the pilot has more than 25% bad masks, the mask branch is replaced by point-only supervision.

### 13.9 Risks

| risk | check |
|---|---|
| few clicks → point branch reduces to centre bias | learning curve (P3); image-centre baseline |
| SAM2 masks grab an organ or an instrument | gold-set IoU; review screen; colour and change gates |
| centre overfit (as with the spatial adapter v2, −57% on Bern) | Bern after every change |
| coupled heads reinforce each other's errors | detached cross-inputs first; P4 ablations |
| the source is not visible in DINOv3 patches | P0 before any training |
| one annotator | blind repeat on 10% of items |

### 13.10 Timeline
| days | work |
|---|---|
| 1 | dataset step 2 (SAM2 + tracker test) and the full-frame patch check |
| 2 | portal passes A/B; pilot; go / no-go on masks |
| 3–4 | labelling (~8 h) |
| 5 | review pass, QA, dataset v1 frozen |
| then | P0 baselines → P1 → single couplings → P2 → learning curve → ablations |

---

## Appendix A. Per-threshold AP (bleeding, selected epoch)

| variant | AP@0.1 | AP@0.2 | AP@0.3 | AP@0.4 | AP@0.5 | mean |
|---|---:|---:|---:|---:|---:|---:|
| step prior (Stras val) | 0.172 | 0.114 | 0.048 | 0.033 | 0.010 | 0.0754 |
| control | 0.303 | 0.225 | 0.173 | 0.100 | 0.058 | 0.1718 |
| spatial v1 | 0.310 | 0.234 | 0.185 | 0.110 | 0.079 | 0.1836 |
| spatial v2 | 0.380 | 0.309 | 0.198 | 0.105 | 0.085 | 0.2155 |
| multi-depth v1 | 0.235 | 0.199 | 0.141 | 0.080 | 0.053 | 0.1415 |
| multi-depth v2 | 0.331 | 0.231 | 0.175 | 0.127 | 0.039 | 0.1806 |
| temporal, 2 layers | 0.298 | 0.240 | 0.150 | 0.096 | 0.054 | 0.1675 |
| temporal, 5 layers | 0.333 | 0.239 | 0.157 | 0.088 | 0.062 | 0.1758 |

**Bern zero-shot, bleeding:**

| variant | AP@0.1 | AP@0.2 | AP@0.3 | AP@0.4 | AP@0.5 | mean |
|---|---:|---:|---:|---:|---:|---:|
| control | 0.242 | 0.179 | 0.121 | 0.077 | 0.034 | 0.1307 |
| spatial v1 | 0.227 | 0.164 | 0.117 | 0.074 | 0.043 | 0.1251 |
| spatial v2 | 0.163 | 0.130 | 0.086 | 0.057 | 0.028 | 0.0925 |
| temporal, 2 layers | 0.238 | 0.170 | 0.115 | 0.072 | 0.037 | 0.1265 |
| temporal, 5 layers | 0.206 | 0.159 | 0.112 | 0.072 | 0.037 | 0.1173 |

**Bern zero-shot, mechanical (mean AP@tIoU):** control 0.0181, spatial v1 0.0066, spatial v2 0.0038, temporal 2 layers 0.0067, temporal 5 layers 0.0162.

## Appendix B. Training-curve summary

| variant | train loss epoch 0 → 39 | epoch-0 val mAP | bleeding AP, last epoch | bleeding AP max (epoch) |
|---|---|---:|---:|---|
| control | 1.459 → 0.566 | 0.0025 | 0.1669 | 0.1718 (30) |
| spatial v1 | 1.400 → 0.531 | 0.0022 | 0.1766 | 0.1836 (38) |
| spatial v2 | 1.398 → 0.528 | 0.0013 | 0.1935 | 0.2155 (36) |
| multi-depth v1 | 1.467 → 0.630 | 0.0020 | 0.1285 | 0.1415 (30) |
| multi-depth v2 | 1.439 → 0.616 | 0.0027 | 0.1645 | 0.1806 (25) |
| temporal, 2 layers | 1.546 → 0.556 | 0.0006 | 0.1382 | 0.1722 (35) |
| temporal, 5 layers | 1.546 → 0.620 | 0.0006 | 0.1403 | 0.1758 (27) |

DBT-Bleed validation AP@tIoU per epoch (job 3080): 0.047 (epoch 0), 0.05–0.07 until epoch 29, 0.094 (30), 0.103 (38, best), 0.096 (39).

## Appendix C. Slurm jobs

| job | purpose | outcome |
|---|---|---|
| 1971, 1975 | DINOv3 smoke test | 1975 passed (offline load, 384-d output) |
| 1985, 1986 | pooled features, Strasbourg | 464,789 frames in 477 s |
| 1988, 2006–2010 | attention / patch-structure / nearest-neighbour figures | figures in `docs/figures/` |
| 1989 | control `temporal_v1` (CPU) | 827 s, best epoch 30 |
| 2853 | pooled features, Bern | 305,907 frames in 273 s |
| 3077, 3079 | DBT-Bleed smoke | – |
| 3078 | first DBT-Bleed 40-epoch attempt | superseded by 3080 |
| 3080 | DBT-Bleed 40 epochs | best AP@tIoU 0.1027 (epoch 38) |
| 3085, 3086 | final-block patch tokens, Strasbourg | 86 GB |
| 3087, 3095 | spatial-adapter smoke | passed; exposed `decode.py` CPU bug |
| 3098 | spatial adapter v1 | best epoch 38 |
| 3103 | final-block patch tokens, Bern | 57 GB |
| 3112 | block-5 patch tokens, Strasbourg | 86 GB |
| 3113 | multi-depth smoke | 1 epoch before 15-min limit |
| 3115 | multi-depth v1, first attempt | CUDA OOM at epoch-8 validation |
| 3119 | multi-depth v1 | best epoch 30 |
| 3182 | multi-depth v2 | best epoch 25 |
| 3185 | spatial adapter v2 | best epoch 36 |
| 3376 | block-5 patch tokens, Bern | 57 GB |
| 4228 | temporal-adapter smoke | passed |
| 4230 | temporal adapter, 2 layers | 214 s, best epoch 38 |
| 4231 | temporal adapter, 5 layers | 272 s, best epoch 27 |

Logs: `runs/slurm/` and `archive_temporal_head_wip/runs/slurm/`.

## Appendix D. Reproducibility map

| item | path |
|---|---|
| detector code (model, losses, decode, Soft-NMS, metric, data) | `archive_temporal_head_wip/src/kowshik_iae/` |
| control training / step prior | `archive_temporal_head_wip/scripts/train_temporal.py`, `baseline_step_prior.py` |
| adapter training | `scripts/train_temporal_{spatial,multidepth,temporal}_adapter.py` |
| feature extraction | `scripts/extract_features{,_bern}.py`, `extract_patch_features{,_bern,_mid,_mid_bern}.py`, `prefetch_dinov3.py` |
| cross-centre evaluation | `scripts/evaluate_cross_center*.py`, `cross_center_bern_baselines.py` |
| DBT-Bleed bridge | `scripts/build_dbt_bleed_csvs.py`, `dbt_bleed_tiou_metric.py`; repo in `reference_repos/DBT-Bleed/` |
| analyses and figures | `scripts/visualize_*.py`, `analyze_pooling_disambiguation.py`, `analyze_pyramid_features.py`, `plot_training_curves.py` (Figures 1–2); `docs/figures/` |
| feature caches | `data/features/dinov3_vits16{,_bern,_patches,_patches_bern,_patches_mid,_patches_mid_bern}/` |
| run outputs | `runs/<run>/{log.txt,metrics.json,provenance.json,checkpoint_*.pt}`, `runs/cross_center_*/result.json` |
| Slurm scripts | `slurm/`, `archive_temporal_head_wip/slurm/` |
| working notes | `docs/plan.md`, `docs/presentation_2026-10-05.md`, `docs/presentation_guide.md`, `docs/dbt_bleed_analysis.md`, `docs/code_walkthrough.md`, `docs/adapter_code_walkthrough.md` |

The repository has no git commits; `provenance.json` records `git_commit = None`.

## Appendix E. Independent re-scoring under a stricter protocol (done outside `code/kowshik`)
The single-depth spatial adapter v2 checkpoint was later re-scored by a separate localisation workstream in this project (`runs/localiser/analysis_compare_kowshik/result_job3484.txt`) on the same 10 Strasbourg validation videos:
- Reproduction under this report's protocol: 0.2159 (logged 0.2155).
- Under a stricter protocol — one event per annotated Event_ID (70 events instead of 63 contiguous runs), mean AP over tIoU {0.1, 0.3, 0.5, 0.7}: **0.158** (AP 0.364 / 0.190 / 0.074 / 0.003), median absolute start error 39 s, end error 29 s, recall 0.271 at 1 false alarm per hour.

The stricter protocol lowers the number by about a quarter, mainly through the tIoU 0.7 term and through un-merged events. Any comparison with other work must use the same event definition and thresholds.

## Appendix F. Figures available for the paper (`docs/figures/`)

| figure | content | section |
|---|---|---|
| `attention_maps_bleeding_mechanical_background.png` | CLS attention on three conditions | 6.1 |
| `pca_rgb_bleeding_vs_mechanical.png`, `bleeding_frame.png`, `negative_frame.png`, `*_similarity.png` | patch-token structure | 6.2 |
| `nearest_neighbors_{bleeding,mechanical}.png` | cross-video neighbours | 6.3 |
| `tsne_single_vs_pooled.png` | single vs pooled features | 6.4 |
| `detection_curve_SBP60.png` | score over time, finest vs coarsest level, one validation video | 7.1 (qualitative) |
| `{bleeding,negative}_adapter_attention.png` | learned adapter attention (v1) | 7.6 |
| `bleeding_ap_tiou_overlay{,_best}.png` | AP@tIoU overlays of predictions | 7.6 |

| `training_curves_bleeding_ap.png` | per-epoch bleeding AP@tIoU, all variants + DBT-Bleed (Figure 1) | 7.9 |
| `selected_vs_stable_vs_bern.png` | selected epoch vs last-10 mean vs Bern (Figure 2) | 7.9 |

## Appendix G. Catalogue of every analysis performed

| # | analysis | question | data | method | result | section |
|---|---|---|---|---|---|---|
| 1 | label audit (group, inherited) | are the labels consistent, and which tasks do they support? | all 770,701 label rows | full scan, independent second scan | consistent; 5 rows dropped; only bleeding/mechanical supported | 3.4 |
| 2 | thermal support check | can thermal be a second class? | `data/index/`, folds 0–4, both centres | count validation events | 0 in every Strasbourg fold | 3.2 |
| 3 | event-duration statistics | which temporal scales must the detector cover? | Strasbourg, both classes | median / quartiles / range of contiguous runs | bleeding median 62 s; mechanical 18 s | 3.2, 4.3 |
| 4 | class-overlap count | do bleeding and mechanical co-occur? | Strasbourg index | count seconds with both flags | 1,363 of 3,674 mechanical seconds | 3.4 |
| 5 | attention maps | what does DINOv3 attend to? | 3 example frames | last-block CLS attention, 6 heads | glare and instruments | 6.1 |
| 6 | PCA-to-RGB | is patch structure injury-specific? | example frames | per-frame PCA of 256 tokens | tissue type, not injury | 6.2 |
| 7 | cross-video nearest neighbours | do classes cluster in frozen features? | 464,789 Strasbourg seconds; 2,311 mechanical queries + equal-size bleeding / negative controls | top-10 cosine, same video excluded, enrichment vs base rate | bleeding 1.89×; mechanical ≈ chance | 6.3 |
| 8 | untrained pooling test | does Max/Avg pooling separate a confused pair? | 1 confused + 1 control pair; t-SNE of 300 per class | ±15 s pooling, cosine; t-SNE (perplexity 30) | pooling homogenises | 6.4 |
| 9 | trained pyramid neighbours | does the trained pyramid separate classes? | control checkpoint, levels 0/3/6 | as #7 per level | bleeding 1.56× → 2.34× with cell size | 6.5 |
| 10 | step-prior floor | how much AP is free from the schedule? | train step rates → val | same-step runs as proposals | 0.0754 bleeding | 7.2 |
| 11 | random-init floor | what does the metric give an uninformed model? | epoch-0 evaluation | – | 0.0019 bleeding | 7.2 |
| 12 | detection curve | where does the detector fire? | SBP60 | score over time, finest vs coarsest level | coarse level structured, not clean | 7.1 |
| 13 | cross-centre transfer | does it generalise to Bern? | 70 Bern videos | zero-shot, same metric; Strasbourg step prior | −24% (control) to −57% (spatial v2) | 7.4, 7.8 |
| 14 | DBT-Bleed code reading | what does DBT-Bleed actually do? | their repository | line-by-line | MFCFC only; test-set threshold; no regression | 2.3 |
| 15 | DBT-Bleed reproduction | how does it score on our metric? | our fold-0 split | their training, our AP@tIoU | 0.1027 | 7.5 |
| 16 | adapter attention maps | what did the adapters learn to look at? | v1 checkpoints, 2 frames | per-patch attention weights | mid-block head speckled | 7.6 |
| 17 | five-point bug checklist | why did multi-depth v1 regress? | both adapter scripts and logs | selection / LR / train-val gap / init | missing residual | 7.6, 8 |
| 18 | evaluation audit | is the spatial-v2 Bern drop real? | checkpoint, scripts | timestamp, weight norm, strict load, code diff | no bug | 7.8 |
| 19 | stability analysis | how much of each gain is selection noise? | all `metrics.json` | last-10 mean, s.d., epoch-to-epoch change | only spatial v2 survives | 7.9 |
| 20 | stricter re-scoring (external) | how protocol-dependent is the number? | spatial v2 checkpoint | Event_ID events, tIoU up to 0.7 | 0.158 | App. E |

## Appendix H. Decision log

| decision | alternatives considered | reason | evidence / status |
|---|---|---|---|
| frozen DINOv3 ViT-S/16 | fine-tuning; larger encoders | exp001's fine-tune memorised; 194 training bleeds | kept; frozen throughout |
| timm mirror of the weights | wait for gated Hugging Face access | identical weights, no gate | worked offline on GPU nodes |
| one embedding per second, no clips | 16-frame clips as in StOP? | DINOv3 is an image encoder; data are 1 fps | kept |
| Strasbourg fold 0 only for training | both centres | group rule R4 (centre confounds) | kept; Bern only zero-shot |
| bleeding + mechanical | thermal (requested); `overall` binary | thermal has 0 val events in every fold | mechanical later shown unlearnable |
| AP averaged over tIoU 0.1–0.5 as primary | frame AUPRC; single tIoU | reference paper's metric | kept; stricter protocol in App. E |
| events = contiguous runs | one event per annotation id | simple, label-file independent | merges overlapping annotations (App. E) |
| 8 pyramid levels, $2^l$-s cells | copy L = 7 settings blindly | match measured durations (level 6 ≈ bleeding median) | kept |
| duration-gated assignment, whole interval positive | central sampling region | simplest FCOS/TriDet-style rule; paper silent | kept (the notes call it "centre sampling"; the code marks every position inside the event) |
| focal α 0.25, γ 2; Soft-NMS σ 0.5, threshold 1e-3 | tuning | standard defaults; no tuning budget | untuned |
| AdamW 1e-4, 40 epochs, batch = 1 video | paper's batch 2 | whole videos vary in length; no padding needed | kept |
| control trained on CPU | GPU | model too small to benefit | exposed a latent GPU bug later |
| best epoch by two-class val mAP | bleeding-only selection; last epoch | defined before training | inflates selected numbers (Section 7.9) |
| single-variable ablations | redesigning the detector around adapters | attributable effects | kept for all adapters |
| spatial adapter ~100 K params, hidden 128 | transformer adapter | capacity vs 194 events | best in-domain; worst on Bern |
| multi-depth uses blocks 5 + 11 | more depths | DBT-Bleed's idea with minimum cost | v2 within noise of control |
| zero-initialised residuals (v2) | keep v1 | identity at init needed for a fair ablation | changed two conclusions |
| windowed attention, 512 s | full attention | videos up to 10,705 s | made the temporal ablation tractable |
| 2 then 5 attention layers | start at DBT-Bleed's 6 | start small; then test "too small?" | neither beats the control |
| DBT-Bleed on our split, our metric | their checkpoint and split | same videos for both models | 0.103; 1-fps window caveat |
| DBT windows used directly as intervals | merge adjacent positive windows first | no custom post-processing imposed on their method | kept; stated as our translation |
| Bern step prior uses Strasbourg rates | Bern rates | a fair "never saw Bern" comparator | 0.0765 |
| no class re-weighting / re-sampling | DBT-Bleed's weighted sampler | group finding: memorisation, not imbalance | kept |
| test split untouched | – | no method fixed yet | still untouched |

## Appendix I. Interpretation log — what was concluded at the time, and what holds now

| observation | interpretation at the time | status now |
|---|---|---|
| frozen-feature analyses (Section 6) | DINOv3 organises by context, not injury | **holds**; confirmed by the trained-pyramid analysis (6.5) |
| mechanical AP ≈ 0, below floors | mechanical has no visual signature; not a data-count problem | **holds** (36 events > StOP?'s 22; nearest neighbours at chance) |
| control bleeding 0.172 = 2.28× step prior | the model uses image information beyond the schedule | **holds** |
| Bern −24% for the control | partial but real transfer | **holds**; confounds unseparated |
| DBT-Bleed 0.103 | structural ceiling (no regression head) | **holds in direction**; magnitude affected by the 300-s window at 1 fps |
| spatial v1 +6.9% | trained pooling shifts towards injury-relevant patches | **revised**: within noise (+0.005 on last-10 mean); its attention stays close to DINOv3's salience |
| multi-depth v1 −17.6% | DBT-Bleed's multi-depth idea does not help; mid-block features are too low-level | **revised**: mostly the missing residual; mid-block speckle may still explain part of the gap |
| spatial v2 +25.4% | init fix mattered; best in-domain | **holds, smaller**: +0.029 on last-10 mean |
| spatial v2 Bern −57% | capacity trades generalisation (centre-specific fit) | **holds**; evaluation audited |
| multi-depth v2 +5.1% | multi-depth helps once fixed | **revised**: below control on last-10 mean (−0.012) |
| temporal 2 layers −2.5% | no gain from attention at this scale | **holds** |
| temporal 5 layers +2.3% | more depth flips the sign, barely | **revised**: within noise (−0.002) |
| "every regression had a findable cause" | – | **holds for the bugs**; not every remaining difference is an effect |
