# DBT-Bleed — code analysis

**Paper:** Mishra et al., *"DBT-Bleed: Dual-Branch Temporal Modeling with
Key-Frame Selection for Surgical Bleeding Detection"*, arXiv:2606.22829
(2026). **Code:** `github.com/jinlab-imvr/DBT-Bleed`, cloned into
`code/kowshik/reference_repos/DBT-Bleed/` (read-only reference, not part of
our own pipeline).

**Task:** this is different from ours in a fundamental way, stated up front
so everything below is read correctly: DBT-Bleed does **video-level binary
classification** (does this ~10-second clip contain a bleeding IAE, yes/no)
on MultiBypass, using the **same underlying dataset** we use but a
completely different modeling paradigm — a frozen CLIP vision-language
model with learned adapters and learned text prompts, not a frame encoder
+ trained temporal detector. It does not localize *when* within a clip
bleeding occurs (no start/end regression, no tIoU) — its metrics are F1 /
Recall / MCC on the clip-level yes/no decision.

---

## 1. Repo map

```
DBT-Bleed/
├── train.py                       # main training loop (~825 lines, one big main())
├── test.py                        # evaluation-only script, richer metrics than train.py's inline eval
├── loss.py                        # FocalLoss/Dice (unused, disabled path) + Loss_detection (the real loss)
├── utils.py                       # text-prompt-ensemble helper, image augmentation (unused, disabled path)
├── dataset/video_csv.py           # CSV-driven clip dataset + frame sampling strategies
├── key_frame_selection/
│   ├── entropy_segment.py         # HiRED itself: entropy scoring + hierarchical elimination
│   └── run.py                     # standalone CLI/visualization wrapper around entropy_segment.py
├── CLIP/
│   ├── adapter_shared.py          # the actual model: CLIP_Inplanted (spatial adapters + MTA + forward pass)
│   ├── clip.py                    # CLIP loading, checkpoint handling, position-embedding resize
│   ├── model.py, modified_resnet.py, transformer.py, tokenizer.py, openai.py  # stock CLIP internals
├── Prompt/
│   ├── CoOp.py                    # PromptLearner/PromptMaker/TextEncoder — CoOp-style learnable prompts
│   └── promptChooser.py           # builds the bleeding/non-bleeding prompt text, wraps CoOp
└── scripts/train.sh, test.sh      # actual invocations (all defaults, no override flags)
```

---

## 2. Data pipeline — `dataset/video_csv.py`

```python
13  class VideoCSVDataset(Dataset):
```
A standard PyTorch `Dataset` reading from a CSV with columns `clip_path,
num_frames, gt, start_frame, end_frame`. Each row is one *clip* (a
contiguous frame range within a video, **not** the whole procedure) with a
single binary label. This is the concrete form of the paper's `N=300,
stride=200` windowing (Table 3's ablation, folder name
`mby140_N=300_Stride=200`) — MultiBypass procedures are chopped into
overlapping 300-frame windows before this dataset ever sees them; that
chopping itself isn't in this repo (presumably a separate preprocessing
step not included).

```python
65  def __getitem__(self, idx):
      ...
74      frame_indices = self._sample_indices(...)
      ...
88      video = torch.stack(frames, dim=0)  # [T, 3, H, W]
89      label = torch.tensor(entry["gt"], dtype=torch.float32)
```
Per clip: pick `num_frames` (16 by default) indices out of the full
300-frame window via `_sample_indices`, load and resize+tensor-ify just
those frames, stack into `[T, 3, H, W]`. **The other ~284 frames in the
window are never read from disk for this sample** — this is the actual
mechanism behind "efficiently modeling long surgical videos": frame
selection happens *before* any image is decoded, not after.

```python
156 def _sample_indices(self, start_idx, end_idx, ...):
163     if self.sample_mode in ("entropy_segment", "entropy_segment_jitter"):
            from key_frame_selection.entropy_segment import (...)
            scores = compute_all_scores(...)
170         if self.sample_mode == "entropy_segment_jitter" and self.is_train:
                return entropy_segment_select_jitter(...)
174         return entropy_segment_select(...)
179     if self.sample_mode == "uniform_jitter" and self.is_train:
            ... # random offset within each of num_frames equal-width bins
190     offsets = np.linspace(0, total - 1, self.num_frames)
```
Four sampling modes, selected by a string flag: `entropy_segment[_jitter]`
(HiRED, described below) or plain `uniform[_jitter]` (evenly-spaced frames,
optionally jittered within each bin during training). **The default
(`entropy_segment_jitter`) is HiRED with its stochastic training variant**
— confirmed in `train.py` line 74's argparse default.

---

## 3. HiRED — `key_frame_selection/entropy_segment.py`

This is the paper's first claimed contribution. Two phases, exactly as
Section 2's "Phase 1 / Phase 2" describes.

```python
21  def compute_red_entropy(image_bgr: np.ndarray) -> float:
22      red = image_bgr[:, :, 2]  # BGR -> R is channel 2
24      hist = cv2.calcHist([red], [0], None, [256], [0, 256]).flatten()
25      hist = hist / (hist.sum() + 1e-12)
26      hist = hist[hist > 0]
27      return float(-np.sum(hist * np.log2(hist)))
```
**Phase 1, literally**: read a frame, take only the red channel, build a
256-bin histogram, compute Shannon entropy of that histogram. This is the
paper's `S_i = -Σ p_i(k) log2 p_i(k)`. **The frame is resized to 64×64
first** (`compute_all_scores`'s `resize=64` default) before this — cheap
enough to run on every frame of a long video without a GPU.

Why red-channel entropy is a bleeding proxy, and its real limitation: blood
is red and saturates the red channel unevenly (some pixels near-pure-red,
some shadowed) — high red-channel entropy is a genuine, cheap correlate of
"there's blood-like variation in this frame." **But this cannot
distinguish bleeding IAE from residual blood** (the paper's own Fig. 1
problem) — a completely static pool of old blood has the same red-channel
entropy as fresh active bleeding. HiRED's job is only to *not throw away*
frames with visible blood before the real classifier sees them; it is not
itself doing any IAE-specific reasoning, and the paper doesn't claim it
does.

```python
110 def entropy_segment_select(scores, start_idx, end_idx, num_frames, segment_size=4):
129     total = end_idx - start_idx + 1
132     if total <= num_frames:
133         offsets = np.linspace(0, total - 1, num_frames)  # fallback: uniform
137     candidates = list(range(start_idx, end_idx + 1))
139     while len(candidates) > num_frames:
140         n_segs = max(1, len(candidates) // segment_size)
143         if n_segs < num_frames:
                n_segs = num_frames
146         if n_segs >= len(candidates):
                n_segs = num_frames
149         segments = _split_into_segments(candidates, n_segs)
150         new_candidates = []
151         for seg in segments:
153             best_idx = max(seg, key=lambda idx: scores[idx - start_idx])
154             new_candidates.append(best_idx)
155         candidates = new_candidates
157     return sorted(candidates[:num_frames])
```
**Phase 2, literally.** Start with all 300 candidate frames. Each round:
split the current candidates into `len(candidates)//segment_size` roughly-
equal *contiguous* groups (contiguous is important — it's what guarantees
the final keyframes still span the whole clip, not cluster in one region),
keep only the single highest-entropy frame per group, repeat. This matches
the paper's `G^(t) = max(K, floor(|C^(t)|/s))` (Eq. 1) — the code's
`n_segs = max(1, len(candidates)//segment_size)` then clamped up to
`num_frames` when it would otherwise undershoot is the same rule written
as a loop guard rather than a closed-form max. With `segment_size=4` and
starting from 300 candidates down to 16: round 1 → 75 segments → 75
survivors, round 2 → ~18 → 18, round 3 → clamped to 16 directly. **3
rounds**, not many — this is cheap.

```python
160 def entropy_segment_select_jitter(scores, ..., jitter_prob=0.3):
    ...
191         sorted_seg = sorted(seg, key=lambda idx: scores[idx - start_idx], reverse=True)
193         if len(sorted_seg) >= 2 and np.random.random() < jitter_prob:
194             new_candidates.append(sorted_seg[1])   # 2nd-best, not best
195         else:
196             new_candidates.append(sorted_seg[0])
```
**HiRED-J**, the training-only stochastic variant: 30% of the time, keep
the *second*-highest-entropy frame in a segment instead of the highest.
This is a form of data augmentation specific to the selection step — it
prevents the model from always seeing the literal reddest frame in every
segment every epoch, presumably to reduce overfitting to a fixed keyframe
set. **At test time this is always off** (`entropy_segment_select`, no
jitter) — selection is deterministic for evaluation.

**`key_frame_selection/run.py`** is a standalone CLI for visualizing this
process (plots the entropy curve, marks selected vs. uniform frames,
renders a thumbnail grid) — a debugging/figure-generation tool, not part
of the training or inference path. Fig. 3 in the paper (the entropy
distribution by frame class) was almost certainly produced with this.

---

## 4. Model — `CLIP/adapter_shared.py`

### 4.1 Spatial adapters — five implementations, paper describes one

The paper's Fig. 2 shows a single generic "A" (spatial adapter) box. The
code actually contains **five different adapter architectures**, selected
by `--visionA`:

| name | design | notes |
|---|---|---|
| `MCNNFC` | Conv1d(1x1) → InstanceNorm → LeakyReLU → 2 parallel Linear branches | simplest, conv-based |
| `MFCFC` | Linear → InstanceNorm → LeakyReLU → 2 parallel Linear branches | **the default (`train.sh` uses no override)** |
| `MFCFC_v2` | LayerNorm → bottleneck Linear+GELU+Dropout → 2 output Linears, **zero-initialized**, explicit residual skip | more careful init (starts as identity), described in its own docstring as "improved" |
| `LKA_Adapter` | down-project → depthwise large-kernel Conv2d on the reshaped patch grid → up-project, zero-init outputs | the only one that does spatial convolution *between patches* (the others treat each token independently) |
| `MViTFC` | full `TransformerEncoderLayer` over the token sequence, then 2 Linear branches | heaviest, adds real self-attention over patches |

**Only `MFCFC` is used in the reported numbers** (`scripts/train.sh` passes
no `--visionA`, so the argparse default applies). The other four read like
an ablation/exploration space that didn't make it into the paper's
results table — the paper's text never mentions choosing between adapter
architectures. Worth knowing if the professor asks "which adapter do they
actually use": **the plainest one**, not the more sophisticated
convolutional or attention-based ones sitting right next to it in the same
file.

Every variant follows the same **dual-branch** pattern: two separate
adapter instances per CLIP layer (`normal_det_adapters`,
`abnormal_det_adapters`), each producing its own projected feature — one
branch's job is to align with "normal" text prompts, the other with
"abnormal" ones. This dual-branch structure itself is **not novel to this
paper** — it's the same design MadCLIP and VadCLIP (both cited baselines,
`CLIP/adapter_shared.py`'s whole `CLIP_Inplanted` class is visibly adapted
from that lineage) already use for anomaly detection. What DBT-Bleed adds
on top is the temporal adapter (next section) and HiRED.

### 4.2 Multi-scale Temporal Adapter (MTA) — the paper's second contribution

```python
64  class TemporalAdapter(nn.Module):
71      self.frame_position_embeddings = nn.Embedding(context_length, embed_dim)
72      self.transformer = TemporalTransformer(width=embed_dim, layers=layers, heads=heads)

84      def forward(self, x):  # x: [B, T, C] per-frame features
96          x_original = x
97          position_ids = torch.arange(t, ...).unsqueeze(0).expand(b, -1)
99          frame_position_embeddings = self.frame_position_embeddings(position_ids)
100         x = x + frame_position_embeddings
101         x = x.permute(1, 0, 2)  # NLD -> LND
102         x = self.transformer(x)
103         x = x.permute(1, 0, 2)  # LND -> NLD
104         x = x.type(x_original.dtype) + x_original     # <-- residual
105         if self.pool_mode == "max":
106             return x.max(dim=1)[0]
107         return x.mean(dim=1, keepdim=False)
```
This is exactly the paper's Eq.: `v̂ = norm(MaxPool(Transf(F + E_pos)) + F)`
— learnable per-frame position embeddings added, passed through a
multi-head self-attention transformer (`TemporalTransformer`, a stack of
`ResidualAttentionBlock`s — standard pre-norm transformer blocks, literally
copied from CLIP's own transformer implementation style), **residual
connection back to the un-transformed input** (`+x_original`, so the
adapter starts close to a no-op if the transformer weights are near zero,
a common trick for stabilizing adapter training), then pooled over time —
`max`, matching the paper's diagram, not `mean` (the code exposes both,
default is `max`).

```python
370 self.temporal_per_layer = True
    ...
375 num_temporal = len(self.features)   # 4, for features_list=[6,12,18,24]
381 self.temporal_normal = nn.ModuleList([TemporalAdapter(...) for _ in range(num_temporal)])
392 self.temporal_abnormal = nn.ModuleList([TemporalAdapter(...) for _ in range(num_temporal)])
```
**"Multi-scale"** means: one *entire separate* `TemporalAdapter` instance
per CLIP depth {6, 12, 18, 24} — not one shared temporal module reused at
different scales. 4 depths × 2 branches (normal/abnormal) = **8 separate
temporal transformers**, each with its own learned position embeddings and
weights. This is a real source of parameter count and is worth knowing
before comparing "how many parameters does their temporal component have"
against our single Conv1D+pyramid (889,860 total, no per-depth
duplication).

```python
486 v_normal = self.temporal_normal[t_idx](normal_f_det_i)
490 v_normal = F.normalize(v_normal, dim=-1, eps=1e-8)
498 sim_same_normal = (v_normal * text_features[:, 0]).sum(dim=-1)   # cosine sim to "normal" text
499 sim_cross_normal = (v_normal * text_features[:, 1]).sum(dim=-1)  # cosine sim to "abnormal" text
500 sim_det_normal = self.contrast(sim_same_normal, sim_cross_normal)  # = sim_same - sim_cross
```
The actual decision signal: each branch's pooled video embedding is
L2-normalized and dot-producted against **both** the normal and abnormal
text embeddings; `contrast_mood='yes'` (the default) subtracts them —
`sim_det_normal = sim(v_normal, t_normal) − sim(v_normal, t_abnormal)`.
This "how much closer to my own prompt than the opposite one" difference,
not a raw similarity, is fed to the loss — this is the **dual-contrast**
in the paper's title/Eq., and it's applied **independently per CLIP depth**
(the loop accumulates one `det_scores_cur` per feature layer, summed later
in the loss), which is the paper's `Σ_{i,π,c}` sum over adapter layers `π`.

### 4.3 Text prompts — `Prompt/CoOp.py`, `Prompt/promptChooser.py`

```python
69  prompt_abnormal = ['{}', 'active {}', 'visible {}', 'oozing {}', 'area of {}', 'significant {}', 'tissue {}']
70  prompted_state_abnormal = [state.format(REAL_NAME[args.obj]) for state in prompt_abnormal]
71  prompt_normal = ['no {}', 'zero {}', 'clean of {}', 'without {}', 'free of {}', 'clear of {}', 'no active {}']
```
Seven hand-written templates per class, filled with `'bleeding'`, fed into
CoOp-style learnable prompt vectors (`PromptLearner`) rather than used as
literal fixed sentences. **This `PromptLearner`/`PromptMaker`/
`TextEncoder` trio in `CoOp.py` is a direct reimplementation of CoOp
("Learning to Prompt for Vision-Language Models", Zhou et al. 2022)** — a
well-known, pre-existing prompt-tuning method, not something DBT-Bleed
invented. It prepends `n_ctx=8` learnable context-vector tokens before/
around/after the class name (`class_token_position` ∈ {front, middle,
end}, all three used simultaneously here — `["end", "front", "middle"]`)
and optimizes those vectors while the CLIP text encoder itself stays
frozen.

```python
# promptChooser.py, lines 8-33 (commented out)
# DOMAIN_PROMPTS = {'Bleeding': {'normal': [...surgical-specific phrases...], 'abnormal': [...]}}
```
Notable: a **surgical-domain-specific prompt set is present in the code but
disabled** (`prompt_style='default'` is the only path actually used,
confirmed by `train.sh`'s lack of `--prompt_style surgical`). The reported
result uses the **generic MadCLIP-style templates** (`{}`, `active {}`,
`oozing {}`, ...), not surgery-specific phrasing like "hemorrhage during
surgery" — the more domain-tailored prompts were tried and apparently not
kept for the final configuration. Worth noting if reproducing: don't
assume the surgical prompts are what produced the paper's numbers.

---

## 5. Loss — `loss.py`

```python
104 class LossSigmoid(nn.Module):
109     def forward(self, logits, labells, dec):
111         labels = (2.0 * labells - 1.0).unsqueeze(-1)   # {0,1} -> {-1,+1}
113         label_all = torch.cat([-1 * labels, labels], dim=1)  # [B,2]: col0=normal sign, col1=abnormal sign
114         input_sig = label_all.unsqueeze(1) * logits   # [B, 1, 2] * [B, L, 2]
124         loss_each = self.log_sigmoid(input_sig)        # log(sigmoid(...))
129         dec_each_in = dec(loss_each)                    # mean or max over L (the "decision" aggregation)
131         loss = - torch.mean(torch.sum(dec_each_in, dim=-1))
```
This is the paper's `L = -(1/B) Σ log σ(ℓ_{i,c} · (sim_same − sim_cross))`
implemented directly: `label_all` builds the signed label `ℓ_{i,c}` for
both branches at once (a bleeding video gets `+1` for the abnormal branch
and `-1` for the normal branch, matching "each branch should be pushed
toward its own matched prompt and away from the opposite one"),
multiplying by the already-computed `sim_same − sim_cross` logits and
taking `log_sigmoid` is exactly `log σ(ℓ · logit)`. `dec` is the
`args.dec_type` aggregation (`mean`, `max`, or a learned mix of both,
`Loss_detection.__init__`'s `self.decision` lambda) applied **per adapter
layer**, and the outer `train.py` loop sums this loss across all 4 CLIP
depths (the `for layer in range(len(det_model))` accumulation) — matching
the paper's `Σ_π` sum over adapter depths.

**Note**: `FocalLoss` and `BinaryDiceLoss` at the top of `loss.py` are
**not used anywhere in the active training path** — they belong to a
disabled image-level segmentation branch (visible as commented-out code
throughout `train.py`/`adapter_shared.py`). The actual loss for the
reported bleeding-detection numbers is `Loss_detection` → `LossSigmoid`
only.

---

## 6. Training loop — `train.py`

Notable mechanics beyond the model/loss themselves:

```python
347 if args.use_weighted_sampler:   # default: True
348     train_labels = np.array([int(e["gt"]) for e in train_dataset.entries])
349     class_counts = np.bincount(train_labels, minlength=2)
350     class_weights = 1.0 / np.clip(class_counts, a_min=1.0, a_max=None)
351     sample_weights = class_weights[train_labels]
352     sampler = torch.utils.data.WeightedRandomSampler(weights=..., num_samples=len(sample_weights), replacement=True)
```
Class-imbalance handling: **oversampling via `WeightedRandomSampler`**, not
a loss-level class weight. From the paper's Table 1: 600 bleeding / 1,586
non-bleed in train — roughly 1:2.6 — this resamples so both classes are
seen roughly equally often per epoch. This is a different imbalance
strategy than our project's approach (we don't reweight/resample; `surg_iae`
explicitly argued *against* class weighting after exp001 found it wouldn't
fix the real problem, which was memorization, not imbalance — worth
noting as a genuine methodological difference, not necessarily a flaw in
either direction).

```python
457 def lr_lambda(current_step):
458     if warmup_steps > 0 and current_step < warmup_steps:
459         return float(current_step + 1) / float(warmup_steps)
460     progress = (current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
462     cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
463     return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine
```
Standard linear-warmup + cosine-decay schedule (`warmup_epochs=3.0` of 90
total), applied to **three separate optimizers** simultaneously (adapter
params, the loss module's own learnable decision-mixing parameter, and the
text-prompt optimizer) via three `LambdaLR` instances sharing the same
schedule function.

```python
524 torch.nn.utils.clip_grad_norm_(model_unwrapped.normal_det_adapters.parameters(), max_norm=5.0)
```
Gradient clipping (`max_norm=5.0`) applied separately to each parameter
group (spatial adapters ×2 branches, temporal adapters ×2 branches, prompt
learners) — defensive against the instability that mixed-precision
training with several interacting optimizers can produce; `loss.py`'s
`LossSigmoid.forward` even has explicit NaN/Inf detection and
replacement (`torch.nan_to_num`) built in, suggesting this was a real
problem encountered during development, not a hypothetical concern.

**CLIP backbone**: fully frozen (`for param in clip_model.parameters():
param.requires_grad = False`, `train.py` line ~250). Only adapters +
temporal modules + text prompt vectors are trained — confirmed by the
logged parameter counts (`trainable_params` vs `total_params`), matching
the paper's "All backbone parameters are frozen; only the lightweight
spatial adapter modules, temporal adapter modules & learnable text prompts
are optimized."

---

## 7. Evaluation — `test.py` — **one finding worth flagging clearly**

```python
515 precision, recall, thresholds = precision_recall_curve(labels, scores)
516 f1_scores = (2 * precision * recall) / (precision + recall + 1e-12)
518 best_idx = int(np.nanargmax(f1_scores[:-1]))
520 best_thr = float(thresholds[best_idx])
525 if fixed_threshold is not None:
526     best_thr = fixed_threshold
529 preds = (scores >= best_thr).astype(np.int32)
```
`labels` and `scores` here are the **test set's own** labels and predicted
scores — the threshold that maximizes F1 is chosen by scanning the
precision-recall curve **computed on the test set itself**, unless a
`--threshold` is explicitly passed (and `scripts/test.sh` doesn't pass
one). **All of F1, MCC, precision, and recall in Table 2 are then computed
at that test-set-optimal threshold.** AUC and AP are threshold-free and
unaffected by this.

This is worth being explicit about because it's a direct contrast with
this project's own standing rule (`surg_iae` §1.4 / `CLAUDE.md`:
*"Model selection, hyperparameter choice, threshold selection and early
stopping all use validation. Never test."*) — DBT-Bleed's reported F1/MCC
numbers are optimized on the same data they're evaluated on for the
threshold specifically (not for the model weights, which are fixed by
training — only the decision boundary is test-set-tuned). This doesn't
necessarily invalidate the paper's *relative* comparisons (every baseline
in Table 2 gets the same test-set-optimal-threshold treatment, so the
ranking between methods is likely still fair), but it means the *absolute*
F1/MCC numbers are somewhat optimistic versions of what a truly
held-out-threshold evaluation would show, and it's not a comparison
convention we should silently adopt without noting the difference.

`_compute_video_metrics` also reports MCC via `sklearn.metrics.
matthews_corrcoef(labels, preds)` — a straightforward call, no custom
implementation, using those same threshold-tuned-on-test predictions.

---

## 8. What's genuinely new vs. borrowed — summary

| component | status |
|---|---|
| Dual-branch CLIP adapters (normal/abnormal branches, per-layer) | **borrowed** — same paradigm as MadCLIP/VadCLIP (their own cited baselines) |
| CoOp-style learnable text prompts | **borrowed** — direct reimplementation of Zhou et al.'s CoOp |
| HiRED (entropy-based hierarchical keyframe selection) | **genuinely new to this paper** |
| Multi-scale Temporal Adapter (per-depth temporal transformer) | **genuinely new to this paper** — the specific "one full temporal transformer per CLIP depth" design isn't in the cited baselines |
| Dual-contrast log-sigmoid loss | incremental — a specific loss formulation built for their dual-branch setup, closely related to but not identical to standard CLIP contrastive loss |
| Zero-shot cross-procedure evaluation (EndoPit-IAE) | new dataset contribution, evaluation protocol itself (zero-shot transfer) is standard practice |

So: **the paper's real novelty is HiRED + the multi-scale temporal
adapter**, layered on top of an existing (MadCLIP/VadCLIP-style) dual-
branch CLIP-adapter anomaly-detection framework, with prompts borrowed
from CoOp. This is consistent with how the paper itself frames its
contributions (Section 1's numbered list) — nothing in the code overstates
what the text claims. The dual-branch adapter idea being pre-existing
isn't hidden; the paper's baselines (MadCLIP, VadCLIP) are literally the
source of that idea and are compared against directly.

---

## 9. How this differs from our own approach (DINOv3 + temporal pyramid)

| | DBT-Bleed | our `code/kowshik` pipeline |
|---|---|---|
| Backbone | CLIP ViT-L/14 (336-native, run at 240px), frozen | DINOv3 ViT-S/16, frozen |
| What's trained | spatial + temporal adapters, text prompts (CoOp) | small Conv1D backbone + pooling-pyramid heads |
| Task | video-clip-level binary classification (bleeding present in this ~10s window, yes/no) | frame-level temporal event detection (start/end times, tIoU-scored) |
| Frame use | HiRED selects 16 of 300 frames per clip via cheap entropy scoring | every 1fps frame used, no selection |
| Temporal modeling | learned self-attention transformer, 4 parallel instances (one per CLIP depth) × 2 branches | one parameter-free Max/Avg pooling pyramid, 7 levels, shared heads |
| Supervision signal | text-image contrastive alignment (CLIP-style) | direct classification + DIoU regression against event intervals |
| Classes | bleeding vs. non-bleeding only | bleeding **and** mechanical injury (their setup doesn't address mechanical at all) |
| Metric | F1 / Recall / MCC at a tuned threshold | AP averaged over 5 tIoU thresholds |
| Cross-domain test | zero-shot to a different *procedure type* (pituitary surgery) | zero-shot to a different *center*, same procedure (Strasbourg → Bern) |
| Threshold selection | tuned on the test set itself (test.py) | N/A — AP is threshold-free by construction |

The two are answering related but distinct questions: DBT-Bleed asks "is
there bleeding somewhere in this clip" (classification), we ask "exactly
when does bleeding start and end" (detection/localization). If DBT-Bleed
is being adopted as a baseline, the fairest comparison would need either
(a) collapsing our tIoU-based detections into clip-level yes/no decisions
to match their protocol, or (b) reimplementing their architecture to
output start/end intervals instead of a single clip score — worth
deciding explicitly before claiming a head-to-head number, since neither
metric is directly convertible to the other without a defined procedure.
