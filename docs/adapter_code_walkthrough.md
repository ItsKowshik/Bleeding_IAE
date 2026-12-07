# Adapter code walkthrough — DBT-Bleed vs. our own, line by line

Three things, in the order asked:

1. DBT-Bleed's spatial adapter and temporal adapter code, line by line.
2. Why DBT-Bleed's code can't produce a reliable AP@tIoU number, shown
   from the actual code that computes it.
3. How our own spatial adapter (single-depth and multi-depth) is wired
   into `TemporalDetector`, line by line.

All file paths are relative to `code/kowshik/`. DBT-Bleed's code lives
under `reference_repos/DBT-Bleed/`; ours lives under
`archive_temporal_head_wip/src/kowshik_iae/`.

---

## Part 1 — DBT-Bleed's adapter code

File: `reference_repos/DBT-Bleed/CLIP/adapter_shared.py`

### 1.1 Supporting pieces (used by the temporal adapter)

```python
class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-5):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias
```

A hand-rolled LayerNorm (TF-style: epsilon inside the square root, rather
than PyTorch's built-in which puts it differently in the variance
computation). `u` = mean over the last dim, `s` = variance over the last
dim, `x` gets standardized, then rescaled by a learned `weight` and
`bias` — this is textbook LayerNorm, just written out instead of calling
`nn.LayerNorm`. Exists as its own class because CLIP's original weights
were trained with this exact epsilon placement, and swapping in
`nn.LayerNorm` would shift numerics slightly.

```python
class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)
```

An approximation to GELU using a sigmoid instead of the erf-based exact
form — cheaper to compute, what CLIP itself uses internally. `1.702` is
the constant that makes `x * sigmoid(1.702x)` numerically close to true
GELU.

```python
class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x: torch.Tensor):
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x
```

A standard pre-norm Transformer block: self-attention on the
LayerNorm'd input, added back as a residual (`x = x + self.attention(...)`),
then an MLP (`Linear -> QuickGELU -> Linear`, 4x expansion — the usual
Transformer FFN ratio) on the LayerNorm'd result of that, again added as
a residual. `self.attn(x, x, x, ...)` — query, key, and value are all the
same tensor `x`, i.e. this is self-attention, not cross-attention.

```python
class TemporalTransformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks((x))
```

Just stacks `layers` copies of the block above and runs them in sequence
— a small standalone Transformer, separate from CLIP's own (frozen) one,
whose only job is to mix information *across time* (across frames), not
across space (patches). This is what gets applied to per-frame feature
vectors, not per-patch ones — see 1.2 below for why that matters.

### 1.2 `TemporalAdapter` — the "Multi-scale Temporal Adapter" (MTA)

```python
class TemporalAdapter(nn.Module):
    """Multi-scale Temporal Adapter (MTA)."""
    def __init__(self, embed_dim: int, num_frames: int, layers: int, heads: int, context_length: int, pool_mode: str = "mean"):
        super().__init__()
        self.num_frames = num_frames
        self.context_length = context_length
        self.pool_mode = pool_mode
        self.frame_position_embeddings = nn.Embedding(context_length, embed_dim)
        self.transformer = TemporalTransformer(width=embed_dim, layers=layers, heads=heads)
        self.apply(self._init_weights)
```

`frame_position_embeddings`: a learned embedding table, one vector per
possible frame position (up to `context_length`), added to each frame's
feature so the transformer below knows frame order (Transformers have no
inherent notion of sequence order — this is the standard fix, same idea
as positional encodings in any Transformer).

```python
    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [B, T, C] per-frame features
        Returns:
            [B, C] video embedding
        """
        b, t, c = x.size()
        if t > self.context_length:
            raise ValueError(...)
        x_original = x
        position_ids = torch.arange(t, dtype=torch.long, device=x.device)
        position_ids = position_ids.unsqueeze(0).expand(b, -1)
        frame_position_embeddings = self.frame_position_embeddings(position_ids)
        x = x + frame_position_embeddings
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = x.type(x_original.dtype) + x_original
        if self.pool_mode == "max":
            return x.max(dim=1)[0]
        return x.mean(dim=1, keepdim=False)
```

Line by line:
- `x_original = x` — save the input before touching it, for the residual
  at the end.
- `position_ids = arange(t)` then `.expand(b, -1)` — build `[0,1,...,t-1]`
  for every item in the batch.
- `frame_position_embeddings(position_ids)` — look up the learned
  position vector for each frame index.
- `x = x + frame_position_embeddings` — add position info onto the
  per-frame features.
- `x.permute(1, 0, 2)` — `nn.MultiheadAttention` (used inside the
  transformer block) expects `(seq_len, batch, dim)` by default, not
  `(batch, seq_len, dim)`, hence the permute before and the inverse
  permute after.
- `self.transformer(x)` — runs the stacked self-attention blocks from
  1.1 over the **time** axis: every frame attends to every other frame.
  This is where "temporal" modeling actually happens.
- `x.type(x_original.dtype) + x_original` — residual: add the original
  per-frame features back onto the transformer's output. Since the
  transformer wasn't zero-initialized (see `_init_weights`, normal
  std=0.02 for Linear/Embedding, not zero), this residual doesn't start
  the module at an exact identity the way our own adapters do — the same
  category of init question we ran into and fixed on our side (Part 3).
- Final pooling: `x.max(dim=1)[0]` or `x.mean(dim=1)` — collapses the
  time axis, giving one `[B, C]` vector per video. This is where "many
  frames" becomes "one video embedding" — after this point, no
  per-frame or per-time information survives in the forward path at all.
  **This is the load-bearing fact for Part 2.**

### 1.3 The spatial adapters — five variants, one used in practice

DBT-Bleed defines five spatial-adapter classes (`MCNNFC`, `MFCFC`,
`MFCFC_v2`, `LKA_Adapter`, `MViTFC`); their own training config selects
one via `args.visionA`. The checkpoint we trained and compared against
used **`MFCFC`**, so that's the one worth reading closely; the others
follow the same `forward(x, det_only=False) -> y` (or `y, z`) shape and
are noted briefly afterward.

```python
class MFCFC(nn.Module):
    def __init__(self, c_in, bottleneck=768):
        super(MFCFC, self).__init__()
        self.fc1 = nn.Sequential(
            nn.Linear(c_in, c_in, bias=False),
            nn.LeakyReLU(inplace=False)
        )
        self.norm1 = nn.InstanceNorm1d(c_in)
        self.fc2 = nn.Sequential(
            nn.Linear(c_in, bottleneck, bias=False),
            nn.LeakyReLU(inplace=False)
        )
        self.fc3 = nn.Sequential(
            nn.Linear(c_in, bottleneck, bias=False),
            nn.LeakyReLU(inplace=False)
        )

    def forward(self, x, det_only=False):
        x = self.fc1(x)
        x = self.norm1(x)
        y = self.fc2(x)
        if det_only:
            return y
        z = self.fc3(x)
        return y, z
```

- `c_in=1024`: CLIP ViT-L/14's hidden width.
- `fc1`: a same-width (1024->1024) linear projection + LeakyReLU —
  applied identically and independently to *every token* in the sequence
  (CLS + all patches), since `nn.Linear` acts on the last dimension only.
  This is the key structural fact: **there is no mixing across tokens
  here at all** — `fc1` doesn't know a patch is next to another patch, it
  just transforms each token's 1024-dim vector on its own. "Spatial
  adapter" in DBT-Bleed's naming means "adapter that runs on the spatial
  (patch) tokens," not "adapter that does spatial pooling/attention" —
  important distinction from what our own `SpatialAdapter` does (Part
  3).
- `norm1 = InstanceNorm1d(c_in)`: normalizes each channel across the
  sequence dimension, per sample — a different normalization axis than
  LayerNorm (which normalizes across channels, per token). This is one
  of the exact points DBT-Bleed's own `MFCFC_v2` docstring calls out as
  worth improving ("LayerNorm instead of InstanceNorm — normalizes
  across channels, not tokens").
- `fc2` / `fc3`: two separate output heads, `det_only=True` returns just
  `y` (the "detection" branch), otherwise both `y` (det) and `z` (seg,
  segmentation) branches are returned. The video-classification path
  (Part 2) always calls this with `det_only=True` — segmentation is
  unused for video.
- No residual connection anywhere in this class, and no zero-init either
  — every parameter starts at whatever `nn.Linear`'s default init gives.
  (Contrast with `MFCFC_v2`, defined right below it in the same file,
  which explicitly adds a zero-initialized residual — their own code
  acknowledges this is a real improvement, they just didn't use it for
  the run we compared against.)

**The other four, briefly** (same file, not the one actually used for
our comparison, so read at a lower level of detail):
- `MCNNFC`: same idea as MFCFC but `fc1` is replaced with a `Conv1d`
  (kernel size 1, i.e. still a per-token-independent linear map — a 1x1
  conv doesn't mix neighboring tokens either) and `norm1` is applied
  before the LeakyReLU rather than combined with it.
- `MFCFC_v2`: the fixed version — `LayerNorm` instead of `InstanceNorm`,
  a bottleneck hidden layer, no activation on the final output
  projections (so the output can point in any direction for cosine
  similarity, not just the positive orthant a LeakyReLU output would
  imply), dropout, and critically a zero-initialized residual
  (`nn.init.zeros_(self.fc_det.weight/bias)` etc.) — the same fix
  pattern we independently arrived at for our own adapters in Part 3,
  including the naming: their docstring literally says "starts near
  identity (skip dominates early)."
- `LKA_Adapter`: the one exception that *does* mix across patches — it
  reshapes the patch tokens back into a 2D grid (`H x H`) and runs a
  depthwise `Conv2d` with a large kernel (default 7x7) over them, before
  projecting back up. This is the only one of the five with any real
  spatial receptive field larger than one token.
- `MViTFC`: replaces the per-token linear layers with a full
  `nn.TransformerEncoderLayer` run over the sequence (CLS + patches) —
  this one does mix across tokens (self-attention over the whole
  sequence), unlike MFCFC/MCNNFC.

### 1.4 Wiring it together: `CLIP_Inplanted`

File: same file, `class CLIP_Inplanted`.

```python
if args.visionA == "MFCFC":
    self.normal_det_adapters = nn.ModuleList([MFCFC(1024, bottleneck=768) for i in range(len(self.features))])
    self.abnormal_det_adapters = nn.ModuleList([MFCFC(1024, bottleneck=768) for i in range(len(self.features))])
```

`self.features` is `args.features_list`, default `[6, 12, 18, 24]` — four
depths inside CLIP's 24-layer ViT-L. So this instantiates **8 separate
MFCFC adapters total**: one per depth (4), times two branches
("normal" and "abnormal" — DBT-Bleed's dual-contrast design scores each
clip against both a "this looks normal" and "this looks bleeding" text
prompt independently, each with its own adapter stack).

```python
self.temporal_normal = nn.ModuleList([TemporalAdapter(...) for _ in range(num_temporal)])
self.temporal_abnormal = nn.ModuleList([TemporalAdapter(...) for _ in range(num_temporal)])
```

Same pattern for the temporal adapter: one `TemporalAdapter` per depth,
per branch — another 8 modules (4 depths x 2 branches).

### 1.5 `forward()` — the video path, line by line

File: same, `CLIP_Inplanted.forward`. Only the `is_video=True` branch is
walked here (that's the path used for the 300-frame clip classification
we compared against).

```python
x = self.image_encoder.conv1(x)
x = x.reshape(x.shape[0], x.shape[1], -1)
x = x.permute(0, 2, 1)
x = torch.cat([self.image_encoder.class_embedding... , x], dim=1)
x = x + self.image_encoder.positional_embedding.to(x.dtype)
x = self.image_encoder.patch_dropout(x)
x = self.image_encoder.ln_pre(x)
x = x.permute(1, 0, 2)
```

Standard ViT patchify: `conv1` turns the image into a grid of patch
embeddings (stride = patch size, so this *is* the patchification), reshape
flattens the spatial grid into a sequence, `torch.cat([class_embedding, x])`
prepends the CLS token, add positional embeddings, then permute to
`(seq, batch, dim)` for the attention blocks ahead — all of this is
CLIP's own frozen encoder, unmodified.

```python
for i in range(24):
    if i + 1 == 12:
        x, attn = self.image_encoder.transformer.resblocks[i](x, attn_mask=None)
    else:
        x, attn_map = self.image_encoder.transformer.resblocks[i](x, attn_mask=None)
    if (i + 1) in self.features:
        adapter_idx = self.features.index(i + 1)
        if is_video:
            normal_f_det_i = self.normal_det_adapters[adapter_idx](x, det_only=True)
            abnormal_f_det_i = self.abnormal_det_adapters[adapter_idx](x, det_only=True)
```

Runs all 24 of CLIP's own frozen Transformer blocks in sequence (the
`i+1==12` special case is dead-code-equivalent — both branches call the
same thing, just capture the return differently; likely a debugging
leftover). After block `i`, if `i+1` is one of `[6,12,18,24]`, the
*current* hidden state `x` (shape `[seq, B*T, 1024]` — note batch and
time are already flattened together at this point, from the reshape
earlier in `forward`) is fed through that depth's adapter pair.

```python
normal_f_det_i = normal_f_det_i.permute(1, 0, 2)
abnormal_f_det_i = abnormal_f_det_i.permute(1, 0, 2)
normal_f_det_i = normal_f_det_i[:, 1:, :].contiguous()
abnormal_f_det_i = abnormal_f_det_i[:, 1:, :].contiguous()
normal_f_det_i = normal_f_det_i.view(batch_size, num_frames, normal_f_det_i.shape[1], normal_f_det_i.shape[2])
abnormal_f_det_i = abnormal_f_det_i.view(batch_size, num_frames, abnormal_f_det_i.shape[1], abnormal_f_det_i.shape[2])
```

Permute back to `(B*T, seq, C)`, drop the CLS token (`[:, 1:, :]` — index
0 was CLS), then reshape `(B*T, P, C) -> (B, T, P, C)` — same tensor
shape our own patch-token cache uses.

```python
t_idx = adapter_idx if self.temporal_per_layer else 0
normal_f_det_i = normal_f_det_i.mean(dim=2)    # [B, T, C]
abnormal_f_det_i = abnormal_f_det_i.mean(dim=2)
v_normal = self.temporal_normal[t_idx](normal_f_det_i)
v_abnormal = self.temporal_abnormal[t_idx](abnormal_f_det_i)
```

**This is the line that matters most for understanding what "spatial
adapter" means in this codebase**: `.mean(dim=2)` is a plain,
un-weighted average over the patch dimension `P`. The MFCFC adapter
transformed every patch token individually (1.3), but the actual
reduction from "256 patches" down to "1 vector per frame" is a flat
mean, not anything learned — no attention, no weighting. Whatever the
MFCFC adapter contributed is a per-token feature refinement; the spatial
pooling step itself is architecturally identical to "no adapter, just
average the patches," which is close to what DINOv3's own generic
pooling effectively does too. This directly informed our design choice
in Part 3: we built our `SpatialAdapter`'s attention-weighted pooling
specifically *because* DBT-Bleed's own spatial adapter, on inspection,
turns out not to do learned spatial pooling at all.

```python
v_normal = F.normalize(v_normal, dim=-1, eps=1e-8)
v_abnormal = F.normalize(v_abnormal, dim=-1, eps=1e-8)
sim_same_normal = (v_normal * text_features[:, 0]).sum(dim=-1)
sim_cross_normal = (v_normal * text_features[:, 1]).sum(dim=-1)
sim_det_normal = self.contrast(sim_same_normal, sim_cross_normal)
sim_same_ab = (v_abnormal * text_features[:, 1]).sum(dim=-1)
sim_cross_ab = (v_abnormal * text_features[:, 0]).sum(dim=-1)
sim_det_abnormal = self.contrast(sim_same_ab, sim_cross_ab)
det_scores_cur = torch.stack([sim_det_normal, sim_det_abnormal], dim=-1)  # [B,2]
det_scores_cur = det_scores_cur * logit_scale
det_scores.append(det_scores_cur)
```

L2-normalize the video embeddings (so the dot product below is cosine
similarity), then compute similarity against both text prompts
(`text_features[:, 0]` = "normal" prompt, `[:, 1]` = "abnormal" prompt).
`self.contrast(a, b)` is `a - b` when `contrast_mood == "yes"` — the
"dual contrast" is literally "similarity to own class minus similarity
to the other class." `det_scores_cur` is `[B, 2]`: one score per video,
per branch (normal-branch score, abnormal-branch score). Multiplied by
`logit_scale` (CLIP's learned temperature) and appended to a list —
`det_scores` ends up with 4 entries (one per adapter depth), each `[B,
2]`.

**Nowhere in this function does a start time or end time get computed.**
The entire spatial+temporal adapter stack, at every depth, produces
exactly one `[B, 2]` classification score per video clip. That's the
fact Part 2 builds on.

---

## Part 2 — why DBT-Bleed's AP@tIoU is not a reliable number

### 2.1 What actually comes out of the model

From Part 1.5: `det_scores` is a list of 4 tensors, each `[B, 2]` — a
classification logit pair, once per adapter depth, with **no temporal
extent attached to it at any point**. Confirmed downstream, in both
`train.py` and `test.py`:

```python
# train.py, validation loop
det_scores_cur = det_model[layer]  # [B, 2]
anomaly_scores_all += loss_det.validation(det_scores_cur.unsqueeze(1))
...
det_scores = np.array(det_final)
det_scores = (det_scores - det_scores.min()) / (1e-4 + det_scores.max() - det_scores.min())
metrics = _compute_video_metrics(det_scores, gt_list)
tiou_predictions = [{"clip_path": p, "score": float(s)} for p, s in zip(clip_paths, det_scores)]
```

`anomaly_scores_all` sums the per-depth scores into one scalar per clip
(`loss_det.validation(...)` collapses `[B, 2]` to a `[B]` anomaly
probability — softmax/sigmoid-based, see `loss.py`). That scalar is
min-max normalized across the whole test set and handed to
`_compute_video_metrics` (their own AUC/AP/F1/MCC, all clip-level
binary-classification metrics, which this is legitimately good for) —
and separately packaged as `{"clip_path": p, "score": s}` for our
AP@tIoU integration. **One number per clip. No start. No end.**

### 2.2 How we (had to) turn that into a "detection" — `dbt_bleed_tiou_metric.py`

```python
CLIP_ID_RE = re.compile(r"([A-Za-z0-9]+)_(\d{8})_(\d{8})$")

def parse_clip_path(clip_path):
    """Returns (video_id, start_frame_pos, end_frame_pos) or raises."""
    basename = os.path.basename(clip_path)
    m = CLIP_ID_RE.search(basename)
    video_id, start_fid, end_fid = m.group(1), int(m.group(2)), int(m.group(3))
    return video_id, start_fid, end_fid
```

This regex pulls the start/end frame numbers out of the **filename** —
e.g. `SBP01_00000100_00000399` -> `start=100, end=399`. Those numbers
were baked into the filename by our own CSV builder
(`build_dbt_bleed_csvs.py`) as the boundaries of the fixed-size sliding
window the frame sequence was cut from — **they are not a model output
at all**. They exist before the model ever runs.

```python
proposals.append((video_id, float(start_fid), float(end_fid), float(p["score"])))
```

So every "detection" we feed into `mean_average_precision` (our own
AP@tIoU implementation) has `(start, end)` = the entire 300-frame window
the clip was cut from, for every single clip, regardless of what the
model actually predicted about it. **The model's only actual output is
the confidence score; we are supplying the temporal extent ourselves,
from the input windowing, not from the model.**

### 2.3 Why this caps the achievable score, independent of model quality

`build_dbt_bleed_csvs.py` cuts the video into overlapping windows of
**300 frames, stride 200** (i.e. each window covers 300 frames, the next
one starts 200 frames later — a 100-frame overlap). A real bleeding
event, from our own label data, averages far shorter than 300 frames —
e.g. an 18-frame event sitting inside a 300-frame window that contains
it.

tIoU for that "detection" against the true event:

```
intersection = 18 frames (the true event, assuming the window fully contains it)
union = 300 frames (window) + 18 frames (event) - 18 frames (overlap) = 300 frames
tIoU = 18 / 300 = 0.06
```

Our metric scores AP@tIoU at thresholds `{0.1, 0.2, 0.3, 0.4, 0.5}` and
averages them (see `docs/plan.md`'s metric definition). A tIoU of 0.06
scores **zero credit at every one of those thresholds** — not because
the model mislocalized anything, but because the box we handed it
(300-frame window) can structurally never be tight enough, even for a
hypothetically perfect classifier that assigns the right score to every
clip. The only way a window-as-box "detection" clears tIoU >= 0.1 is if
the true event is long relative to the window (>= ~30 frames for a
window that tightly contains it, more if the window only partially
overlaps) — a geometric coincidence of event length and window
placement, not a localization capability.

### 2.4 What their reported number (best AP@tIoU 0.1027) actually reflects

Given 2.3, a nonzero AP@tIoU from this setup is measuring: *how often did
a 300-frame, stride-200 window happen to land such that a
long-enough-relative-to-300-frames bleeding event sits inside it, and did
the (legitimately trained) classifier score that window highly.* That's
a real, measurable thing — but it's not temporal localization, and it's
not comparable to our own AP@tIoU, where `(start, end)` is a value the
model itself regressed per event (from our `Heads.reg_out`, Part 3.4 —
an actual learned prediction, different for every proposal, tightenable
during training) rather than a fixed property of how we chose to slice
the input.

**Conclusion:** DBT-Bleed's clip-classification metrics (AUC, AP, F1,
MCC — all reported in `_compute_video_metrics`) are legitimate and were
computed correctly; the model is doing real work on that task. The
AP@tIoU number we bolted on is not a fair or meaningful comparison point
against our own model's AP@tIoU, and should be read as roughly "how good
is DBT-Bleed's classifier at the windowing geometry we gave it," not
"how well does DBT-Bleed localize bleeding in time." This is why the
5-day roadmap's original plan to treat DBT-Bleed as a head-to-head
localization baseline was revised (docs/plan.md) — the fairer question
turned out to be "do DBT-Bleed's *adapter ideas* help our model," not
"does DBT-Bleed's full pipeline beat ours."

---

## Part 3 — how our spatial adapter is wired in, line by line

File: `archive_temporal_head_wip/src/kowshik_iae/model.py` (current, v2 —
the zero-init-residual fix applied to both classes).

### 3.1 `SpatialAdapter` (single-depth)

```python
class SpatialAdapter(nn.Module):
    def __init__(self, in_dim=384, hidden_dim=128):
        super().__init__()
        self.attn_score = nn.Linear(in_dim, 1)
        self.refine = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dim),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)
```

- `attn_score = Linear(384, 1)`: given a patch token (384-dim, DINOv3
  ViT-S/16's width), produces one scalar "how much should this patch
  matter" logit. This is the piece that's actually different from
  DBT-Bleed's MFCFC (Part 1.3) — DBT-Bleed's per-token transform doesn't
  produce a weighting at all, it just transforms every token the same
  way and then flat-averages; ours explicitly learns which patches to
  weight higher.
- `refine`: `LayerNorm -> Linear(384,128) -> GELU -> Linear(128,384)` — a
  small bottleneck MLP, structurally similar to MFCFC_v2's
  `norm -> fc_down -> act -> fc_det/fc_seg` (Part 1.3), same idea of "normalize,
  compress, project back."
- `nn.init.zeros_(self.refine[-1].weight/bias)`: zero out the *last*
  layer's weight and bias — `self.refine[-1]` is the second `Linear`
  (index 3 in the `Sequential`, but `[-1]` reaches it directly). This
  guarantees `refine(anything) == 0` right after construction, before
  any training — see forward, below, for why that matters.

```python
    def forward(self, patch_tokens):  # patch_tokens: (B, T, P, C)
        weights = torch.softmax(self.attn_score(patch_tokens), dim=2)  # (B, T, P, 1)
        pooled = (patch_tokens * weights).sum(dim=2)  # (B, T, C)
        return pooled + self.refine(pooled)
```

- `self.attn_score(patch_tokens)`: applies the `Linear(384,1)` to every
  patch, every frame, every batch item independently (broadcasting over
  the leading dims) -> shape `(B, T, P, 1)`, one logit per patch.
- `torch.softmax(..., dim=2)`: softmax **over the patch axis** (dim 2) —
  so for each frame, the 256 patch weights sum to 1. At init, since
  `attn_score`'s weights are small and random (default `nn.Linear`
  init), the logits are all close to 0, so the softmax output is close
  to uniform (`~1/256` each) — i.e. close to plain average pooling, by
  construction of the architecture (not by an explicit zero-init on this
  particular layer — its logits just start small enough that softmax
  flattens them out).
- `(patch_tokens * weights).sum(dim=2)`: multiply each patch's 384-dim
  vector by its scalar weight, then sum over patches -> `(B, T, C)`, one
  384-dim vector per frame — a **weighted** average, as opposed to
  DBT-Bleed's flat `.mean(dim=2)` (Part 1.5).
- `pooled + self.refine(pooled)`: residual. Because `refine`'s last
  layer is zero-initialized, `self.refine(pooled) == 0` at construction
  time, so the module's output at init is exactly `pooled` (≈ plain
  average pooling, per the point above) — a sensible, near-identity
  starting point, matching the fix pattern DBT-Bleed's own `MFCFC_v2`
  independently uses (`nn.init.zeros_(self.fc_det.weight/bias)`, Part
  1.3) for the same reason: an untrained correction path should start at
  "do nothing" rather than "do something random," so training can move
  away from a good default instead of first having to recover from a bad
  one.

### 3.2 `MultiDepthSpatialAdapter`

```python
class MultiDepthSpatialAdapter(nn.Module):
    def __init__(self, in_dim=384, hidden_dim=128, num_depths=2):
        super().__init__()
        self.num_depths = num_depths
        self.attn_scores = nn.ModuleList([nn.Linear(in_dim, 1) for _ in range(num_depths)])
        self.fuse = nn.Sequential(
            nn.LayerNorm(in_dim * num_depths),
            nn.Linear(in_dim * num_depths, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dim),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)
```

- `attn_scores`: **one separate** `Linear(384,1)` per depth (a
  `ModuleList` of `num_depths` of them, not one shared layer) — each
  depth gets its own learned weighting, since a mid-layer token and a
  final-layer token carry different kinds of information (Part-4 finding
  in `docs/plan.md`: mid-block attention turned out visibly noisier).
  This mirrors DBT-Bleed's own structure of one adapter instance *per
  depth* (Part 1.4 — 4 separate `MFCFC` instances for `[6,12,18,24]`),
  though DBT-Bleed additionally has a *separate temporal adapter* per
  depth too, which we do not replicate (our model has one shared
  backbone/pyramid/heads downstream of the fused pooled vector,
  regardless of how many depths fed into it).
- `fuse`: takes the **concatenation** of all depths' pooled vectors
  (hence `in_dim * num_depths` as its input width) and projects back
  down to `in_dim` — this is the actual fusion step, analogous to
  DBT-Bleed's MFCFC variant name itself (Multi-Feature Concat
  Fully-Connected).
- Same zero-init pattern as 3.1, on `fuse`'s last layer.

```python
    def forward(self, patch_tokens_by_depth):  # list of (B, T, P, C), len num_depths
        assert len(patch_tokens_by_depth) == self.num_depths
        pooled = []
        for tokens, attn_score in zip(patch_tokens_by_depth, self.attn_scores):
            weights = torch.softmax(attn_score(tokens), dim=2)  # (B, T, P, 1)
            pooled.append((tokens * weights).sum(dim=2))  # (B, T, C)
        concat = torch.cat(pooled, dim=-1)  # (B, T, C * num_depths)
        mean_pooled = torch.stack(pooled, dim=0).mean(dim=0)  # (B, T, C)
        return mean_pooled + self.fuse(concat)
```

- The `for` loop repeats 3.1's attention-weighted pooling once per depth,
  independently, using that depth's own `attn_score` head, producing a
  list of `(B, T, C)` vectors — one per depth.
- `concat = torch.cat(pooled, dim=-1)`: stack all depths side by side
  along the channel axis -> `(B, T, C * num_depths)`. This is the input
  to `fuse`.
- `mean_pooled = torch.stack(pooled, dim=0).mean(dim=0)`: **separately**,
  average the (not-yet-concatenated) per-depth pooled vectors together
  -> `(B, T, C)`, same width as a single depth. This is the residual
  anchor.
- `return mean_pooled + self.fuse(concat)`: the residual here can't be
  `concat + fuse(concat)` the way 3.1 did `pooled + refine(pooled)`,
  because `concat` is `num_depths` times wider than `fuse`'s output —
  the shapes don't match. `mean_pooled` is the natural "same shape as
  the output, sensible default" analogue: at init (`fuse(concat) == 0`
  from the zero-init), the module's output is exactly the *average of
  the two depths' own attention-weighted pools* — a reasonable starting
  point before `fuse` learns anything.

### 3.3 Wiring into `TemporalDetector`

```python
class TemporalDetector(nn.Module):
    def __init__(self, in_dim=384, hidden_dim=256, num_levels=7, class_names=("bleeding", "mechanical"),
                 use_spatial_adapter=False, spatial_adapter_hidden=128,
                 use_multidepth_adapter=False, multidepth_num_depths=2):
        super().__init__()
        self.class_names = list(class_names)
        self.num_levels = num_levels
        assert not (use_spatial_adapter and use_multidepth_adapter), "pick one adapter mode"
        if use_spatial_adapter:
            self.spatial_adapter = SpatialAdapter(in_dim, spatial_adapter_hidden)
        elif use_multidepth_adapter:
            self.spatial_adapter = MultiDepthSpatialAdapter(in_dim, spatial_adapter_hidden, multidepth_num_depths)
        else:
            self.spatial_adapter = None
        self.backbone = ConvBackbone(in_dim, hidden_dim)
        self.pyramid = PoolingPyramid(num_levels)
        self.heads = Heads(hidden_dim, num_classes=len(self.class_names))
        self.level_ranges = level_duration_ranges(num_levels)
```

Three mutually-exclusive modes, chosen by two boolean flags (asserted to
never both be true): plain control (`self.spatial_adapter = None`),
single-depth, or multi-depth. Everything after this — `backbone`,
`pyramid`, `heads` — is constructed identically regardless of which
adapter mode is picked; the adapter is purely a front-end that decides
what the backbone receives, never touched by which mode is active.

```python
    def forward(self, x):
        if isinstance(x, (list, tuple)):
            assert isinstance(self.spatial_adapter, MultiDepthSpatialAdapter), \
                "got a list of depth tensors but no multi-depth adapter attached"
            x = self.spatial_adapter(x)  # list of (B, T, P, C) -> (B, T, C)
        elif x.dim() == 4:
            assert self.spatial_adapter is not None, "got patch tokens (4D input) but no spatial adapter attached"
            x = self.spatial_adapter(x)  # (B, T, P, C) -> (B, T, C)
        x = x.transpose(1, 2)  # (B, in_dim, T)
        z1 = self.backbone(x)
        levels = self.pyramid(z1)
        ...
```

Dispatch on the *shape/type* of the input, not on a separate mode flag:
- `x` is a Python `list`/`tuple` (of tensors) -> must be the multi-depth
  case; asserts the model was actually built with a
  `MultiDepthSpatialAdapter` (catches a config mismatch immediately,
  loudly, rather than silently doing the wrong thing), then calls it.
- `x` is a single 4D tensor `(B, T, P, C)` -> single-depth patch-token
  case; asserts some adapter is attached.
- Otherwise (`x` is already `(B, T, in_dim)`, i.e. pooled DINOv3 vectors)
  -> falls through untouched, exactly the control model's original path.
  This is what lets one `TemporalDetector` class serve all three
  experiments (control, single-depth, multi-depth) without three
  separate model files — the training scripts decide which input shape
  to hand it (`load_features` for control, `load_patch_features` for
  single-depth, `load_multidepth_features` for multi-depth), and the
  model reacts to whatever it's given.
- After the adapter (or the pass-through), `x.transpose(1, 2)` moves from
  `(B, T, C)` to `(B, C, T)` — the layout `ConvBackbone`'s `Conv1d`
  layers expect (channels second) — and everything downstream (pyramid,
  heads, per-level cls/reg outputs) is identical for all three modes,
  unaffected by how the pooled vector was produced.

### 3.4 What feeds this, and where the regressed `(start, end)` actually comes from

Two extraction scripts produce the inputs:
- `scripts/extract_patch_features.py` — final-block (block 12 of 12)
  patch tokens, via `model.forward_features(images)`, `(T, 256, 384)`
  float16 per video. Feeds both the single-depth adapter and, as the
  "final" depth, the multi-depth adapter.
- `scripts/extract_patch_features_mid.py` — mid-block (block 5 of 12)
  patch tokens, via timm's `forward_intermediates(images, indices=[5],
  norm=True, output_fmt="NLC")`. Feeds only the multi-depth adapter's
  second depth.

Unlike DBT-Bleed (Part 2), our model's `Heads.reg_out` (in the same
`model.py`, `Heads` class) is a `Conv1d` producing a genuine per-position
`(left, right)` distance prediction at every point in every pyramid
level — trained against real event boundaries via the DIoU regression
loss (`losses.py`). `decode.py` turns that into `(start, end) = (center -
left, center + right)` per proposal — an actual model output, different
for every detection, not a fixed property of how the input was windowed.
This is the structural difference (real regression head vs. none) behind
why our AP@tIoU numbers and DBT-Bleed's are not comparable (Part 2.4).
