# Code walkthrough — line by line

Covers every script behind the presentation: the three feature-space
analyses (attention maps + PCA-RGB, nearest neighbors, t-SNE single-vs-pooled)
and the full end-to-end training pipeline (model, loss, metrics, decode,
NMS, data, training loop). Read alongside the actual files — line numbers
below match the files as of this write-up.

---

# Part 1 — Feature-space visualizations

## 1.1 `scripts/visualize_patch_structure.py` (attention maps + PCA-RGB)

```python
1   """Two presentation visualizations, ...
9   Attention note: this model (Eva-style ViT) uses PyTorch's fused
10  scaled-dot-product-attention by default, which never materializes an
11  attention matrix. Fixed here by forcing eager attention on just the last
12  block (fused_attn = False) and hooking attn_drop's input, ...
```
**Lines 1–19 (docstring):** Explains *why* this file exists before any code:
DINOv3's implementation (in `timm`) uses PyTorch's fused attention kernel,
which computes attention as a single optimized operation and never exposes
the actual attention-weight matrix. To get real weights out, we have to
force the "slow path" (the explicit `softmax` computation) on just the one
block we care about, and read the matrix off as it passes through.

```python
20  import os
21
22  os.environ.setdefault("HF_HOME", "/storage/projects/vinkle/surg_iae/data/hf_home")
23  os.environ.setdefault("HF_HUB_OFFLINE", "1")
```
**Lines 22–23:** Set two environment variables *before* importing
`transformers`/`timm`/`huggingface_hub` (which read them at import time).
`HF_HOME` points HuggingFace's cache at our shared, pre-downloaded location
instead of the default `~/.cache` (which doesn't exist reliably on compute
nodes). `HF_HUB_OFFLINE=1` tells the library to never attempt a network
call and fail loudly if a file isn't already cached — important because the
GPU node has no internet at all.

```python
25  import matplotlib
27  matplotlib.use("Agg")
28  import matplotlib.pyplot as plt
```
**Lines 25–28:** `matplotlib.use("Agg")` must run *before* `pyplot` is
imported. `"Agg"` is a non-interactive backend that renders straight to a
file — there's no display attached to a Slurm job, so the default
interactive backend would crash trying to open a window.

```python
34  FRAMES_ROOT = (
35      "/storage/projects/vinkle/datasets_pt_models/MultiBypass140/datasets/MultiBypass140"
36  )
37  OUT_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/docs/figures"
38  CHECKPOINT = "vit_small_patch16_dinov3.lvd1689m"
```
**Lines 34–38:** Constants. `FRAMES_ROOT` is the read-only dataset location
(never written to); `OUT_DIR` is where every figure in this project lands;
`CHECKPOINT` is the exact `timm` model name (the public, non-gated mirror
of Meta's DINOv3 ViT-S/16 weights).

```python
40  EXAMPLES = {
41      "bleeding": {
42          "rel_path": "StrasBypass70/frames/SBP01/SBP01_00003059.jpg",
43          "title": "bleeding\nSBP01 frame 00003059",
44      },
45      "mechanical": { ... },
49      "background": { ... },
53  }
```
**Lines 40–53:** A hand-picked dictionary of the three example frames used
throughout this script. These specific frame paths were chosen earlier by
scanning `frames.csv` for a mid-event bleeding frame, a mid-event mechanical
frame, and a frame far from any labelled event — not arbitrary.

```python
56  def get_attention_hook(storage):
57      def hook(module, inputs, output):
58          storage["attn"] = inputs[0].detach()  # (B, num_heads, N, N), pre-dropout = post-softmax
59      return hook
```
**Lines 56–59:** A *hook factory*. PyTorch lets you attach a function
("hook") to any `nn.Module` that fires every time that module's `forward`
runs. `get_attention_hook` returns a closure over `storage` (a plain dict
passed in from outside) so the hook can smuggle a value out of PyTorch's
internal forward pass into ordinary Python code. The hook itself receives
`(module, inputs, output)` — we only want `inputs[0]`, the *input* to the
dropout layer, because in the model's source code the sequence is
`attn = attn.softmax(dim=-1); attn = self.attn_drop(attn)` — so dropout's
input **is** the real post-softmax attention matrix, before any dropout is
applied. `.detach()` strips it from the autograd graph since we're only
reading it, not training through it.

```python
62  def forward_with_attention(model, transform, image, device):
63      """Returns (tokens (N,C), attn_weights (num_heads, N, N)) for one image."""
64      x = transform(image).unsqueeze(0).to(device)
65      storage = {}
66      last_attn_module = model.blocks[-1].attn
67      last_attn_module.fused_attn = False  # force eager path so softmax output exists
68      handle = last_attn_module.attn_drop.register_forward_hook(get_attention_hook(storage))
69      try:
70          with torch.no_grad():
71              tokens = model.forward_features(x)[0]  # (N, C)
72      finally:
73          handle.remove()
74      attn = storage["attn"][0]  # (num_heads, N, N)
75      return tokens, attn
```
- **Line 64:** `transform` is the model's expected preprocessing (resize,
  normalize) resolved from its own config; `.unsqueeze(0)` adds a batch
  dimension of size 1 since the model expects `(batch, channels, H, W)`.
- **Line 66:** Reach into the model's internal structure — `model.blocks`
  is the list of transformer blocks, `[-1]` is the last one, `.attn` is its
  attention sub-module.
- **Line 67:** This is the actual fix described in the docstring — flip the
  fused-attention flag off *only on this one module*, so its `forward`
  takes the branch that computes an explicit softmax matrix instead of
  calling the fused kernel.
- **Line 68:** Attach the hook. `register_forward_hook` returns a `handle`
  you can later use to detach it — hooks are global side effects on the
  module, so leaving one attached would silently affect every future
  forward pass.
- **Lines 69–73:** `try/finally` guarantees `handle.remove()` runs even if
  something inside raises an exception — otherwise a crash here would leave
  a permanent, hard-to-debug hook attached to the shared model object.
  `torch.no_grad()` disables gradient tracking since this is inference
  only. `model.forward_features(x)` runs the full transformer and returns
  the token sequence (as opposed to `model(x)`, which would also apply the
  classification head we don't want here); `[0]` drops the batch dimension.
- **Line 74:** `storage["attn"]` was populated by the hook as a side effect
  during the `forward_features` call above; `[0]` again drops the batch
  dimension, leaving `(num_heads, N, N)`.

```python
78  def attention_figure(model, transform, grid_size, num_prefix_tokens, device):
79      h, w = grid_size
80      fig, axes = plt.subplots(2, len(EXAMPLES), figsize=(6 * len(EXAMPLES), 10.5))
```
- **Line 79:** `grid_size` is `(16, 16)` — how many patches DINOv3 divides
  a 256×256 image into (16-pixel patches).
- **Line 80:** A 2-row (original image / attention overlay), 3-column (one
  per example) grid of subplots.

```python
82      for col, (key, ex) in enumerate(EXAMPLES.items()):
83          image = Image.open(os.path.join(FRAMES_ROOT, ex["rel_path"])).convert("RGB")
84          _tokens, attn = forward_with_attention(model, transform, image, device)
85
86          # CLS token's row (query=CLS, keys=all patches), averaged over heads
87          cls_to_patches = attn[:, 0, num_prefix_tokens:].mean(dim=0).cpu().numpy()  # (num_patches,)
```
- **Line 83:** `.convert("RGB")` normalizes away any images that might be
  grayscale or have an alpha channel — guarantees a consistent 3-channel
  input.
- **Line 87:** `attn` has shape `(num_heads, N, N)` where `N` = total token
  count (prefix tokens + patches). `attn[:, 0, num_prefix_tokens:]` reads
  this as: for every head (`:`), take the row for query position `0` (the
  CLS token), and take only the columns from `num_prefix_tokens` onward
  (skip past the CLS + register tokens to reach the actual patch columns).
  This is "how much does the CLS token attend to each patch." `.mean(dim=0)`
  averages that across the 6 attention heads into one number per patch —
  a simplification (each head can specialize differently) but the only
  tractable way to show one static image instead of 6.

```python
88          att_grid = cls_to_patches.reshape(h, w)
89          att_grid = (att_grid - att_grid.min()) / (att_grid.max() - att_grid.min() + 1e-8)
```
- **Line 88:** The 256 patch-attention values are a flat list in raster
  order (left-to-right, top-to-bottom) — `.reshape(16, 16)` puts them back
  into their real 2D spatial layout.
- **Line 89:** Min-max normalize to `[0, 1]` purely for *visualization
  contrast* — the raw attention weights might all be small numbers; this
  stretches whatever range exists to use the full colormap. `+1e-8` avoids
  a division by zero if all values were identical.

```python
91          att_img = Image.fromarray((att_grid * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)
92          att_upsampled = np.asarray(att_img).astype(np.float32) / 255.0
```
The 16×16 attention grid is far coarser than the original image resolution.
This converts it to an 8-bit image, **upsamples it to the original frame's
pixel size using bilinear interpolation** (smooth blending between grid
cells, not blocky), then converts back to a `[0, 1]` float array for
overlaying.

```python
94          axes[0, col].imshow(image)
95          axes[0, col].set_title(ex["title"])
96          axes[0, col].axis("off")
98          axes[1, col].imshow(image)
99          im = axes[1, col].imshow(att_upsampled, cmap="inferno", alpha=0.55, vmin=0, vmax=1)
```
Top row: just the original image. Bottom row: the original image drawn
*first*, then the attention heatmap drawn *on top* with `alpha=0.55`
(55% opacity) so the underlying anatomy is still visible through the
heatmap color. `cmap="inferno"` maps 0→black, 1→bright yellow.

```python
103     fig.colorbar(im, ax=axes[1, :], fraction=0.02, pad=0.02)
104     out_path = os.path.join(OUT_DIR, "attention_maps_bleeding_mechanical_background.png")
105     fig.savefig(out_path, dpi=150, bbox_inches="tight")
106     plt.close(fig)
```
One shared colorbar for the whole bottom row (`ax=axes[1, :]` targets all
three bottom subplots at once). `plt.close(fig)` frees the figure's memory
— without it, generating many figures in one script run would leak memory.

### `pca_rgb_figure` — lines 110–144

```python
119         patch_tokens = tokens[num_prefix_tokens:].cpu().numpy()  # (num_patches, C)
121         mean = patch_tokens.mean(axis=0)
122         centered = patch_tokens - mean
123         cov = centered.T @ centered / (centered.shape[0] - 1)
124         eigvals, eigvecs = np.linalg.eigh(cov)
125         top3 = eigvecs[:, -3:][:, ::-1]
126         proj = centered @ top3  # (num_patches, 3)
```
This is PCA implemented directly with linear algebra (no sklearn needed —
384 dimensions is small enough that computing the covariance matrix
directly is cheap):
- **121–122:** Center the data — subtract the mean patch vector from every
  patch, a required PCA preprocessing step.
- **123:** The covariance matrix: `centered.T @ centered` is a `(384, 384)`
  matrix of how each feature dimension co-varies with every other; dividing
  by `n-1` (256 patches − 1) makes it an unbiased estimate.
- **124:** `eigh` (eigendecomposition for symmetric matrices — covariance
  matrices are always symmetric, so this is faster and more numerically
  stable than the general `eig`) returns eigenvalues in **ascending**
  order alongside their eigenvectors.
- **125:** The 3 largest eigenvalues (hence their eigenvectors — the
  directions of most variance) are the *last* 3 columns since they're
  ascending; `[:, ::-1]` reverses them to descending order (largest
  variance first, by convention).
- **126:** Projecting the centered data onto those 3 directions gives each
  patch a 3-number "coordinate" in the most-informative 3D subspace of the
  original 384 dimensions.

```python
127         proj = (proj - proj.min(axis=0)) / (proj.max(axis=0) - proj.min(axis=0) + 1e-8)
128         rgb_grid = proj.reshape(h, w, 3)
130         rgb_img = Image.fromarray((rgb_grid * 255).astype(np.uint8)).resize(image.size, Image.NEAREST)
```
- **127:** Normalize each of the 3 PCA dimensions independently to `[0,1]`
  — this is what turns them into valid R, G, B channel values.
- **128:** Reshape the flat 256-patch list back into the 16×16 spatial grid,
  now with 3 channels instead of 1.
- **130:** Upsample to display size — `Image.NEAREST` (as opposed to
  `BILINEAR` used for attention) is used here deliberately: nearest-
  neighbor upsampling keeps each 16×16 cell as a sharp, visible block
  rather than blurring adjacent clusters together, which matters for
  seeing the *boundaries* between feature clusters.

### `main()` — lines 147–166

```python
151     model = timm.create_model(CHECKPOINT, pretrained=True).to(device).eval()
152     data_cfg = timm.data.resolve_data_config({}, model=model)
153     transform = timm.data.create_transform(**data_cfg)
154     grid_size = model.patch_embed.grid_size
155     num_prefix_tokens = model.num_prefix_tokens
```
- **151:** Load the pretrained weights (from local cache, since
  `HF_HUB_OFFLINE=1`); `.eval()` puts the model in inference mode (disables
  dropout, freezes any batch-norm-like statistics — matters for correctness
  even though we also use `torch.no_grad()` separately for gradients).
- **152–153:** `timm` inspects the model and returns the exact
  preprocessing it expects (input size, normalization mean/std, resize
  method) — reading this from the model rather than hardcoding it avoids a
  silent mismatch if a different checkpoint were swapped in later.
- **154–155:** Query the model for its own architecture facts — patch grid
  shape (16×16) and how many non-patch tokens (CLS + registers) precede the
  patches in the sequence — rather than hardcoding `5` and `(16,16)`
  as magic numbers.

---

## 1.2 `scripts/visualize_nearest_neighbors.py`

```python
50  def load_labels():
51      labels_by_video = defaultdict(dict)
52      with open(FRAMES_CSV) as f:
53          for row in csv.DictReader(f):
54              if row["center"] != "strasbourg":
55                  continue
56              fid = int(row["frame_id"])
57              if int(row["bleeding"]) == 1:
58                  label = "bleeding"
59              elif int(row["mechanical"]) == 1:
60                  label = "mechanical"
61              else:
62                  label = "negative"
63              labels_by_video[row["video_id"]][fid] = (label, row["rel_path"])
64      return labels_by_video
```
- **51:** `defaultdict(dict)` — a dict that auto-creates an empty `{}` the
  first time a new key (video id) is accessed, so you never need to check
  "does this video already have an entry."
- **54–55:** Only Strasbourg is in scope (Bern excluded per the project's
  R4 rationale) — skip any other center's rows entirely.
- **57–62:** Assigns exactly one label per frame. Since this project only
  models `bleeding` and `mechanical`, `bleeding` is checked first, then
  `mechanical`, and anything else falls to `negative` — this means a frame
  that happened to be both would silently be counted as `bleeding` only,
  but the dataset audit already established these two categories partition
  the positives in this fold (no overlap in practice).
- **63:** Stores label *and* file path together, keyed by video then frame
  id, for later lookup.

```python
67  def load_all(labels_by_video):
68      all_emb, all_label, all_video, all_frame, all_path = [], [], [], [], []
69      for fname in sorted(os.listdir(FEATURES_DIR)):
70          if not fname.endswith(".npz"):
71              continue
72          vid = fname[:-4]
73          d = np.load(os.path.join(FEATURES_DIR, fname))
74          for fid, emb in zip(d["frame_id"], d["embedding"]):
75              label, rel_path = labels_by_video[vid][int(fid)]
76              all_emb.append(emb)
...
81      return (
82          np.stack(all_emb).astype(np.float32),
83          np.array(all_label),
84          np.array(all_video),
85          np.array(all_frame),
86          np.array(all_path),
87      )
```
- **69–71:** Iterate every cached `.npz` file (one per video), skipping the
  `provenance.json` file that also lives in that directory.
- **72:** `fname[:-4]` strips the `.npz` extension to recover the video id
  (e.g. `"SBP01.npz"` → `"SBP01"`).
- **74–75:** For every (frame_id, embedding) pair stored in that video's
  cache, look up its label from the dict built in `load_labels()`. This
  join is only valid because `extract_features.py` guaranteed (with an
  assertion) that the cached order matches `frames.csv`'s order exactly.
- **81–87:** Convert the 5 parallel Python lists into numpy arrays —
  `np.stack` on the embeddings creates one big `(N, 384)` matrix;
  `.astype(np.float32)` ensures a consistent, memory-efficient dtype.

```python
90  def top_k_neighbors_batch(query_idx, X_norm, videos, k, exclude_own_video=True, batch_size=200):
93      all_topk = []
94      for start in range(0, len(query_idx), batch_size):
95          batch = query_idx[start:start + batch_size]
96          sims = X_norm[batch] @ X_norm.T  # (batch, N)
97          if exclude_own_video:
98              own_video_mask = videos[None, :] == videos[batch][:, None]
99              sims[own_video_mask] = -np.inf
101         part = np.argpartition(-sims, k, axis=1)[:, :k]
102         for row_sims, row_idx in zip(sims, part):
103             order = row_idx[np.argsort(-row_sims[row_idx])]
104             all_topk.append(order)
105     return all_topk
```
This is the computational core of the whole script.
- **94–95:** Process queries in batches of 200 rather than all at once —
  computing similarity to the *entire* 465k-row corpus for thousands of
  queries simultaneously would need many gigabytes of memory for the
  similarity matrix alone; batching bounds that.
- **96:** `X_norm[batch] @ X_norm.T` — matrix multiplication of
  `(batch_size, 384)` by `(384, N)` gives a `(batch_size, N)` matrix of
  cosine similarities (since `X_norm` rows are already unit-length,
  dot product **is** cosine similarity). This is the "compute similarity to
  everything at once" trick — one large, BLAS-accelerated matrix multiply
  instead of a Python loop over 465k comparisons per query.
- **98:** `videos[None, :]` reshapes the video-id array to a row
  `(1, N)`; `videos[batch][:, None]` reshapes the batch's own video ids to
  a column `(batch_size, 1)`. Broadcasting these against each other with
  `==` produces a `(batch_size, N)` boolean matrix: `True` wherever a
  candidate is from the *same video* as that row's query.
- **99:** Setting those entries to `-inf` guarantees they can never be
  selected as a "top" neighbor (this is the fix for the near-duplicate
  problem described in the file's docstring).
- **101:** `np.argpartition(-sims, k, axis=1)[:, :k]` is a performance
  trick: fully sorting each row of 465k values just to get the top `k`
  would be wasteful (`O(N log N)`). `argpartition` only guarantees the
  first `k` elements (after negating, so "first k" means "k largest") are
  the correct top-k *set*, in arbitrary order, which is `O(N)` — much
  faster, and we only need to sort those `k` afterward, not all 465k.
- **102–104:** For each query row, take just its `k` selected indices,
  sort *those* by similarity descending (`np.argsort(-row_sims[row_idx])`),
  and store the fully-ordered top-k neighbor indices.

```python
108 def composition(indices_list, labels, classes=("bleeding", "mechanical", "negative")):
109     counts = {c: 0 for c in classes}
110     total = 0
111     for idx_list in indices_list:
112         for idx in idx_list:
113             counts[labels[idx]] += 1
114             total += 1
115     return {c: counts[c] / total for c in classes}, total
```
Flattens every query's list of neighbor indices, tallies how many neighbors
fell into each class, and converts counts to fractions (percentages).

```python
123     base_rate = {c: (labels == c).sum() / n for c in ("bleeding", "mechanical", "negative")}
```
The corpus-wide base rate for each class — e.g. what fraction of *all*
465k frames are bleeding, used later to compute enrichment (does a class
show up in neighbors *more* than you'd expect by pure chance).

```python
127     X_norm = X / np.linalg.norm(X, axis=1, keepdims=True)
```
Normalizes every embedding vector to unit length (L2 norm = 1). This is
what makes a plain dot product equivalent to cosine similarity later —
cosine similarity is `(a·b)/(|a||b|)`, and if both `|a|=1` and `|b|=1` that
formula reduces to just `a·b`.

```python
130     mech_idx = np.where(labels == "mechanical")[0]
131     bleed_idx = rng.choice(np.where(labels == "bleeding")[0], size=len(mech_idx), replace=False)
132     neg_idx = rng.choice(np.where(labels == "negative")[0], size=len(mech_idx), replace=False)
```
`mech_idx` is *every* mechanical frame (there are only 2,311 of them, so
using all of them is affordable). The bleeding and negative control groups
are then **subsampled down to the same size** (`size=len(mech_idx)`) —
this is important for a fair comparison: if you compared "all 2,311
mechanical frames" against "all 33,634 bleeding frames" the raw *counts*
of neighbor labels wouldn't be comparable, though the composition
percentages would still be valid; matching sample sizes here mainly keeps
compute symmetric and avoids any doubt about it.

```python
138     results = {}
139     for name, idx in [("mechanical", mech_idx), ("bleeding (control)", bleed_idx), ("negative (control)", neg_idx)]:
140         topk = top_k_neighbors_batch(idx, X_norm, videos, TOP_K)
141         comp, total = composition(topk, labels)
142         enrichment = {c: (comp[c] / base_rate[c] if base_rate[c] > 0 else float("nan")) for c in comp}
```
Runs the whole neighbor-search-and-tally pipeline for each of the three
query groups, then computes enrichment as `observed_fraction / base_rate`
— a value of `1.0` means "exactly what you'd expect by chance," above 1
means "enriched," below 1 means "under-represented relative to chance."

### `make_visual_figure` — lines 157–182

```python
158     rng = np.random.default_rng(seed)
159     vis_queries = rng.choice(query_pool, size=3, replace=False)
160     vis_topk = top_k_neighbors_batch(vis_queries, X_norm, videos, VISUAL_TOP_K)
```
Picks 3 random query frames (from whichever class is being visualized) and
finds their top-5 neighbors for a small illustrative figure.

```python
162     fig, axes = plt.subplots(3, VISUAL_TOP_K + 1, figsize=(3 * (VISUAL_TOP_K + 1), 9.5))
163     for row, (qi, neighbors) in enumerate(zip(vis_queries, vis_topk)):
164         img = Image.open(os.path.join(FRAMES_ROOT, paths[qi])).convert("RGB")
165         axes[row, 0].imshow(img)
...
168         for col, ni in enumerate(neighbors):
169             sim = float(X_norm[qi] @ X_norm[ni])
```
3 rows (one per query), `VISUAL_TOP_K + 1 = 6` columns (query frame + 5
neighbors). **Line 169** recomputes that specific pair's cosine similarity
directly (a single dot product, since both vectors are already
unit-normalized) purely to display it as a caption — it was already known
implicitly from the neighbor search, this just re-derives the exact number
for that one pair for the figure's label.

---

## 1.3 `scripts/analyze_pooling_disambiguation.py`

```python
WINDOW = 15  # +-15 frames = 31s window, matches the flat 31-61s optimum found earlier (surg_iae R10)
CONFUSED = {"anchor": ("SBP34", 2318, "bleeding"), "other": ("SBP31", 3318, "negative")}
CONTROL = {"anchor": ("SBP34", 2318, "bleeding"), "other": ("SBP35", 9704, "negative")}
```
Both pairs share the same bleeding anchor frame (`SBP34` frame `2318`) —
this is deliberate, so the comparison is "how does this one bleeding frame
relate to a confusing negative vs. an obviously different one," not two
unrelated pairs, which would make the pooling effect harder to isolate.

```python
_video_cache = {}

def load_video(vid):
    if vid not in _video_cache:
        d = np.load(os.path.join(FEATURES_DIR, f"{vid}.npz"))
        _video_cache[vid] = (d["frame_id"], d["embedding"])
    return _video_cache[vid]
```
A manual memoization cache: since this script repeatedly asks for frames
from the same handful of videos (e.g. every sample in the t-SNE part needs
its source video's `.npz` loaded), caching each video's arrays after the
first load avoids re-reading the same file from disk dozens of times.

```python
def pooled_window_embedding(vid, fid, window=WINDOW):
    frame_ids, embs = load_video(vid)
    idx = np.where(frame_ids == fid)[0][0]
    lo, hi = max(0, idx - window), min(len(frame_ids), idx + window + 1)
    w = embs[lo:hi]  # (n, 384)
    z_max = w.max(axis=0)
    z_avg = w.mean(axis=0)
    return z_max + z_avg  # paper Eq 4
```
This is the paper's pooling operation, implemented directly:
- `idx = np.where(frame_ids == fid)[0][0]` finds *where in the array* this
  particular frame id sits (frame ids aren't necessarily the same as array
  positions, since a video's labelled range can start mid-video).
- `lo, hi = max(0, idx-window), min(len(frame_ids), idx+window+1)` builds
  the window bounds, **clamped** so a query near the start or end of a
  video doesn't try to index before 0 or past the array's length.
- `w.max(axis=0)` — for each of the 384 feature dimensions independently,
  take the maximum value across all frames in the window (`Z_max`).
- `w.mean(axis=0)` — same, but the average (`Z_avg`).
- `z_max + z_avg` is exactly the paper's Eq. 4 merge rule, applied at a
  single level (no further pyramid) as agreed for this demo.

```python
def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
```
Cosine similarity computed the general way (not assuming pre-normalized
inputs, unlike the nearest-neighbor script) — safer here since pooled
vectors (`max + avg`) are not unit length.

```python
def part_a():
    for name, pair in [("CONFUSED", CONFUSED), ("CONTROL", CONTROL)]:
        (v1, f1, l1), (v2, f2, l2) = pair["anchor"], pair["other"]
        e1s, e2s = single_frame_embedding(v1, f1), single_frame_embedding(v2, f2)
        e1p, e2p = pooled_window_embedding(v1, f1), pooled_window_embedding(v2, f2)
        sim_single = cos(e1s, e2s)
        sim_pooled = cos(e1p, e2p)
```
For each pair: compute both frames' *single-frame* embeddings and both
frames' *pooled-window* embeddings, then compare the cosine similarity
under each representation — this is the direct "before vs. after pooling"
test.

```python
def part_b():
    for cls in ("bleeding", "mechanical", "negative"):
        pool = [(vid, int(r["frame_id"])) for vid, rows in rows_by_video.items() for r in rows
                if (r["bleeding"] == "1" if cls == "bleeding" else
                    r["mechanical"] == "1" if cls == "mechanical" else
                    r["overall"] == "0")]
        chosen = rng.choice(len(pool), size=min(N_PER_CLASS_TSNE, len(pool)), replace=False)
        samples += [(pool[i][0], pool[i][1], cls) for i in chosen]
```
A nested conditional expression (Python's ternary chained three ways)
picks, for each class, the right column to filter on: bleeding frames,
mechanical frames, or `overall == 0` (fully negative) frames. Builds a
flat pool of `(video_id, frame_id)` candidates per class, then randomly
samples up to 300 of each — capping the t-SNE input size for speed.

```python
    single_emb = np.stack([single_frame_embedding(v, f) for v, f, _ in samples])
    pooled_emb = np.stack([pooled_window_embedding(v, f) for v, f, _ in samples])
    labels = np.array([c for _, _, c in samples])

    tsne_single = TSNE(n_components=2, random_state=SEED, init="pca", perplexity=30).fit_transform(single_emb)
    tsne_pooled = TSNE(n_components=2, random_state=SEED, init="pca", perplexity=30).fit_transform(pooled_emb)
```
Build two parallel embedding matrices for the *same* 900 sampled frames —
one using raw single-frame vectors, one using their pooled-window versions
— then run t-SNE (a nonlinear dimensionality reduction, better than PCA at
revealing cluster structure, at the cost of being slower and having no
simple closed form) on each independently. `random_state=SEED` makes the
result reproducible; `init="pca"` starts t-SNE from a PCA projection
(more stable/reproducible than its default random initialization);
`perplexity=30` is t-SNE's main tuning parameter, roughly "how many
neighbors each point should try to stay close to" — 30 is a common default
for a dataset of this size (900 points).

---

# Part 2 — End-to-end training pipeline

## 2.1 `src/kowshik_iae/model.py`

```python
def level_duration_ranges(num_levels):
    bounds = [2 ** l for l in range(num_levels + 2)]  # 1,2,4,8,...
    ranges = []
    for l in range(num_levels + 1):
        lo = 0 if l == 0 else bounds[l]
        hi = float("inf") if l == num_levels else bounds[l + 1]
        ranges.append((lo, hi))
    return ranges
```
Builds the table of "which event durations belong to which pyramid level."
`bounds` is `[1, 2, 4, 8, 16, 32, 64, 128, 256]` for `num_levels=7`. For
each level `l` from 0 to 7 (8 levels total — level 0 plus 7 pooled levels):
the lower bound is `bounds[l]` (except level 0, which starts at 0 instead
of 1, so nothing falls through the cracks below 1 second); the upper bound
is `bounds[l+1]`, except the *last* level's upper bound is infinity (so
very long events, e.g. a 504-second bleeding event, still get assigned
somewhere). Result: level 0 covers `[0, 2)` seconds, level 3 covers
`[8, 16)`, level 6 covers `[64, 128)`, level 7 covers `[128, inf)`.

```python
class ChannelLayerNorm(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)
```
`nn.LayerNorm` normalizes over whatever is the *last* dimension of its
input. But our tensors are shaped `(batch, channels, time)` — channels
are in the *middle*, not last, because that's the convention PyTorch's
`Conv1d` expects. So: `x.transpose(1, 2)` swaps channels and time to get
`(batch, time, channels)`, LayerNorm normalizes over the now-last
`channels` dimension (exactly what we want — normalize each timestep's
feature vector independently), then `.transpose(1, 2)` swaps back so the
rest of the network can keep using the `(batch, channels, time)`
convention.

```python
class ConvBackbone(nn.Module):
    def __init__(self, in_dim=384, hidden_dim=256):
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1)
        self.ln1 = ChannelLayerNorm(hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.ln2 = ChannelLayerNorm(hidden_dim)
        self.act = nn.GELU()

    def forward(self, x):  # x: (B, in_dim, T)
        x = self.act(self.ln1(self.conv1(x)))
        x = self.act(self.ln2(self.conv2(x)))
        return x  # (B, hidden_dim, T)
```
Two back-to-back `Conv1d` layers. `kernel_size=3, padding=1` means each
output timestep looks at itself plus its immediate left and right
neighbor (3-wide window), and the padding keeps the sequence length
unchanged (`T` in, `T` out) rather than shrinking by 2 each layer. The
first conv projects from DINOv3's 384 dimensions down to the model's
internal working width of 256; the second stays at 256. Each conv is
followed by the channel-wise LayerNorm above and a GELU nonlinearity
(a smooth alternative to ReLU, standard in modern transformer-adjacent
architectures).

```python
class PoolingPyramid(nn.Module):
    def __init__(self, num_levels=7):
        super().__init__()
        self.num_levels = num_levels
        self.maxpool = nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True)
        self.avgpool = nn.AvgPool1d(kernel_size=2, stride=2, ceil_mode=True)

    def forward(self, z1):  # z1: (B, C, T)
        levels = [z1]
        zm, za = z1, z1
        for _ in range(self.num_levels):
            zm = self.maxpool(zm)
            za = self.avgpool(za)
            levels.append(zm + za)
        return levels
```
`kernel_size=2, stride=2` means: take every non-overlapping pair of
adjacent timesteps and collapse them into one — this halves the sequence
length at each level. `ceil_mode=True` means if the sequence length is
odd, the last, incomplete pair still gets its own output (rounding *up*
rather than discarding the leftover timestep — otherwise a video's last
second of context could silently vanish). The `forward` loop: start with
`z1` as both the "max branch" and "avg branch" input, and at each of the 7
iterations, pool *both* branches down by half and store their **sum** as
that level's pyramid feature (paper's Eq. 4) — while continuing to pool
the *previous level's* max/avg branches forward, not re-pooling `z1` from
scratch each time (that's what makes it a pyramid: level 3 is built from
level 2, which is built from level 1, etc., not independently from level
0 each time).

```python
class Heads(nn.Module):
    def __init__(self, hidden_dim=256, num_classes=2):
        super().__init__()
        self.cls_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.cls_out = nn.Conv1d(hidden_dim, num_classes, kernel_size=3, padding=1)
        self.reg_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.reg_out = nn.Conv1d(hidden_dim, 2, kernel_size=3, padding=1)
        self.act = nn.ReLU()

    def forward(self, feat):
        cls_logits = self.cls_out(self.act(self.cls_conv(feat)))
        reg = F.relu(self.reg_out(self.act(self.reg_conv(feat))))
        return cls_logits, reg
```
Two independent small sub-networks sharing the same input feature map:
- **Classification branch**: one hidden conv (`cls_conv`, 256→256) + ReLU,
  then an output conv (`cls_out`, 256→`num_classes`=2) producing one raw
  score ("logit") per class per timestep — not yet a probability (that
  conversion, `sigmoid`, happens later, only where needed, since the loss
  function works more numerically stably on raw logits).
- **Regression branch**: same shape, but outputs exactly 2 numbers per
  timestep (`reg_out` → 2 channels): the predicted distance to an event's
  start and to its end. `F.relu(...)` at the very end forces these
  distances to be non-negative — a distance can't be negative.
- Because this same `Heads` module (one set of weights) gets applied to
  *every* pyramid level in the model below, it's "shared" — the model
  doesn't need 8 separate head networks, just one, applied 8 times.

```python
class TemporalDetector(nn.Module):
    def __init__(self, in_dim=384, hidden_dim=256, num_levels=7, class_names=("bleeding", "mechanical")):
        super().__init__()
        self.class_names = list(class_names)
        self.num_levels = num_levels
        self.backbone = ConvBackbone(in_dim, hidden_dim)
        self.pyramid = PoolingPyramid(num_levels)
        self.heads = Heads(hidden_dim, num_classes=len(self.class_names))
        self.level_ranges = level_duration_ranges(num_levels)
```
Assembles the three pieces above into one module, and precomputes
`level_ranges` once (rather than recomputing it on every forward pass).

```python
    def forward(self, x):
        x = x.transpose(1, 2)  # (B, in_dim, T)
        z1 = self.backbone(x)
        levels = self.pyramid(z1)
        outputs = []
        for l, feat in enumerate(levels):
            cls_logits, reg = self.heads(feat)
            stride = 2 ** l
            t_l = feat.shape[-1]
            outputs.append({
                "level": l,
                "stride": stride,
                "cls_logits": cls_logits,
                "reg": reg,
                "center_time": (torch.arange(t_l, device=feat.device, dtype=torch.float32) + 0.5) * stride,
            })
        return outputs
```
- **Line 1:** The input `x` arrives as `(batch, time, 384)` (the natural
  shape for "a sequence of per-frame vectors"), but `Conv1d` wants
  `(batch, channels, time)` — the transpose converts between these two
  conventions.
- The rest runs the backbone once, gets all 8 pyramid levels, and applies
  the *same* `Heads` instance to each level in a loop.
- `"center_time"`: for a level with stride `s` and length `T_l`, position
  `i` (0-indexed) in the downsampled sequence corresponds to original-time
  seconds `(i + 0.5) * s` — the `+0.5` places the "center" of the pooling
  window that produced that cell (e.g. at stride 2, position 0 came from
  averaging/max-ing original positions 0 and 1, whose center is 1.0
  seconds in, matching `(0+0.5)*2 = 1.0`). This precomputed array is what
  lets every other part of the pipeline (loss assignment, decoding) work
  directly in real seconds instead of level-local index units.

---

## 2.2 `src/kowshik_iae/losses.py`

```python
def assign_targets(outputs, events_per_class, level_ranges, class_names, device):
    targets = {c: [] for c in class_names}
    for level_out in outputs:
        t_l = level_out["cls_logits"].shape[-1]
        center_time = level_out["center_time"]
        lo, hi = level_ranges[level_out["level"]]
        for c in class_names:
            pos_mask = torch.zeros(t_l, dtype=torch.bool, device=device)
            target_left = torch.zeros(t_l, device=device)
            target_right = torch.zeros(t_l, device=device)
            for (start, end) in events_per_class.get(c, []):
                duration = end - start
                if not (lo <= duration < hi):
                    continue
                in_event = (center_time >= start) & (center_time < end)
                pos_mask = pos_mask | in_event
                target_left = torch.where(in_event, center_time - start, target_left)
                target_right = torch.where(in_event, end - center_time, target_right)
            targets[c].append({...})
    return targets
```
This is "center-sampling" assignment — deciding, for every timestep at
every pyramid level, whether it should be treated as a positive example
for a given class during training, and if so, what the regression targets
should be.
- For each level, `lo, hi = level_ranges[...]` fetches that level's
  assigned duration range (e.g. level 3 → `[8, 16)`).
- For each ground-truth event of class `c`: `duration = end - start`; if
  that duration doesn't fall in *this level's* range, `continue` — **skip
  it entirely at this level** (a very short mechanical event should not
  become a positive example at the coarse level 6, since level 6 is
  reserved for long events). This is what prevents one event from being
  assigned redundantly at every level.
- `in_event = (center_time >= start) & (center_time < end)` is a
  vectorized boolean mask over *all* timesteps at once: `True` wherever
  that timestep's center falls inside the event's `[start, end)` interval.
- `pos_mask = pos_mask | in_event` accumulates positives across
  potentially multiple events of the same class in the same video (OR'd
  together — a timestep is positive if it falls inside *any* qualifying
  event).
- `torch.where(in_event, center_time - start, target_left)`: wherever
  `in_event` is `True`, set the regression target to "distance from this
  timestep's center to the event's start"; everywhere else, *keep* the
  existing value in `target_left` (which matters if a timestep somehow
  belonged to more than one event — later events would overwrite earlier
  assignments only at their own positions, not everywhere).

```python
def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return alpha_t * ce * (1 - p_t).pow(gamma)
```
Standard binary focal loss, built from ordinary binary cross-entropy with
two modifications:
- `p_t = p*targets + (1-p)*(1-targets)`: a compact way to write "the
  model's predicted probability *of the correct answer*" — if the true
  label is 1, `p_t = p`; if the true label is 0, `p_t = 1-p`.
- `(1 - p_t).pow(gamma)`: the focal loss's key trick — when the model is
  already confident and correct (`p_t` close to 1), `(1-p_t)` is close to
  0, and raising it to a power (`gamma=2`) makes it vanish even faster.
  This *down-weights* easy, already-correct examples so the loss focuses
  on the hard/uncertain ones — important here because negatives vastly
  outnumber positives (92%+ of frames), and without this, the loss would
  be dominated by trivially-easy negative examples.
- `alpha_t`: a separate, simpler reweighting between positive and negative
  classes (0.25/0.75 split by default) — a standard companion to the
  focal term, addressing plain class imbalance on top of the "easy vs.
  hard" distinction above.

```python
def diou_loss_1d(pred_start, pred_end, gt_start, gt_end, eps=1e-6):
    inter = (torch.minimum(pred_end, gt_end) - torch.maximum(pred_start, gt_start)).clamp(min=0)
    union = (pred_end - pred_start) + (gt_end - gt_start) - inter
    iou = inter / union.clamp(min=eps)

    enclose_start = torch.minimum(pred_start, gt_start)
    enclose_end = torch.maximum(pred_end, gt_end)
    enclose_len = (enclose_end - enclose_start).clamp(min=eps)

    center_pred = (pred_start + pred_end) / 2
    center_gt = (gt_start + gt_end) / 2
    center_dist_sq = (center_pred - center_gt) ** 2

    diou = iou - center_dist_sq / (enclose_len ** 2)
    return 1 - diou, iou.detach()
```
Temporal DIoU (Distance-IoU), the 1D analog of a well-known 2D bounding-box
loss:
- `inter`: the overlap length between predicted and true intervals — the
  usual "min of the ends minus max of the starts," clamped at 0 so
  non-overlapping intervals don't produce a negative "overlap."
- `union`: total length covered by either interval, counting the overlap
  only once (`sum of both lengths minus the intersection`).
- `iou = inter / union`: the plain IoU — 1.0 for a perfect match, 0 for no
  overlap at all.
- `enclose_start/end/len`: the smallest single interval that contains
  *both* the predicted and true intervals — used as a normalizer.
- `center_dist_sq`: squared distance between the two intervals' midpoints.
- `diou = iou - center_dist_sq / enclose_len²`: **penalizes predictions
  whose centers are far apart even if their plain IoU looks the same** —
  this is DIoU's whole point over plain IoU: two intervals can have
  identical overlap area but very different center alignment, and plain
  IoU can't tell them apart, while DIoU can. The loss returned is
  `1 - diou` (0 for a perfect prediction, growing as it worsens), and
  `iou.detach()` is returned *unattached from the gradient graph* — it's
  used elsewhere purely as a **soft weight** (`sigma_IoU` in the paper's
  Eq. 5), not as something to backpropagate through a second time.

```python
def compute_loss(outputs, events_per_class, level_ranges, class_names, device):
    targets = assign_targets(outputs, events_per_class, level_ranges, class_names, device)
    total_loss = torch.zeros((), device=device)
    diagnostics = {}

    for ci, c in enumerate(class_names):
        pos_focal_terms, reg_terms, neg_focal_terms = [], [], []
        n_pos_total = 0

        for level_out, tgt in zip(outputs, targets[c]):
            logits = level_out["cls_logits"][0, ci]
            pos_mask = tgt["pos_mask"]
            neg_mask = ~pos_mask
            n_pos = int(pos_mask.sum().item())
            n_pos_total += n_pos

            if n_pos > 0:
                center = level_out["center_time"][pos_mask]
                pred_left = level_out["reg"][0, 0][pos_mask]
                pred_right = level_out["reg"][0, 1][pos_mask]
                pred_start, pred_end = center - pred_left, center + pred_right
                gt_start = center - tgt["target_left"][pos_mask]
                gt_end = center + tgt["target_right"][pos_mask]

                diou, sigma_iou = diou_loss_1d(pred_start, pred_end, gt_start, gt_end)
                reg_terms.append(diou)

                pos_focal = focal_loss(logits[pos_mask], torch.ones(n_pos, device=device))
                pos_focal_terms.append(sigma_iou * pos_focal)

            if neg_mask.any():
                neg_focal = focal_loss(logits[neg_mask], torch.zeros(int(neg_mask.sum().item()), device=device))
                neg_focal_terms.append(neg_focal)
```
This is the direct implementation of the paper's Eq. 5,
`L = (1/N_pos) * sum(sigma_IoU * L_cls + L_reg) + (1/N_neg) * sum(L_cls)`,
computed independently per class (the outer `for ci, c in
enumerate(class_names)` loop), then summed:
- `logits = level_out["cls_logits"][0, ci]`: pick out just this class's
  channel from the classification output, drop the batch dimension.
- `pos_mask` / `neg_mask`: which timesteps at this level are positive vs.
  negative for this class (from the assignment step).
- For positives: reconstruct the actual predicted interval
  (`pred_start`/`pred_end`, from center ± predicted distances) and the
  actual ground-truth interval (`gt_start`/`gt_end`, from center ± the
  *target* distances computed during assignment) — these should coincide
  when the model is perfect. `diou_loss_1d` scores how close they are, and
  also returns `sigma_iou`, the plain IoU, used to **weight** the positive
  classification loss (`sigma_iou * pos_focal`) — exactly the paper's
  `sigma_IoU * L_cls` term. A prediction that's spatially very wrong gets
  a smaller classification-loss weight here — the reasoning being that its
  own boundary prediction is unreliable, so the "how confident should this
  be labeled positive" signal is scaled down accordingly.
- For negatives: no regression loss (a negative timestep isn't predicting
  any interval), just the classification loss pushing its score toward 0.

```python
        n_pos_total = max(n_pos_total, 1)
        n_neg_total = sum(t.numel() for t in neg_focal_terms) or 1

        pos_term = (torch.cat(pos_focal_terms).sum() + torch.cat(reg_terms).sum()) / n_pos_total if pos_focal_terms else torch.zeros((), device=device)
        neg_term = torch.cat(neg_focal_terms).sum() / n_neg_total if neg_focal_terms else torch.zeros((), device=device)

        class_loss = pos_term + neg_term
        total_loss = total_loss + class_loss
```
- `max(n_pos_total, 1)` and `or 1`: guard against division by zero — a
  video might have zero events of a given class, and the loss formula's
  `1/N_pos` term would be undefined otherwise.
- `torch.cat(pos_focal_terms).sum()`: all the positive-location focal-loss
  values, gathered across *every pyramid level* (not just one), summed
  together — then divided by the total positive count, giving the mean
  positive loss exactly as the paper's formula specifies (summed across
  levels, normalized once by the total count, not level-by-level).
- The final `class_loss` is this class's full Eq. 5 term; the outer loop
  adds each class's loss into one scalar `total_loss` that gets
  backpropagated through the whole network.

---

## 2.3 `src/kowshik_iae/metrics.py`

Already covered conceptually in earlier discussion — the key lines:

```python
def temporal_iou(s1, e1, s2, e2):
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = (e1 - s1) + (e2 - s2) - inter
    return inter / union if union > 0 else 0.0
```
Plain Python (not vectorized — this is called once per prediction-vs-
ground-truth pair during evaluation, not inside the training loop, so
speed matters less here).

```python
def average_precision_at_iou(predictions, ground_truths, iou_threshold):
    total_gt = sum(len(v) for v in ground_truths.values())
    if total_gt == 0:
        return float("nan")
    if len(predictions) == 0:
        return 0.0

    predictions = sorted(predictions, key=lambda p: -p[3])
    matched = {vid: [False] * len(evs) for vid, evs in ground_truths.items()}
    tp = np.zeros(len(predictions))
    fp = np.zeros(len(predictions))

    for i, (vid, s, e, _score) in enumerate(predictions):
        evs = ground_truths.get(vid, [])
        if not evs:
            fp[i] = 1
            continue
        ious = [temporal_iou(s, e, gs, ge) for gs, ge in evs]
        best_j = int(np.argmax(ious))
        if ious[best_j] >= iou_threshold and not matched[vid][best_j]:
            tp[i] = 1
            matched[vid][best_j] = True
        else:
            fp[i] = 1
```
- **`sorted(predictions, key=lambda p: -p[3])`**: sort every prediction
  (across *all* videos at once) by confidence score, descending — this is
  essential to how AP is computed: you sweep through predictions from most
  to least confident, tracking precision and recall as you go.
- **`matched`**: tracks, per video, which ground-truth events have already
  been "claimed" by an earlier (higher-scoring) prediction — a single
  ground-truth event can only count as correctly detected once, no matter
  how many predictions overlap it (otherwise a model could get free credit
  by firing 10 near-identical predictions on the same event).
- For each prediction, find the *best-overlapping* ground-truth event in
  that same video (`np.argmax(ious)`); if that overlap clears the
  threshold **and** that ground-truth hasn't already been claimed, it's a
  true positive (and gets marked claimed); otherwise it's a false
  positive — either because it doesn't overlap well enough with anything,
  or because the event it best matches was already claimed by a
  higher-scoring prediction.

```python
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / total_gt
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
```
- `np.cumsum`: running totals — after processing the first `i` predictions
  (in score order), `cum_tp[i]` and `cum_fp[i]` are the true/false positive
  counts so far.
- `recall`/`precision`: standard definitions, computed at every possible
  cutoff point (i.e., "if I only trusted the top-`i` most confident
  predictions...").
- **The envelope loop** (`for i in range(len(mpre)-2, -1, -1): mpre[i] =
  max(mpre[i], mpre[i+1])`): walks backward through the precision curve,
  replacing each point with the *maximum precision seen at that recall
  level or higher* — this is the standard PASCAL VOC "precision envelope"
  correction, which removes the wiggly, saw-tooth appearance a raw
  precision-recall curve has and produces a fair, standard AP number
  (without it, AP would be sensitive to noise in exactly where a
  false-positive happens to land in the ranking).
- The final sum is a numerical integration: at each point where recall
  actually changes value (`idx`), multiply the width of that recall step
  by the (now-enveloped) precision — this is "area under the
  precision-recall curve," which is the definition of Average Precision.

```python
def mean_average_precision(predictions, ground_truths, thresholds=IOU_THRESHOLDS):
    per_thresh = {t: average_precision_at_iou(predictions, ground_truths, t) for t in thresholds}
    valid = [v for v in per_thresh.values() if not np.isnan(v)]
    mean_ap = float(np.mean(valid)) if valid else float("nan")
    return per_thresh, mean_ap
```
Runs the whole AP computation independently at each of the 5 tIoU
thresholds, then averages — `valid` filters out any `nan` results (which
only happen if a class had zero ground-truth events at all, an edge case
guarded against earlier).

---

## 2.4 `src/kowshik_iae/decode.py`

```python
def decode_video(outputs, class_names, score_thresh=1e-3, nms_sigma=0.5, max_per_class=200):
    results = {c: [] for c in class_names}
    with torch.no_grad():
        for ci, c in enumerate(class_names):
            all_starts, all_ends, all_scores = [], [], []
            for level_out in outputs:
                scores = torch.sigmoid(level_out["cls_logits"][0, ci])
                keep = scores > score_thresh
                if not keep.any():
                    continue
                center = level_out["center_time"][keep]
                left = level_out["reg"][0, 0][keep]
                right = level_out["reg"][0, 1][keep]
                all_starts.append((center - left).numpy())
                all_ends.append((center + right).numpy())
                all_scores.append(scores[keep].numpy())
```
For each class, gather candidate detections from **every pyramid level at
once**: convert raw logits to probabilities (`sigmoid`), throw away
anything below a tiny score threshold early (`keep = scores > score_thresh`)
purely to avoid carrying tens of thousands of near-zero-score candidates
into the next step, and for whatever survives, reconstruct the actual
predicted interval from `center ± predicted distance` — exactly the same
reconstruction used inside the loss function during training.

```python
            if not all_scores:
                continue
            starts = np.concatenate(all_starts)
            ends = np.concatenate(all_ends)
            scores = np.concatenate(all_scores)

            kept_s, kept_e, kept_sc = soft_nms_1d(
                starts, ends, scores, sigma=nms_sigma, score_thresh=score_thresh, top_k=max_per_class
            )
            results[c] = list(zip(kept_s.tolist(), kept_e.tolist(), kept_sc.tolist()))
```
Concatenate candidates *across all levels* into one flat list (a real
event might get proposed by several nearby levels simultaneously — that's
expected and exactly what Soft-NMS is for), then hand them to Soft-NMS to
deduplicate before returning the final list of `(start, end, score)`
tuples for that class.

---

## 2.5 `src/kowshik_iae/nms.py`

```python
def soft_nms_1d(starts, ends, scores, sigma=0.5, score_thresh=0.001, top_k=1000):
    order = np.argsort(-scores)
    starts, ends, scores = starts[order], ends[order], scores[order]

    keep_starts, keep_ends, keep_scores = [], [], []
    while len(scores) > 0 and len(keep_scores) < top_k:
        i = np.argmax(scores)
        s_i, e_i, sc_i = starts[i], ends[i], scores[i]
        if sc_i < score_thresh:
            break
        keep_starts.append(s_i); keep_ends.append(e_i); keep_scores.append(sc_i)

        starts = np.delete(starts, i)
        ends = np.delete(ends, i)
        scores = np.delete(scores, i)
        if len(scores) == 0:
            break

        inter = np.clip(np.minimum(ends, e_i) - np.maximum(starts, s_i), 0, None)
        union = (ends - starts) + (e_i - s_i) - inter
        iou = inter / np.clip(union, 1e-6, None)
        scores = scores * np.exp(-(iou ** 2) / sigma)

    return np.array(keep_starts), np.array(keep_ends), np.array(keep_scores)
```
Classic NMS repeatedly picks the single highest-scoring remaining box and
removes/suppresses anything that overlaps it too much, on the reasoning
that heavily-overlapping detections are almost certainly duplicates of the
same real event. **Soft**-NMS's difference: instead of deleting overlapping
candidates outright, it *decays their score* proportionally to how much
they overlap (`scores * exp(-(iou²) / sigma)`) — a candidate overlapping
90% gets its score crushed almost to zero, but one overlapping only 20%
just gets slightly demoted, rather than being deleted outright even though
it might represent a second, genuinely separate nearby event. The loop:
take the current best remaining candidate, keep it, remove it from the
pool, decay everything else's score by its overlap with the just-kept box,
and repeat until either the pool is empty, `top_k` candidates have been
kept, or the best remaining score has decayed below `score_thresh`.

---

## 2.6 `src/kowshik_iae/data.py`

```python
def events_from_rows(rows, class_names=CLASS_NAMES):
    events = {c: [] for c in class_names}
    for c in class_names:
        start = None
        for i, r in enumerate(rows):
            v = int(r[c])
            if v == 1 and start is None:
                start = i
            if v == 0 and start is not None:
                events[c].append((float(start), float(i)))
                start = None
        if start is not None:
            events[c].append((float(start), float(len(rows))))
    return events
```
Converts a per-frame binary label column into a list of contiguous
`(start, end)` event intervals — a standard "run-length" scan: walk
through frames in order, remember where a run of 1s began (`start`), and
when it ends (hits a 0), record the interval and reset. The final
`if start is not None` after the loop catches the edge case where an event
is still ongoing at the very last frame of the video (never hit a
closing 0).

---

## 2.7 `scripts/train_temporal.py`

```python
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
```
Manually adds the `src/` directory to Python's module search path, so
`from kowshik_iae import data` works without installing the package —
appropriate for a small research project where a full `pip install -e .`
setup would be more ceremony than it's worth.

```python
def evaluate(model, video_ids, rows_by_video, class_names, device):
    model.eval()
    predictions = {c: [] for c in class_names}
    ground_truths = {c: {} for c in class_names}
    for vid in video_ids:
        features = data.load_features(vid)
        x = torch.from_numpy(features).unsqueeze(0).float().to(device)
        outputs = model(x)
        decoded = decode_video(outputs, class_names, score_thresh=SCORE_THRESH, nms_sigma=NMS_SIGMA)
        for c in class_names:
            predictions[c] += [(vid, s, e, sc) for s, e, sc in decoded[c]]
            ground_truths[c][vid] = [(s, e) for s, e in data.events_from_rows(rows_by_video[vid])[c]]
```
`model.eval()` switches off training-only behaviors (relevant if the model
had dropout or batch-norm; here it mainly documents intent, but is
important now and future-proofs against added regularization later). For
every validation video: run it through the model, decode its raw outputs
into `(start, end, score)` proposals, and accumulate both the predictions
*and* the true events into two big pools spanning **all** validation
videos at once — this matters because `mean_average_precision` (Part 2.3)
expects one flat, corpus-wide list, not per-video scores, since AP is
inherently a corpus-wide ranking metric.

```python
    result = {}
    for c in class_names:
        per_thresh, mean_ap = mean_average_precision(predictions[c], ground_truths[c])
        result[c] = {"per_threshold": per_thresh, "mean_ap": mean_ap}
    result["mean_ap_over_classes"] = float(
        np.mean([result[c]["mean_ap"] for c in class_names if not np.isnan(result[c]["mean_ap"])])
    )
    return result
```
Computes each class's AP independently, then averages across classes for
the single headline `val_mAP` number reported each epoch.

```python
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(train_videos))
        running_loss = 0.0
        for idx in order:
            vid = train_videos[idx]
            features = data.load_features(vid)
            x = torch.from_numpy(features).unsqueeze(0).float().to(device)
            events = data.events_from_rows(rows_by_video[vid])

            outputs = model(x)
            loss, _diag = compute_loss(outputs, events, model.level_ranges, class_names, device)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_loss = running_loss / len(train_videos)
        val_result = evaluate(model, val_videos, rows_by_video, class_names, device)
```
The training loop itself: `model.train()` re-enables training-mode
behavior at the start of each epoch (undoing `eval()` from the previous
validation pass — this toggling every epoch is why it's called explicitly
each time rather than once outside the loop). `rng.permutation(len(train_
videos))` produces a fresh random shuffle order each epoch, so the model
doesn't always see videos in the same sequence. For every video (treated
as *one full training example* — recall batch size is 1, an explicit
design choice avoiding any padding/masking complexity for
variable-length sequences): forward pass, compute this video's loss,
`zero_grad()` clears any leftover gradients from the previous step
(PyTorch accumulates gradients by default, so this is mandatory),
`backward()` computes new gradients via backpropagation, `step()` applies
the optimizer's update rule (AdamW) to the model's weights. After a full
epoch over all 40 training videos, run the full validation-set evaluation.

```python
        torch.save(model.state_dict(), os.path.join(run_dir, "checkpoint_last.pt"))
        if val_result["mean_ap_over_classes"] > best_map:
            best_map = val_result["mean_ap_over_classes"]
            torch.save(model.state_dict(), os.path.join(run_dir, "checkpoint_best.pt"))
```
`model.state_dict()` is just the model's learned weights (not the
optimizer state or anything else) as a plain dictionary — `checkpoint_
last.pt` is overwritten every epoch (always the most recent state,
useful for resuming), while `checkpoint_best.pt` is **only** overwritten
when validation performance actually improves — this is the mechanism
that protects the final saved model from the mild overfitting seen after
epoch 30 (the log clearly shows epoch 39's weights were never saved as
"best," since val mAP never beat epoch 30's number again).
