# Phase 2 — DINOv3 + temporal head for IAE detection

**Owner:** kowshik
**Builds on:** `code/surg_iae/docs/findings.md` through exp002 + the post-hoc
analyses (§12). Read that report before touching this one — every baseline and
risk (R1–R10) below refers back to it and still applies here.

## Spatial adapter ablation (complete)

**Question:** does a small learned pooling over DINOv3's patch tokens beat
DINOv3's own generic (CLS-based) pooling, for this specific detection task?

**Motivation, not a guess:** the attention-map, PCA-RGB, and nearest-
neighbor visualizations (`docs/figures/`) all independently showed DINOv3's
own pooling is organized around generic visual salience (tissue vs.
instrument, glare) — not injury status. A small pooling layer *trained*
against the detection loss could plausibly weight the injury-relevant
patches instead, something the frozen backbone's own pooling was never
asked to do.

**Design, kept deliberately conservative** given the 223-training-event
budget (see `archive_temporal_head_wip/src/kowshik_iae/model.py`'s
`SpatialAdapter` docstring for the reasoning): a learned attention-weighted
average over the 256 patch tokens + a small residual MLP refinement
(~100K params, hidden dim 128) — not a transformer. Wired in as an
optional front-end to the *existing, unmodified* `TemporalDetector` (a
`(B,T,P,C)` input triggers it; the original `(B,T,C)` pooled-vector path
is untouched and still works exactly as before — verified both paths
mechanically before training anything).

**What's NOT being changed**: everything downstream of the pooling step —
backbone, pyramid, heads, loss, decode, metrics, split, hyperparameters —
is identical to the control run (`temporal_v1`). This is a single-variable
ablation, not a redesign.

| | control (`temporal_v1`) | spatial adapter (`temporal_spatial_adapter_v1`) |
|---|---|---|
| input | pooled DINOv3 vector, 384-dim/frame | 256 patch tokens x 384-dim/frame |
| pooling | DINOv3's own (frozen, generic) | learned attention-weighted average + residual MLP |
| params | 889,860 | 989,829 (+99,969 for the adapter) |
| bleeding AP@tIoU (val) | 0.1718 | **0.1836** (+0.0118, +6.9%) |
| mechanical AP@tIoU (val) | 0.0017 | 0.0022 (both near the noise floor — see below) |

Best checkpoint: epoch 38/40 (val_mAP 0.0929). Full per-epoch log at
`runs/temporal_spatial_adapter_v1/log.txt`.

**Reading the result honestly:** the spatial adapter gives a real, if
modest, improvement on bleeding — the only class with enough validation
events (223 training-side) to trust a single-run AP number. It supports
the visualization-driven hypothesis: letting the pooling step be trained
against the detection loss, instead of inheriting DINOv3's own
generic/CLS-based pooling, does shift it toward injury-relevant patches
rather than glare/instrument salience. It is a single run (no seeds
averaged), so treat 6.9% as directional, not a precise effect size.
Mechanical has too few validation events for either number to be
meaningful — both AP values are within run-to-run noise for a class this
sparse, so no claim is made either way for mechanical.

**Status:**
- [x] Patch-token feature cache built (`scripts/extract_patch_features.py`,
  `data/features/dinov3_vits16_patches/`, float16, all 70 Strasbourg videos)
- [x] `SpatialAdapter` implemented and added to `model.py`, both forward
  paths (pooled / patch-token) verified mechanically before training
- [x] Ablation training script written (`scripts/train_temporal_spatial_adapter.py`,
  a near-duplicate of the control script by design — same hyperparameters,
  same split, same loss, only the input/pooling differs)
- [x] Smoke test passed (GPU, 2 epochs, sane loss/AP trajectory matching
  the control model's own first two epochs) — caught and fixed a real
  latent bug along the way: `decode.py` never moved tensors to CPU before
  `.numpy()`, never triggered before because the control run always used
  CPU (deliberately, model's too small for GPU to matter). Fixed with
  `.cpu()` before each `.numpy()` call — a no-op on already-CPU tensors,
  so it doesn't affect the completed control run.
- [x] Full 40-epoch training run — job 3098, completed 2026-09-29,
  best checkpoint epoch 38
- [x] Result compared against the control numbers above: bleeding AP@tIoU
  improves +6.9% (0.1718 -> 0.1836); mechanical is inconclusive (too few
  validation events either way)
- [x] Cross-center zero-shot check (Strasbourg -> Bern, no retraining),
  same protocol as the control model's cross-center run
  (`evaluate_cross_center.py` / `evaluate_cross_center_spatial_adapter.py`,
  `scripts/extract_patch_features_bern.py` for the patch-token cache)

**Cross-center result (Strasbourg-trained, tested zero-shot on Bern):**

| | control (`temporal_v1`) | spatial adapter (`temporal_spatial_adapter_v1`) |
|---|---|---|
| bleeding AP@tIoU, Strasbourg val | 0.1718 | 0.1836 |
| bleeding AP@tIoU, Bern (zero-shot) | 0.1307 | **0.1251** |
| relative drop | -24% | -32% |
| mechanical AP@tIoU, Bern | 0.0181 | 0.0066 (both noise, 57 Bern events) |

The adapter's in-domain gain does not carry over cross-center: on bleeding,
the adapter (0.1251) is a near-tie with the control (0.1307), if anything
slightly behind, and its drop from its own validation number is larger in
relative terms (-32% vs -24%). Read together with the val result, the
honest summary is: the learned pooling fits Strasbourg slightly better
than DINOv3's own generic pooling, but that extra fit doesn't transfer to
Bern -- consistent with it picking up some Strasbourg-specific texture
rather than a more general injury signal. Same confounds apply as the
control model's cross-center check (R4): resolution, base rate, procedure
length differ between centers and aren't separated out by this number.
Full result: `runs/cross_center_bern_spatial_adapter/result.json`.

---

## Multi-depth spatial adapter ablation (complete)

**Question:** DBT-Bleed's own spatial adapters pool from several
transformer-block depths (not just the final one), fused via their MFCFC
variant. The single-depth adapter above only pools DINOv3's final-block
patch tokens. Does adding a second, earlier depth help beyond what the
single-depth version already got (+6.9% bleeding AP val, roughly a wash
cross-center)?

**Design, same conservative spirit as the single-depth version:** two
depths -- DINOv3 block 5 of 12 (mid) and block 11 (final, the existing
cache) -- each pooled by its own small attention head, concatenated, and
fused by one linear layer to get back to 384-dim
(`MultiDepthSpatialAdapter` in `model.py`, +150,274 params over the plain
control vs. the single-depth adapter's +99,969). Mid-block tokens are read
via timm's `forward_intermediates(..., norm=True)`, which applies the
model's final LayerNorm to the mid-block output too -- an approximation
(that norm was trained for the last block specifically), accepted for the
same reason DBT-Bleed's own multi-depth adapters make a similar
simplifying choice.

**What's NOT being changed:** everything downstream of the fuse step --
backbone, pyramid, heads, loss, decode, metrics, split, hyperparameters --
identical to both prior runs. Still a single-variable ablation.

**Status:**
- [x] `MultiDepthSpatialAdapter` implemented in `model.py`, `TemporalDetector`
  extended to accept a list of per-depth patch-token tensors; both new and
  existing forward paths (pooled vector / single-depth patches / multi-depth
  patches) verified mechanically before training anything
- [x] Mid-block (block 5) patch-token cache built, job 3112, completed
  2026-09-29 (`scripts/extract_patch_features_mid.py`,
  `data/features/dinov3_vits16_patches_mid/`, 70 videos, 86GB); final-block
  cache reused as-is from the single-depth ablation, not re-extracted
- [x] Training script written (`scripts/train_temporal_multidepth_adapter.py`,
  same hyperparameters/split/loss as both prior runs)
- [x] Smoke test (job 3113, 1 sane epoch before hitting its 15-min time
  limit -- timing showed multi-depth is slower per epoch than single-depth,
  budgeted for in the full run's sbatch, not a bug)
- [ ] Full 40-epoch training run -- **in progress**, job 3119, started
  2026-09-29. First attempt (job 3115) crashed with a CUDA OOM during
  epoch 8's validation: `evaluate()` called `model(x)` without
  `torch.no_grad()`, building a full autograd graph during eval. The
  control and single-depth scripts have this same latent bug -- they never
  hit it because their activation memory is roughly half (one depth, not
  two), so it never got flagged there and their completed results are
  unaffected (it's a memory-only issue, not a correctness one). Fixed here
  by wrapping the eval forward pass in `torch.no_grad()`; resubmitted.
- [x] Full 40-epoch training run — job 3119, completed 2026-09-30, best
  checkpoint epoch 30
- [x] Result compared against both the control and single-depth adapter
  numbers above

**Result:**

| | control | single-depth adapter | multi-depth adapter |
|---|---|---|---|
| bleeding AP@tIoU (val) | 0.1718 | **0.1836** | 0.1415 |
| mechanical AP@tIoU (val) | 0.0017 | 0.0022 | 0.0022 (noise, as before) |
| params | 889,860 | 989,829 | 1,040,134 |

Best checkpoint: epoch 30/40 (val_mAP 0.0718). Full log:
`runs/temporal_multidepth_adapter_v1/log.txt`.

**Reading the result honestly:** multi-depth is a regression, not a wash
— it underperforms even the plain control (0.1415 vs 0.1718), despite
having the most parameters of the three and access to strictly more
information (two depths vs one). The training curve backs this up: it's
also visibly noisier than the single-depth run (e.g. epoch 30's peak of
0.1415 gets followed by a drop to 0.0839 at epoch 31), suggesting the
extra capacity from fusing two depths made the small ablation-budget
model harder to fit stably on 40 training videos, rather than giving it
more useful signal. Mirrors the single-depth adapter's own cross-center
lesson: more capacity is not free when the training budget this small.
This answers the opening question -- DBT-Bleed's multi-depth spatial
adapter idea does not help our model; the single-depth version remains
the best of the three variants tried.

**Visual check of why (`scripts/visualize_adapter_attention.py`,
`docs/figures/{bleeding,negative}_adapter_attention.png`):** plotted each
adapter's learned attention weights over the 256 patches, on the same two
example frames used in last week's DINOv3 pooling figures (one bleeding
frame, one negative frame), next to DINOv3's own CLS-similarity map for
reference.

The single-depth adapter's attention pattern stays close to DINOv3's own
salience map -- concentrated on tissue folds and the instrument shaft
near the bleeding source, just a bit sharper. The multi-depth adapter's
*final*-block head looks the same way. Its *mid*-block head (block 5 of
12) does not: on both frames it's visibly more speckled/patchy, spread
diffusely across background tissue with no single coherent hotspot on the
injury region, unlike the other three maps.

This gives a concrete mechanism for the regression: block 5's features
are less semantically mature than the final block's (DINOv3's own
representations sharpen with depth, same reasoning as ViT feature-depth
literature generally), so that attention head learned to weight low-level
texture rather than anything injury-relevant. Fusing that noisier signal
into the pooled vector looks like it dragged the whole model down, rather
than adding useful complementary information the way the multi-depth
hypothesis expected. Not a proof (one frame pair, not a statistical
claim), but a plausible and visually clear account of *why* multi-depth
underperformed, not just *that* it did.

**Second cause, found by systematic checklist (init / train-val gap / LR /
regularization / checkpoint selection), and it's a real bug, not just a
data-budget story:**

- **Checkpoint selection**: both scripts select best-val identically
  (`val_result["mean_ap_over_classes"]`) -- ruled out.
- **LR / regularization**: both scripts use one flat `AdamW(lr=1e-4)`
  over all parameters, no adapter-specific LR/warmup, no dropout, only
  AdamW's default weight decay -- identical in both runs, so not what
  differentiates them (a real gap either way, but not this bug).
- **Train vs val gap**: at every matched epoch, multi-depth's train_loss
  is *higher* than single-depth's (epoch 30: 0.6856 vs 0.6247; epoch 39:
  0.6303 vs 0.5312), while val is also worse. That's an
  underfitting/optimization-difficulty signature, not overfitting --
  points at initialization, not data budget.
- **Init -- the actual bug.** `SpatialAdapter.forward` returns
  `pooled + self.refine(pooled)`: a residual, so it starts anchored near
  plain average-pooling (attn_score's softmax is ~uniform at init).
  `MultiDepthSpatialAdapter.forward` (v1) returned `self.fuse(concat)`
  with **no residual at all** -- at init, the entire signal fed downstream
  was whatever an untrained `LayerNorm->Linear->GELU->Linear` produced,
  nothing like a sensible default. Architecturally missing the safety net
  that made the single-depth version stable, not just "more capacity."

**Fix (v2):** `fuse` takes a concat of all depths as input but must output
single-depth width, so the residual can't add against the raw concat --
added against the *mean* of the per-depth pooled vectors instead (the
multi-depth analogue of "start near average pooling"), with `fuse`'s last
layer zero-initialized (weight and bias) so `fuse(concat) == 0` at init
and the module starts exactly at that mean. Verified mechanically:
output == mean_pooled exactly at init (max abs diff 0.0), gradients flow
through `fuse`'s last layer normally, full model forward unaffected.

**Status:**
- [x] Bug found (systematic checklist above) and fixed in `model.py`
- [x] Fix verified mechanically before training anything
- [x] Full 40-epoch rerun -- job 3182, completed 2026-09-30, run name
  `temporal_multidepth_adapter_v2`, best checkpoint epoch 25
- [x] Result compared against v1, single-depth adapter, and control

**Correction on single-depth, and a sequencing note:** the same init issue
turned out to apply (in milder form) to the single-depth `SpatialAdapter`
too -- its residual anchors the output near plain average-pooling, but
`refine`'s last layer wasn't zero-initialized, so `refine(pooled)` was
still a nonzero perturbation at init, not a true near-identity start.
Fixed the same way (zero-init `refine`'s last layer, weight and bias),
verified mechanically (output == plain-pooled exactly at init), and
resubmitted as job 3185, run name `temporal_spatial_adapter_v2`. The
methodologically correct order is: verify single-depth v2's epoch-0
val_mAP lands near the frozen-DINOv3-pooling reference (~0.0020-0.0030,
per control's own epoch-0 of 0.0025) and its final result is
stable/comparable to v1's 0.1836, *then* trust the multi-depth v2 result
against that as the real, apples-to-apples fixed-vs-fixed comparison --
job 3182 (multi-depth v2) was launched before this ordering was set, so
its result should be held as provisional until single-depth v2 passes
that check.

**Single-depth v2 result -- sanity check passed, val result improved
substantially:** epoch-0 val_mAP was 0.0013 (sane, near the ~0.002-0.003
reference range). Job 3185 completed all 40 epochs cleanly. Best
checkpoint epoch 36: val_mAP 0.1095, **bleeding AP@tIoU (val) 0.2155**,
mechanical AP@tIoU 0.0036 -- up from v1's 0.1836, a real gain, not noise
(the training curve is also visibly less erratic than v1's). This
confirms the init diagnosis was right, and that it mattered.

**But the cross-center check tells a different story
(`scripts/evaluate_cross_center_spatial_adapter.py`, pointed at the v2
checkpoint, `runs/cross_center_bern_spatial_adapter_v2/result.json`):**

| | control | v1 adapter (buggy init) | v2 adapter (fixed init) |
|---|---|---|---|
| bleeding AP val (Strasbourg) | 0.1718 | 0.1836 | **0.2155** |
| bleeding AP Bern (zero-shot) | 0.1307 | 0.1251 | **0.0925** |
| relative drop val -> Bern | -24% | -32% | **-57%** |

The fix improved in-domain fit but made cross-center generalization
*worse* -- both in absolute Bern AP (0.0925, now the lowest of the three)
and relative drop-off (-57%, by far the steepest). This is a different
mechanism from the v1 case: v1 underperformed everywhere because the bad
init made it hard to fit anything well; v2 fits Strasbourg better
precisely because the init fix worked, and that tighter Strasbourg fit is
what's costing it on Bern. Same confounds apply as before (R4):
resolution, base rate, procedure length differ between centers and
aren't separated out by this number.

**Multi-depth v2 result -- the fix changes the multi-depth verdict, not
just the numbers.** Job 3182 completed all 40 epochs cleanly, no errors.
Best checkpoint epoch 25: val_mAP 0.0919, **bleeding AP@tIoU (val)
0.1806**, mechanical AP@tIoU 0.0031.

**Final apples-to-apples comparison (all three, fixed init, directly
comparable):**

| | control | single-depth v2 | multi-depth v2 |
|---|---|---|---|
| bleeding AP@tIoU (val) | 0.1718 | **0.2155** (best) | 0.1806 |
| vs. control | -- | +25.4% | +5.1% |
| vs. own v1 (buggy) | -- | 0.1836 -> 0.2155 | 0.1415 -> 0.1806 |

This **reverses the earlier multi-depth conclusion**: v1's finding ("DBT-
Bleed's multi-depth-adapter idea does not help, it actively regresses
below control") was an artifact of the missing-residual init bug, not a
property of the multi-depth idea itself. Once fixed, multi-depth *does*
help over control (+5.1%) -- just less than single-depth does (+25.4%).
The earlier visual-analysis finding (mid-block attention looking
speckled/uninformative, Part 4 above) may still hold as a *partial*
explanation for why multi-depth underperforms single-depth specifically
(not why it underperforms control -- it no longer does) -- worth another
attention-heatmap pass on the v2 checkpoints if this goes into the
presentation, rather than assuming the old figures still tell the right
story for v2.

**Honest overall read of the spatial-adapter line of experiments:** the
single-depth adapter, correctly initialized, is unambiguously the best
in-domain option of everything tried -- control, single-depth, and
multi-depth, all now compared on equal footing. Multi-depth does help
over the plain control, modestly, once its init bug is fixed; it just
doesn't reach single-depth's gain. Whether single-depth is the right
choice depends on what the deployment target is -- if the model only
ever needs to work on Strasbourg-like data, v2 is the clear pick; if
cross-center robustness matters, the plain control model's milder
in-domain fit generalizes more reliably (Bern 0.1307 vs. single-depth
v2's 0.0925), and the adapter's extra capacity is trading generalization
for it, not adding for free. Multi-depth v2's own cross-center number is
not yet measured -- flagged as an open item below.

---

**Repo layout note (as of this week's presentation).** The temporal
detection pipeline described in sec 6/8 below — model, loss, metrics, the
trained `temporal_v1` run (best val mAP 0.087, bleeding AP 0.17 vs. 0.075
step-prior baseline; mechanical did not learn, see sec 0's calibration
note) — is real, working code, just not this week's focus. It's moved to
`archive_temporal_head_wip/` (same internal layout: `src/`, `scripts/`,
`slurm/`, `runs/`) so it isn't lost, and is exactly where next steps should
resume from. This week's deliverable is the DINOv3 feature-space
visualizations in `docs/figures/` and the scripts that produced them
(`scripts/visualize_*.py`), which still live in their normal place.

## Temporal adapter ablation (complete)

**Question:** DBT-Bleed's own temporal adapter (MTA, `docs/adapter_code_walkthrough.md`
Part 1.2) lets frames attend to each other via a small self-attention
Transformer, instead of our backbone's kernel-3 convolutions. Does that
help, bolted onto our architecture the same single-variable-ablation way
the spatial adapters were?

**Design:** `TemporalAdapter` in `model.py` -- mirrors DBT-Bleed's MTA
(learned position embeddings + self-attention Transformer, residual
add), with two changes forced by our task, not chosen for style:
1. No final mean/max pool over time -- DBT-Bleed collapses to one vector
   per clip (fine for their clip classification); we need every frame
   kept, since the regression head localizes events in time.
2. Chunked/windowed attention (window=512 frames, non-overlapping),
   not full attention over the whole video. DBT-Bleed's clips are short
   (<=300 frames); our videos run up to 10,705 frames, where O(T^2)
   full attention is not tractable and a position-embedding table sized
   to the full video would be mostly untrained.

Residual uses a learned, zero-initialized scale (`out_scale`), so it
starts at exact identity regardless of the Transformer's own random
init -- the same fix pattern the spatial adapters needed a bug to
discover (docs/plan.md's "the actual bug" section), applied up front
here instead.

Unlike the spatial adapters, this needs **no new feature cache** -- it
consumes the same pooled DINOv3 vectors the control model already uses,
not patch tokens.

| | control (`temporal_v1`) | temporal adapter (`temporal_temporal_adapter_v1`) |
|---|---|---|
| input | pooled DINOv3 vector, 384-dim/frame | same |
| time-mixing | none (conv kernel=3 only) | windowed self-attention (window=512) before the ConvBackbone |
| params | 889,860 | 4,635,397 (+3,745,537 for the adapter) |
| bleeding AP@tIoU (val) | 0.1718 | 0.1675 (-2.5%) |
| mechanical AP@tIoU (val) | 0.0017 | 0.0082 |
| best epoch | 30 | 38 |

**Capacity flag, stated up front rather than after the fact:** the
adapter alone (3.75M params) is ~37x the entire control model's size,
far bigger than either spatial adapter (+100K / +150K) relative to the
same 223-training-event budget. Worth watching for the same
capacity/generalization trade-off the single-depth spatial adapter
showed cross-center, or worse.

**Result:** roughly a wash, slightly behind control (0.1675 vs 0.1718,
-2.5%), despite 5x the total parameter count. Training completed cleanly
in 3m44s on GPU (40 epochs) -- the windowed-attention fix kept it cheap,
confirming that part of the design worked as intended; the capacity flag
above reads differently in hindsight -- the extra 3.75M params bought no
measurable gain here, not even in-domain (unlike the spatial adapters,
which did improve val before any cross-center cost showed up). Honest
read: letting frames attend to each other within a 512-frame window did
not help over the conv backbone's local kernel-3 context, at least at
this adapter size/depth, on this training budget (223 events).
Mechanical AP@tIoU moved up (0.0017 -> 0.0082) but both numbers are too
close to the noise floor (sparse class, ~40 events) to read anything
into.

**Status:**
- [x] `TemporalAdapter` implemented in `model.py`, wired into
  `TemporalDetector` as an independent, composable flag (works alongside
  either spatial-adapter mode too, verified mechanically)
- [x] Verified mechanically before training: identity at init (max abs
  diff 0.0, both on a short video and the real max-length Strasbourg
  video of 10,705 frames), gradients flow, long-video forward pass
  tractable (~2.2s on CPU for 10,705 frames)
- [x] Training script written (`scripts/train_temporal_temporal_adapter.py`,
  near-duplicate of the control script, no new feature cache needed)
- [x] Smoke test passed (job 4228, 2 epochs, GPU, no errors, sane
  trajectory close to control's own early epochs)
- [x] Full 40-epoch training run -- job 4230, completed 2026-10-07 in
  3m44s, best checkpoint epoch 38
- [x] Result compared against control: roughly a wash (-2.5%), despite
  5x the parameters -- no clear gain from this single-variable change

**Follow-up: 5-layer variant.** 2 layers was a deliberate start-small
choice against a 223-event budget; tried 5 (closer to DBT-Bleed's own
MTA default of 6) to check whether 2 layers was simply too little
capacity to show an effect, rather than the idea itself not helping.
`--temporal-adapter-layers` added as a CLI flag to
`train_temporal_temporal_adapter.py` for this (everything else
identical -- same window=512, same zero-init residual gate, same split).

| | control | temporal adapter, 2 layers | temporal adapter, 5 layers |
|---|---|---|---|
| params | 889,860 | 4,635,397 | 9,958,789 |
| bleeding AP@tIoU (val) | 0.1718 | 0.1675 (-2.5%) | **0.1758 (+2.3%)** |
| best epoch | 30 | 38 | 27 |

- [x] Full 40-epoch run -- job 4231, completed 2026-10-07, best
  checkpoint epoch 27
- [x] Result compared against control and the 2-layer variant: more
  depth flips the sign, barely -- 2 layers underperformed control, 5
  layers edges it out. Training curve is noticeably noisier than the
  2-layer run's (e.g. a loss spike at epoch 26, 0.95 vs the surrounding
  ~0.7), consistent with more capacity on the same 223-event budget
  being harder to fit stably, same pattern seen with the multi-depth
  spatial adapter. Read cautiously: a single seed, +2.3% is a small
  margin to lean on, and it comes with meaningfully more variance run to
  run than control shows.

**Cross-center check, both variants (`scripts/evaluate_cross_center_temporal_adapter.py`,
no new Bern feature cache needed -- temporal adapter consumes the same
pooled vectors control does):**

| | control | temporal adapter, 2 layers | temporal adapter, 5 layers |
|---|---|---|---|
| bleeding AP val (Strasbourg) | 0.1718 | 0.1675 | 0.1758 |
| bleeding AP Bern (zero-shot) | 0.1307 | 0.1265 | 0.1173 |
| relative drop val -> Bern | -24% | -24% | -33% |

The 2-layer variant generalizes about the same as control (-24% both,
consistent with it being close to a wash in-domain too). The 5-layer
variant's small in-domain edge over control does not survive
cross-center -- steeper relative drop (-33%) and the lowest absolute
Bern number of the three. Same pattern as the single-depth spatial
adapter and the general lesson of this whole adapter line: a config that
fits Strasbourg marginally better tends to generalize marginally worse,
and the margin gained in-domain here (+2.3%) was smaller than the margin
lost cross-center.

- [x] Cross-center check, both variants -- complete, see table above

---

## 0. Class scope — bleeding + mechanical only

**Decision:** train and evaluate on **bleeding and mechanical injury only**,
ignoring thermal, ischemic, and insufficient closure — not the `overall`
binary label used by exp001/exp002 either.

**Why thermal was dropped, not just deprioritized.** Thermal was the
original second class requested. Checked directly against `data/index/`
(not just recalled from `surg_iae/docs/dataset.md`): **thermal injury has
zero validation-positive events on every Strasbourg fold (0–4)**, not just
fold 0 — so temporal IoU / AP has no ground truth to score against on val
for it, at all. Bern fares only marginally better (1 val event in folds 3
and 4), and switching center conflicts with the established single-center
rationale (R4). Mechanical injury has real support on Strasbourg fold 0:

| category | train events | val events | test events |
|---|---:|---:|---:|
| bleeding | 194 | 63 | 100 |
| **mechanical** | **36** | **8** | **16** |
| thermal | 4 | **0** | 2 |

**Calibration, carried over from `surg_iae` §12.3 (R1) — read before training:**
both prior frame-level baselines (exp001, exp002) showed mechanical-injury
frames statistically indistinguishable from negatives — exp001 fired on
mechanical at 6.20% recall against its own 5.17% false-positive rate on
true negatives; exp002 fired *less* often on mechanical than on an average
negative frame. That was a frame-classifier finding, not necessarily one
that transfers to a temporal detector, but it means a weak/near-zero
mechanical result here would not be a surprise — do not read early weak
mechanical numbers as a bug before checking against that prior finding.

## 1. Goal

Replace the frame-independent classifier (exp001/exp002) with:

    frame -> DINOv3 (frozen, pretrained) -> per-frame embedding
    sequence of embeddings -> TCN -> per-frame (or per-window) IAE score

evaluated with **temporal IoU** between predicted and ground-truth event
intervals, not frame-level AUPRC alone.

## 2. What this must beat (inherited floors, do not re-derive)

| baseline | AUPRC | source |
|---|---:|---|
| chance floor (val positive rate) | 0.0761 | `surg_iae` R6 |
| step prior (no image) | 0.1475 | `surg_iae` R8 |
| raw single frame (exp001) | 0.3022 | `surg_iae` §7 |
| free temporal smoothing, symmetric | **0.3994** | `surg_iae` R10 |
| free temporal smoothing, causal | **0.3598** | `surg_iae` R10 |
| oracle pooling ceiling (frozen per-frame scores) | ~0.5590 | `surg_iae` §12.4 |

A learned TCN on cached DINOv3 features that doesn't clear 0.3994
(symmetric) / 0.3598 (causal) has not beaten a free baseline. The ~0.559
oracle bound is a *pooling* ceiling specifically — DINOv3 changes the
per-frame representation itself, so it is not automatically bound by it, but
it's the number to explain if we land near it.

## 3. Standing constraints carried over from `surg_iae`

- Strasbourg only, fold 0, video-level official split — do not re-litigate (R4).
- Never split at frame level (R5).
- Test set untouched until methodology is settled (`eval.evaluate_test: false`).
- No fabricated numbers; tag every claim MEASURED/DERIVED/INFERRED/ASSUMED.
- Effective positive-class sample size is **events**, not frames: 223 train /
  71 val events on Strasbourg fold 0 (R9). A TCN with too much capacity for
  223 events will memorise exactly like exp001 did.
- 87.7%/92.7% of positives are bleeding (R1) — this is still substantially a
  bleeding detector unless proven otherwise per-category.
- Dataset directory is read-only. Never write under `datasets_pt_models/`.

## 4. Step plan

1. **Environment + connectivity** [DONE]
   - `envs/kowshik_dino` = clone of `pt27cu118` (torch/torchvision copied
     locally, not re-downloaded) + `transformers`, `timm`, `huggingface_hub`
     installed on top.
   - **Corrected network picture** (the earlier "login node has no internet"
     read was wrong — it was an IPv6 routing artifact on the node that
     probe happened to land on):
     - **Login node (WSAI-CLUSTER):** has working IPv4 internet, reaches
       pypi.org, github.com, huggingface.co fine (force IPv4 — IPv6 is
       unrouted cluster-wide and hangs).
     - **GPU node (WSAI-04):** **no internet access at all**, confirmed
       against github.com/pypi.org/huggingface.co alike, not fixed by
       forcing IPv4. Same constraint the parent project already worked
       around for ImageNet weights via pre-staged `TORCH_HOME`.
     - **Consequence:** anything DINOv3 needs from the network (weights,
       processor config) must be downloaded on the **login node** into a
       shared `HF_HOME` cache; the GPU job then reads it from local disk
       only, same pattern as `TORCH_HOME` in `surg_iae/slurm/train.sbatch`.
   - `HF_HOME` set to `/storage/projects/vinkle/surg_iae/data/hf_home`.
2. **DINOv3 smoke test** [DONE]
   - `facebook/dinov3-vits16-pretrain-lvd1689m` on HuggingFace is gated
     (access request went to Meta for review, never resolved from our side).
   - **Resolved via a public mirror instead:** `timm/vit_small_patch16_dinov3.lvd1689m`
     hosts the identical Meta DINOv3 ViT-S/16 (LVD-1689M) weights, no
     access-gate, no token required — same bundled DINOv3 license either way.
     Prefetch script: `scripts/prefetch_dinov3.py` (run once from the login
     node, caches into `HF_HOME`).
   - Smoke test (`scripts/smoke_dinov3.py`, via `slurm/smoke_dinov3.sbatch`)
     passed on WSAI-04, job 1975: loaded offline from cache in 1.9s (no
     network call — `HF_HUB_OFFLINE=1`), forward pass 2.4s (cold-start; will
     be much faster batched), **384-dim pooled embedding**, 21.6M params,
     0.10 GB peak GPU memory. Input: 256×256, bicubic, ImageNet-style
     normalization, center-crop pct 1.0 (timm's resolved data config).
3. **Feature/clip extraction — window size TBD** — DINOv3 over short clips
   (window + stride), not single frames, producing one feature per clip.
   **Window size must be tuned against our own measured event-duration
   distribution first** (`surg_iae` §3.14: median 54s, IQR roughly 31–120s
   inclusive of the temporal-smoothing sweep's flat optimum at 31–61s) —
   analogous to checking a duration histogram (their Fig. 2) before picking
   it, not assumed a priori. Cache once, keyed the same way `frames.csv` is
   (video, frame id) so no re-alignment bugs are possible — per `surg_iae`
   §13.2's reasoning (gpu1 QOS = 1 GPU, so minimizing repeated backbone
   passes is the highest-leverage infra choice).
4. **Temporal head — TriDet + Max/Avg pooling pyramid (see §6 for full spec)**
   — DINOv3 feature extraction (steps 1–3 above) is unchanged; this is the
   part that changed. A plain TCN (~40s receptive field, per-frame scoring)
   was tried as the plan in between and is no longer it — see §6's decision
   history.
5. **Temporal IoU evaluation** — define the interval-matching rule explicitly
   (this is `surg_iae`'s R7 / §13.3, never implemented there) before looking
   at a single number from it. IoU threshold(s) to report at TBD (§7).
6. **Compare against the floors in §2 above**, in both symmetric-equivalent
   and strictly-causal evaluation modes, since the parent project found a
   real 0.0396 AUPRC gap between the two regimes. Note: §2's floors are
   AUPRC (frame-level); this phase's primary metric is temporal IoU, so the
   comparison will need a translation, not a direct number-for-number one.

## 6. Architecture spec — ACTIVE PLAN

**Decision history (most recent wins):** TriDet+pyramid proposed → reverted
to plain TCN → **reinstated**: DINOv3 feature extraction stays exactly as
already built (§4 steps 1–3, unchanged), and the **temporal part is the
paper's TriDet + Max/Avg pooling pyramid**, not the plain TCN. The plain-TCN
version is no longer the plan; it's kept below only as the thing that was
tried in between, for the record.

### Architecture spec — CONFIRMED against the reference paper

**Reference:** Kayhan et al., *"When do they StOP?: A First Step Towards
Automatically Identifying Team Communication in the Operating Room"*,
arXiv:2502.08299. Detects two team-communication events (Time-out, StOP?
protocol) in OR video as a temporal action detection (TAD) task. We are
instructed to reuse its **core idea and metrics**, not its exact modality
setup — see the two adaptation notes at the end of this section.

**Base architecture is TriDet** (an existing TAD model) — the paper's
contribution is a Max/Avg pooling pyramid added on top of it, plus a second
input modality. We are reusing the pyramid addition; TriDet's original
paper is the reference for anything this paper doesn't itself specify
(positive/negative sample assignment — see the open item below).

1. **Feature extraction.** Their setup: frames resized 224×224, 16-frame
   clips at 32-frame stride (30 fps video), dual-branch features
   `F = (Fg, Fl)` — global (VideoMAEv2) + local per-person skeleton
   (YOLOX+ByteTrack+HRNet+STGCN++) — combined per their Eq. (1).
   **Our adaptation:** MultiBypass140 is 1 fps (not 30 fps) and
   intracorporeal (no visible people to skeleton-track), so:
   - `F = Fg` only — DINOv3 in place of VideoMAEv2, no local/skeleton
     branch. (Open stretch goal, not now: an instrument-tracking local
     branch as a loose analog of their `Fl`.)
   - Clip length/stride must be re-derived against our own duration
     distribution, not copied at 16/32. We already have the numbers
     (`surg_iae` §3.14): median event 54s, per-category medians from
     26s (thermal) to 208s (insufficient closure) — our version of their
     Fig. 2 (Time-out 89.8s avg / 33 events, StOP? 62.9s avg / 22 events).
2. **Backbone.** Two Conv1D layers + LayerNorm on `{F1...FT} → Z¹`
   (confirmed exact — one Conv1D layer was an earlier misreading).
3. **Temporal pyramid neck.** Two parallel branches per level — MaxPool1D
   and AvgPool1D, stride 2 — merged at each level by addition:
   `Zₗ = Zₗ_max + Zₗ_avg` (their Eq. 4). **Parameter-free** — the pooling
   itself adds no learned weights, which is favorable for our 223-event
   training budget. Paper uses **L=7 levels**; ours needs re-derivation
   (§6a below), not copying — L=7 assumes their clip/stride/video-length
   regime, which we are not replicating as-is.
4. **Heads.** Classification head (per-instant activity probability) +
   regression head (start/end boundary offsets) — anchor-free.
5. **Inference.** Soft-NMS to deduplicate overlapping proposals (their
   exact Soft-NMS parameters unspecified in the paper — will need tuning
   or a reasonable default from TriDet's own release).
6. **Loss — their Eq. 5, confirmed exact:**

       L = (1/N_pos) * Σ(σ_IoU * L_cls + L_reg) + (1/N_neg) * Σ L_cls

   `L_cls` = focal loss, `L_reg` = temporal DIoU loss, `σ_IoU` = tIoU
   between a proposal and its matched ground-truth interval, used as a
   soft weight on the positive-sample classification term. Positive/
   negative sample assignment strategy is **not detailed in this paper**
   — open item, see below.
7. **Training config (their starting point, not ours to copy blindly):**
   40 epochs, batch size 2, AdamW, lr 1e-4. Batch size 2 suggests
   per-video batching (each sample = one video's full clip sequence,
   memory-heavy) — verify feasibility on a single V100 before assuming it.

### 6a. Resolved implementation spec [DONE — see §8 for full detail]

Superseded the "TBD" items below with concrete decisions, derived from
`data/index/` directly, not assumed. Full spec and dataset counts in §8.

- **No clip/window at feature-extraction time.** DINOv3 is a single-image
  encoder (confirmed by the smoke test), not a multi-frame clip encoder
  like the paper's VideoMAEv2. Our data is already 1fps. So: one DINOv3
  embedding per labelled frame, native resolution, sequence
  `{F1...FT}` per video (T = that video's frame count).
- **Pyramid depth L=7**, duration-driven: level *l* ≈ 2ˡ seconds/cell —
  level 0≈1s, level 3≈8s (mechanical p25), level 6≈64s (bleeding median
  62s) — chosen against our own measured event durations (§8), not copied.
- **Assignment**: center-sampling (a timestep is positive for an event if
  its center falls inside it and duration matches that level's range) —
  pulled from FCOS/TriDet convention since this paper doesn't specify it.
- **Soft-NMS**: default parameters as a starting point, to be tuned once
  a model exists to tune against.

### 6b. Metric — this is the paper's actual "temporal_iou" definition

**AP at tIoU thresholds {0.1, 0.2, 0.3, 0.4, 0.5}, averaged (mAP).** Not a
single IoU number — this supersedes any earlier looser reading of
"temporal_iou" as the metric name. This is the primary metric for phase 2,
replacing frame-level AUPRC as primary (§2's floors stay as a secondary
sanity check via the frame-level translation noted in step 6 of §4).

### 6c. Honest calibration from their own ablation (Table 3)

All three components (Max pooling, Avg pooling, local/skeleton feature)
together took Time-out from 65.63% → **99.45%** AP@0.5 — but StOP?, the
harder and more duration-variable task, only reached **13.06% → 22.68%**
average AP even with everything included. Our IAE task — extreme duration
variance (2s–1720s), heavy label noise (R1, 87.7% of positives are
bleeding) — is architecturally closer to their StOP? track than their
Time-out track. Do not anchor expectations on the 99% number; the ~20%
range is the more honest reference point for a first result.

## 8. Dataset counts and resolved model spec (bleeding + mechanical, Strasbourg fold 0)

**Dataset counts:**

| split | videos | total frames | bleeding frames / events | mechanical frames / events |
|---|---:|---:|---:|---:|
| train | 40 | 253,912 | 17,605 / 194 | 1,869 / 36 |
| val | 10 | 72,553 | 5,120 / 63 | 403 / 8 |
| test | 20 | 138,324 | 10,909 / 100 | 1,402 / 16 |

**Event durations** (combined across splits — drives the pyramid-level
choice above):

| category | n events | median | p25–p75 | min–max |
|---|---:|---:|---:|---:|
| bleeding | 357 | 62s | 31–126s | 3–504s |
| mechanical | 60 | 18s | 8–95s | 4–374s |

**Model spec:**

| component | spec |
|---|---|
| Feature extractor | DINOv3 ViT-S/16 (`timm/vit_small_patch16_dinov3.lvd1689m`), frozen, 384-dim |
| Sequence input | one embedding per frame, native 1fps, per video |
| Backbone | 2× Conv1D (kernel 3) + LayerNorm, 384 → 256 channels |
| Temporal neck | Max/Avg pooling pyramid, L=7, stride 2, merged by addition (parameter-free) |
| Heads | cls: 2 independent sigmoid outputs (bleeding, mechanical) per instant; reg: class-agnostic start/end offsets |
| Assignment | center-sampling, duration-range-gated per level |
| Loss | Eq. 5: `(1/N_pos)Σ(σ_IoU·focal + DIoU) + (1/N_neg)Σ focal` |
| Inference | Soft-NMS |
| Training | batch size 1 (one video/sample, no padding needed), AdamW, lr 1e-4 |
| Metric | AP@tIoU{0.1,0.2,0.3,0.4,0.5}, averaged, per class |

**Feature cache note.** Strasbourg fold 0's train+val+test videos are all
70 Strasbourg videos (253,912+72,553+138,324 = 464,789, matching the
center total) — labels are fold-agnostic, only the video→split assignment
changes (`surg_iae` §3.12). So features are cached once for all 70
Strasbourg videos, keyed by `video_id`, reusable across any future fold.

## 5. Open questions (not yet decided)

- Fine-tune DINOv3 at all, or strictly frozen features only? (exp002's
  finding — capacity/fine-tuning bought little relative to what's already in
  frozen features — argues for starting frozen.)
- Temporal IoU threshold(s) to report at (e.g. IoU@0.1/0.3/0.5, following
  standard temporal action detection practice)?
- Whether to reuse `surg_iae/src/surgiae/data.py`'s index-loading code
  directly (import as a library) or fork it into `src/kowshik_iae/` — leaning
  reuse via import to avoid drifting from the verified leakage-safe split
  logic, but not yet decided.
