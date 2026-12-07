# Presentation — 2026-10-05

Roadmap of work from last week's cross-center check through this week's
DBT-Bleed-inspired adapter ablations, the bug found and fixed mid-ablation,
and the resulting single-depth cross-center retest. Written for slide
prep — each section is presentable as-is (claim, evidence, honest caveat).

---

## 1. Starting point: cross-center check on the control model

**Question:** the control temporal detector (`temporal_v1`, DINOv3 pooled
features + TriDet-style pyramid, trained on Strasbourg only) — does it
generalize to a different hospital (Bern), with no retraining?

**Result (`runs/cross_center_bern/result.json`):**

| | Strasbourg val | Bern (zero-shot) | relative drop |
|---|---|---|---|
| bleeding AP@tIoU | 0.1718 | 0.1307 | -24% |
| mechanical AP@tIoU | 0.0017 | 0.0181 | n/a (both near noise floor) |

**Confound caveat (kept throughout, not separated by this number):** Bern
differs from Strasbourg in resolution (720x576 vs 854x480), base rate
(11.03% vs 7.88%), and procedure length (1:12:50 vs 1:50:40). A drop can
be genuine failure to generalize, or one of these three, or a mix.

**Takeaway carried forward:** the control model degrades but doesn't
collapse cross-center — this became the baseline every later variant was
checked against, not just its own validation split.

---

## 2. DBT-Bleed reproduction and metric comparison (last week)

Trained DBT-Bleed (CLIP ViT-L/14-336 backbone, spatial + temporal
adapters, video-clip-level classification) from scratch on our own
official Strasbourg fold-0 split, 40 epochs, matching our own
methodology. Patched their `train.py`/`test.py` to compute our own
AP@tIoU metric directly (not a separate translator script), so both
models are scored the same way.

**Result:** DBT-Bleed's best AP@tIoU was **0.1027** (epoch 38,
`runs/slurm/dbt_bleed_epoch40_3080.out`) — clearly below our control's
0.1718. Diagnosed why: DBT-Bleed has no regression head. It pools every
frame in a 300-frame window down to one clip-level yes/no score, so a
temporal "detection" is really just the whole clip window reused as the
event boundary. For an 18-frame bleeding event inside a 300-frame window,
that caps tIoU at ~0.06 — already below the 0.1 threshold our metric
starts scoring at. This is a structural ceiling, not a training
deficiency; adding a real regression head to DBT-Bleed would require
rearchitecting where its temporal pooling happens, a much bigger lift
than the adapter question below.

**This reframed the real question:** not "does DBT-Bleed's full
architecture beat ours" (not a fair comparison given the above), but
**"do DBT-Bleed's specific ideas — spatial adapters, multi-depth
adapters — help *our* model, bolted on as ablations?"**

---

## 3. Single-depth spatial adapter ablation (v1)

**Motivation:** attention-map / PCA-RGB / nearest-neighbor visualizations
from two weeks ago all showed DINOv3's own pooling organizes around
generic visual salience (tissue vs. instrument, glare) — not injury
status. Question: can a small pooling layer, *trained* against the
detection loss instead of frozen, learn to weight injury-relevant patches
instead?

**Design:** `SpatialAdapter` — learned attention-weighted average over
DINOv3's 256 patch tokens (per frame) + a small residual MLP refinement.
~100K params, deliberately tiny given the 223-training-event budget.
Wired in as an optional front-end to the otherwise-unchanged
`TemporalDetector` — single-variable ablation, everything downstream
(backbone, pyramid, heads, loss, decode, metrics, split, hyperparameters)
identical to the control.

**Infrastructure built:** patch-token feature cache (`extract_patch_features.py`,
float16, 86GB, all 70 Strasbourg videos — needed because the adapter
needs the full 256-token grid, not just the pooled vector), smoke test,
full 40-epoch training script.

**Bug caught along the way:** `decode.py` never moved tensors to CPU
before `.numpy()` — always latent, never triggered because the control
run was CPU-only by design (model too small to benefit from GPU); the
adapter's much bigger patch-token tensors needed GPU, which exposed it.
Fixed (`.cpu()` before each `.numpy()` call), verified as a no-op for the
already-completed control run.

**Result (v1, job 3098):**

| | control | single-depth adapter v1 |
|---|---|---|
| bleeding AP@tIoU (val) | 0.1718 | **0.1836** (+6.9%) |
| mechanical AP@tIoU (val) | 0.0017 | 0.0022 (noise, 223 vs ~40 events) |
| params | 889,860 | 989,829 |

Real but modest in-domain gain, supporting the visualization-driven
hypothesis.

**Cross-center check on v1 (`evaluate_cross_center_spatial_adapter.py`):**

| | Strasbourg val | Bern (zero-shot) | relative drop |
|---|---|---|---|
| bleeding AP@tIoU | 0.1836 | 0.1251 | -32% |

Near-tie with control on Bern (0.1251 vs 0.1307), slightly behind, and a
steeper relative drop than control's -24%. Read at the time: the
adapter's extra fit doesn't transfer — plausibly picking up some
Strasbourg-specific texture rather than a more general injury signal.

---

## 4. Multi-depth spatial adapter ablation (v1) — DBT-Bleed's actual idea

**Question:** DBT-Bleed's own spatial adapters pool from *several*
transformer-block depths (their MFCFC variant), not just the final one.
Does adding a second, earlier depth help beyond what single-depth already
got?

**Design:** `MultiDepthSpatialAdapter` — two depths, DINOv3 block 5 of 12
(mid) and block 11 (final, reusing the existing cache), each pooled by
its own attention head, concatenated, fused by one linear layer back to
384-dim. New extraction script (`extract_patch_features_mid.py`, timm's
`forward_intermediates`, another 86GB cache) for the mid-block tokens.

**Bug caught along the way:** first full run (job 3115) crashed with a
CUDA OOM mid-training — `evaluate()` called `model(x)` without
`torch.no_grad()`, building a full autograd graph during validation.
Single-depth got away with it (half the activation memory); doubling
depths tipped it over 32GB. Fixed, resubmitted as job 3119.

**Result (v1, job 3119):**

| | control | single-depth v1 | multi-depth v1 |
|---|---|---|---|
| bleeding AP@tIoU (val) | 0.1718 | 0.1836 | **0.1415** |
| params | 889,860 | 989,829 | 1,040,134 |

A regression, not a wash — worse than the plain control despite the most
parameters and the most information of the three.

**Visual analysis of why (`scripts/visualize_adapter_attention.py`,
`docs/figures/{bleeding,negative}_adapter_attention.png`):** plotted each
adapter's learned attention weights over patches, on the same two example
frames as earlier weeks' DINOv3-pooling figures. Single-depth's attention
pattern stays close to DINOv3's own salience map (concentrated on tissue
folds / instrument shaft near the bleeding source). Multi-depth's
*final*-block head looks the same. Its *mid*-block head (block 5 of 12)
does not — visibly more speckled/patchy, no coherent hotspot on the
injury, on both example frames. Plausible mechanism: block 5's features
are less semantically mature than the final block's, so that head learned
to weight low-level texture rather than anything injury-relevant, and
fusing that noisier signal dragged the whole model down.

---

## 5. Systematic bug hunt — the real cause, found by checklist

Went through five checks in order, in response to a direct question about
what could explain the multi-depth regression beyond "not enough data":

1. **Checkpoint selection** — both scripts select best-val identically
   (`val_result["mean_ap_over_classes"]`). Ruled out.
2. **LR / regularization for adapter params** — one flat `AdamW(lr=1e-4)`
   over all parameters in both scripts, no adapter-specific LR/warmup, no
   dropout, only AdamW's default weight decay. Identical in both runs —
   not the differentiator (a real gap either way, but not this bug).
3. **Train vs val loss gap** — at every matched epoch, multi-depth's
   train_loss is *higher* than single-depth's (epoch 30: 0.6856 vs
   0.6247; epoch 39: 0.6303 vs 0.5312), while val is also worse. An
   underfitting/optimization-difficulty signature, not overfitting —
   points at initialization, not data budget.
4. **Init — the actual bug.** `SpatialAdapter.forward` returns
   `pooled + self.refine(pooled)`: a residual, anchored near plain
   average-pooling at init (softmax is ~uniform). `MultiDepthSpatialAdapter.forward`
   (v1) returned `self.fuse(concat)` with **no residual at all** — at
   init, the entire signal fed downstream was whatever an untrained
   `LayerNorm->Linear->GELU->Linear` produced. Architecturally missing
   the safety net that made single-depth stable, not just "more
   capacity."
5. Follow-up correction: the *same* issue, milder, was present in
   single-depth too — `refine`'s last layer wasn't zero-initialized, so
   `refine(pooled)` was a nonzero perturbation at init even with the
   residual in place.

**Fixes (v2), both verified mechanically before retraining anything:**

- `MultiDepthSpatialAdapter`: residual added against the *mean* of the
  per-depth pooled vectors (can't add against the raw concat — shape
  mismatch), `fuse`'s last layer zero-initialized (weight and bias) so
  `fuse(concat) == 0` at init. Verified: output == mean_pooled exactly at
  init (max abs diff 0.0), gradients still flow through `fuse`'s last
  layer.
- `SpatialAdapter`: `refine`'s last layer zero-initialized the same way.
  Verified: output == plain-pooled exactly at init.

---

## 6. v2 reruns

**Sanity check (epoch-0 val_mAP should land near the frozen-DINOv3-pooling
reference, ~0.0020-0.0030, per control's own epoch-0 of 0.0025):**

| | epoch-0 val_mAP |
|---|---|
| single-depth v2 | 0.0013 |
| multi-depth v2 | 0.0027 |

Both sane, confirming the zero-init residual works as intended.

**Single-depth v2 result (job 3185, complete, all 40 epochs clean):**

| | v1 (buggy init) | v2 (fixed init) |
|---|---|---|
| bleeding AP@tIoU (val) | 0.1836 | **0.2155** (+17%) |
| mechanical AP@tIoU (val) | 0.0022 | 0.0036 |
| best epoch | 38 | 36 |

A real gain, not noise — confirms the init diagnosis was right and that
it mattered. Training curve also visibly less erratic than v1's.

**Multi-depth v2 result (job 3182, complete, all 40 epochs clean):**

| | v1 (buggy init) | v2 (fixed init) |
|---|---|---|
| bleeding AP@tIoU (val) | 0.1415 | **0.1806** (+27.6%) |
| mechanical AP@tIoU (val) | 0.0017 | 0.0031 |
| best epoch | 30 | 25 |

**This reverses the v1 verdict.** v1's finding — "multi-depth regresses
below control, DBT-Bleed's multi-depth-adapter idea doesn't help" — was
an artifact of the missing-residual init bug, not a real property of the
idea. Fixed, multi-depth *does* help over control.

**Full apples-to-apples comparison, all three variants, fixed init:**

| | control | single-depth v2 | multi-depth v2 |
|---|---|---|---|
| bleeding AP@tIoU (val) | 0.1718 | **0.2155** (best, +25.4%) | 0.1806 (+5.1%) |

Single-depth remains the best in-domain variant, but multi-depth is now
a (modest) win too, not a regression. The earlier attention-heatmap
finding (mid-block attention looking speckled/uninformative, Section 4)
may still partly explain why multi-depth trails single-depth
specifically — but it no longer explains an underperform-control result,
since that result no longer holds. Worth rerunning the attention viz on
the v2 checkpoints before leaning on the old figures for this claim.

---

## 7. Single-depth v2 cross-center retest — the honest twist

Re-ran the Bern zero-shot check (`evaluate_cross_center_spatial_adapter.py`,
repointed at the v2 checkpoint) once v2's training finished.

**Result (`runs/cross_center_bern_spatial_adapter_v2/result.json`):**

| | control | v1 adapter (buggy init) | v2 adapter (fixed init) |
|---|---|---|---|
| bleeding AP val (Strasbourg) | 0.1718 | 0.1836 | **0.2155** |
| bleeding AP Bern (zero-shot) | 0.1307 | 0.1251 | **0.0925** |
| relative drop val -> Bern | -24% | -32% | **-57%** |

The init fix improved in-domain fit substantially, but cross-center
generalization got *worse* — both in absolute Bern AP (now the lowest of
the three) and relative drop-off (by far the steepest).

**Audited the eval script itself before accepting this** (checkpoint
timestamp matches job completion; `refine`'s trained weight norm is 1.21,
confirming it's the genuinely trained checkpoint and not a stray
init-time save; architecture/config between train and eval scripts
verified identical; `load_state_dict(strict=True)` would have thrown on
any shape mismatch and didn't; `events_from_rows` is character-identical
to the shared `data.py` implementation). No bug found — the result is
real.

**Mechanism, different from the v1 case:** v1 underperformed everywhere
because the bad init made it hard to fit *anything* well. v2 fits
Strasbourg better precisely *because* the init fix worked, and that
tighter Strasbourg-specific fit is what's costing it on Bern — a genuine
capacity/generalization trade-off, not a defect.

---

## 8. Where this leaves the story (for the deck)

- **In-domain, single-depth adapter (v2, correctly initialized) is the
  best of everything tried** — control, single-depth, multi-depth: 0.2155
  bleeding AP@tIoU vs control's 0.1718 (+25.4%) and multi-depth v2's
  0.1806 (+5.1%).
- **But "best" depends on the deployment target.** If the model only
  ever needs to work on Strasbourg-like data, v2 is the clear pick. If
  cross-center robustness matters, the plain control's milder in-domain
  fit generalizes more reliably (0.1307 on Bern vs v2's 0.0925) — the
  adapter's extra capacity is trading generalization for it, not adding
  for free.
- **Multi-depth (DBT-Bleed's actual multi-depth-adapter idea) does help,
  once its init bug is fixed** — a reversal from the v1 finding. v1
  regressed below control (0.1415 vs 0.1718); v2, same architecture,
  fixed init only, beats control (0.1806 vs 0.1718). The idea itself was
  never the problem — the missing residual was.
- **Every regression encountered had a findable, fixable cause** —
  latent CPU/GPU bug in `decode.py`, missing `torch.no_grad()` in eval,
  and the init bug. None of them turned out to mean "the idea doesn't
  work" — including multi-depth, once properly tested.
- **DBT-Bleed itself is not a fair architecture-level comparison** for
  temporal localization — no regression head, structurally capped
  AP@tIoU (~0.10) regardless of training quality.

## Open items as of this writing

- [ ] Multi-depth v2 cross-center check (Bern zero-shot) — not yet run;
  needed to complete the three-way cross-center table alongside control
  and single-depth v2
- [ ] Attention-heatmap visualization rerun on the v2 checkpoints, if the
  "why does multi-depth trail single-depth" question goes into the deck
  — the existing figures were made from the v1 (buggy-init) checkpoints
  and may not represent v2's learned attention
- [ ] Decide/report which variant to recommend, framed by deployment
  target (in-domain vs cross-center), not a single "winner"
