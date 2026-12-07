# Presentation guide — DINOv3 feature analysis + temporal detector (Week 2)

Slide-by-slide script. Each section = one slide: **Title**, **Visual**
(exact file path), **Key numbers**, **Talking points**, **Say this if asked**.
Figures are in `docs/figures/`; open each PNG to place it before presenting.

---

## Slide 1 — Title

**Visual:** none (title slide)

**Content:**
- Project: Surgical IAE detection — Phase 2
- This week: DINOv3 as a frame encoder + a TriDet-style temporal detector
- Presenter: kowshik

**Talking points:**
- Last week (previous phase) established frame-level baselines (ResNet-50,
  linear probe) on the `surg_iae` project — AUPRC ~0.30, shown to be
  substantially a bleeding detector, and shown to be ~half explainable by
  the operative schedule alone (no image read).
- This week picks up from there: swap the encoder for DINOv3, and move from
  frame classification to temporal event detection.

---

## Slide 2 — This week's goal and scope

**Visual:** none

**Content:**
- Goal: detect **bleeding** and **mechanical injury** events (start/end
  times, not just per-frame presence) from DINOv3 features, using a
  TriDet-style temporal detector (paper: *"When do they StOP?"*,
  arXiv:2502.08299 — reused core idea + metric, adapted encoder/scope).
- **Scope decision: bleeding + mechanical only.** Thermal was the original
  second class requested — dropped because it has **zero validation events
  on every Strasbourg fold (0–4)**, confirmed directly against the index,
  not just recalled from docs. No model selection is possible on a metric
  with nothing to score against.
- Mechanical has real, if thin, support: 36 train / 8 val / 16 test events
  (Strasbourg fold 0).

**Say this if asked "why not thermal":** "Checked directly — 0 validation
events in all 5 folds, not fixable by picking a different fold or even
switching center (Bern gives only 1 val event). It's a data-support wall,
not a modeling choice."

---

## Slide 3 — Setup

**Visual:** none (or a simple text/table slide)

**Content:**

| | |
|---|---|
| Encoder | DINOv3 ViT-S/16 (`timm/vit_small_patch16_dinov3.lvd1689m`), frozen, 384-dim |
| Data | MultiBypass140, Strasbourg only, official fold 0 |
| Frames cached | 464,789 (all 70 Strasbourg videos, 1fps) |
| Train / val / test | 40 / 10 / 20 videos — 253,912 / 72,553 / 138,324 frames |
| Bleeding events | 194 train / 63 val / 100 test |
| Mechanical events | 36 train / 8 val / 16 test |

**Talking points:**
- Same official video-level split as last week — never split at frame
  level (adjacent frames are near-duplicates).
- DINOv3 features cached once (~8 minutes, 977 img/s on one V100), reused
  for every analysis this week — no repeated encoder passes.

---

## Slide 4 — Attention maps: what does DINOv3 actually look at?

**Visual:** `docs/figures/attention_maps_bleeding_mechanical_background.png`

**Key numbers:** last-layer CLS→patch attention, averaged over 6 heads,
eager attention forced on the last block only (this model uses a fused
attention kernel by default that doesn't expose weights — worked around
for this one visualization).

**Talking points:**
- Three conditions side by side: bleeding, mechanical, background —
  original frame on top, attention overlay below.
- **The bright spots (attention) sit on glare/specular reflections and
  instrument surfaces in all three conditions — not on the injury site.**
  In the bleeding frame, the brightest attention is on light reflections,
  not the active bleeding point at the grasper tip.
- Direct answer to "does it get distracted by tools/glare": **yes.**
  Attention is driven by generic visual salience, not clinical relevance.

---

## Slide 5 — PCA-to-RGB: spatial structure of a single frame's features

**Visual:** `docs/figures/pca_rgb_bleeding_vs_mechanical.png`

**Talking points:**
- Known DINO-family trick: take one frame's 256 patch tokens (16×16 grid),
  PCA to 3 components, map to RGB — color = feature cluster.
- Both bleeding and mechanical frames show **clean, spatially coherent
  clustering** (not noisy) — DINOv3's patch tokens do carry real spatial
  structure.
- But the clusters track **generic tissue type/color/texture** (reddish
  vascular tissue vs. yellow fatty tissue vs. metal instrument) — the
  injury site itself doesn't get its own distinct color, it blends into
  the same cluster as ordinary nearby tissue.
- Same conclusion as the attention maps, from a different angle: organized
  by *what kind of thing is in the image*, not *is something wrong here*.

---

## Slide 6 — Nearest neighbors: mechanical injury frames

**Visual:** `docs/figures/nearest_neighbors_mechanical.png`

**Key numbers (top-10 neighbors, own-video excluded, corpus base rates:
bleeding 7.24%, mechanical 0.50%, negative 92.27%):**

| mechanical query → neighbor is | rate | enrichment vs. base rate |
|---|---:|---:|
| bleeding | 5.40% | **0.75×** (below chance) |
| mechanical | 0.60% | 1.21× (barely above chance) |
| negative | 94.00% | 1.02× (essentially chance) |

**Talking points:**
- Methodological note worth stating: adjacent frames of the same video are
  near-duplicates, so same-video candidates were excluded — a neighbor can
  only come from a genuinely different event/video.
- **The intuitive hypothesis — "mechanical gets confused with bleeding" —
  is refuted.** Mechanical frames are *not* enriched for bleeding
  neighbors.
- **What's actually happening is more specific and more concerning:
  mechanical frames have no distinctive signature at all** — their
  neighbor composition is nearly identical to a negative frame's. They're
  camouflaged as background, not confused with a specific other class.
- Visually: neighbors mostly show the *same operative activity* (suturing,
  needle driver near tissue) regardless of injury label — DINOv3 retrieves
  by "what's happening," not "is this an adverse event."

---

## Slide 7 — Nearest neighbors: bleeding frames

**Visual:** `docs/figures/nearest_neighbors_bleeding.png`

**Key numbers (same protocol):**

| bleeding query → neighbor is | rate | enrichment |
|---|---:|---:|
| bleeding | 13.64% | **1.89×** (real, above chance) |
| mechanical | 0.44% | 0.88× |
| negative | 85.92% | 0.93× |

**Talking points:**
- Unlike mechanical, bleeding **does** show real self-clustering — nearly
  2× enrichment. This is the positive control: it confirms the method
  works when there's a real signal to find.
- The visual figure adds nuance: **vivid, unambiguous bleeding** (row 3 —
  a real pool of blood) retrieves genuinely blood-like neighbors, even
  ones technically labeled negative. **Subtler bleeding** (rows 1–2 — gauze
  packing, minor oozing) retrieves by activity-context instead, same as
  mechanical.
- Side note worth a sentence if there's time: some "negative" neighbors in
  row 3 look like they could contain visible blood — plausibly a labeling
  boundary effect (frames just outside an annotated event interval can
  still show blood), not a retrieval failure.

---

## Slide 8 — Interim synthesis: what raw frozen features tell us

**Visual:** none (text/summary slide — good place to pause)

**Talking points, tying slides 4–7 together:**
- Four independent visualizations (PCA scatter from earlier work, attention
  maps, PCA-RGB, nearest neighbors) all point the same direction: **DINOv3
  organizes frames by generic visual/operative context — tissue type,
  glare, instrument presence, what activity is happening — not by
  injury status.**
- Bleeding has a partial, genuine visual signature (self-enrichment above
  chance) when it's visually dominant. Mechanical injury has essentially
  none in the raw frozen space.
- This sets up the key question for the rest of the talk: **can pooling
  and/or training recover the signal that isn't sitting on the surface?**

---

## Slide 9 — Does pooling alone fix this? (t-SNE, single-frame vs. pooled)

**Visual:** `docs/figures/tsne_single_vs_pooled.png`

**Key numbers — concrete confused-pair test (paper's Eq. 2–4 pooling,
Z = MaxPool + AvgPool over a ±15-frame/31s window, no training):**

| pair | single-frame cos sim | pooled-window cos sim | change |
|---|---:|---:|---:|
| confused (SBP34 bleeding vs. its top negative NN) | 0.9375 | 0.9556 | **+0.018** |
| control (same bleeding anchor vs. a genuinely dissimilar negative) | 0.6605 | 0.7870 | **+0.127** |

**Talking points:**
- This is the honest, non-dramatic result, not the "money slide" outcome —
  worth presenting as-is rather than hiding it.
- **Pooling didn't separate the confused pair — it pulled both pairs
  *closer* together, and pulled the already-easy control pair closer by
  *more* than the confused one.**
- Why: pooling blends in ~31 seconds of surrounding context. If two clips
  from different videos share similar surrounding activity, pooling
  amplifies that shared context rather than isolating what's different.
  Smoothing helps when the *same* thing is happening across a window; raw
  pooling of untrained features has no way to know what's supposed to
  matter.
- The t-SNE panels show the same story at a population level: pooling
  creates some tighter local clumps but doesn't produce clean class
  separation on its own.
- **Conclusion: pooling is necessary machinery, not sufficient by itself.**
  This directly motivates the next slides — training.

---

## Slide 10 — The trained model: architecture

**Visual:** none (architecture diagram if time allows, otherwise a bullet list)

**Content:**
- DINOv3 (frozen) → one embedding per frame (native 1fps, no clip windowing
  needed — DINOv3 is a single-image encoder, unlike the paper's VideoMAEv2)
- 2× Conv1D + LayerNorm backbone (384→256 channels)
- **Max/Avg pooling pyramid, 7 levels, parameter-free**, merged by addition
  (paper's Eq. 4) — level *l* ≈ 2ˡ seconds/cell, duration-derived (level
  0≈1s, level 3≈8s matches mechanical's typical duration, level 6≈64s
  matches bleeding's median 62s)
- Classification head (2 independent sigmoids: bleeding, mechanical) +
  regression head (start/end offsets) — anchor-free, center-sampling
  assignment
- Loss: paper's Eq. 5 — focal loss + temporal DIoU, tIoU-weighted
- 889,860 parameters total. Trained 40 epochs, batch size 1 (one video per
  sample), AdamW lr 1e-4, on CPU (~8 minutes — the model is small enough
  that GPU doesn't meaningfully help)

**Talking points:**
- Deliberately kept small given the data budget: 223 training bleeding
  events, 36 training mechanical events. A big model would just memorize,
  the way last week's full ResNet-50 fine-tune did.

---

## Slide 11 — Training results

**Visual:** optionally a simple line plot of `archive_temporal_head_wip/runs/temporal_v1/log.txt`
(train_loss and val_mAP vs. epoch) if there's time to make one; otherwise present the table.

**Key numbers:**

| epoch | train loss | val mAP | bleeding AP | mechanical AP |
|---:|---:|---:|---:|---:|
| 0 | 1.459 | 0.0025 | 0.0019 | 0.0031 |
| 10 | 0.864 | 0.0588 | 0.1144 | 0.0032 |
| 22 | 0.737 | 0.0809 | 0.1584 | 0.0034 |
| **30 (best)** | 0.668 | **0.0868** | **0.1718** | 0.0017 |
| 39 (last) | 0.566 | 0.0837 | 0.1669 | 0.0005 |

**Talking points:**
- Train loss falls smoothly the whole way; **val mAP peaks at epoch 30 and
  gently declines after** — a mild overfitting signal (much milder than
  last week's full fine-tune, which collapsed hard). Checkpoint selection
  correctly picked epoch 30, not epoch 39.
- **Bleeding: real, substantial learning** — AP rose ~90× from random init.
- **Mechanical: did not learn** — stayed flat near zero the whole run, and
  by epoch 39 was *below* where it started. This was flagged as the likely
  outcome *before* training even began (see slide 2's data-support note).

---

## Slide 12 — Is that actually good? Baseline comparison

**Visual:** none (table slide)

**Key numbers — same AP@tIoU metric throughout, so directly comparable:**

| | bleeding | mechanical | mean |
|---|---:|---:|---:|
| random-network floor (epoch 0) | 0.0019 | 0.0031 | 0.0025 |
| step-prior baseline (no image, operative-schedule only) | 0.0754 | 0.0034 | 0.0394 |
| **trained model (best, epoch 30)** | **0.1718** | 0.0017 | 0.0868 |

**Talking points:**
- **Bleeding: 2.28× the step-prior baseline** — the model learned
  something about bleeding specifically, beyond just the operative
  schedule. Same magnitude of "beyond-schedule" lift as last week's
  frame-level result (2.05×) — consistent story, now confirmed in the
  temporal-detection metric.
- **Mechanical: the trained model (0.0017) is actually *below* both the
  step-prior baseline (0.0034) and the random floor (0.0031).** Not just
  "didn't learn" — measurably worse than doing nothing informative. This
  sharpens the data-support story from slide 2 into a measured result.

---

## Slide 13 — How does this compare to the paper?

**Visual:** none (table slide)

**Key numbers (their Table 3 ablation, average AP across the same tIoU
thresholds {0.1–0.5}):**

| | their baseline (TriDet only) | their full model | ours |
|---|---:|---:|---:|
| Time-out (AP@0.5 only — not directly comparable) | 65.63% | 99.45% | — |
| **StOP? (average AP — same metric as ours)** | **13.06%** | **22.68%** | **bleeding: 17.18%** |

**Talking points:**
- The fair comparison is against their **StOP?** track (harder, more
  duration-variable), not Time-out.
- **Our bleeding result lands inside their StOP? range** — above their
  baseline, below their full model — despite using a **single input
  modality** (DINOv3 only, no analog of their local skeleton-tracking
  branch) and **zero hyperparameter tuning**. Reasonable placement for a
  first untuned pass.
- Sharper observation for mechanical: **our mechanical class has more
  training events (36) than their entire StOP? class has in total (22,
  all splits combined)** — yet StOP? reached 13–23% AP while mechanical
  reached ~0%. Event count alone doesn't explain the gap. The nearest-
  neighbor result (slide 6) gives the likely reason: mechanical has no
  distinctive visual signature at all, whereas a team briefing (StOP?) is
  presumably a visually distinctive event even with less data.

---

## Slide 14 — Overall synthesis

**Visual:** none

**Talking points — the whole week's story in five lines:**
1. Raw DINOv3 features organize by generic visual context (tissue type,
   glare, instrument, operative activity), not injury status — shown four
   independent ways (PCA, attention, PCA-RGB, nearest neighbors).
2. Untrained pooling alone doesn't fix this — it homogenizes rather than
   discriminates.
3. Training the small backbone + pyramid + heads *does* extract real,
   above-baseline signal — but only for bleeding.
4. Bleeding result (17.18% AP) is competitive with the reference paper's
   comparable-difficulty task, using less input and no tuning.
5. Mechanical injury remains undetectable — not primarily a data-count
   problem (more training events than the paper's whole comparable class),
   more likely a genuine visual-ambiguity problem, confirmed at the raw
   feature level before any training happened.

---

## Slide 15 — Limitations and honest caveats

**Visual:** none

**Talking points:**
- Single fold, single center (Strasbourg fold 0) — no variance estimate
  across folds yet.
- Test set never touched — everything shown is validation.
- No hyperparameter tuning yet (pyramid depth, NMS parameters, loss
  weighting are first-pass, duration-derived choices).
- Detection curves (backup slide, if asked) show the model's score is
  elevated in some regions with no ground-truth event — real signal, not
  yet a usable standalone detector.
- Mechanical injury is out of scope for further tuning this phase without
  more data or a different approach (see next steps).

---

## Slide 16 — Next steps

**Visual:** none

**Talking points:**
- Tune pyramid depth/NMS/loss weighting against validation (currently all
  first-pass choices).
- Event-level qualitative review: where does the model fire correctly vs.
  spuriously (the detection-curve analysis, extend to more videos).
- Revisit mechanical injury only if more data or a fundamentally different
  signal (not appearance-based) becomes available — current evidence
  suggests appearance alone won't solve it.
- Cross-fold variance estimate before trusting any single number too far.

---

## Backup slide — Detection curve (if there's time or a question warrants it)

**Visual:** `docs/figures/detection_curve_SBP60.png`

**Talking points:**
- One full validation video (SBP60, has both bleeding and mechanical
  events), predicted score over time at the finest pyramid level (blue)
  vs. the coarsest (red), ground-truth spans shaded green.
- Fine level stays flat and low throughout — no discrimination.
- Coarse level is far more structured — confirms pooling adds real signal
  — but doesn't cleanly gate to only the true event spans; elevated in
  some regions with no labelled event too. Consistent with the modest
  (not high) AP numbers on slide 11–12.
