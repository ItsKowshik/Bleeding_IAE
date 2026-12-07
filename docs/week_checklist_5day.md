# 5-day checklist — cross-center, DBT-Bleed comparison, adapter integration

For presentation the following week. Three work items, scoped across 5 days.
Each day lists concrete tasks with checkboxes and, where relevant, an **open
decision** that needs a call before proceeding — flagged rather than decided
unilaterally, same as everything else this phase.

---

## Day 1 — Close out cross-center, set up DBT-Bleed

**Cross-center (mostly done — finish the writeup)**
- [ ] Fold the existing Bern comparison table (model / random floor / step-prior
      floor, both classes) into `docs/plan.md` as a finished section, not just
      chat output
- [ ] Write the 3–4 sentence honest summary for the slide: bleeding transfers
      with a real but partial drop (2.28x -> 1.71x beyond-schedule lift),
      mechanical fails the same way in both centers, schedule prior itself
      transfers almost perfectly (0.0754 -> 0.0765)
- [ ] Confirm figure(s) needed for this slide are current (reuse
      `runs/cross_center_bern/result.json` + the baseline script's output)

**DBT-Bleed setup**
- [ ] Download CLIP backbone weights (`ViT-L-14-336px.pt`, direct link in their
      README) — from the login node, direct HTTPS, no auth needed
- [ ] Download the DBT-Bleed checkpoint (Google Drive link in README) —
      needs `gdown` or manual browser download + transfer, since Drive links
      need auth-token handling that plain `curl` won't do cleanly
- [ ] Create a separate conda/venv env per their `environment.yml` (CLIP ViT-L/14
      + kornia + wandb + their specific dependency set — do **not** reuse
      `kowshik_dino`, likely dependency conflicts with a from-scratch CLIP install)
- [ ] Smoke test: run `scripts/test.sh` on **their own** sample data path
      (if any ships with the repo) or a tiny hand-built CSV, just to confirm
      the checkpoint loads and inference runs end-to-end before pointing it
      at our data

---

## Day 2 — Get DBT-Bleed running on our data

- [ ] Build a CSV in their `VideoCSVDataset` format (`clip_path, num_frames,
      gt, start_frame, end_frame`) from our Strasbourg fold-0 **val** videos,
      windowed the way their pipeline expects (300-frame clips, 200-frame
      stride — matches `mby140_N=300_Stride=200`, their reported best config)
- [ ] Verify their frame-path convention matches ours (`VIDEO_FRAMEID.jpg`) —
      `surg_iae` already found the upstream loader's naming bug once; check
      DBT-Bleed's `_parse_frame_name`/`_frame_path` don't hit the same issue
      before trusting any output
- [ ] Run inference (`test.py` or a small custom script) over that val CSV,
      save the raw per-clip `(clip_path, gt, score)` output — do **not**
      apply their test-set-tuned threshold logic (see Day 3's open decision)

**Open decision — needs a call before Day 3, not something to decide alone:**
DBT-Bleed outputs one score per 300-frame clip (stride 200), not a start/end
interval. To score it with our AP@tIoU code, clip-level scores need to become
predicted intervals somehow. Two reasonable options:
  1. Treat each scored clip window directly as a candidate interval
     `(window_start, window_end, score)` — feed all overlapping windows into
     Soft-NMS exactly like our pyramid levels' raw candidates, let NMS
     deduplicate the overlap from stride=200
  2. Merge contiguous above-threshold windows into single longer intervals
     first, then score
Option 1 keeps the comparison closer to "what their model would produce
before any custom-built merging logic" and reuses our existing `nms.py`
unmodified. Recommend option 1 unless told otherwise — flag this choice
explicitly in the writeup either way, since it's a translation we're
imposing on their method, not something they designed for.

---

## Day 3 — tIoU comparison + writeup

- [ ] Implement the chosen interval-construction rule from Day 2, run through
      the exact same `mean_average_precision` code already used for our own
      model and the step-prior baselines (`archive_temporal_head_wip/src/kowshik_iae/metrics.py`)
- [ ] Produce the comparison table: our trained model vs. DBT-Bleed-derived
      intervals, both scored with AP@tIoU{0.1-0.5}, on the same Strasbourg
      val videos
- [ ] **State plainly, not buried in a footnote**: DBT-Bleed's checkpoint was
      trained on its own MultiBypass split (not necessarily our official
      Strasbourg-only fold-0 train/val/test partition) — so this is a
      **different-training-data comparison**, not a strictly controlled
      same-split bake-off. Say this up front on the slide, not just in this doc.
- [ ] Time permitting: repeat on Bern too, for a second cross-center data
      point using a completely different architecture family (CLIP-adapter
      vs. our DINOv3+pyramid) — bonus, not required for the core comparison
- [ ] Write the honest interpretation: does DBT-Bleed's clip-level score,
      translated into intervals, beat/match/lose to our purpose-built
      detector on the metric it wasn't designed for? Either answer is a
      real finding — don't let "it wasn't designed for this" become an
      excuse not to report the number

---

## Day 4 — Reimplement their adapters into our pipeline

Reference: `docs/dbt_bleed_analysis.md` (already written) has the line-by-line
breakdown of both components below.

**Spatial adapter (their `MFCFC` — the one actually used in their reported
result, not the fancier `MFCFC_v2`/`LKA`/`MViTFC` variants also in their repo)**
- [ ] Implement `MFCFC`-equivalent: Linear -> InstanceNorm -> LeakyReLU -> a
      small bottleneck projection, applied to DINOv3's patch tokens before
      they get pooled into a per-frame vector (our current pipeline pools
      DINOv3's CLS/pooled output directly — this adapter would sit on the
      **patch-token** representation instead, closer to what DBT-Bleed
      actually adapts)
- [ ] Decide and document: train this adapter jointly with the rest of our
      temporal head, or pretrain/freeze separately? (Their setup keeps CLIP
      frozen and trains only the adapter — our DINOv3 is likewise frozen, so
      the same pattern applies directly)

**Multi-scale Temporal Adapter (MTA)**
- [ ] Implement their `TemporalAdapter`: learnable per-frame position
      embeddings + a small self-attention transformer + residual connection
      + max-pool over time
- [ ] Decide the "multi-scale" mapping onto our architecture: they instantiate
      one full temporal transformer per CLIP depth {6,12,18,24}; our pyramid
      already has 8 levels by *duration scale*, not network depth — the
      natural adaptation is one small MTA-style transformer **per pyramid
      level**, replacing (or augmenting, as an ablation) the parameter-free
      Max/Avg pooling at that level
- [ ] Wire both into `archive_temporal_head_wip/src/kowshik_iae/model.py` as
      an **optional, flagged alternative path** — do not silently replace the
      working `TemporalDetector`; keep the existing parameter-free pyramid
      as the control condition for the ablation in Day 5

---

## Day 5 — Ablation, analysis, writeup

- [ ] Train (or, if compute-constrained, run a smoke-scale version of) three
      variants on the same Strasbourg fold-0 split: (a) current model
      (parameter-free pyramid, the control), (b) + spatial adapter only,
      (c) + spatial adapter + MTA
- [ ] Compare val AP@tIoU across all three, same metric, same split — does
      either addition move bleeding/mechanical AP, and in which direction?
- [ ] Nearest-neighbor / feature-space check (reuse
      `scripts/analyze_pyramid_features.py`'s methodology) on whichever
      variant changes the features most, to see *why* it helped or didn't —
      consistent with how every other finding this phase was grounded in a
      feature-space explanation, not just a metric delta
- [ ] Write the final comparison into `docs/plan.md`: does adding their
      adapter machinery to our lighter pipeline actually buy anything, or
      does our existing parameter-free design already capture what they're
      doing with more parameters? Honest answer either direction is the
      deliverable, not "the adapters must help because they're more
      sophisticated"
- [ ] Assemble the presentation: cross-center result, DBT-Bleed tIoU
      comparison, adapter ablation — in that order, each with its own
      honest caveat stated on the slide, matching this phase's established
      style

---

## Standing reminders carried over from this phase (don't relitigate)

- Never split at frame level; official video-level splits only
- Test set untouched unless a deliberate, stated decision is made to spend it
- Report every AP@tIoU number against its own floor (random-init and/or
  step-prior), not in isolation
- Bleeding + mechanical only — thermal stays out of scope (zero validation
  events on every Strasbourg fold, established earlier)
- Any number not actually measured this week gets written as "not yet
  measured," not estimated
