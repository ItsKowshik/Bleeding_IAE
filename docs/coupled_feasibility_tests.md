# Feasibility tests of the coupled temporal–mask–point model on existing data

*Run 2026-11-19. Plan: `code/localiser/docs/explained.md`, Entry 64 (written before any number was computed). Context: Section 13 of `docs/report.md` (the planned coupled model) and Entry 62.*

## 1. Purpose

The coupled model (temporal, mask and point branches, Section 13.6 of the report) needs clicks on training bleeds and SAM2 masks that do not exist yet. Before building them, we asked which parts of the design can be tested on data we already have, and what those tests say. Two tests qualified:

| test | tests which part of the design | labels it needs |
|---|---|---|
| **1. P0 baseline** | whether the source point is visible in the change of frozen DINOv3 patch tokens around the onset (the premise of coupling 2) | none for training; scored on the 27 items already labelled by the user |
| **2. Proxy coupling 1** | whether a blood-focused summary improves onset prediction (coupling 1, mask → temporal), using a crude colour-based mask in place of the SAM2 mask | dataset onsets only |

Everything else (point and mask branches, couplings 2 to 4, the full model) needs training clicks and SAM2 masks, so it was not run.

**Headline.** Neither test supports the coupled design. Test 1 is negative and triggers the stop rule that was fixed in advance. Test 2 is a null result that points to memorisation and to a proxy mask that is too weak, so it does not say that coupling 1 fails.

## 2. Rules fixed before computing

| test | rule | verdict if met |
|---|---|---|
| 1 | the patch-change peak "beats the image centre" only if the 95% bootstrap interval (over bleeds, 1000 resamples) of *peak minus centre* is above 0 | otherwise coupling 2 has nothing to work with in these features, and this is reported before any training |
| 2 | coupling 1 is supported only if *B1 + blood* beats both *B1* and the *shifted control*, with both 95% intervals (paired video bootstrap, 200 resamples) above 0 | otherwise it is not supported; a null says the proxy is too weak, not that coupling 1 fails |

Primary metric for test 2: mean onset-AP over ±5, ±10, ±30 s at the **last epoch** (not selected on validation), mean of 3 seeds. Best-checkpoint numbers are also reported but are selected on validation and therefore optimistic.

## 3. Input check: the patch caches crop the frame

The DINOv3 patch caches (`code/kowshik/data/features/dinov3_vits16_patches{,_bern}`, 16×16 tokens × 384 per labelled second, float16) were made with timm's default transform, whose logged data config is `input_size (3, 256, 256)`, `crop_pct 1.0`, `crop_mode center`. That is: resize the shorter side to 256, then centre-crop 256×256.

| centre | frame | after resize | visible part of the frame |
|---|---|---|---|
| Strasbourg | 854×480 | 455×256 | x ∈ [0.22, 0.78], y complete |
| Bern | 720×576 | 320×256 | x ∈ [0.10, 0.90], y complete |

So about 44% (Strasbourg) and 20% (Bern) of the frame width is invisible to these features. All 59 source points the user labelled fall inside the visible part (reachability 100%), so the crop did not affect test 1. It will matter for the full dataset, and the plan re-extracts full-frame tokens before any spatial training. The caches are uncompressed `.npz`, so test 1 memory-maps only the seconds it needs. Frame ids of the caches cover every labelled second of `frames_iae.csv` (checked for every video used).

## 4. Test 1: is the bleeding source visible in DINOv3 patch change? (P0)

### 4.1 Question
Coupling 2 feeds the spatial heads the change of patch features around the onset, on the argument that blood *appears* at the source while old blood stays. If that holds in frozen DINOv3 tokens, the largest change should sit on the source.

### 4.2 Data
- 27 items labelled by the user in the portal (blinded protocol, Entry 53/60): 19 bleeds with an onset and visible points (the other labelled items are decoys or bleeds without an onset).
- **59 points**: onset frame, +2 s and +5 s for each bleed (57), plus 2 extra points. Coordinates are normalised to the full frame.

### 4.3 Method
For each bleed, let k0 be the labelled second of the user's onset. For every patch p of the 16×16 grid:

C_p = ‖ mean of x(s,p) over s ∈ [k0, k0+5] − mean of x(s,p) over s ∈ [k0−10, k0−1] ‖₂

The predicted source is the centre of the arg-max patch, mapped from the crop back to the full frame. The same prediction is scored against the onset, +2 s and +5 s points of that bleed. A point counts as correct when its distance to the user's point is below 0.10 (and below 0.05) in normalised full-frame coordinates (the Entry 60 convention).

Variants: cosine distance instead of L2; k0 = the dataset's start instead of the user's onset.

Baselines: image centre; BlooDet zero-shot point (a frame without a confident point counts as a miss); uniform random point (mean of 1000 draws).

### 4.4 Results

| method | within 10% | within 5% | median distance | within 10% at onset / +2 s / +5 s |
|---|---:|---:|---:|---|
| patch change, L2, user onset (primary) | 0.153 (9/59) | 0.051 | 0.329 | 0.11 / 0.16 / 0.21 |
| patch change, cosine, user onset | 0.153 | 0.051 | 0.312 | 0.11 / 0.16 / 0.21 |
| patch change, L2, dataset start | 0.119 | 0.034 | 0.289 | 0.11 / 0.11 / 0.16 |
| **image centre** | **0.288 (17/59)** | 0.102 | 0.133 | 0.37 / 0.21 / 0.32 |
| BlooDet zero-shot (no point = miss) | 0.288 (17/59) | 0.220 | 0.056* | 0.21 / 0.32 / 0.32 |
| uniform random point | 0.032 | 0.008 | – | – |

*Median over the points where BlooDet gives a point, so it is not comparable with the other rows.

Bootstrap over bleeds, 95% interval of *method minus image centre*:

| method | within 10% | within 5% |
|---|---|---|
| patch change, L2, user onset | **[−0.333, +0.051]** | [−0.158, +0.053] |
| patch change, cosine, user onset | [−0.322, +0.051] | [−0.158, +0.053] |
| patch change, L2, dataset start | [−0.373, +0.017] | [−0.175, +0.033] |
| BlooDet | [−0.246, +0.230] | [0.000, +0.254] |

### 4.5 Analysis
1. **The stop rule triggers.** The primary interval is not above 0; the point estimate is 14 points *below* the image centre. The patch-change peak is above random placement (0.153 vs 0.032, about 5×), so the change map carries some spatial information, but less than putting the point at the middle of the image.
2. **The image-centre baseline is strong.** 29% of the user's points fall within 10% of the image centre, which says surgeons keep the camera on the bleeding area. Any point model must beat this, and a model trained on few clicks risks learning exactly this centre bias.
3. **BlooDet is precise when it fires, but not better than the centre at 10%.** At 5% it reaches 22% against 10% for the centre (interval [0.000, +0.254], borderline above 0), and its median distance on the points it gives is 0.056. At 10% it ties the centre, because it gives no point on part of the frames.
4. **Why patch change fails (hypotheses, not tested here).**
   - Frozen DINOv3 features organise frames by context (Section 6 of the report), so what changes most around the onset may be an instrument or the camera moving, not new blood.
   - A 16×16 patch of a 256-px crop is about 6% of the frame width, close to the 10% tolerance, so one patch of error is already a large share of the budget.
   - Using the user's onset instead of the dataset's start helps slightly (0.153 vs 0.119) but not significantly.
5. **Consequence for the design.** Coupling 2 cannot rely on raw patch change. It would need a spatial head trained with clicks (the planned route), or features that resolve finer detail than 16×16 patches of a cropped frame.

### 4.6 Caveats
Small sample: 19 bleeds, 59 points, intervals roughly ±0.2 wide. One annotator. The patch features are cropped (no effect here, see Section 3). The rule uses the image centre as the bar; a stricter test would use a trained point model.

## 5. Test 2: coupling 1 with a proxy blood mask

### 5.1 Question
Coupling 1 gives the temporal branch a blood-focused summary (mask-weighted patch pooling, blood area and its growth). Does that improve onset prediction? The real mask (SAM2 from clicks) does not exist yet, so a colour-threshold proxy stands in for it.

### 5.2 Proxy features
For each labelled second k of the 100 fold-0 train and validation videos, JPEG k is resized (shorter side to 256, `INTER_AREA`) and centre-cropped to 256×256, matching the patch tokens. A pixel is "blood-red" when, in OpenCV HSV, H ≤ 10 or H ≥ 170, S ≥ 100 and 40 ≤ V ≤ 200. The share of such pixels in each cell of a 16×16 grid gives a per-patch mask m(k,p). From it:

| part | dim | definition |
|---|---:|---|
| `bpool` | 384 | Σ_p m(k,p)·x(k,p) / (Σ_p m(k,p) + 1), blood-weighted pooling of the patch tokens |
| `area` | 3 | mean_p m(k,p); its change over 5 s; max_p m(k,p) |
| `change` | 3 | mean, max and 90th percentile over p of ‖mean x over [k, k+4] − mean x over [k−5, k−1]‖₂ |

All dimensions are standardised with the mean and sd of the **training** videos' labelled seconds only. A **shifted control** has the same arrays, with each video circularly shifted in time by a seeded random offset of at least 600 s (the same offset for all parts of a video). It keeps the distribution and the internal consistency of the features and breaks their alignment with the video.

Cache build: CPU job 7919, 100 videos, 45 min, 0 errors.

**Checks before training:** every video aligns with the label frame ids; standardised training features have mean 0 and sd 1; the shifted copy contains the same values in a different order. The signal is weak: the within-video correlation with the bleeding label is 0.10 for blood area and −0.03 for the change statistic. The mean blood area is also high in the videos we logged (0.43 to 0.68 of cells), so the colour rule marks most of the frame as blood-red.

### 5.3 Arms and training
The onset model is B1 of Entry 54: offline, from scratch, the localiser's temporal backbone, a per-second onset heatmap head plus an auxiliary state head. Data: 80 training videos (420,262 s, 367 onsets) and 20 validation videos (119,050 s, 33.1 h, 107 onsets). 30 epochs, batch 2, AdamW lr 1e-4, weight decay 0.05, 3 warm-up epochs, EMA 0.999, 4096-s crops, speed jitter ×0.8–1.25, input dropout 0.3, fp32; 3.2 M parameters (3.33 M with the 390-d proxy). Each run takes 1.1 to 1.5 min on a V100 (WSAI-04). 3 seeds per arm (0, 1, 2). The proxy enters as extra input through the existing `data.extra_cache` path, concatenated after the 2304-d DINOv3 vector.

| arm | input | purpose |
|---|---|---|
| **B1** | DINOv3, 2304-d | baseline (re-run in the same batch) |
| **B1 + blood (primary)** | + `bpool` + `area` + `change`, 2694-d | coupling 1 with the proxy |
| B1 + blood, low-dim | + `area` + `change`, 2310-d | the same without the 384-d vector |
| B1 + blood, shifted | the primary features, misaligned, 2694-d | control: same distribution, no alignment |

**Reproduction check.** The B1 re-run has best epochs 12 / 24 / 14, identical to Entry 54, and a last-epoch mean of 0.162, identical to the 0.162 of Entry 54. The cache, training and scoring pipeline therefore reproduce earlier results.

### 5.4 Results

**Table A. Mean onset-AP (validation, 107 onsets), mean ± sd over 3 seeds.**

| arm | last epoch (primary) | per seed | best checkpoint (selected on validation) |
|---|---:|---|---:|
| B1 | **0.1619 ± 0.0039** | 0.166 / 0.164 / 0.157 | 0.1792 |
| B1 + blood (primary) | 0.1556 ± 0.0219 | 0.187 / 0.141 / 0.140 | 0.1655 |
| B1 + blood, low-dim | 0.1627 ± 0.0109 | 0.175 / 0.165 / 0.148 | 0.1790 |
| B1 + blood, shifted | 0.1284 ± 0.0038 | 0.129 / 0.123 / 0.133 | 0.1388 |

Chance onset-AP is 0.014 to 0.017 for every arm.

**Table B. Last-epoch detail (mean of 3 seeds).**

| arm | onset-AP @5 s | @10 s | @30 s | recall at 1 false alarm/h (±10 s) | median abs. error (≤30 s) |
|---|---:|---:|---:|---:|---:|
| B1 | 0.125 | 0.155 | 0.207 | 0.153 | 4.5 s |
| B1 + blood | 0.114 | 0.143 | 0.211 | 0.115 | 8.0 s |
| B1 + blood, low-dim | 0.115 | 0.160 | 0.212 | 0.178 | 5.2 s |
| B1 + blood, shifted | 0.088 | 0.114 | 0.184 | 0.112 | 7.8 s |

Recall at 1 false alarm per hour by grade (grade 1 / 2 / 3–5): B1 0.12 / 0.17 / 0.16; blood 0.09 / 0.11 / 0.19; low-dim 0.11 / 0.22 / 0.19; shifted 0.10 / 0.11 / 0.16.

**Table C. Paired video bootstrap, 95% interval of the difference in mean onset-AP (200 resamples).**

| difference | last epoch | best checkpoint |
|---|---|---|
| **blood − B1** | **[−0.049, +0.028]** | [−0.056, +0.010] |
| **blood − shifted** | **[−0.019, +0.066]** | [−0.011, +0.073] |
| low-dim − B1 | [−0.015, +0.018] | [−0.017, +0.021] |
| shifted − B1 | [−0.074, +0.0005] | [−0.098, +0.002] |

**Table D. Training loss at epoch 30 (mean of 3 seeds).**

| arm | total | onset | state |
|---|---:|---:|---:|
| B1 | 1.39 | 0.95 | 0.43 |
| B1 + blood | 0.64 | 0.28 | 0.36 |
| B1 + blood, low-dim | 1.36 | 0.92 | 0.43 |
| B1 + blood, shifted | 0.63 | 0.26 | 0.36 |

### 5.5 Analysis
1. **The rule is not met.** The primary arm is not better than B1 (0.156 vs 0.162, interval [−0.049, +0.028]) and its interval against the shifted control includes 0. The same holds at the best checkpoint. Coupling 1 with this proxy is **not supported**.
2. **The primary arm is also less stable.** Its seed spread is 0.022 against 0.004 for B1 (one seed reaches 0.187, two sit at 0.14). Recall at 1 false alarm per hour and the median error are worse than B1.
3. **Memorisation, not information, drives the training-loss drop.** The two arms with the 384-d vector fit the training videos far better (onset loss 0.28 and 0.26 vs 0.95), yet validation does not improve. The shifted arm shows the same low training loss while being *worse* on validation, so the drop does not depend on the features being aligned with the video: a 384-d per-second vector gives each training second a nearly unique identifier that the model can memorise. This matches the earlier finding that the localiser fits its training videos far better than validation (per-second AUPRC 0.70 vs 0.44 in the project's audit).
4. **The primary's apparent edge over the shifted control is not evidence for blood.** The point estimate (+0.027) comes from the shifted control being worse than B1 (−0.034): misaligned features act as structured noise that the model cannot ignore. The interval includes 0.
5. **The low-dim arm equals B1.** With only 6 extra dimensions the model cannot memorise, and nothing improves: 0.163 vs 0.162 at the last epoch, 0.179 vs 0.179 at the best checkpoint, interval [−0.015, +0.018]. Its higher recall at 1 false alarm per hour (0.178 vs 0.153) was not tested and sits within seed spread. So the blood-area and change statistics add no usable onset information on top of DINOv3.
6. **The proxy mask is too weak (the likely cause of the null).** A colour threshold marks all red tissue, not only new blood: the mean blood area is 0.43 to 0.68 of the cells in the videos we logged, so area barely varies with bleeding (within-video correlation 0.10). It also marks old pooled blood and instruments' reflections. Coupling 1 depends on a mask that isolates the bleeding region and its growth, which this one does not.
7. **This does not show that coupling 1 fails.** It shows that a crude colour mask plus a high-dimensional pooled vector does not help. The planned SAM2 masks are untested, and Entry 55's result (a real BlooDet area signal, fixed fusion, +0.033 onset-AP) remains the evidence that blood-area information can help onsets.

### 5.6 Caveats
Validation only; 3 seeds; one operating setting per rule. Best-checkpoint numbers are selected on validation and are optimistic (they agree in direction with the last-epoch numbers). The proxy's resize uses OpenCV `INTER_AREA`, whereas the patch tokens used PIL bicubic, so the grid cells are aligned in layout but not pixel-identical.

## 6. What the two tests tell us together

| question | answer from these tests |
|---|---|
| can frozen DINOv3 patch change locate the source (premise of coupling 2)? | no: 15% within 10%, against 29% for the image centre |
| does a blood-area summary from a colour proxy help onset prediction (coupling 1)? | no gain; a 384-d spatial summary is memorised |
| is a point model worth building? | the bar to beat is the image centre (29% within 10%) and BlooDet (22% within 5%); only a trained model can beat these |
| lessons for the planned model | (a) never add a high-dimensional per-second spatial vector without a bottleneck or strong dropout; (b) low-dimensional summaries are safe but uninformative when the mask is weak; (c) always include a shifted/misaligned control, because a lower training loss on the real features proves nothing |

**What remains untested.** Training of the mask and point branches, couplings 2 to 4, two-round training, and the joint metric (onset within ±5 s and point within 10%). All of them need dataset steps 2 to 5 (SAM2 masks, portal, clicks on 136 training and 80 validation bleeds).

**What this does to the plan.** The planned route, trained point and mask heads on real labels, is unchanged and is now the only route left, since the two shortcuts that need no new labels did not work. The risk list gains a concrete item: memorisation of high-dimensional spatial inputs (Section 13.9 of the report).

## 7. Reproduction

| step | command or file | output |
|---|---|---|
| test 1 | `python scripts/p0_source_point_baselines.py` | `runs/localiser/analysis_coupled_p0/report.json` |
| proxy cache | `sbatch slurm/proxy_blood_cache.sbatch` (job 7919), `scripts/build_proxy_blood_cache.py` | `data/localiser/features/proxy_blood_1fps{,_shift}/` |
| smoke | job 7927 (3 epochs, 2+2 videos; not a result) | – |
| training | jobs 7928–7937, 7939, 7940; configs `configs/onset_e64_{b1,blood,lowdim,shift}.yaml`, `--set run.seed={0,1,2}` | `runs/localiser/onset_e64_<arm>_seed<k>/` |
| scoring | job 7941, `scripts/eval_onset_e64.py` | `runs/localiser/analysis_onset_e64/report.json` |

All scripts are in `code/localiser`. Per-experiment prose: Entry 64 of `code/localiser/docs/explained.md`.
