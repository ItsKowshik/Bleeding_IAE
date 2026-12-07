# Bleeding IAE: temporal detection of bleeding adverse events in laparoscopic gastric bypass video

Which seconds of a laparoscopic gastric bypass video contain a bleeding adverse event, when does each one start and end, and, as the next step of this work, **when and where in the image does a bleed begin?** This repository holds the code, run records, figures and write-ups of a project that moves from per-frame classification to temporal event detection on frozen DINOv3 features, tests ideas from a recent published bleeding detector (DBT-Bleed) as controlled ablations, measures how well the results transfer to a second hospital, and then narrows the problem to an onset-and-source-point task that needs its own labels.

> **Status (December 2026): research in progress.** All numbers are validation numbers from single runs (seed 1234) unless stated otherwise. The official test split has not been used. Single-run differences below about 0.03 AP@tIoU are within epoch-to-epoch noise ([Section 6.4](#64-how-much-of-each-gain-is-real)).

**Start with [`docs/report.md`](docs/report.md)**, the full technical report. This README is the guided tour.

---

## Contents

1. [Project at a glance](#1-project-at-a-glance)
2. [Why this problem](#2-why-this-problem)
3. [Data](#3-data)
4. [Task and metric](#4-task-and-metric)
5. [Method](#5-method)
6. [Results](#6-results)
7. [Problems found and fixed](#7-problems-found-and-fixed)
8. [Lessons learned](#8-lessons-learned)
9. [New direction: onset and source point](#9-new-direction-onset-and-source-point)
10. [Month-by-month log](#10-month-by-month-log)
11. [Repository structure](#11-repository-structure)
12. [Reproducing](#12-reproducing)
13. [Papers and references](#13-papers-and-references)
14. [Data, licences and notices](#14-data-licences-and-notices)
15. [Limitations and honest status](#15-limitations-and-honest-status)

---

## 1. Project at a glance

| | |
|---|---|
| **Task** | Temporal detection of bleeding (and mechanical injury) events: predict the start and end of every event in a surgical video. Next phase: the onset time and the source point of a bleed. |
| **Data** | MultiBypass140: 140 laparoscopic Roux-en-Y gastric bypass videos from two hospitals (Strasbourg, Bern), one labelled frame per second, 770,696 labelled seconds in total. |
| **Encoder** | DINOv3 ViT-S/16, frozen, one 384-d embedding per second (or 256 patch tokens per second for the adapters). |
| **Detector** | Two 1-D convolutions, a parameter-free Max/Avg pooling pyramid with 8 levels, anchor-free classification and regression heads, Soft-NMS. 889,860 trainable parameters; trains in 14 minutes on a CPU. |
| **Metric** | Average precision at temporal IoU 0.1 to 0.5 (AP@tIoU), always shown next to two floors: a randomly initialised network and a no-image operative-step prior. |
| **Best in-domain** | Bleeding AP@tIoU 0.216 at the selected epoch (0.187 as the mean of the last 10 epochs) with a spatial adapter, against 0.172 (0.158) for the control. |
| **Cross-hospital** | The control keeps 76% of its score on the unseen hospital (0.131); the best in-domain model keeps 43% (0.092). |
| **Main finding** | With frozen generic features and "inside an annotated interval" labels, architecture changes give effects the size of the noise, and capacity bought in-domain fit at the cost of transfer. The limit is what the inputs and labels express, which motivated the onset and source-point direction. |

---

## 2. Why this problem

Intraoperative adverse events (IAEs) such as bleeding, mechanical injury, thermal injury, ischaemic injury and insufficient anastomosis closure are clinically important, and MultiBypass140 annotates them second by second. A frame classifier answers "is something wrong in this frame?" and was found to be largely explained by the operative schedule alone. A useful assistant has to say **when an event starts and ends**, and ideally **where the blood comes from**. That is a temporal detection problem, scored with the standard temporal-action-detection metric, and then a spatial one that has no public labels.

Bleeding dominates the data (87.7% of IAE seconds), so everything here is in practice **bleeding detection**.

---

## 3. Data

MultiBypass140, official video-level splits, Strasbourg fold 0 (40 train / 10 validation / 20 test videos). Splits are by video, never by frame, because adjacent seconds are near-duplicates.

| | Strasbourg | Bern |
|---|---|---|
| Videos | 70 | 70 |
| Frame size | 854 x 480 | 720 x 576 |
| Labelled seconds | 464,789 | 305,907 |
| Mean procedure length | 1 h 50 min | 1 h 12 min |
| Share of IAE seconds | 7.88% | 11.03% |

**Events used in the detector experiments** (contiguous runs of positive seconds, Strasbourg fold 0):

| split | videos | seconds | bleeding events | mechanical events |
|---|---:|---:|---:|---:|
| train | 40 | 253,912 | 194 | 36 |
| validation | 10 | 72,553 | 63 | 8 |
| test (unused) | 20 | 138,324 | 100 | 16 |
| Bern (zero-shot only) | 70 | 305,907 | 291 | 57 |

Bleeding events have a median duration of 62 s (middle half 31 to 126 s, range 3 to 504 s); mechanical events 18 s (8 to 95 s). These durations chose the pyramid depth.

**Scope decisions made from the label audit.** Thermal injury has no validation events in any Strasbourg fold, ischaemic injury has no training events in fold 0, and insufficient closure has one. Only bleeding, and arguably mechanical injury, can be modelled. The audit also found 5 label rows without an image, 20 frames with two bleeding severities (kept as recorded), a file-naming bug in the upstream loader, and that "positive" means "inside an annotated interval", not "visible in this frame". Details: [`docs/report.md`, Section 3](docs/report.md).

---

## 4. Task and metric

**Primary metric.** For each class, AP@tIoU at thresholds 0.1, 0.2, 0.3, 0.4 and 0.5, averaged. A prediction is a true positive when its temporal IoU with a not-yet-matched ground-truth event reaches the threshold. This is the metric of the reference paper "When do they StOP?".

**Floors reported with every result.**

| floor | bleeding | mechanical |
|---|---:|---:|
| randomly initialised network (epoch 0) | 0.0019 | 0.0031 |
| operative-step prior (scores each second by its step's training positive rate; no image read) | 0.0754 | 0.0034 |

---

## 5. Method

```mermaid
flowchart LR
    V["Laparoscopic video<br/>1 labelled frame per second"] --> E["DINOv3 ViT-S/16<br/>frozen"]
    E -->|"pooled 384-d vector"| P["Per-second<br/>feature sequence"]
    E -->|"256 patch tokens x 384"| SA["Spatial adapter<br/>optional"]
    SA --> P
    P --> TA["Temporal adapter<br/>optional, windowed attention"]
    TA --> B["Conv backbone<br/>2 x Conv1d k3 + LayerNorm<br/>384 to 256 channels"]
    P -->|"control"| B
    B --> PY["Max + Avg pooling pyramid<br/>8 levels, cells of 1 s to 128 s"]
    PY --> H1["Classification head<br/>bleeding, mechanical"]
    PY --> H2["Regression head<br/>distance to start and end"]
    H1 --> N["Soft-NMS"]
    H2 --> N
    N --> O["Events<br/>start, end, score"]
    O --> M["AP@tIoU 0.1 to 0.5"]
```

| component | specification |
|---|---|
| Encoder | DINOv3 ViT-S/16 (`timm/vit_small_patch16_dinov3.lvd1689m`), frozen; input 256 x 256, centre crop. |
| Backbone | Two Conv1d layers (kernel 3) with channel LayerNorm, 384 to 256 channels. |
| Pyramid | `Z_l = MaxPool(Z_{l-1}) + AvgPool(Z_{l-1})`, kernel 2, stride 2, levels 0 to 7. Parameter-free. Level `l` handles events of 2^l to 2^(l+1) seconds. |
| Heads | Shared across levels. Classification: one sigmoid per class. Regression: class-agnostic distances to the start and end. Anchor-free. |
| Loss | `(1/N_pos) * sum(IoU * focal + DIoU) + (1/N_neg) * sum(focal)`, focal alpha 0.25 and gamma 2, 1-D DIoU on (start, end). |
| Inference | Every position with score above 0.001 becomes a proposal; Gaussian Soft-NMS (sigma 0.5), at most 200 per class and video. |
| Training | AdamW, lr 1e-4, 40 epochs, one whole video per step, fp32, no augmentation, seed 1234. |

**Variants tested as single-variable ablations** (everything downstream identical to the control):

| variant | what changes | extra parameters |
|---|---|---:|
| Spatial adapter | learned attention pooling over the 256 patch tokens plus a residual MLP, replacing DINOv3's own pooling | 99,969 |
| Multi-depth spatial adapter | the same on two depths (DINOv3 blocks 5 and 11), fused | 150,274 |
| Temporal adapter, 2 or 5 layers | self-attention over the per-second sequence in windows of 512 s, gated residual, before the backbone | 3.7 M / 9.1 M |

All residual adapters are **zero-initialised so they start as the identity**. Getting this right changed two conclusions ([Section 7](#7-problems-found-and-fixed)).

---

## 6. Results

### 6.1 Headline (Strasbourg fold 0 validation, bleeding AP@tIoU)

| model | parameters | selected epoch | mean of epochs 30 to 39 | Bern zero-shot |
|---|---:|---:|---:|---:|
| random initialisation | 889,860 | 0.002 | | |
| no-image step prior | 0 | 0.075 | | 0.077 |
| DBT-Bleed, reproduced on our split (clip windows) | frozen CLIP ViT-L | 0.103 | | |
| **control**: DINOv3 + pyramid | 889,860 | 0.172 | 0.158 | **0.131** |
| spatial adapter v1 (residual not zero-initialised) | 989,829 | 0.184 | 0.162 | 0.125 |
| **spatial adapter v2** (zero-initialised residual) | 989,829 | **0.216** | **0.187** | 0.092 |
| multi-depth adapter v1 (no residual) | 1,040,134 | 0.142 | 0.110 | |
| multi-depth adapter v2 | 1,040,134 | 0.181 | 0.146 | |
| temporal adapter, 2 layers | 4,635,397 | 0.168 | 0.151 | 0.127 |
| temporal adapter, 5 layers | 9,958,789 | 0.176 | 0.155 | 0.117 |

Mechanical injury is not learned by any variant (all values between 0.002 and 0.008, below the floors); it has no visual signature in the frozen features.

### 6.2 Training curves

![Validation bleeding AP@tIoU per epoch for every variant](docs/figures/training_curves_bleeding_ap.png)

*Per-epoch validation bleeding AP@tIoU. Blue: the variant; grey: the control; dot: the selected epoch; dashed: mean of epochs 30 to 39. The last panel is DBT-Bleed.*

### 6.3 In-domain fit versus transfer to the second hospital

![Selected epoch, stable mean and Bern score per variant](docs/figures/selected_vs_stable_vs_bern.png)

*Orange: selected epoch. Blue: mean and spread of epochs 30 to 39. Green: Bern zero-shot. The ranking by Bern score differs from the ranking by in-domain score.*

| variant | Strasbourg validation | Bern | Bern / Strasbourg |
|---|---:|---:|---:|
| control | 0.172 | 0.131 | 0.76 |
| spatial adapter v1 | 0.184 | 0.125 | 0.68 |
| spatial adapter v2 | 0.216 | 0.092 | 0.43 |
| temporal adapter, 2 layers | 0.168 | 0.127 | 0.76 |
| temporal adapter, 5 layers | 0.176 | 0.117 | 0.67 |

Hospitals differ in resolution, base rate and procedure length, and a single aggregate cannot separate those causes from a genuine failure to generalise.

### 6.4 How much of each gain is real

Every result above is one run at the best validation epoch. To measure selection bias, the last 10 epochs of every run were averaged. The selected epoch overstates every model by 0.014 to 0.035. **Only the fixed spatial adapter stays clearly ahead of the control** (+0.029). The gains of the first spatial adapter (+0.005), the fixed multi-depth adapter (-0.012) and the 5-layer temporal adapter (-0.002) are within noise. Multiple seeds and a video-level bootstrap are the next requirement for any claim at this scale.

### 6.5 DBT-Bleed reproduction

DBT-Bleed (CLIP ViT-L/14 with learned adapters and prompts) was trained from scratch on our split with its own code (about 7.6 h on one V100) and scored with our metric by treating each scored 300-frame window as a candidate interval. Best AP@tIoU: **0.103** (epoch 38). It has no boundary regression, so a short event inside a long window cannot reach a high temporal IoU: a structural ceiling, not a training deficiency. This turned a whole-architecture comparison into the component ablations above. Caveat: at one frame per second a 300-frame window spans 300 s, much longer than the clips of the original paper.

### 6.6 What frozen DINOv3 features encode (before any training)

| analysis | finding |
|---|---|
| Attention maps | Attention sits on specular glare and instruments, not on the injury site. |
| PCA-to-RGB of patch tokens | Clusters follow tissue type and material; the injury shares the colour of nearby tissue. |
| Cross-video nearest neighbours (top 10, same video excluded) | Bleeding frames retrieve bleeding frames 1.89x above the base rate. Mechanical-injury frames are not enriched at all (1.21x for their own class, 1.02x for negatives). |
| Untrained Max/Avg pooling | Pulls a confused pair together by +0.018 and an easy control pair by +0.127: pooling homogenises, it does not separate. |
| Trained pyramid (control checkpoint) | Bleeding self-enrichment grows with cell size, 1.56x at 1 s to 2.34x at 64 s. Mechanical stays near chance. |

<table>
<tr>
<td><img src="docs/figures/attention_maps_bleeding_mechanical_background.png" alt="Attention maps on bleeding, mechanical and background frames"></td>
<td><img src="docs/figures/pca_rgb_bleeding_vs_mechanical.png" alt="PCA to RGB of patch tokens"></td>
</tr>
<tr>
<td align="center"><em>Attention concentrates on glare and instruments.</em></td>
<td align="center"><em>Patch features follow tissue type, not injury.</em></td>
</tr>
</table>

---

## 7. Problems found and fixed

| # | problem | cause | fix | effect |
|---|---|---|---|---|
| 1 | Pretrained weights inaccessible | the original repository is access-gated | an ungated mirror with identical weights | none |
| 2 | Downloads hung on GPU nodes | no internet on compute nodes; IPv6 unrouted | download on the login node over IPv4, run offline | none |
| 3 | Multi-depth adapter 0.142, below the control | no residual path: the detector saw an untrained MLP at initialisation | residual against the mean-pooled vector, zero-initialised last layer | 0.142 to 0.181 |
| 4 | Single-depth adapter not an identity at start | residual present but the refine layer was not zero-initialised | zero-initialise it | 0.184 to 0.216 |
| 5 | Crash when moving to GPU | `.numpy()` on CUDA tensors in decoding; the control had only run on CPU | `.cpu()` before `.numpy()` | none |
| 6 | CUDA out of memory at epoch 8 | evaluation ran with autograd enabled; two depths doubled the memory | evaluate under `torch.no_grad()` | memory only |
| 7 | Full attention impossible on 10,705-second videos | quadratic cost, untrainable position table | windows of 512 s with a zero-initialised gate | enabled the temporal ablation |
| 8 | DBT-Bleed threshold tuned on its own test set | found by reading its `test.py` | report AUC, AP and our AP@tIoU instead | interpretation of its paper |

---

## 8. Lessons learned

1. **Measure the noise before reading a difference.** With 194 training bleeds, validation AP@tIoU moves by 0.01 to 0.03 between neighbouring epochs, and best-epoch selection adds a bias of the same size.
2. **Initialise every residual adapter at identity.** Otherwise the ablation also changes the detector's input at step 0.
3. **In-domain fit and cross-hospital robustness trade off.** Each variant that fitted Strasbourg better transferred worse.
4. **Look at the features before training.** The nearest-neighbour study predicted that mechanical injury would not be learned, and it was not, despite having more training events than the comparable class in the reference paper.
5. **Compare components, not whole architectures,** when one model cannot output what the metric needs.
6. **Read the evaluation code of every baseline.**
7. **Record provenance automatically.** Every run stores its command, job id, library versions, seed and wall time.

---

## 9. New direction: onset and source point

### 9.1 How the problem was narrowed

```mermaid
flowchart TD
    A["A: Is any IAE in this frame?<br/>per-frame AUPRC 0.30, mostly bleeding"] --> B["B: When do events start and end?<br/>bleeding + mechanical, AP@tIoU"]
    B --> C["C: Does frozen DINOv3 see injuries?<br/>bleeding partly, mechanical not at all"]
    C --> D["D: Is the published DBT-Bleed better?<br/>no boundary regression, 0.103"]
    D --> E["E: Do its components help?<br/>gains within noise, cost at the second hospital"]
    E --> F["F: When and where does a bleed start?<br/>onset + source point"]
    F --> G["Own labels and a coupled<br/>temporal, mask and point model"]
```

Why onset and source point: it is the clinically actionable part; the start is better defined than the end (in a blinded relabelling of the first 19 bleeds, 14 onsets fell within 2 s of the dataset's start); spatial blood evidence helped onset detection (BlooDet's area signal raised onset average precision from 0.162 to 0.195, bootstrap interval of the gain [+0.018, +0.051]) but not whole-segment ranking (0.254 to 0.259, interval [-0.001, +0.012]); and a source-point label is tied to the injury by definition. Full argument: [`docs/report.md`, Section 12](docs/report.md).

### 9.2 Building a source-point dataset: a few clicks per bleed

```mermaid
flowchart LR
    L["Dataset labels<br/>start and end of each bleed"] --> I["Blinded items<br/>156 bleeds + 30 decoys"]
    I --> A["Pass A in a labelling portal<br/>onset, source click, pool clicks"]
    A --> S["Batch job on GPU<br/>SAM 2 masks + point tracker"]
    S --> R["Pass B review<br/>accept, redo, skip"]
    R --> D["Dataset v1<br/>onset, source point, mask"]
```

Items are blinded and shuffled so the labeller's onset is an independent second opinion on the dataset's start; at most two bleeds per training video are drawn with a fixed seed; decoys are stretches where an earlier model fires although nothing is annotated. 186 training items (66,900 frames, 186 clips) are extracted; steps 2 to 5 (SAM 2 and tracker test, portal passes, pilot, labelling) are pending.

### 9.3 The planned coupled model

```mermaid
flowchart LR
    X["DINOv3 patch tokens<br/>16 x 16 x 384 per second"] --> T["Temporal branch<br/>when: onset curve + state"]
    X --> M["Mask branch<br/>where is blood"]
    X --> P["Point branch<br/>where does it start"]
    M -->|"1 blood-focused summary, area growth"| T
    T -->|"2 patch change, active vs residual"| M
    T -->|"2 patch change, active vs residual"| P
    M -->|"3 search inside the blood"| P
    P -->|"4 region grows from the source"| M
    T --> O["Output<br/>onset time + source point + region"]
    M --> O
    P --> O
```

Each coupling is tied to a measured problem: the temporal branch knows **when** but not where; the mask branch knows where blood is but not which blood is new; the point branch knows where a bleed starts but has few labels. Time is what separates new blood from old, which a single-image detector cannot use. Cross-inputs are detached first, all residuals are zero-initialised, and the primary metric is the share of bleeds with an onset within 5 s **and** a source point within 10% of the image, at one false alarm per hour.

### 9.4 What could be tested without the new labels

Two tests ran on existing data, both with pass/fail rules fixed beforehand ([`docs/coupled_feasibility_tests.md`](docs/coupled_feasibility_tests.md)):

| test | result |
|---|---|
| Is the source visible in the change of frozen DINOv3 patch tokens around the onset? (59 labelled points, 19 bleeds) | **No.** The largest-change patch lands within 10% of the labelled point in 15% of cases, against 29% for the image centre. |
| Does a blood-colour proxy mask, fed to the onset model, help? (3 seeds, 107 validation onsets) | **No gain.** 0.156 against 0.162 for the baseline, interval [-0.049, +0.028]. The 384-d input is memorised (training loss 0.28 against 0.95 for the baseline) and the misaligned control is worse (0.128). |

Neither shortcut works, so the planned route (trained point and mask heads on real clicks and SAM 2 masks) is the one left to test.

---

## 10. Month-by-month log

```mermaid
gantt
    title Work timeline 2026
    dateFormat YYYY-MM-DD
    axisFormat %b %d
    section Baseline detector
    DINOv3 setup features and control detector :done, 2026-08-25, 2026-08-27
    Feature-space analyses and figures :done, 2026-08-28, 2026-09-21
    Bern cross-centre check :done, 2026-09-25, 2026-09-26
    section DBT-Bleed and adapters
    DBT-Bleed reproduction :done, 2026-09-28, 2026-09-29
    Spatial and multi-depth adapters :done, 2026-09-28, 2026-10-01
    Temporal adapters :done, 2026-10-07, 2026-10-08
    section New direction
    Onset and source point added :milestone, 2026-10-12, 0d
    BlooDet tests and onset prediction :done, 2026-10-12, 2026-10-27
    Coupled model and dataset plan :done, 2026-11-11, 2026-11-13
    Feasibility tests :done, 2026-11-19, 2026-11-20
    section Publishing
    Report and repository :done, 2026-11-13, 2026-12-07
```

Items marked **(localisation workstream)** come from a separate repository of the same project that is not part of this one; they are included for context.

### August 2026

| date | what | result |
|---|---|---|
| Aug 25 | Environment and DINOv3 smoke test | Offline load in 1.9 s, 384-d output, 21.6 M parameters, 0.10 GB GPU memory. |
| Aug 26 | Pooled features for all 70 Strasbourg videos | 464,789 frames in 477 s (about 970 images/s). |
| Aug 26 | Control detector `temporal_v1` (CPU, 14 min) | Bleeding AP@tIoU **0.172**, 2.3x the step prior; mechanical 0.002 (not learned). |
| Aug 26 to 28 | Attention maps, PCA-to-RGB, nearest-neighbour figures | Frozen features follow context, not injury ([Section 6.6](#66-what-frozen-dinov3-features-encode-before-any-training)). |
| Aug 28 | Temporal detector moved to `archive_temporal_head_wip/` | Feature-space work became the weekly focus. |
| Aug 29 | Presentation script ([`docs/presentation_guide.md`](docs/presentation_guide.md)) | |

### September 2026

| date | what | result |
|---|---|---|
| Sep 13 | Line-by-line code walkthrough ([`docs/code_walkthrough.md`](docs/code_walkthrough.md)) | |
| Sep 25 | Pooled features for the 70 Bern videos; zero-shot cross-hospital check | 305,907 frames in 273 s. Bleeding **0.131** on Bern (-24%); step prior transfers almost unchanged (0.075 to 0.077). |
| Sep 25 | Code analysis of DBT-Bleed ([`docs/dbt_bleed_analysis.md`](docs/dbt_bleed_analysis.md)) | Simplest adapter is the one used; its F1 threshold is tuned on the test set. |
| Sep 28 | DBT-Bleed trained on our split (7.6 h) and scored with AP@tIoU | **0.103**; structurally capped (Section 6.5). |
| Sep 28 | Patch-token cache for Strasbourg (86 GB); adapter code | Needed by the spatial adapters. |
| Sep 28 to 29 | GPU smoke runs | Exposed the CPU-only decoding bug (Section 7, #5). |
| Sep 29 | Spatial adapter v1 | 0.184 (+6.9%). |
| Sep 29 | Bern patch tokens; block-5 tokens; multi-depth adapter v1 | First attempt ran out of memory (#6); v1 reached **0.142**, below the control. |
| Sep 30 | Systematic bug hunt | Missing residual and non-identity initialisation found (#3, #4). |
| Sep 30 | Version 2 runs | Spatial **0.216**, multi-depth 0.181; Bern retest of spatial v2 **0.092** (-57%). |
| Sep 30 | Attention-of-adapter figures; presentation notes | |

### October 2026

| date | what | result |
|---|---|---|
| Oct 2 | Block-5 tokens for Bern | Prepared the multi-depth transfer check (never run). |
| Oct 5 | Presentation of the adapter results ([`docs/presentation_2026-10-05.md`](docs/presentation_2026-10-05.md)) | |
| Oct 7 | Temporal adapters, 2 and 5 layers | 0.168 and 0.176 in-domain; 0.127 and 0.117 on Bern. No clear gain. |
| Oct 9 to 10 | **(localisation workstream)** Stronger localiser tested across hospitals; a blood-dynamics stream tested | Trained on one hospital only it keeps about 75% of its score on the other (0.199 against 0.264); the blood-dynamics stream was a no-go. |
| Oct 12 | **Onset and source point added as outputs of the task** | Direction change ([Section 9](#9-new-direction-onset-and-source-point)). |
| Oct 12 | **(localisation workstream)** BlooDet (bleeding region and point detector) run zero-shot; labelling portal built | Reproduced the published numbers; a blinded labelling tool for onsets and source points. |
| Oct 15 to 19 | **(localisation workstream)** Onset-prediction framework; BlooDet signal fused with onset candidates; alignment and pipeline audits | Onset average precision 0.162 to **0.195**; audits found and fixed label-axis and grade-attribution issues, and earlier results were re-checked against the fixes. |
| Oct 25 to 26 | **(localisation workstream)** First 27 blinded clips labelled | 14 of 19 onsets within 2 s of the dataset's start; BlooDet's points agree with the labels in 17 of 60 cases, the same as the image centre. |

### November 2026

| date | what | result |
|---|---|---|
| Nov 11 | **(localisation workstream)** BlooDet's signal fused with whole-segment predictions | No gain (0.254 to 0.259, interval includes 0). |
| Nov 11 | Coupled model designed; source-point dataset planned | [Sections 9.2 and 9.3](#92-building-a-source-point-dataset-a-few-clicks-per-bleed). |
| Nov 11 to 12 | 186 blinded training items selected and extracted | 156 bleeds + 30 decoys; 66,900 frames and 186 clips; all checks passed. |
| Nov 13 | Technical report written, with training-curve figures and the stability analysis | [`docs/report.md`](docs/report.md). |
| Nov 19 | Feasibility tests of the coupled model | Both negative ([Section 9.4](#94-what-could-be-tested-without-the-new-labels)). |

### December 2026

| date | what | result |
|---|---|---|
| Dec 7 | Repository set up: ignore rules, pre-commit guard, one-command publishing | This repository. |
| Dec 7 | README with diagrams, references and this log | |

### Next

1. Dataset step 2: test SAM 2 and a point tracker end to end on three items; check the tracker against the existing hand-clicked points.
2. Re-extract DINOv3 patch tokens on the **full frame** (the current caches centre-crop and hide about 44% of the Strasbourg frame width).
3. Portal passes, pilot of 20 items, then labelling of the remaining 136 training and 80 validation bleeds.
4. Baselines (image centre, BlooDet, patch change), then the separate heads, each coupling alone, the full coupled model and a learning curve over the number of labelled bleeds.
5. Three or more seeds and a video-level bootstrap for every comparison; a single final test-set evaluation only after the method is fixed.

---

## 11. Repository structure

```
.
├── README.md                          this file
├── NOTICE.md                          dataset, third-party and model notices
├── publish.sh                         stage, confirm, commit and push in one command
├── docs/
│   ├── report.md                      full technical report (start here)
│   ├── coupled_feasibility_tests.md   the two feasibility tests of the coupled model
│   ├── plan.md                        working log in time order
│   ├── presentation_guide.md          slide-by-slide script, week 2
│   ├── presentation_2026-10-05.md     roadmap of the adapter work
│   ├── week_checklist_5day.md         the five-day plan for cross-centre, DBT-Bleed and adapters
│   ├── code_walkthrough.md            line-by-line walkthrough of the pipeline
│   ├── adapter_code_walkthrough.md    DBT-Bleed adapters versus ours, line by line
│   ├── dbt_bleed_analysis.md          code analysis of DBT-Bleed
│   └── figures/                       figures used in the reports
├── archive_temporal_head_wip/
│   ├── src/kowshik_iae/               model, losses, decoding, Soft-NMS, metric, data loading
│   ├── scripts/                       control training and the step-prior baseline
│   ├── slurm/                         submission script
│   └── runs/                          control run records
├── scripts/                           feature extraction, adapter training, cross-centre evaluation, analyses, figures
├── slurm/                             Slurm submission scripts
├── runs/                              run records: logs, per-epoch metrics, provenance, results (no checkpoints)
└── patches/                           our changes to DBT-Bleed's train.py and test.py
```

---

## 12. Reproducing

Requirements: Python 3.10, PyTorch 2.7 (CUDA 11.8), timm, numpy, matplotlib. The datasets, DINOv3 features, checkpoints and the DBT-Bleed checkout are **not** in this repository, and paths in the scripts point to the cluster where the work was done (`/storage/projects/...`); adapt them first.

```bash
# features (login node downloads the weights once; GPU nodes run offline)
python scripts/prefetch_dinov3.py
sbatch slurm/extract_features.sbatch            # pooled 384-d features, Strasbourg
sbatch slurm/extract_features_bern.sbatch       # same for Bern
sbatch slurm/extract_patch_features.sbatch      # 256 patch tokens, for the spatial adapters

# detector runs (commands as recorded in each run's provenance.json)
python archive_temporal_head_wip/scripts/train_temporal.py --epochs 40 --run-name temporal_v1
python scripts/train_temporal_spatial_adapter.py --epochs 40 --run-name temporal_spatial_adapter_v2
python scripts/train_temporal_multidepth_adapter.py --epochs 40 --run-name temporal_multidepth_adapter_v2
python scripts/train_temporal_temporal_adapter.py --epochs 40 --run-name temporal_temporal_adapter_5layer_v1 --temporal-adapter-layers 5

# zero-shot transfer to the second hospital
python scripts/evaluate_cross_center.py

# regenerate the two training-curve figures from the included run records
python scripts/plot_training_curves.py
```

DBT-Bleed: clone https://github.com/jinlab-imvr/DBT-Bleed at the commit in `patches/.upstream_commit`, then `git apply patches/dbt_bleed_tiou_metric.patch`.

Each run folder holds `log.txt`, `metrics.json` (per-epoch, both classes, every tIoU threshold) and `provenance.json` (command, Slurm job, versions, seed, wall time). Compute used: one V100 32 GB for the adapters and DBT-Bleed, CPU only for the control detector; feature caches total about 287 GB.

---

## 13. Papers and references

IDs below were taken from the project notes and standard references; check titles and identifiers against the published versions before citing.

| topic | reference | link |
|---|---|---|
| Detector design and metric | Kayhan et al., *When do they StOP?: A first step towards automatically identifying team communication in the operating room*, 2025 | [arXiv:2502.08299](https://arxiv.org/abs/2502.08299) |
| Anchor-free temporal action detection | Shi et al., *TriDet: Temporal Action Detection with Relative Boundary Modeling*, CVPR 2023 | [arXiv:2303.07347](https://arxiv.org/abs/2303.07347) |
| Published bleeding detector tested as ablations | Mishra et al., *DBT-Bleed: Dual-Branch Temporal Modeling with Key-Frame Selection for Surgical Bleeding Detection*, 2026 | [arXiv:2606.22829](https://arxiv.org/abs/2606.22829), [code](https://github.com/jinlab-imvr/DBT-Bleed) |
| Frozen image encoder | Siméoni et al., *DINOv3*, 2025 | [arXiv:2508.10104](https://arxiv.org/abs/2508.10104) |
| Dataset | Lavanchy et al., *Challenges in multi-centric generalization: phase and step recognition in Roux-en-Y gastric bypass surgery*, IJCARS 2024 | |
| Focal loss | Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017 | [arXiv:1708.02002](https://arxiv.org/abs/1708.02002) |
| DIoU loss | Zheng et al., *Distance-IoU Loss*, AAAI 2020 | [arXiv:1911.08287](https://arxiv.org/abs/1911.08287) |
| Anchor-free assignment | Tian et al., *FCOS: Fully Convolutional One-Stage Object Detection*, ICCV 2019 | [arXiv:1904.01355](https://arxiv.org/abs/1904.01355) |
| Soft-NMS | Bodla et al., *Soft-NMS: Improving Object Detection with One Line of Code*, ICCV 2017 | [arXiv:1704.04503](https://arxiv.org/abs/1704.04503) |
| Vision-language encoder inside DBT-Bleed | Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021 | [arXiv:2103.00020](https://arxiv.org/abs/2103.00020) |
| Learnable prompts inside DBT-Bleed | Zhou et al., *Learning to Prompt for Vision-Language Models* (CoOp), IJCV 2022 | [arXiv:2109.01134](https://arxiv.org/abs/2109.01134) |
| Video encoder of the reference detector | Wang et al., *VideoMAE V2*, CVPR 2023 | [arXiv:2303.16727](https://arxiv.org/abs/2303.16727) |
| Bleeding region and point detector (zero-shot tests) | BlooDet, CVPR 2026, with the SurgBlood dataset | [code](https://github.com/PJLallen/SurgBlood) |
| Promptable masks for the planned dataset | Ravi et al., *SAM 2: Segment Anything in Images and Videos*, 2024 | [arXiv:2408.00714](https://arxiv.org/abs/2408.00714) |
| Point tracking for the planned dataset | Karaev et al., *CoTracker3*, 2024 | [arXiv:2410.11831](https://arxiv.org/abs/2410.11831) |

---

## 14. Data, licences and notices

See [`NOTICE.md`](NOTICE.md). MultiBypass140 is licensed CC BY-NC-SA and is **not** included: no videos, frames, labels or features are redistributed. Figures in `docs/figures/` show individual frames from it and are shared under the same terms (attribution, non-commercial use, share-alike). DBT-Bleed is MIT-licensed and only our patch to it is included. BlooDet and SurgBlood are research-only and are not redistributed. No code licence has been chosen yet.

---

## 15. Limitations and honest status

- Single seed, single fold, single training hospital; differences below about 0.03 AP@tIoU are not resolved.
- The selected epoch is chosen on the validation set it is reported on, so selected-epoch numbers are optimistic.
- The second hospital was used repeatedly for the transfer question and is no longer a clean held-out test.
- Events are contiguous runs of positive seconds, which merge overlapping annotations; a stricter one-event-per-annotation protocol with tIoU up to 0.7 lowers the best model's score from 0.216 to 0.158.
- The DINOv3 caches centre-crop the frame; events near the sides of a Strasbourg frame are not visible to the encoder.
- Mechanical injury is not learned by any variant; all mechanical numbers are noise.
- No hyperparameter tuning was done.
- The onset and source-point work is a plan with two negative feasibility tests, not a result.
