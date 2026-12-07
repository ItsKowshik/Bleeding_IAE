# Temporal detection of bleeding adverse events in laparoscopic gastric bypass video

Frozen DINOv3 features, a Max/Avg pooling pyramid with anchor-free heads, ablations of the DBT-Bleed components (spatial and temporal adapters), zero-shot cross-centre evaluation, and a plan for an onset and source-point model. Data: MultiBypass140 (Strasbourg and Bern).

Status: research in progress. All numbers are validation numbers from single runs (seed 1234) unless stated otherwise. The test split has not been used.

**Start with [`docs/report.md`](docs/report.md)**, the full technical report (dataset handling, method, every experiment, bugs found and fixed, lessons, limitations, next phase).

## Main results (Strasbourg fold 0 validation, bleeding AP@tIoU, mean over tIoU 0.1 to 0.5)

| model | selected epoch | mean of epochs 30 to 39 | Bern zero-shot |
|---|---:|---:|---:|
| no-image step prior | 0.0754 | | 0.0765 |
| DBT-Bleed reproduced on our split (clip windows) | 0.103 | | |
| control: DINOv3 + pyramid | 0.172 | 0.158 | 0.131 |
| spatial adapter v2 (zero-initialised residual) | 0.216 | 0.187 | 0.092 |
| temporal adapter, 2 layers | 0.168 | 0.151 | 0.127 |

Only the fixed spatial adapter clearly beats the control in-domain, and it transfers worst to the second centre. The best-epoch numbers are optimistic; Section 7.9 of the report explains why the last-10-epoch mean is the safer comparison.

## Layout

| path | content |
|---|---|
| `docs/report.md` | the report |
| `docs/coupled_feasibility_tests.md` | two feasibility tests of the planned coupled model (source point from patch change; blood-proxy input to an onset model), both negative |
| `docs/plan.md`, `docs/presentation_*.md`, `docs/week_checklist_5day.md` | working notes in time order |
| `docs/code_walkthrough.md`, `docs/adapter_code_walkthrough.md`, `docs/dbt_bleed_analysis.md` | line-by-line code walkthroughs, including the DBT-Bleed code analysis |
| `docs/figures/` | figures used in the report |
| `archive_temporal_head_wip/src/kowshik_iae/` | the detector: model, losses, decoding, Soft-NMS, metric, data loading |
| `scripts/` | feature extraction, adapter training, cross-centre evaluation, analyses, figures |
| `slurm/` | the Slurm submission scripts that were used |
| `runs/`, `archive_temporal_head_wip/runs/` | run records: logs, per-epoch metrics, provenance, result files (no checkpoints) |
| `patches/` | our local changes to the DBT-Bleed code (see NOTICE.md) |

## Reproducing

- The datasets, DINOv3 features, checkpoints and the DBT-Bleed checkout are not in this repository. Paths in the scripts point to the cluster where the work was done (`/storage/projects/...`) and must be adapted.
- The two training-curve figures can be regenerated from the included run records: `python scripts/plot_training_curves.py` (needs numpy and matplotlib).
- Every run folder has a `provenance.json` with the command, job id, library versions and seed.

## Data and third-party material

See [`NOTICE.md`](NOTICE.md). In short: MultiBypass140 is licensed CC BY-NC-SA and is not included; some figures show frames from it and are shared under the same terms (attribution, non-commercial, share-alike).
