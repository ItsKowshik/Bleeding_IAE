#!/bin/bash
#SBATCH --job-name=train_temporal
#SBATCH --partition=public
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/storage/projects/vinkle/surg_iae/code/kowshik/runs/slurm/%x_%j.out
#SBATCH --error=/storage/projects/vinkle/surg_iae/code/kowshik/runs/slurm/%x_%j.err
#
# CPU-only on purpose: the temporal head is ~890K params operating on
# cached 384-dim feature sequences, not images -- a 40-epoch run takes
# ~8 minutes on CPU (measured), and GPU wouldn't meaningfully help at
# this tensor size. No --gres requested.

set -euo pipefail

REPO=/storage/projects/vinkle/surg_iae/code/kowshik
ENV=/storage/projects/vinkle/surg_iae/envs/kowshik_dino

mkdir -p "${REPO}/runs/slurm"
module purge

cd "${REPO}"
exec "${ENV}/bin/python" -u scripts/train_temporal.py --epochs 40 --run-name temporal_v1
