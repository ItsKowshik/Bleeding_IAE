#!/bin/bash
#SBATCH --job-name=extract_dinov3_patches_mid_bern
#SBATCH --partition=public
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/storage/projects/vinkle/surg_iae/code/kowshik/runs/slurm/%x_%j.out
#SBATCH --error=/storage/projects/vinkle/surg_iae/code/kowshik/runs/slurm/%x_%j.err

set -euo pipefail

REPO=/storage/projects/vinkle/surg_iae/code/kowshik
ENV=/storage/projects/vinkle/surg_iae/envs/kowshik_dino

mkdir -p "${REPO}/runs/slurm"
module purge
module load cuda/11.8

echo "node: $(hostname)"
nvidia-smi -L

cd "${REPO}"
exec "${ENV}/bin/python" -u scripts/extract_patch_features_mid_bern.py
