#!/bin/bash
#SBATCH --job-name=smoke_dinov3
#SBATCH --partition=public
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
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
exec "${ENV}/bin/python" -u scripts/smoke_dinov3.py
