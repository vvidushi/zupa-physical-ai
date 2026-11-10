#!/bin/bash
#SBATCH --job-name=m3-lora
#SBATCH --partition=gpu               # GPU partition — adjust to your cluster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1                  # 1 GPU; Qwen2.5-VL-7B fits on a single A100/V100
#SBATCH --time=04:00:00
#SBATCH --output=logs/m3-lora_%j.out
#SBATCH --error=logs/m3-lora_%j.err
#
# Train Model 3 (Qwen2.5-VL-7B + LoRA) on SJSU HPC.
#
# Prerequisites:
#   1. Conda env built via scripts/hpc/setup_env.sh
#   2. Model 3 DSL pairs available to Model_3.vlm_dataset.build_examples
#      (it reads DSL pairs via interfaces.loaders.load_dsl_pairs, not raw zarr)
#   3. `mkdir -p logs` in repo root
#
# Submit:
#   sbatch scripts/hpc/train_m3.slurm
#
# Monitor:
#   squeue -u $USER
#   tail -f logs/m3-lora_<jobid>.out
#
# ── Tunables ──────────────────────────────────────────────────────────────────
CONDA_MODULE="${CONDA_MODULE:-anaconda3}"
CUDA_MODULE="${CUDA_MODULE:-cuda/12.1}"
ENV_NAME="${ENV_NAME:-zupa}"

MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-1e-4}"

# HF cache: put model weights on scratch, not $HOME
export HF_HOME="${HF_HOME:-/scratch/$USER/.cache/huggingface}"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
# ──────────────────────────────────────────────────────────────────────────────
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
mkdir -p logs

echo "== job $SLURM_JOB_ID on $(hostname) at $(date) =="

# ── Modules + env ─────────────────────────────────────────────────────────────
module load "$CONDA_MODULE"
module load "$CUDA_MODULE"
conda activate "$ENV_NAME"

echo "== GPU info =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "== torch check =="
python -c "import torch; print(f'torch {torch.__version__}  CUDA {torch.cuda.is_available()}  device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"none\"}')"

# ── Dry run first (validates DSL dataset, no GPU cost) ────────────────────────
echo "== dry run =="
PYTHONPATH=scripts python scripts/Model_3/train_m3_lora.py --dry-run

# ── Train ─────────────────────────────────────────────────────────────────────
echo "== training: $MODEL  epochs=$EPOCHS  bs=$BATCH_SIZE  lr=$LR =="
PYTHONPATH=scripts python scripts/Model_3/train_m3_lora.py \
    --model "$MODEL" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --lr "$LR"

echo
echo "== DONE at $(date) =="
echo "== adapter saved to checkpoints/m3_lora/ =="
ls -lh checkpoints/m3_lora/ 2>/dev/null || echo "(no checkpoint dir found)"
