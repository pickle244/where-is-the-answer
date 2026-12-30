#!/bin/bash
# One-time setup: create the vLLM conda env on scratch and pre-download the models.
# Runs on a GPU node so it can read the NVIDIA driver version and pick a compatible vLLM:
#   driver >= 580 (CUDA 13) -> vllm 0.35.0 (torch 2.14, cu13)
#   older driver            -> vllm 0.18.1 (torch 2.10, cu12)
#
#   cd /cluster/tufts/c26fa1cs0153/$USER/final-project
#   sbatch scripts/slurm/setup_vllm_env.sbatch
#
#SBATCH --job-name=cs153-vllm-setup
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/cluster/tufts/c26fa1cs0153/%u/final-project/logs/setup_%j.out
#SBATCH --error=/cluster/tufts/c26fa1cs0153/%u/final-project/logs/setup_%j.out
set -euo pipefail

# If a previous env was damaged by scratch cleanup, remove it so it is rebuilt from scratch.
ENV_PATH=/cluster/scratch/$USER/envs/cs153-vllm
if [ -d "$ENV_PATH" ] && [ ! -f "$ENV_PATH/lib/python3.12/encodings/__init__.py" ]; then
    echo "Removing damaged env $ENV_PATH"
    rm -rf "$ENV_PATH"
fi

source /cluster/tufts/c26fa1cs0153/$USER/final-project/scripts/env.sh
mkdir -p "$SCRATCH_DIR/envs" "$HF_HOME" "$XDG_CACHE_HOME" "$CONDA_PKGS_DIRS"

nvidia-smi
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
DRIVER_MAJOR=${DRIVER%%.*}
if [ "$DRIVER_MAJOR" -ge 580 ]; then VLLM_VERSION=0.35.0; else VLLM_VERSION=0.18.1; fi
echo "NVIDIA driver $DRIVER -> vllm==$VLLM_VERSION"

if [ ! -d "$VLLM_ENV" ]; then
    conda create -y -p "$VLLM_ENV" python=3.12
fi
source activate "$VLLM_ENV"
pip install --upgrade pip
pip install "vllm==$VLLM_VERSION" pyyaml

# conda and pip keep the original (often months-old) file dates from the packages, so
# scratch cleanup treats a fresh env as stale. Stamp every file with the current time.
echo "Refreshing file timestamps in $VLLM_ENV"
find "$VLLM_ENV" -exec touch -h {} +

python - <<'PY'
import torch, vllm, transformers
print("vllm", vllm.__version__, "| torch", torch.__version__, "cuda", torch.version.cuda,
      "| transformers", transformers.__version__)
assert torch.cuda.is_available(), "torch cannot see the GPU"
x = torch.ones(1024, 1024, device="cuda", dtype=torch.bfloat16)
print("GPU OK:", torch.cuda.get_device_name(0), float((x @ x).sum()))
PY

# Pre-download weights (safetensors only) so inference jobs don't spend GPU time downloading.
for MODEL in Qwen/Qwen2.5-7B-Instruct meta-llama/Llama-3.1-8B-Instruct; do
    echo "Downloading $MODEL"
    hf download "$MODEL" --exclude "original/*" \
        || echo "WARNING: could not download $MODEL (gated? set HF_TOKEN or run 'hf auth login')"
done
du -sh "$VLLM_ENV" "$HF_HOME"
echo "Setup done."
