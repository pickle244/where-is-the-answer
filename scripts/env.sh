#!/bin/bash
# Shared environment for the vLLM jobs. Source it: `source scripts/env.sh`.
# Large files (conda env, model weights, caches) go to personal scratch, because the
# class project volume is nearly full and home has a 28 GB quota.
# Note: scratch is for working data. Keep results in the project folder.

export PROJECT_DIR=/cluster/tufts/c26fa1cs0153/$USER/final-project
export SCRATCH_DIR=/cluster/scratch/$USER
export VLLM_ENV=$SCRATCH_DIR/envs/cs153-vllm

export HF_HOME=$SCRATCH_DIR/hf_cache
export XDG_CACHE_HOME=$SCRATCH_DIR/.cache          # vLLM, torch compile caches
export VLLM_CACHE_ROOT=$SCRATCH_DIR/.cache/vllm
export TRITON_CACHE_DIR=$SCRATCH_DIR/.cache/triton
export PIP_CACHE_DIR=$SCRATCH_DIR/.cache/pip
export CONDA_PKGS_DIRS=$SCRATCH_DIR/.conda/pkgs
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false

# Gated models (meta-llama/*) need a Hugging Face token. Either `export HF_TOKEN=...`
# before submitting, or run once: `hf auth login` (saves it under $HF_HOME).

module purge
module load miniforge/25.3.0
if [ -d "$VLLM_ENV" ]; then
    # Scratch cleanup can delete old-dated files inside the env (conda keeps package
    # file dates), which leaves Python without its stdlib. Fail with a clear message.
    if [ ! -f "$VLLM_ENV/lib/python3.12/encodings/__init__.py" ]; then
        echo "ERROR: conda env $VLLM_ENV is damaged (Python stdlib missing)." >&2
        echo "       Rebuild it: sbatch $PROJECT_DIR/scripts/slurm/setup_vllm_env.sbatch" >&2
        return 1 2>/dev/null || exit 1
    fi
    source activate "$VLLM_ENV"
fi
