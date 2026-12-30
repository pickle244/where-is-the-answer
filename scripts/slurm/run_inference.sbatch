#!/bin/bash
# Run the benchmark through vLLM, one array task per model (0 = Qwen2.5-7B, 1 = Llama-3.1-8B).
# Run setup_vllm_env.sbatch once first.
#
#   cd /cluster/tufts/c26fa1cs0153/$USER/final-project
#   sbatch scripts/slurm/run_inference.sbatch                        # both models, full benchmark
#   sbatch --array=0 scripts/slurm/run_inference.sbatch              # Qwen only
#   SMOKE=1 sbatch --time=00:30:00 scripts/slurm/run_inference.sbatch # 2 questions per model
#   EXTRA_ARGS="--lengths 2048 4096" sbatch scripts/slurm/run_inference.sbatch
#   EXTRA_ARGS="--prompt-style repeat" sbatch scripts/slurm/run_inference.sbatch  # -> <model>_repeat.jsonl
#
# The script resumes from existing predictions, so if a task runs out of time, resubmit it.
#
#SBATCH --job-name=cs153-infer
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=/cluster/tufts/c26fa1cs0153/%u/final-project/logs/infer_%A_%a.out
#SBATCH --error=/cluster/tufts/c26fa1cs0153/%u/final-project/logs/infer_%A_%a.out
set -euo pipefail

MODELS=(qwen2.5-7b llama3.1-8b)
MODEL=${MODEL:-${MODELS[${SLURM_ARRAY_TASK_ID:-0}]}}

source /cluster/tufts/c26fa1cs0153/$USER/final-project/scripts/env.sh
if [ ! -d "$VLLM_ENV" ]; then
    echo "No env at $VLLM_ENV - run scripts/slurm/setup_vllm_env.sbatch first." >&2
    exit 1
fi
cd "$PROJECT_DIR"

ARGS=(--model "$MODEL")
OUT_DIR=results/predictions
if [ "${SMOKE:-0}" = "1" ]; then
    ARGS+=(--limit-questions 2)
    OUT_DIR=results/predictions/smoke
fi
ARGS+=(--output-dir "$OUT_DIR")
# shellcheck disable=SC2206
ARGS+=(${EXTRA_ARGS:-})

echo "Job $SLURM_JOB_ID (array task ${SLURM_ARRAY_TASK_ID:-none}) on $(hostname): $MODEL"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -m src.models.run_vllm "${ARGS[@]}"
