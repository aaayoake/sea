#!/bin/bash
#SBATCH --job-name=seeker-verbosity-ablation
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

SEEKER_JOB_ID="${1:-}"
MAX_SAMPLES="${2:-100}"
CHECKPOINT_KIND="${3:-final}"
if [[ ! "$SEEKER_JOB_ID" =~ ^[0-9]+$ ]]; then
    echo "Usage: sbatch sbatch/ablate_seeker_verbosity.sbatch SEEKER_TRAIN_JOB_ID [MAX_SAMPLES] [best|final]" >&2
    exit 2
fi
if [[ ! "$MAX_SAMPLES" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "MAX_SAMPLES must be zero (all records) or a positive integer" >&2
    exit 2
fi
if [[ "$CHECKPOINT_KIND" != "best" && "$CHECKPOINT_KIND" != "final" ]]; then
    echo "CHECKPOINT_KIND must be best or final" >&2
    exit 2
fi

cd "${SLURM_SUBMIT_DIR:-$PWD}"

export CONDA_PKGS_DIRS="$HOME/scratch/conda/pkgs"
export HF_HOME="/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache"
mkdir -p "$CONDA_PKGS_DIRS" eval_outputs

ENV_PREFIX="${ENV_PREFIX:-$HOME/.conda/envs/sea}"
PYTHON="$ENV_PREFIX/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo "Python executable not found: $PYTHON (set ENV_PREFIX if the sea environment is elsewhere)" >&2
    exit 2
fi

echo "SLURM_JOB_ID=${SLURM_JOB_ID:-unset}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -L
else
    echo "nvidia-smi not found on compute-node PATH"
fi
"$PYTHON" -c 'import torch; print("cuda_available:", torch.cuda.is_available(), "device_count:", torch.cuda.device_count()); torch.cuda.init(); print("device:", torch.cuda.get_device_name(0))'

MODEL_ID="${MODEL_ID:-meta-llama/Llama-3.1-8B-Instruct}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

if [[ ! -d "$HF_HOME" ]]; then
    echo "Shared Hugging Face cache is not accessible: $HF_HOME" >&2
    exit 2
fi

ADAPTER_DIR="checkpoints/${SEEKER_JOB_ID}/seeker/${CHECKPOINT_KIND}"
if [[ ! -d "$ADAPTER_DIR" ]]; then
    echo "Seeker adapter checkpoint not found: $(pwd)/$ADAPTER_DIR" >&2
    exit 2
fi
if [[ ! -f "data/esconv_sft_val.jsonl" ]]; then
    echo "Validation data not found: $(pwd)/data/esconv_sft_val.jsonl" >&2
    exit 2
fi

OUTPUT_FILE="eval_outputs/seeker_verbosity_ablation_${SLURM_JOB_ID}.jsonl"
SUMMARY_FILE="eval_outputs/seeker_verbosity_ablation_summary_${SLURM_JOB_ID}.json"
"$PYTHON" -u ablate_seeker_verbosity.py \
    --model-id "$MODEL_ID" \
    --adapter-dir "$ADAPTER_DIR" \
    --val-file data/esconv_sft_val.jsonl \
    --output-file "$OUTPUT_FILE" \
    --summary-file "$SUMMARY_FILE" \
    --max-samples "$MAX_SAMPLES" \
    --seed 42

echo "Saved paired Seeker verbosity ablation to $OUTPUT_FILE and $SUMMARY_FILE"
