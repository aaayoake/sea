#!/bin/bash
#SBATCH --job-name=esconv-val-rollouts
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

SEEKER_JOB_ID="${1:-}"
SUPPORTER_JOB_ID="${2:-}"
NUM_CONVERSATIONS="${3:-50}"
SEEKER_PROMPT="${4:-vanilla}"
if [[ ! "$SEEKER_JOB_ID" =~ ^[0-9]+$ || ! "$SUPPORTER_JOB_ID" =~ ^[0-9]+$ ]]; then
    echo "Usage: sbatch sbatch/generate_val_conversations.sbatch SEEKER_TRAIN_JOB_ID SUPPORTER_TRAIN_JOB_ID [NUM_CONVERSATIONS] [vanilla|persona]" >&2
    exit 2
fi
if [[ ! "$NUM_CONVERSATIONS" =~ ^[1-9][0-9]*$ ]]; then
    echo "NUM_CONVERSATIONS must be a positive integer" >&2
    exit 2
fi
if [[ "$SEEKER_PROMPT" != "vanilla" && "$SEEKER_PROMPT" != "persona" ]]; then
    echo "SEEKER_PROMPT must be vanilla or persona" >&2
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
if [[ ! -f "esconv_val.json" ]]; then
    echo "Validation data not found: $(pwd)/esconv_val.json" >&2
    exit 2
fi

SEEKER_ADAPTER="checkpoints/${SEEKER_JOB_ID}/seeker/final"
SUPPORTER_ADAPTER="checkpoints/${SUPPORTER_JOB_ID}/supporter/final"
for adapter_dir in "$SEEKER_ADAPTER" "$SUPPORTER_ADAPTER"; do
    if [[ ! -d "$adapter_dir" ]]; then
        echo "Final adapter checkpoint not found: $(pwd)/$adapter_dir" >&2
        exit 2
    fi
done

OUTPUT_FILE="eval_outputs/val_live_rollouts_${SLURM_JOB_ID}.jsonl"
"$PYTHON" -u generate_val_conversations.py \
    --model-id "$MODEL_ID" \
    --seeker-adapter "$SEEKER_ADAPTER" \
    --supporter-adapter "$SUPPORTER_ADAPTER" \
    --input-file esconv_val.json \
    --output-file "$OUTPUT_FILE" \
    --num-conversations "$NUM_CONVERSATIONS" \
    --min-turns 16 \
    --max-turns 24 \
    --seeker-prompt "$SEEKER_PROMPT" \
    --seed 42

echo "Generated $NUM_CONVERSATIONS $SEEKER_PROMPT validation-seeded conversations in $OUTPUT_FILE"
