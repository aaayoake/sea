#!/bin/bash
#SBATCH --job-name=esconv-supporter-strategy-eval
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

SUPPORTER_JOB_ID="${1:-}"
STRATEGY="${2:-all}"
CHECKPOINT_KIND="${3:-best}"
MAX_PER_CELL="${4:-25}"
if [[ ! "$SUPPORTER_JOB_ID" =~ ^[0-9]+$ ]]; then
    echo "Usage: sbatch sbatch/generate_supporter_strategy_eval.sbatch SUPPORTER_TRAIN_JOB_ID [all|STRATEGY] [best|final] [MAX_PER_STAGE_STRATEGY]" >&2
    exit 2
fi
if [[ "$CHECKPOINT_KIND" != "best" && "$CHECKPOINT_KIND" != "final" ]]; then
    echo "CHECKPOINT_KIND must be best or final" >&2
    exit 2
fi
if [[ ! "$MAX_PER_CELL" =~ ^[0-9]+$ ]]; then
    echo "MAX_PER_STAGE_STRATEGY must be zero (all) or a positive integer" >&2
    exit 2
fi
case "$STRATEGY" in
    all|Restatement\ or\ Paraphrasing|Reflection\ of\ feelings|Affirmation\ and\ Reassurance|Providing\ Suggestions|Information|Self-disclosure)
        ;;
    *)
        echo "Unknown generation strategy: $STRATEGY" >&2
        exit 2
        ;;
esac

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
if [[ ! -d "$HF_HOME" ]]; then
    echo "Shared Hugging Face cache is not accessible: $HF_HOME" >&2
    exit 2
fi
if [[ ! -f "esconv_val.json" ]]; then
    echo "Validation data not found: $(pwd)/esconv_val.json" >&2
    exit 2
fi

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
MODEL_ID="${MODEL_ID:-meta-llama/Llama-3.1-8B-Instruct}"
ADAPTER_DIR="checkpoints/${SUPPORTER_JOB_ID}/supporter/${CHECKPOINT_KIND}"
if [[ ! -d "$ADAPTER_DIR" ]]; then
    echo "Supporter adapter checkpoint not found: $(pwd)/$ADAPTER_DIR" >&2
    exit 2
fi

STRATEGY_TAG="${STRATEGY// /_}"
OUTPUT_FILE="eval_outputs/supporter_strategy_${STRATEGY_TAG}_${SLURM_JOB_ID}.jsonl"
GENERATION_ARGS=(
    --model-id "$MODEL_ID"
    --adapter-dir "$ADAPTER_DIR"
    --val-file esconv_val.json
    --output-file "$OUTPUT_FILE"
    --max-per-cell "$MAX_PER_CELL"
    --seed 42
)
if [[ "$STRATEGY" != "all" ]]; then
    GENERATION_ARGS+=(--strategy "$STRATEGY")
fi
"$PYTHON" -u generate_supporter_strategy_eval.py "${GENERATION_ARGS[@]}"
