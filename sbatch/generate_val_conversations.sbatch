#!/bin/bash
#SBATCH --job-name=esconv-val-rollouts
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

SEEKER_JOB_ID="${1:-}"
SUPPORTER_JOB_ID="${2:-}"
NUM_CONVERSATIONS="${3:-50}"
SEEKER_PROMPT="${4:-vanilla}"
CHECKPOINT_KIND="${5:-final}"
SEEKER_VERBOSITY="${6:-baseline}"
SUPPORTER_STRATEGY_MODE="${7:-native}"
if [[ "$SEEKER_JOB_ID" == "base" ]]; then
    SEEKER_MODE="base"
else
    SEEKER_MODE="sft"
fi
if [[ ( "$SEEKER_MODE" == "sft" && ! "$SEEKER_JOB_ID" =~ ^[0-9]+$ ) || ! "$SUPPORTER_JOB_ID" =~ ^[0-9]+$ ]]; then
    echo "Usage: sbatch sbatch/generate_val_conversations.sbatch SEEKER_TRAIN_JOB_ID|base SUPPORTER_TRAIN_JOB_ID [NUM_CONVERSATIONS] [vanilla|persona|persona_paced] [best|final] [baseline|moderate|elaborate] [native|stage]" >&2
    exit 2
fi
if [[ ! "$NUM_CONVERSATIONS" =~ ^[1-9][0-9]*$ ]]; then
    echo "NUM_CONVERSATIONS must be a positive integer" >&2
    exit 2
fi
if [[ "$SEEKER_PROMPT" != "vanilla" && "$SEEKER_PROMPT" != "persona" && "$SEEKER_PROMPT" != "persona_paced" ]]; then
    echo "SEEKER_PROMPT must be vanilla, persona, or persona_paced" >&2
    exit 2
fi
if [[ "$CHECKPOINT_KIND" != "best" && "$CHECKPOINT_KIND" != "final" ]]; then
    echo "CHECKPOINT_KIND must be best or final" >&2
    exit 2
fi
if [[ "$SEEKER_VERBOSITY" != "baseline" && "$SEEKER_VERBOSITY" != "moderate" && "$SEEKER_VERBOSITY" != "elaborate" ]]; then
    echo "SEEKER_VERBOSITY must be baseline, moderate, or elaborate" >&2
    exit 2
fi
if [[ "$SUPPORTER_STRATEGY_MODE" != "native" && "$SUPPORTER_STRATEGY_MODE" != "stage" ]]; then
    echo "SUPPORTER_STRATEGY_MODE must be native or stage" >&2
    exit 2
fi
if [[ ( "$SEEKER_PROMPT" == "persona" || "$SEEKER_PROMPT" == "persona_paced" ) && "$SEEKER_VERBOSITY" != "baseline" ]]; then
    echo "Persona prompts use persona-generated verbosity; leave SEEKER_VERBOSITY at baseline" >&2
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

SUPPORTER_ADAPTER="checkpoints/${SUPPORTER_JOB_ID}/supporter/${CHECKPOINT_KIND}"
if [[ "$SEEKER_MODE" == "sft" ]]; then
    SEEKER_ADAPTER="checkpoints/${SEEKER_JOB_ID}/seeker/${CHECKPOINT_KIND}"
    adapter_dirs=("$SEEKER_ADAPTER" "$SUPPORTER_ADAPTER")
else
    adapter_dirs=("$SUPPORTER_ADAPTER")
fi
for adapter_dir in "${adapter_dirs[@]}"; do
    if [[ ! -d "$adapter_dir" ]]; then
        echo "Adapter checkpoint not found: $(pwd)/$adapter_dir" >&2
        exit 2
    fi
done

if [[ "$SEEKER_MODE" == "sft" && "$SEEKER_VERBOSITY" == "baseline" ]]; then
    OUTPUT_TAG="$SEEKER_PROMPT"
else
    OUTPUT_TAG="${SEEKER_PROMPT}_${SEEKER_MODE}_${SEEKER_VERBOSITY}"
fi
if [[ "$SUPPORTER_STRATEGY_MODE" == "stage" ]]; then
    OUTPUT_TAG="${OUTPUT_TAG}_supporter_strategy"
fi
OUTPUT_FILE="eval_outputs/val_live_rollouts_${OUTPUT_TAG}_${SLURM_JOB_ID}.jsonl"
GENERATION_ARGS=(
    --model-id "$MODEL_ID" \
    --supporter-adapter "$SUPPORTER_ADAPTER" \
    --input-file esconv_val.json \
    --output-file "$OUTPUT_FILE" \
    --num-conversations "$NUM_CONVERSATIONS" \
    --min-turns 16 \
    --max-turns 24 \
    --seeker-mode "$SEEKER_MODE" \
    --seeker-prompt "$SEEKER_PROMPT" \
    --seeker-verbosity "$SEEKER_VERBOSITY" \
    --supporter-strategy-mode "$SUPPORTER_STRATEGY_MODE" \
    --seed 42
)
if [[ "$SEEKER_MODE" == "sft" ]]; then
    GENERATION_ARGS+=(--seeker-adapter "$SEEKER_ADAPTER")
fi
"$PYTHON" -u generate_val_conversations.py "${GENERATION_ARGS[@]}"

echo "Generated $NUM_CONVERSATIONS $SEEKER_MODE-Seeker $SEEKER_PROMPT validation-seeded conversations ($SEEKER_VERBOSITY verbosity, $SUPPORTER_STRATEGY_MODE Supporter strategy mode) in $OUTPUT_FILE"
