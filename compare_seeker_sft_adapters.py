import argparse
import json
import random
from pathlib import Path

from prepare_esconv import FULLER_RESPONSE_GUIDANCE
from generation_utils import llama3_eos_token_ids


CONDITIONS = (
    "base_vanilla",
    "base_fuller",
    "sft_vanilla",
    "sft_fuller",
    "retrained_vanilla",
    "retrained_fuller",
)
BASELINE_RESPONSE_GUIDANCE = (
    "Keep responses conversational, usually 1-2 short sentences."
)


def validate_paired_validation_records(
    baseline_records: list[dict], fuller_records: list[dict]
) -> None:
    if len(baseline_records) != len(fuller_records):
        raise ValueError("Baseline and fuller validation files have different lengths")

    for index, (baseline, fuller) in enumerate(
        zip(baseline_records, fuller_records)
    ):
        baseline_messages = baseline.get("messages")
        fuller_messages = fuller.get("messages")
        if (
            not isinstance(baseline_messages, list)
            or not isinstance(fuller_messages, list)
            or len(baseline_messages) < 2
            or len(fuller_messages) != len(baseline_messages)
        ):
            raise ValueError(f"Validation record {index} has invalid messages")
        if baseline_messages[0].get("role") != "system" or fuller_messages[0].get(
            "role"
        ) != "system":
            raise ValueError(f"Validation record {index} must start with system prompts")
        if baseline_messages[1:] != fuller_messages[1:]:
            raise ValueError(
                f"Validation record {index} differs beyond its system prompt"
            )
        if BASELINE_RESPONSE_GUIDANCE not in baseline_messages[0].get("content", ""):
            raise ValueError(
                f"Validation record {index} is missing the baseline response prompt"
            )
        if FULLER_RESPONSE_GUIDANCE not in fuller_messages[0].get("content", ""):
            raise ValueError(
                f"Validation record {index} is missing the fuller response prompt"
            )
        baseline_system = baseline_messages[0]["content"]
        fuller_system = fuller_messages[0]["content"]
        if (
            baseline_system.count(BASELINE_RESPONSE_GUIDANCE) != 1
            or fuller_system.count(FULLER_RESPONSE_GUIDANCE) != 1
            or baseline_system.replace(
                BASELINE_RESPONSE_GUIDANCE, "{RESPONSE_GUIDANCE}"
            )
            != fuller_system.replace(
                FULLER_RESPONSE_GUIDANCE, "{RESPONSE_GUIDANCE}"
            )
        ):
            raise ValueError(
                f"Validation record {index} differs beyond the response guidance"
            )
        if baseline_messages[-1].get("role") != "assistant":
            raise ValueError(f"Validation record {index} has no human target")


def _set_torch_seed(torch, seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _generate_reply(
    model,
    tokenizer,
    messages: list[dict],
    torch,
    seed: int,
    adapter_name: str | None,
) -> str:
    _set_torch_seed(torch, seed)
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        if adapter_name is None:
            with model.disable_adapter():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=llama3_eos_token_ids(tokenizer),
                )
        else:
            model.set_adapter(adapter_name)
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=llama3_eos_token_ids(tokenizer),
            )
    return tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()


def _load_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare old and fuller-prompt Seeker adapters on paired contexts."
        )
    )
    parser.add_argument("--model-id", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--baseline-adapter-dir", required=True)
    parser.add_argument("--retrained-adapter-dir", required=True)
    parser.add_argument("--baseline-val-file", default="data/esconv_sft_val.jsonl")
    parser.add_argument(
        "--fuller-val-file",
        default="data/esconv_sft_fuller_val.jsonl",
    )
    parser.add_argument(
        "--output-file",
        default="eval_outputs/seeker_sft_retraining_comparison.jsonl",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=100,
        help="Number of paired validation contexts (0 = all)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.max_samples < 0:
        raise ValueError("max-samples must be zero or a positive integer")
    for adapter_dir in (args.baseline_adapter_dir, args.retrained_adapter_dir):
        if not Path(adapter_dir).is_dir():
            raise FileNotFoundError(f"Adapter directory does not exist: {adapter_dir}")
    for validation_file in (args.baseline_val_file, args.fuller_val_file):
        if not Path(validation_file).is_file():
            raise FileNotFoundError(
                f"Validation file does not exist: {validation_file}"
            )

    baseline_records = _load_jsonl(args.baseline_val_file)
    fuller_records = _load_jsonl(args.fuller_val_file)
    validate_paired_validation_records(baseline_records, fuller_records)
    indices = list(range(len(baseline_records)))
    if args.max_samples > 0 and len(indices) > args.max_samples:
        indices = random.Random(args.seed).sample(indices, args.max_samples)
    if not indices:
        raise ValueError("Validation files contain no records")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _set_torch_seed(torch, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id, local_files_only=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(
        base_model,
        args.baseline_adapter_dir,
        adapter_name="baseline",
        local_files_only=True,
    )
    model.load_adapter(
        args.retrained_adapter_dir,
        adapter_name="retrained",
        local_files_only=True,
    )
    model.eval()

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        for index in indices:
            baseline_record = baseline_records[index]
            fuller_record = fuller_records[index]
            baseline_prompt = baseline_record["messages"][:-1]
            fuller_prompt = fuller_record["messages"][:-1]
            targets = {
                condition: (
                    baseline_prompt
                    if condition.endswith("vanilla")
                    else fuller_prompt
                )
                for condition in CONDITIONS
            }
            adapters = {
                "base_vanilla": None,
                "base_fuller": None,
                "sft_vanilla": "baseline",
                "sft_fuller": "baseline",
                "retrained_vanilla": "retrained",
                "retrained_fuller": "retrained",
            }
            generated = {
                condition: _generate_reply(
                    model,
                    tokenizer,
                    targets[condition],
                    torch,
                    seed=args.seed + index,
                    adapter_name=adapters[condition],
                )
                for condition in CONDITIONS
            }
            human_response = baseline_record["messages"][-1]["content"]
            result = {
                "record_index": index,
                "problem": baseline_record.get("problem"),
                "emotion": baseline_record.get("emotion"),
                "human_response": human_response,
                "human_word_count": len(human_response.split()),
                "generated": generated,
                "word_counts": {
                    condition: len(reply.split())
                    for condition, reply in generated.items()
                },
            }
            output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            output_file.flush()

    print(f"Saved paired adapter comparisons to {output_path}")


if __name__ == "__main__":
    main()
