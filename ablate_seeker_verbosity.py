import argparse
import json
import random
import re
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, median

from prepare_esconv import (
    SeekerPersona,
    build_seeker_persona_prompt,
    generate_seeker_persona,
)
from generation_utils import llama3_eos_token_ids


SHORT_GUIDANCE = "Keep responses conversational, usually 1-2 short sentences."
NO_SHORT_GUIDANCE = "Keep responses conversational."
BACKSTORY_PREFIX = (
    "Backstory (reveal gradually, do NOT dump all at once): "
)
BACKSTORY_SUFFIX = "\nOnly share specific backstory details when directly prompted or relevant."

CONDITIONS = (
    "base_vanilla",
    "sft_vanilla",
    "sft_no_short",
    "sft_persona_elaborate",
)


def _copy_messages(messages: list[dict]) -> list[dict]:
    return [dict(message) for message in messages]


def _extract_persona_scenario(system_prompt: str) -> dict:
    problem_match = re.search(r"^Problem Category: (.+)$", system_prompt, re.MULTILINE)
    if problem_match is None:
        raise ValueError("Could not extract Problem Category from validation prompt")

    backstory_start = system_prompt.find(BACKSTORY_PREFIX)
    if backstory_start < 0:
        raise ValueError("Could not extract Backstory from validation prompt")
    backstory_start += len(BACKSTORY_PREFIX)
    backstory_end = system_prompt.find(BACKSTORY_SUFFIX, backstory_start)
    if backstory_end < 0:
        raise ValueError("Could not find the end of Backstory in validation prompt")

    scenario = {
        "problem": problem_match.group(1).strip(),
        "situation": system_prompt[backstory_start:backstory_end].strip(),
    }
    emotion_match = re.search(r"^Primary Emotion: (.+)$", system_prompt, re.MULTILINE)
    if emotion_match is not None:
        scenario["emotion"] = emotion_match.group(1).strip()
    if not scenario["situation"]:
        raise ValueError("Validation prompt contains an empty Backstory")
    return scenario


def build_prompt_variants(
    messages: list[dict], record_seed: int
) -> tuple[dict[str, list[dict]], SeekerPersona]:
    if not messages or messages[0].get("role") != "system":
        raise ValueError("Validation messages must start with a system message")

    vanilla_messages = _copy_messages(messages)
    system_prompt = vanilla_messages[0]["content"]
    if SHORT_GUIDANCE not in system_prompt:
        raise ValueError(
            "Expected short-response guidance was not found in validation prompt"
        )

    no_short_messages = _copy_messages(messages)
    no_short_messages[0]["content"] = system_prompt.replace(
        SHORT_GUIDANCE, NO_SHORT_GUIDANCE, 1
    )

    scenario = _extract_persona_scenario(system_prompt)
    persona = generate_seeker_persona(scenario, seed=record_seed)
    persona = replace(persona, verbosity="elaborate")
    persona_messages = _copy_messages(messages)
    persona_messages[0]["content"] = build_seeker_persona_prompt(persona)

    return (
        {
            "base_vanilla": vanilla_messages,
            "sft_vanilla": vanilla_messages,
            "sft_no_short": no_short_messages,
            "sft_persona_elaborate": persona_messages,
        },
        persona,
    )


def summarize_lengths(records: list[dict]) -> dict:
    summary = {"n": len(records), "conditions": {}}
    for condition in CONDITIONS:
        lengths = [record["word_counts"][condition] for record in records]
        if not lengths:
            summary["conditions"][condition] = {
                "avg_words": None,
                "median_words": None,
                "share_at_most_3_words": None,
                "share_at_most_10_words": None,
            }
            continue
        summary["conditions"][condition] = {
            "avg_words": mean(lengths),
            "median_words": median(lengths),
            "share_at_most_3_words": sum(n <= 3 for n in lengths) / len(lengths),
            "share_at_most_10_words": sum(n <= 10 for n in lengths) / len(lengths),
        }

    human_lengths = [record["human_word_count"] for record in records]
    summary["human_reference"] = {
        "avg_words": mean(human_lengths) if human_lengths else None,
        "median_words": median(human_lengths) if human_lengths else None,
    }
    summary["paired_mean_word_differences_vs_sft_vanilla"] = {
        condition: mean(
            record["word_counts"][condition] - record["word_counts"]["sft_vanilla"]
            for record in records
        )
        if records
        else None
        for condition in CONDITIONS
    }
    return summary


def _set_torch_seed(torch, seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _generate_reply(model, tokenizer, messages: list[dict], torch_seed: int) -> str:
    import torch

    _set_torch_seed(torch, torch_seed)
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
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


def _load_records(path: str, max_samples: int, seed: int) -> list[tuple[int, dict]]:
    with open(path, "r", encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    indexed_records = list(enumerate(records))
    if max_samples > 0 and len(indexed_records) > max_samples:
        indexed_records = random.Random(seed).sample(indexed_records, max_samples)
    return indexed_records


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare base and SFT Seeker verbosity on identical held-out contexts."
        )
    )
    parser.add_argument("--model-id", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--val-file", default="data/esconv_sft_val.jsonl")
    parser.add_argument(
        "--output-file",
        default="eval_outputs/seeker_verbosity_ablation.jsonl",
    )
    parser.add_argument(
        "--summary-file",
        default="eval_outputs/seeker_verbosity_ablation_summary.json",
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
    if not Path(args.adapter_dir).is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {args.adapter_dir}")
    if not Path(args.val_file).is_file():
        raise FileNotFoundError(f"Validation file does not exist: {args.val_file}")

    indexed_records = _load_records(args.val_file, args.max_samples, args.seed)
    if not indexed_records:
        raise ValueError(f"No validation records found in {args.val_file}")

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
        base_model, args.adapter_dir, local_files_only=True
    )
    model.eval()

    output_path = Path(args.output_file)
    summary_path = Path(args.summary_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    results = []

    with output_path.open("w", encoding="utf-8") as output_file:
        for record_index, record in indexed_records:
            full_messages = record.get("messages")
            if not isinstance(full_messages, list) or len(full_messages) < 2:
                raise ValueError(
                    f"Validation record {record_index} has invalid messages"
                )
            target = full_messages[-1]
            if target.get("role") != "assistant":
                raise ValueError(
                    f"Validation record {record_index} has no assistant target"
                )
            prompt_messages = full_messages[:-1]
            prompt_variants, persona = build_prompt_variants(
                prompt_messages, record_seed=args.seed + record_index
            )
            output_seed = args.seed + record_index
            generated = {}
            for condition in CONDITIONS:
                if condition == "base_vanilla":
                    with model.disable_adapter():
                        reply = _generate_reply(
                            model,
                            tokenizer,
                            prompt_variants[condition],
                            output_seed,
                        )
                else:
                    model.set_adapter("default")
                    reply = _generate_reply(
                        model,
                        tokenizer,
                        prompt_variants[condition],
                        output_seed,
                    )
                generated[condition] = reply

            result = {
                "record_index": record_index,
                "problem": record.get("problem"),
                "emotion": record.get("emotion"),
                "human_response": target["content"],
                "human_word_count": len(target["content"].split()),
                "seeker_persona": asdict(persona),
                "generated": generated,
                "word_counts": {
                    condition: len(reply.split())
                    for condition, reply in generated.items()
                },
            }
            results.append(result)
            output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            output_file.flush()

    summary = summarize_lengths(results)
    summary["settings"] = {
        "model_id": args.model_id,
        "adapter_dir": args.adapter_dir,
        "validation_file": args.val_file,
        "seed": args.seed,
        "max_new_tokens": 128,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
        "persona_verbosity": "elaborate",
    }
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, ensure_ascii=False)
        summary_file.write("\n")

    print(f"Saved paired generations to {output_path}")
    print(f"Saved length summary to {summary_path}")


if __name__ == "__main__":
    main()
