import argparse
import json
import random
from pathlib import Path
from statistics import mean, median

from prepare_esconv import (
    GENERATED_SUPPORTER_STRATEGIES,
    SUPPORTER_STRATEGY_LABELS,
    build_supporter_strategy_prompt,
    load_local_esconv,
    supporter_stage,
)


def _append_history(history: list[dict], role: str, content: str) -> None:
    if history and history[-1]["role"] == role:
        history[-1]["content"] += " " + content
    else:
        history.append({"role": role, "content": content})


def build_validation_examples(
    dialogues: list[dict], strategies: tuple[str, ...]
) -> list[dict]:
    examples = []
    for source_index, dialogue in enumerate(dialogues):
        turns = [
            (turn_index, turn)
            for turn_index, turn in enumerate(dialogue.get("dialog", []))
            if isinstance(turn.get("text"), str) and turn["text"].strip()
        ]
        supporter_turns = [
            turn for _, turn in turns if turn.get("speaker") == "sys"
        ]
        supporter_index = 0
        history = []

        for turn_index, turn in turns:
            speaker = turn.get("speaker")
            text = turn["text"].strip()
            if speaker == "usr":
                _append_history(history, "user", text)
                continue
            if speaker != "sys":
                continue

            strategy = turn.get("strategy")
            if strategy not in SUPPORTER_STRATEGY_LABELS:
                raise ValueError(
                    f"Validation dialogue {source_index}, turn {turn_index} has "
                    f"unknown or missing Supporter strategy {strategy!r}"
                )
            stage = supporter_stage(supporter_index, len(supporter_turns))
            if strategy in strategies:
                example_history = [
                    {"role": message["role"], "content": message["content"]}
                    for message in history
                ]
                if not example_history:
                    example_history.append(
                        {"role": "user", "content": "[Session started]"}
                    )
                examples.append(
                    {
                        "source_index": source_index,
                        "turn_index": turn_index,
                        "stage": stage,
                        "strategy": strategy,
                        "messages": [
                            {
                                "role": "system",
                                "content": build_supporter_strategy_prompt(
                                    stage, strategy
                                ),
                            },
                            *example_history,
                            {"role": "assistant", "content": text},
                        ],
                        "human_response": text,
                    }
                )
            _append_history(history, "assistant", text)
            supporter_index += 1
    return examples


def select_examples(
    examples: list[dict],
    max_per_cell: int,
    seed: int,
) -> list[dict]:
    if max_per_cell < 0:
        raise ValueError("max-per-cell must be zero (all examples) or positive")
    grouped = {}
    for example in examples:
        grouped.setdefault((example["stage"], example["strategy"]), []).append(example)

    rng = random.Random(seed)
    selected = []
    for group in grouped.values():
        if max_per_cell and len(group) > max_per_cell:
            group = rng.sample(group, max_per_cell)
        selected.extend(group)
    return sorted(
        selected, key=lambda item: (item["source_index"], item["turn_index"])
    )


def _word_count(text: str) -> int:
    return len(text.split())


def _percentile(values: list[int], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _length_profile(texts: list[str]) -> dict:
    lengths = [_word_count(text) for text in texts]
    return {
        "n": len(lengths),
        "mean_words": round(mean(lengths), 2) if lengths else None,
        "median_words": median(lengths) if lengths else None,
        "p10_words": _percentile(lengths, 0.1),
        "p90_words": _percentile(lengths, 0.9),
        "share_at_most_5_words": (
            round(sum(length <= 5 for length in lengths) / len(lengths), 4)
            if lengths else None
        ),
    }


def build_comparison_report(records: list[dict]) -> dict:
    groups = {}
    strategy_groups = {}
    for record in records:
        key = (record["stage"], record["strategy"])
        groups.setdefault(key, []).append(record)
        strategy_groups.setdefault(record["strategy"], []).append(record)

    by_cell = {}
    for (stage, strategy), group in sorted(groups.items()):
        by_cell[f"{stage}|{strategy}"] = {
            "stage": stage,
            "strategy": strategy,
            "human": _length_profile(
                [record["human_response"] for record in group]
            ),
            "generated": _length_profile(
                [record["generated_response"] for record in group]
            ),
        }
    by_strategy = {
        strategy: {
            "human": _length_profile(
                [record["human_response"] for record in group]
            ),
            "generated": _length_profile(
                [record["generated_response"] for record in group]
            ),
        }
        for strategy, group in sorted(strategy_groups.items())
    }
    return {
        "comparison": (
            "Generated Supporter turns and their exact held-out human targets, "
            "grouped by derived stage and ESConv strategy label."
        ),
        "note": (
            "Length profiles describe distributional similarity, not semantic "
            "quality or strategy adherence."
        ),
        "overall": {
            "human": _length_profile(
                [record["human_response"] for record in records]
            ),
            "generated": _length_profile(
                [record["generated_response"] for record in records]
            ),
        },
        "by_strategy": by_strategy,
        "by_stage_strategy": by_cell,
    }


def generate_reply(model, tokenizer, messages: list[dict], max_new_tokens: int) -> str:
    import torch

    with torch.no_grad():
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_length = inputs["input_ids"].shape[1]
        from generation_utils import llama3_eos_token_ids

        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=llama3_eos_token_ids(tokenizer),
        )
        return tokenizer.decode(
            output[0][input_length:], skip_special_tokens=True
        ).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate Supporter responses for held-out ESConv turns, conditioned "
            "on each target's derived stage and human strategy label."
        )
    )
    parser.add_argument("--model-id", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--val-file", default="esconv_val.json")
    parser.add_argument(
        "--output-file",
        default="eval_outputs/supporter_strategy_val_generations.jsonl",
    )
    parser.add_argument("--summary-file")
    parser.add_argument("--max-per-cell", type=int, default=25)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--strategy",
        choices=GENERATED_SUPPORTER_STRATEGIES,
        help="Generate only this strategy; by default generate all six selected strategies.",
    )
    args = parser.parse_args()

    adapter_dir = Path(args.adapter_dir)
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Supporter adapter directory does not exist: {adapter_dir}")
    if args.max_new_tokens < 1:
        raise ValueError("max-new-tokens must be positive")

    strategies = (args.strategy,) if args.strategy else GENERATED_SUPPORTER_STRATEGIES
    all_examples = build_validation_examples(
        load_local_esconv(args.val_file), strategies
    )
    examples = select_examples(all_examples, args.max_per_cell, args.seed)
    if not examples:
        raise ValueError("No matching held-out validation turns were found")

    import torch
    from peft import PeftModel
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    print(f"Loading cached base model ({args.model_id}) and adapter ({adapter_dir})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(
        base_model, str(adapter_dir), local_files_only=True
    )
    model.eval()

    records = []
    with open(args.output_file, "w", encoding="utf-8") as output_file:
        for example in tqdm(examples, desc="Generating matched Supporter turns"):
            record = {
                key: example[key]
                for key in ("source_index", "turn_index", "stage", "strategy")
            }
            record["context"] = example["messages"][:-1]
            record["human_response"] = example["human_response"]
            record["generated_response"] = generate_reply(
                model,
                tokenizer,
                example["messages"][:-1],
                args.max_new_tokens,
            )
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_file.flush()
            records.append(record)

    summary_path = (
        Path(args.summary_file)
        if args.summary_file
        else Path(args.output_file).with_suffix(".summary.json")
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(build_comparison_report(records), indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved {len(records)} generated/reference pairs to {args.output_file}")
    print(f"Saved stage/strategy length comparison to {summary_path}")


if __name__ == "__main__":
    main()
