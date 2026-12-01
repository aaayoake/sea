import argparse
import json
from pathlib import Path

from prepare_esconv import (
    SUPPORTER_STRATEGY_LABELS,
    build_supporter_strategy_prompt,
    build_supporter_system_prompt,
    load_local_esconv,
    merge_consecutive_turns,
    split_dialogues,
    supporter_stage,
)


def _append_history(history: list[dict], role: str, content: str) -> None:
    if history and history[-1]["role"] == role:
        history[-1]["content"] += " " + content
    else:
        history.append({"role": role, "content": content})


def build_strategy_conditioned_examples(dialogue: dict) -> list[dict]:
    raw_turns = [
        turn
        for turn in dialogue.get("dialog", [])
        if turn.get("text", "").strip()
    ]
    supporter_turns = [
        turn for turn in raw_turns if turn.get("speaker") == "sys"
    ]
    history = []
    examples = []
    supporter_index = 0

    for turn in raw_turns:
        if turn.get("speaker") == "usr":
            _append_history(history, "user", turn["text"].strip())
            continue
        if turn.get("speaker") != "sys":
            continue

        strategy = turn.get("strategy")
        if strategy not in SUPPORTER_STRATEGY_LABELS:
            raise ValueError(f"Unknown or missing Supporter strategy: {strategy!r}")
        if not history:
            history.append({"role": "user", "content": "[Session started]"})

        stage = supporter_stage(supporter_index, len(supporter_turns))
        examples.append(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": build_supporter_strategy_prompt(stage, strategy),
                    },
                    *[
                        {"role": message["role"], "content": message["content"]}
                        for message in history
                    ],
                    {"role": "assistant", "content": turn["text"].strip()},
                ],
                "stage": stage,
                "strategy": strategy,
            }
        )
        _append_history(history, "assistant", turn["text"].strip())
        supporter_index += 1

    return examples


def process_esconv_supporter(
    input_path: str = "esconv_train.json",
    output_dir: str = "data",
    val_ratio: float = 0.1,
    seed: int = 42,
    strategy_conditioned: bool = False,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    train_dialogues, val_dialogues = split_dialogues(
        load_local_esconv(input_path), val_ratio, seed
    )

    for split_name, dialogues in (("train", train_dialogues), ("val", val_dialogues)):
        variant = "strategy_" if strategy_conditioned else ""
        out_path = output_path / f"esconv_supporter_{variant}sft_{split_name}.jsonl"
        count = 0
        with out_path.open("w", encoding="utf-8") as file:
            for dialogue in dialogues:
                emotion = dialogue.get("emotion_type", "distressed")
                problem = dialogue.get("problem_type", "personal issue")
                if strategy_conditioned:
                    examples = build_strategy_conditioned_examples(dialogue)
                    for example in examples:
                        record = {
                            **example,
                            "emotion": emotion,
                            "problem": problem,
                        }
                        file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += len(examples)
                    continue

                history = []
                for turn in merge_consecutive_turns(dialogue):
                    if turn["speaker"] == "usr":
                        history.append({"role": "user", "content": turn["content"]})
                    elif turn["speaker"] == "sys":
                        if not history:
                            history.append({"role": "user", "content": "[Session started]"})

                        messages = [
                            {
                                "role": "system",
                                "content": build_supporter_system_prompt(),
                            },
                            *history,
                            {"role": "assistant", "content": turn["content"]},
                        ]
                        file.write(
                            json.dumps(
                                {
                                    "messages": messages,
                                    "emotion": emotion,
                                    "problem": problem,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        count += 1
                        history.append({"role": "assistant", "content": turn["content"]})

        print(f"Wrote {count} supporter SFT examples to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare baseline or stage-and-strategy-conditioned Supporter SFT data."
    )
    parser.add_argument("--input-file", default="esconv_train.json")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--strategy-conditioned",
        action="store_true",
        help="Create separate training files with derived stage and original strategy labels.",
    )
    args = parser.parse_args()
    process_esconv_supporter(
        input_path=args.input_file,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
        strategy_conditioned=args.strategy_conditioned,
    )
