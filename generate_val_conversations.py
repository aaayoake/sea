import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

from prepare_esconv import generate_seeker_persona, load_local_esconv
from run_live_rollouts import simulate_conversation

def select_validation_scenarios(
    input_file: str, num_conversations: int, seed: int
) -> list[dict]:
    dialogues = load_local_esconv(input_file)
    if num_conversations < 1:
        raise ValueError("num-conversations must be positive")
    if num_conversations > len(dialogues):
        raise ValueError(
            f"Requested {num_conversations} conversations but the validation file "
            f"contains only {len(dialogues)} records"
        )

    scenarios = []
    for source_index, dialogue in enumerate(dialogues):
        problem = dialogue.get("problem_type")
        situation = dialogue.get("situation")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (problem, situation)
        ):
            raise ValueError(
                f"Validation record {source_index} must have non-empty "
                "problem_type and situation fields"
            )
        emotion = dialogue.get("emotion_type")
        if emotion is not None and (
            not isinstance(emotion, str) or not emotion.strip()
        ):
            raise ValueError(
                f"Validation record {source_index} has an invalid emotion_type"
            )
        scenario = {
            "source_index": source_index,
            "problem": problem.strip(),
            "situation": situation.strip(),
        }
        if emotion:
            scenario["emotion"] = emotion.strip()
        survey_score = dialogue.get("survey_score", {})
        seeker_score = (
            survey_score.get("seeker", {})
            if isinstance(survey_score, dict)
            else {}
        )
        if (
            isinstance(seeker_score, dict)
            and "initial_emotion_intensity" in seeker_score
        ):
            scenario["initial_emotion_intensity"] = seeker_score[
                "initial_emotion_intensity"
            ]
        scenarios.append(scenario)

    return random.Random(seed).sample(scenarios, num_conversations)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate complete seeker/supporter conversations from ESConv validation "
            "problems and situations. The model simulates emotional reactions naturally "
            "without predicting a dataset emotion label."
        )
    )
    parser.add_argument("--model-id", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--seeker-adapter", required=True)
    parser.add_argument("--supporter-adapter", required=True)
    parser.add_argument("--input-file", default="esconv_val.json")
    parser.add_argument("--output-file", default="eval_outputs/val_live_rollouts.jsonl")
    parser.add_argument("--num-conversations", type=int, default=50)
    parser.add_argument("--min-turns", type=int, default=16)
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seeker-prompt",
        choices=("vanilla", "persona"),
        default="vanilla",
        help="Use the unchanged vanilla prompt or add a generated seeker persona",
    )
    args = parser.parse_args()

    if args.min_turns < 1 or args.max_turns < args.min_turns:
        raise ValueError("Turn counts must satisfy 1 <= min-turns <= max-turns")
    scenarios = select_validation_scenarios(
        args.input_file, args.num_conversations, args.seed
    )
    if not Path(args.seeker_adapter).is_dir():
        raise FileNotFoundError(f"Seeker adapter directory does not exist: {args.seeker_adapter}")
    if not Path(args.supporter_adapter).is_dir():
        raise FileNotFoundError(
            f"Supporter adapter directory does not exist: {args.supporter_adapter}"
        )

    import torch
    from peft import PeftModel
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading cached base model {args.model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )

    print("Attaching seeker and supporter adapters...")
    model = PeftModel.from_pretrained(
        base_model, args.seeker_adapter, adapter_name="seeker", local_files_only=True
    )
    model.load_adapter(
        args.supporter_adapter, adapter_name="supporter", local_files_only=True
    )
    model.eval()

    with open(args.output_file, "w", encoding="utf-8") as output_file:
        for scenario in tqdm(scenarios, desc="Generating validation rollouts"):
            seed_info = {
                "problem": scenario["problem"],
                "emotion": (
                    scenario.get("emotion")
                    if args.seeker_prompt == "persona"
                    else None
                ),
                "situation": scenario["situation"],
            }
            if "initial_emotion_intensity" in scenario:
                seed_info["initial_emotion_intensity"] = scenario[
                    "initial_emotion_intensity"
                ]
            persona = (
                generate_seeker_persona(seed_info, args.seed + scenario["source_index"])
                if args.seeker_prompt == "persona"
                else None
            )
            num_turns = random.randint(args.min_turns, args.max_turns)
            transcript = simulate_conversation(
                model,
                tokenizer,
                seed_info,
                num_turns,
                use_sft_seeker=True,
                persona=persona,
            )
            record = {
                "id": scenario["source_index"],
                "source_index": scenario["source_index"],
                "num_turns": num_turns,
                "problem": scenario["problem"],
                "situation": scenario["situation"],
                "seeker_prompt": args.seeker_prompt,
                "sft_seeker_transcript": transcript,
            }
            if persona is not None:
                record["seeker_persona"] = asdict(persona)
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_file.flush()

    print(
        f"Saved {len(scenarios)} complete validation-seeded conversations "
        f"to {args.output_file}"
    )


if __name__ == "__main__":
    main()
