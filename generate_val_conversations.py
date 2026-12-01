import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

from prepare_esconv import (
    generate_seeker_persona,
    load_local_esconv,
    supporter_strategy_priors,
)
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
    parser.add_argument("--seeker-adapter")
    parser.add_argument("--supporter-adapter", required=True)
    parser.add_argument("--input-file", default="esconv_val.json")
    parser.add_argument("--output-file")
    parser.add_argument("--num-conversations", type=int, default=50)
    parser.add_argument("--min-turns", type=int, default=16)
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--supporter-strategy-mode",
        choices=("native", "stage"),
        default="native",
        help=(
            "Use the adapter's default behavior, or condition each Supporter turn "
            "on a derived stage and a strategy sampled from ESConv train frequencies."
        ),
    )
    parser.add_argument(
        "--supporter-strategy-reference-file",
        default="esconv_train.json",
        help="Training dialogues used to derive stage-specific strategy frequencies.",
    )
    parser.add_argument(
        "--seeker-mode",
        choices=("sft", "base"),
        default="sft",
        help="Use the Seeker LoRA adapter or the unadapted base model",
    )
    parser.add_argument(
        "--seeker-prompt",
        choices=("vanilla", "persona", "persona_paced"),
        default="vanilla",
        help="Use vanilla, persona, or persona with explicit disclosure pacing rules",
    )
    parser.add_argument(
        "--seeker-verbosity",
        choices=("baseline", "moderate", "elaborate"),
        default="baseline",
        help="Response-length guidance for vanilla prompts; persona prompts set their own",
    )
    args = parser.parse_args()

    if args.output_file is None:
        args.output_file = (
            "eval_outputs/val_live_rollouts_supporter_strategy.jsonl"
            if args.supporter_strategy_mode == "stage"
            else "eval_outputs/val_live_rollouts.jsonl"
        )
    if args.min_turns < 1 or args.max_turns < args.min_turns:
        raise ValueError("Turn counts must satisfy 1 <= min-turns <= max-turns")
    if args.seeker_mode == "sft" and not args.seeker_adapter:
        raise ValueError("--seeker-adapter is required when --seeker-mode is sft")
    if args.seeker_mode == "base" and args.seeker_adapter:
        raise ValueError("--seeker-adapter must be omitted when --seeker-mode is base")
    if args.seeker_prompt in ("persona", "persona_paced") and args.seeker_verbosity != "baseline":
        raise ValueError(
            "--seeker-verbosity applies only to vanilla prompts; persona verbosity "
            "is generated as part of the persona"
        )
    scenarios = select_validation_scenarios(
        args.input_file, args.num_conversations, args.seed
    )
    strategy_priors = None
    if args.supporter_strategy_mode == "stage":
        strategy_priors = supporter_strategy_priors(
            load_local_esconv(args.supporter_strategy_reference_file)
        )
    if args.seeker_adapter and not Path(args.seeker_adapter).is_dir():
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

    print("Attaching supporter adapter...")
    if args.seeker_mode == "sft":
        model = PeftModel.from_pretrained(
            base_model,
            args.seeker_adapter,
            adapter_name="seeker",
            local_files_only=True,
        )
        model.load_adapter(
            args.supporter_adapter, adapter_name="supporter", local_files_only=True
        )
    else:
        model = PeftModel.from_pretrained(
            base_model,
            args.supporter_adapter,
            adapter_name="supporter",
            local_files_only=True,
        )
    model.eval()

    with open(args.output_file, "w", encoding="utf-8") as output_file:
        for scenario in tqdm(scenarios, desc="Generating validation rollouts"):
            seed_info = {
                "problem": scenario["problem"],
                "emotion": (
                    scenario.get("emotion")
                    if args.seeker_prompt in ("persona", "persona_paced")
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
                if args.seeker_prompt in ("persona", "persona_paced")
                else None
            )
            num_turns = random.randint(args.min_turns, args.max_turns)
            transcript = simulate_conversation(
                model,
                tokenizer,
                seed_info,
                num_turns,
                use_sft_seeker=args.seeker_mode == "sft",
                persona=persona,
                response_style=args.seeker_verbosity,
                persona_paced=args.seeker_prompt == "persona_paced",
                stage_strategy_priors=strategy_priors,
                strategy_seed=args.seed + scenario["source_index"],
            )
            record = {
                "id": scenario["source_index"],
                "source_index": scenario["source_index"],
                "num_turns": num_turns,
                "problem": scenario["problem"],
                "situation": scenario["situation"],
                "seeker_mode": args.seeker_mode,
                "seeker_prompt": args.seeker_prompt,
                "seeker_verbosity": (
                    persona.verbosity if persona is not None else args.seeker_verbosity
                ),
                f"{args.seeker_mode}_seeker_transcript": transcript,
            }
            if args.supporter_strategy_mode == "stage":
                record["supporter_strategy_mode"] = "stage"
            if persona is not None:
                record["seeker_persona"] = asdict(persona)
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_file.flush()

    print(
        f"Saved {len(scenarios)} complete validation-seeded "
        f"{args.seeker_mode}-Seeker conversations to {args.output_file}"
    )


if __name__ == "__main__":
    main()
