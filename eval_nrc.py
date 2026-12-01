from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nltk.stem import WordNetLemmatizer

NRC_CATEGORIES = [
    "anger", "anticipation", "disgust", "fear", "joy",
    "sadness", "surprise", "trust", "positive", "negative",
]
_GREETING_ONLY = re.compile(
    r"^(?:(?:hi|hello|hey)(?:\s+there)?|good\s+(?:morning|afternoon|evening)|"
    r"how\s+are\s+you(?:\s+doing)?|how'?s\s+it\s+going)"
    r"(?:[\s,.!?]+(?:(?:hi|hello|hey)|how\s+are\s+you(?:\s+doing)?|"
    r"how'?s\s+it\s+going))*[.!?]*$",
    re.IGNORECASE,
)
_CLOSING_ENDING = re.compile(
    r"(?:\b(?:bye|goodbye|good\s+bye|take\s+care|see\s+you(?:\s+later|soon)?|"
    r"have\s+a\s+(?:good|great|nice)\s+day(?:\s+and\s+good\s+luck)?)\b)"
    r"[\s,.!?]*$",
    re.IGNORECASE,
)


def load_nrc_lexicon(lexicon_path: str | None = None) -> dict[str, list[str]]:
    """
    Loads the NRC Emotion Lexicon as {word: [emotions...]}.
    Uses the official tab-separated .txt file if provided, otherwise falls back to NRCLex.
    """
    lexicon = defaultdict(list)

    if lexicon_path:
        path = Path(lexicon_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"NRC lexicon file not found or is not a file: {path}. "
                "Pass the official NRC-Emotion-Lexicon-Wordlevel-v0.92.txt file."
            )
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 3 and parts[2] == "1":
                    word, emotion = parts[0].lower(), parts[1].lower()
                    if emotion in NRC_CATEGORIES:
                        lexicon[word].append(emotion)
        if not lexicon:
            raise ValueError(f"No valid NRC emotion entries found in lexicon file: {path}")
    else:
        from nrclex import NRCLex
        # NRCLex stores its internal word -> [emotions] mapping on the class/instance
        try:
            dummy = NRCLex("")
        except (IsADirectoryError, FileNotFoundError) as exc:
            raise RuntimeError(
                "NRCLex could not locate its bundled lexicon (it resolved a directory "
                "instead of a lexicon file). Pass the official NRC lexicon explicitly "
                "with --lexicon-path PATH or set NRC_LEXICON_PATH to that file."
            ) from exc
        raw_dict = getattr(dummy, "__lexicon__", None) or getattr(NRCLex, "__lexicon__", None)
        if raw_dict is None:
            raise RuntimeError(
                "Could not read internal NRCLex dictionary. "
                "Please download NRC-Emotion-Lexicon-Wordlevel-v0.92.txt and pass --lexicon-path."
            )
        for word, emotions in raw_dict.items():
            valid = [e.lower() for e in emotions if e.lower() in NRC_CATEGORIES]
            if valid:
                lexicon[word.lower()] = valid

    return dict(lexicon)


def _to_wordnet_pos(treebank_tag: str) -> str:
    from nltk.corpus import wordnet

    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    if treebank_tag.startswith("V"):
        return wordnet.VERB
    if treebank_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def lemmatize_text(text: str, lemmatizer: WordNetLemmatizer) -> list[str]:
    from nltk import pos_tag
    from nltk.tokenize import word_tokenize

    tokens = [t.lower() for t in word_tokenize(text) if re.match(r"^[a-zA-Z']+$", t)]
    tagged = pos_tag(tokens)
    return [lemmatizer.lemmatize(tok, _to_wordnet_pos(pos)) for tok, pos in tagged]


def compute_nrc_stats(texts: list[str], lexicon: dict[str, list[str]], lemmatizer: WordNetLemmatizer) -> dict:
    total_words = 0
    emotion_counts = Counter({cat: 0 for cat in NRC_CATEGORIES})
    matched_words = Counter()

    for text in texts:
        lemmas = lemmatize_text(text, lemmatizer)
        total_words += len(lemmas)
        for lemma in lemmas:
            if lemma in lexicon:
                matched_words[lemma] += 1
                for emo in lexicon[lemma]:
                    emotion_counts[emo] += 1

    freqs = {
        cat: (emotion_counts[cat] / total_words) if total_words > 0 else 0.0
        for cat in NRC_CATEGORIES
    }
    avg_words_per_turn = total_words / max(len(texts), 1)

    return {
        "total_turns": len(texts),
        "total_words": total_words,
        "avg_words_per_turn": avg_words_per_turn,
        "freqs": freqs,
        "top_matched_words": matched_words.most_common(25),
    }


def sorensen_dice(model_val: float, human_val: float) -> float:
    if model_val == 0.0 and human_val == 0.0:
        return 100.0
    return (2.0 * min(model_val, human_val) / (model_val + human_val)) * 100.0


def evaluate_subset(records: list[dict], lexicon: dict, lemmatizer: WordNetLemmatizer, label: str) -> dict:
    has_human_reference = all("human_response" in record for record in records)
    has_base = all("base_response" in record for record in records)
    has_sft = all("sft_response" in record for record in records)
    if not has_sft and not has_base:
        raise ValueError("Evaluation records must contain sft_response or base_response")

    human_stats = (
        compute_nrc_stats([r["human_response"] for r in records], lexicon, lemmatizer)
        if has_human_reference
        else None
    )
    base_stats = (
        compute_nrc_stats([r["base_response"] for r in records], lexicon, lemmatizer)
        if has_base
        else None
    )
    sft_stats = (
        compute_nrc_stats([r["sft_response"] for r in records], lexicon, lemmatizer)
        if has_sft
        else None
    )

    if human_stats and base_stats and sft_stats:
        base_dice = {
            c: sorensen_dice(base_stats["freqs"][c], human_stats["freqs"][c])
            for c in NRC_CATEGORIES
        }
        sft_dice = {
            c: sorensen_dice(sft_stats["freqs"][c], human_stats["freqs"][c])
            for c in NRC_CATEGORIES
        }
        base_mean = sum(base_dice.values()) / len(NRC_CATEGORIES)
        sft_mean = sum(sft_dice.values()) / len(NRC_CATEGORIES)
    else:
        base_dice = (
            {
                c: sorensen_dice(base_stats["freqs"][c], human_stats["freqs"][c])
                for c in NRC_CATEGORIES
            }
            if human_stats and base_stats
            else None
        )
        sft_dice = (
            {
                c: sorensen_dice(sft_stats["freqs"][c], human_stats["freqs"][c])
                for c in NRC_CATEGORIES
            }
            if human_stats and sft_stats
            else None
        )
        base_mean = sum(base_dice.values()) / len(NRC_CATEGORIES) if base_dice else None
        sft_mean = sum(sft_dice.values()) / len(NRC_CATEGORIES) if sft_dice else None

    print(f"\n==================== {label} (n={len(records)}) ====================")
    if human_stats and base_stats and sft_stats:
        print(
            f"Avg Words/Turn | Human: {human_stats['avg_words_per_turn']:.1f} | "
            f"Base: {base_stats['avg_words_per_turn']:.1f} | "
            f"SFT: {sft_stats['avg_words_per_turn']:.1f}"
        )
        print(
            f"{'Category':<14} {'Human %':>9} {'Base %':>9} {'SFT %':>9} | "
            f"{'Base Dice':>10} {'SFT Dice':>10}"
        )
    elif base_stats and sft_stats:
        print(
            f"Avg Words/Turn | Base seeker: {base_stats['avg_words_per_turn']:.1f} | "
            f"SFT seeker: {sft_stats['avg_words_per_turn']:.1f}"
        )
        print(f"{'Category':<14} {'Base %':>9} {'SFT %':>9}")
    elif sft_stats:
        print(f"Avg Words/Turn | SFT seeker: {sft_stats['avg_words_per_turn']:.1f}")
        print(f"{'Category':<14} {'SFT %':>9}")
    else:
        print(f"Avg Words/Turn | Base seeker: {base_stats['avg_words_per_turn']:.1f}")
        print(f"{'Category':<14} {'Base %':>9}")
    print("-" * (70 if human_stats and base_stats and sft_stats else (38 if base_stats and sft_stats else 26)))
    for c in NRC_CATEGORIES:
        if human_stats and base_stats and sft_stats:
            print(
                f"{c:<14} {human_stats['freqs'][c]*100:>8.2f}% "
                f"{base_stats['freqs'][c]*100:>8.2f}% "
                f"{sft_stats['freqs'][c]*100:>8.2f}% | "
                f"{base_dice[c]:>9.2f} {sft_dice[c]:>9.2f}"
            )
        elif base_stats and sft_stats:
            print(f"{c:<14} {base_stats['freqs'][c]*100:>8.2f}% {sft_stats['freqs'][c]*100:>8.2f}%")
        elif sft_stats:
            print(f"{c:<14} {sft_stats['freqs'][c]*100:>8.2f}%")
        else:
            print(f"{c:<14} {base_stats['freqs'][c]*100:>8.2f}%")
    print("-" * (70 if human_stats and base_stats and sft_stats else (38 if base_stats and sft_stats else 26)))
    if human_stats and base_stats and sft_stats:
        print(f"{'MEAN DICE':<44} | {base_mean:>9.2f} {sft_mean:>9.2f}")
    elif human_stats and (base_dice or sft_dice):
        means = []
        if base_mean is not None:
            means.append(f"Base: {base_mean:.2f}")
        if sft_mean is not None:
            means.append(f"SFT: {sft_mean:.2f}")
        print(f"Mean Dice vs human | {' | '.join(means)}")

    report = {
        "n": len(records),
        "avg_words_per_turn": {
            "human": human_stats["avg_words_per_turn"] if human_stats else None,
            "base": base_stats["avg_words_per_turn"] if base_stats else None,
            "sft": sft_stats["avg_words_per_turn"] if sft_stats else None,
        },
        "base_mean_dice_vs_human": base_mean,
        "sft_mean_dice_vs_human": sft_mean,
        "per_category_dice_vs_human": (
            {"base": base_dice, "sft": sft_dice} if human_stats else None
        ),
        "emotion_frequencies": {
            **({"base": base_stats["freqs"]} if base_stats else {}),
            **({"sft": sft_stats["freqs"]} if sft_stats else {}),
            **({"human": human_stats["freqs"]} if human_stats else {}),
        },
        "top_matched_words": {
            "human": human_stats["top_matched_words"] if human_stats else [],
            **({"base": base_stats["top_matched_words"]} if base_stats else {}),
            **({"sft": sft_stats["top_matched_words"]} if sft_stats else {}),
        },
    }
    return report


def mainbody_seeker_turns(
    transcript: list[dict],
    seeker_speakers: set[str],
    content_key: str,
) -> tuple[list[dict], dict[str, int]]:
    closing_start = next(
        (
            index
            for index, turn in enumerate(transcript)
            if len(str(turn.get(content_key, "")).split()) <= 12
            and _CLOSING_ENDING.search(str(turn.get(content_key, "")).strip())
        ),
        len(transcript),
    )
    kept = []
    excluded = {"greeting_turns": 0, "closing_turns": 0}
    for index, turn in enumerate(transcript):
        if turn.get("speaker") not in seeker_speakers:
            continue
        text = str(turn.get(content_key, "")).strip()
        if not text:
            continue
        if index >= closing_start:
            excluded["closing_turns"] += 1
        elif _GREETING_ONLY.fullmatch(text):
            excluded["greeting_turns"] += 1
        else:
            kept.append(turn)
    return kept, excluded


def _rollout_seeker_turns(
    record: dict,
    transcript_key: str,
    mainbody_only: bool,
) -> list[dict]:
    if transcript_key not in record:
        return []
    transcript = record[transcript_key]
    if mainbody_only:
        return mainbody_seeker_turns(
            transcript, {"seeker"}, "content"
        )[0]
    return [turn for turn in transcript if turn.get("speaker") == "seeker"]


def normalize_live_rollouts(
    source_records: list[dict],
    mainbody_only: bool = False,
) -> list[dict]:
    records = []
    for record in source_records:
        has_sft = "sft_seeker_transcript" in record
        has_base = "base_seeker_transcript" in record
        if not has_sft and not has_base:
            records.append(record)
            continue

        sft_turns = _rollout_seeker_turns(
            record, "sft_seeker_transcript", mainbody_only
        )
        base_turns = _rollout_seeker_turns(
            record, "base_seeker_transcript", mainbody_only
        )
        if has_sft and has_base:
            if len(base_turns) != len(sft_turns):
                raise ValueError(
                    f"Rollout {record.get('id', '?')} has unpaired seeker turns "
                    "after applying the mainbody filter"
                    if mainbody_only
                    else f"Rollout {record.get('id', '?')} has unpaired seeker turns"
                )
            for base_turn, sft_turn in zip(base_turns, sft_turns):
                records.append({
                    "base_response": base_turn["content"],
                    "sft_response": sft_turn["content"],
                })
        elif has_sft:
            records.extend(
                {"sft_response": turn["content"]}
                for turn in sft_turns
            )
        else:
            records.extend(
                {"base_response": turn["content"]}
                for turn in base_turns
            )
    return records


def normalize_verbosity_ablation(source_records: list[dict]) -> tuple[list[dict], list[str]]:
    if not source_records:
        raise ValueError("The ablation input contains no records")

    first_generated = source_records[0].get("generated")
    if not isinstance(first_generated, dict) or not first_generated:
        raise ValueError("Ablation records must contain a non-empty generated mapping")
    conditions = list(first_generated)
    base_condition = (
        "base_moderate" if "base_moderate" in conditions else "base_vanilla"
    )
    sft_condition = (
        "sft_moderate" if "sft_moderate" in conditions else "sft_vanilla"
    )
    if base_condition not in conditions or sft_condition not in conditions:
        raise ValueError(
            "Ablation records must include base/sft moderate or vanilla conditions"
        )

    records = []
    for index, source_record in enumerate(source_records):
        generated = source_record.get("generated")
        if not isinstance(generated, dict) or set(generated) != set(conditions):
            raise ValueError(
                f"Ablation record {index} has inconsistent generated conditions"
            )
        human_response = source_record.get("human_response")
        if not isinstance(human_response, str):
            raise ValueError(
                f"Ablation record {index} is missing its human_response target"
            )
        if any(not isinstance(generated[condition], str) for condition in conditions):
            raise ValueError(f"Ablation record {index} contains a non-text response")

        records.append({
            "human_response": human_response,
            "base_response": generated[base_condition],
            "sft_response": generated[sft_condition],
        })
    return records, conditions


def evaluate_verbosity_ablation(
    source_records: list[dict],
    conditions: list[str],
    lexicon: dict,
    lemmatizer: WordNetLemmatizer,
) -> dict:
    human_stats = compute_nrc_stats(
        [record["human_response"] for record in source_records],
        lexicon,
        lemmatizer,
    )
    condition_results = {}
    for condition in conditions:
        generated_stats = compute_nrc_stats(
            [record["generated"][condition] for record in source_records],
            lexicon,
            lemmatizer,
        )
        per_category_dice = {
            category: sorensen_dice(
                generated_stats["freqs"][category], human_stats["freqs"][category]
            )
            for category in NRC_CATEGORIES
        }
        mean_dice = sum(per_category_dice.values()) / len(NRC_CATEGORIES)
        condition_results[condition] = {
            "generated": generated_stats,
            "per_category_dice_vs_human": per_category_dice,
            "mean_dice_vs_human": mean_dice,
        }
        print(
            f"{condition}: avg words/turn="
            f"{generated_stats['avg_words_per_turn']:.2f}, "
            f"mean NRC Dice={mean_dice:.2f}"
        )

    return {
        "n": len(source_records),
        "human_reference": human_stats,
        "conditions": condition_results,
    }


def evaluate_validation_references(
    source_records: list[dict],
    reference_file: str,
    lexicon: dict,
    lemmatizer: WordNetLemmatizer,
    mainbody_only: bool = False,
) -> dict:
    with open(reference_file, "r", encoding="utf-8") as file:
        reference_dialogues = [
            json.loads(row["text"]) if isinstance(row.get("text"), str) else row
            for line in file
            if line.strip()
            for row in [json.loads(line)]
        ]

    modes = tuple(
        mode
        for mode, field in (
            ("base", "base_seeker_transcript"),
            ("sft", "sft_seeker_transcript"),
        )
        if any(field in record for record in source_records)
    )
    if not modes:
        raise ValueError(
            "Validation reference comparison requires base_seeker_transcript "
            "or sft_seeker_transcript records"
        )

    generated_texts = {mode: [] for mode in modes}
    excluded_generated = {
        mode: {"greeting_turns": 0, "closing_turns": 0}
        for mode in modes
    }
    excluded_human = {"greeting_turns": 0, "closing_turns": 0}
    human_texts = []
    per_conversation = []
    seen_indices = set()

    for record in source_records:
        record_modes = tuple(
            mode
            for mode, field in (
                ("base", "base_seeker_transcript"),
                ("sft", "sft_seeker_transcript"),
            )
            if field in record
        )
        if record_modes != modes:
            raise ValueError(
                "Validation rollout records must contain the same Seeker model "
                "transcripts"
            )
        source_index = record.get("source_index")
        if not isinstance(source_index, int) or not 0 <= source_index < len(reference_dialogues):
            raise ValueError(
                f"Invalid or out-of-range source_index in rollout: {source_index!r}"
            )
        if source_index in seen_indices:
            raise ValueError(f"Duplicate validation source_index in rollouts: {source_index}")
        seen_indices.add(source_index)

        reference = reference_dialogues[source_index]
        if record.get("problem") != reference.get("problem_type"):
            raise ValueError(
                f"Rollout {source_index} problem does not match the validation reference"
            )
        if record.get("situation") != reference.get("situation"):
            raise ValueError(
                f"Rollout {source_index} situation does not match the validation reference"
            )

        if mainbody_only:
            generated_turns = {}
            generated_exclusions = {}
            for mode in modes:
                generated_turns[mode], generated_exclusions[mode] = (
                    mainbody_seeker_turns(
                        record[f"{mode}_seeker_transcript"],
                        {"seeker"},
                        "content",
                    )
                )
                for kind, count in generated_exclusions[mode].items():
                    excluded_generated[mode][kind] += count
            human_turns, human_exclusions = mainbody_seeker_turns(
                reference.get("dialog", []), {"usr"}, "text"
            )
            for kind, count in human_exclusions.items():
                excluded_human[kind] += count
        else:
            generated_turns = {
                mode: [
                    turn for turn in record[f"{mode}_seeker_transcript"]
                    if turn.get("speaker") == "seeker"
                    and turn.get("content", "").strip()
                ]
                for mode in modes
            }
            generated_exclusions = {
                mode: {"greeting_turns": 0, "closing_turns": 0}
                for mode in modes
            }
            human_turns = [
                turn for turn in reference.get("dialog", [])
                if turn.get("speaker") == "usr" and turn.get("text", "").strip()
            ]
            human_exclusions = {"greeting_turns": 0, "closing_turns": 0}
        generated_conversations = {
            mode: [turn["content"].strip() for turn in generated_turns[mode]]
            for mode in modes
        }
        conversation_human = [
            turn["text"].strip()
            for turn in human_turns
        ]
        for mode in modes:
            generated_texts[mode].extend(generated_conversations[mode])
        human_texts.extend(conversation_human)

        human_conversation_stats = compute_nrc_stats(
            conversation_human, lexicon, lemmatizer
        )
        generated_conversation_stats = {
            mode: compute_nrc_stats(
                generated_conversations[mode], lexicon, lemmatizer
            )
            for mode in modes
        }
        conversation_comparisons = {}
        for mode, generated_stats in generated_conversation_stats.items():
            per_category_dice = {
                category: sorensen_dice(
                    generated_stats["freqs"][category],
                    human_conversation_stats["freqs"][category],
                )
                for category in NRC_CATEGORIES
            }
            conversation_comparisons[mode] = {
                "per_category_dice": per_category_dice,
                "mean_dice": sum(per_category_dice.values()) / len(NRC_CATEGORIES),
            }
        conversation_result = {
            "source_index": source_index,
            "problem": reference.get("problem_type"),
            "situation": reference.get("situation"),
            "human_reference": human_conversation_stats,
            "generated": generated_conversation_stats,
            "mainbody_filter": {
                "generated_excluded": generated_exclusions,
                "human_excluded": human_exclusions,
            },
            "nrc": {
                "per_category_dice": conversation_comparisons[
                    "sft" if "sft" in modes else "base"
                ]["per_category_dice"],
                "mean_dice": conversation_comparisons[
                    "sft" if "sft" in modes else "base"
                ]["mean_dice"],
                "comparisons": conversation_comparisons,
            },
        }
        if "sft" in generated_conversation_stats:
            conversation_result["generated_sft"] = generated_conversation_stats["sft"]
        if "base" in generated_conversation_stats:
            conversation_result["generated_base"] = generated_conversation_stats["base"]
        per_conversation.append(conversation_result)

    if not seen_indices:
        raise ValueError("No validation rollout records were provided for comparison")

    generated_stats = {
        mode: compute_nrc_stats(texts, lexicon, lemmatizer)
        for mode, texts in generated_texts.items()
    }
    human_stats = compute_nrc_stats(human_texts, lexicon, lemmatizer)
    comparisons = {}
    for mode, stats in generated_stats.items():
        per_category_dice = {
            category: sorensen_dice(
                stats["freqs"][category], human_stats["freqs"][category]
            )
            for category in NRC_CATEGORIES
        }
        mean_dice = sum(per_category_dice.values()) / len(NRC_CATEGORIES)
        comparisons[mode] = {
            "generated": stats,
            "per_category_dice": per_category_dice,
            "mean_dice": mean_dice,
        }
        print(
            f"\nValidation reference comparison ({mode}, n={len(seen_indices)}): "
            f"mean NRC Dice={mean_dice:.2f}"
        )

    nrc_report = {
        "comparisons": comparisons,
        "human_reference": human_stats,
    }
    if "sft" in comparisons:
        nrc_report["generated_sft"] = generated_stats["sft"]
        nrc_report["per_category_dice"] = comparisons["sft"]["per_category_dice"]
        nrc_report["mean_dice"] = comparisons["sft"]["mean_dice"]
    if "base" in comparisons:
        nrc_report["generated_base"] = generated_stats["base"]
        if "sft" not in comparisons:
            nrc_report["per_category_dice"] = comparisons["base"]["per_category_dice"]
            nrc_report["mean_dice"] = comparisons["base"]["mean_dice"]

    return {
        "n_conversations": len(seen_indices),
        "n_generated_seeker_turns": generated_stats[
            "sft" if "sft" in modes else "base"
        ]["total_turns"],
        "generated_seeker_turns_by_mode": {
            mode: stats["total_turns"]
            for mode, stats in generated_stats.items()
        },
        "n_human_seeker_turns": human_stats["total_turns"],
        "mainbody_filter": {
            "enabled": mainbody_only,
            "policy": (
                "Exclude greeting-only Seeker turns; exclude Seeker turns from the "
                "first short explicit farewell turn onward. Embedded greetings and "
                "nonterminal thanks remain."
            ),
            "generated_excluded": excluded_generated,
            "human_excluded": excluded_human,
        },
        "nrc": nrc_report,
        "per_conversation": per_conversation,
    }


def main():
    import nltk
    from nltk.stem import WordNetLemmatizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=str, default="eval_outputs/esconv_val_generations.jsonl")
    parser.add_argument(
        "--reference-file",
        type=str,
        default=None,
        help=(
            "Optional ESConv validation JSONL. Matches source_index to compare generated "
            "seeker NRC profiles against human seeker references."
        ),
    )
    parser.add_argument(
        "--lexicon-path",
        type=str,
        default=os.environ.get("NRC_LEXICON_PATH"),
        help=(
            "Path to NRC-Emotion-Lexicon-Wordlevel-v0.92.txt "
            "(defaults to NRC_LEXICON_PATH when set)"
        ),
    )
    parser.add_argument("--report-file", type=str, default="eval_outputs/nrc_eval_report.json")
    parser.add_argument(
        "--mainbody-only",
        action="store_true",
        help=(
            "Exclude greeting-only Seeker turns and Seeker turns from the first "
            "short explicit farewell onward"
        ),
    )
    args = parser.parse_args()

    try:
        nltk.download("punkt_tab", quiet=True)
        nltk.download("averaged_perceptron_tagger_eng", quiet=True)
        nltk.download("wordnet", quiet=True)
        lexicon = load_nrc_lexicon(args.lexicon_path)
        lemmatizer = WordNetLemmatizer()
    except LookupError as exc:
        raise RuntimeError(
            "Missing NLTK resource. Install the 'punkt_tab', "
            "'averaged_perceptron_tagger_eng', and 'wordnet' resources."
        ) from exc

    with open(args.input_file, "r", encoding="utf-8") as f:
        source_records = [json.loads(line) for line in f if line.strip()]

    if not source_records:
        raise ValueError("The input file contains no evaluation responses")

    has_ablation_records = any("generated" in record for record in source_records)
    if has_ablation_records:
        if args.mainbody_only:
            raise ValueError(
                "--mainbody-only applies to conversation rollouts, not one-turn "
                "verbosity ablation records"
            )
        if args.reference_file:
            raise ValueError(
                "Ablation records already contain their human_response targets. "
                "Omit --reference-file; these record indices do not refer to "
                "esconv_val.json."
            )
        records, conditions = normalize_verbosity_ablation(source_records)
        report = {"overall": evaluate_subset(records, lexicon, lemmatizer, "OVERALL")}
        report["ablation_comparison"] = evaluate_verbosity_ablation(
            source_records, conditions, lexicon, lemmatizer
        )
    else:
        records = normalize_live_rollouts(
            source_records,
            mainbody_only=args.mainbody_only,
        )
        if not records:
            raise ValueError("The input file contains no evaluation responses")
        report = {"overall": evaluate_subset(records, lexicon, lemmatizer, "OVERALL")}
        report["mainbody_filter"] = {
            "enabled": args.mainbody_only,
            "policy": (
                "Exclude greeting-only Seeker turns; exclude Seeker turns from the "
                "first short explicit farewell turn onward. Embedded greetings and "
                "nonterminal thanks remain."
            ),
        }
        if args.reference_file:
            report["validation_reference_comparison"] = evaluate_validation_references(
                source_records,
                args.reference_file,
                lexicon,
                lemmatizer,
                mainbody_only=args.mainbody_only,
            )

    # Print Top-25 matched words for manual false-positive audit
    print("\n=== Top-25 NRC Matched Words (Spot-Check for Domain False Positives) ===")
    groups = list(report["overall"]["top_matched_words"])
    if all("human_response" in record for record in records):
        groups.remove("human")
        groups.insert(0, "human")
    for group in groups:
        words_str = ", ".join(f"{w}({c})" for w, c in report["overall"]["top_matched_words"][group])
        print(f"[{group.upper()}]: {words_str}\n")

    with open(args.report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Full JSON report written to {args.report_file}")


if __name__ == "__main__":
    main()