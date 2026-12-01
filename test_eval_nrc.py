import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eval_nrc import (
    NRC_CATEGORIES,
    evaluate_validation_references,
    evaluate_verbosity_ablation,
    mainbody_seeker_turns,
    normalize_live_rollouts,
    normalize_verbosity_ablation,
)


class VerbosityAblationEvaluationTests(unittest.TestCase):
    def test_mainbody_filter_drops_greeting_and_closing_stage_only(self):
        transcript = [
            {"speaker": "seeker", "content": "Hello!"},
            {"speaker": "supporter", "content": "What brings you here?"},
            {"speaker": "seeker", "content": "Hi, I am worried about work."},
            {"speaker": "supporter", "content": "That sounds hard."},
            {"speaker": "seeker", "content": "Yes, I am afraid I could lose my job."},
            {"speaker": "seeker", "content": "Thank you for listening."},
            {"speaker": "supporter", "content": "You are welcome."},
            {"speaker": "seeker", "content": "Goodbye."},
        ]

        kept, excluded = mainbody_seeker_turns(
            transcript, {"seeker"}, "content"
        )

        self.assertEqual(
            [turn["content"] for turn in kept],
            [
                "Hi, I am worried about work.",
                "Yes, I am afraid I could lose my job.",
                "Thank you for listening.",
            ],
        )
        self.assertEqual(
            excluded,
            {"greeting_turns": 1, "closing_turns": 1},
        )

    def test_mainbody_filter_applies_to_validation_reference_comparison(self):
        source_records = [
            {
                "source_index": 0,
                "problem": "work",
                "situation": "My job is uncertain.",
                "sft_seeker_transcript": [
                    {"speaker": "seeker", "content": "Hello."},
                    {"speaker": "supporter", "content": "What is happening?"},
                    {"speaker": "seeker", "content": "I worry I may lose my job."},
                    {"speaker": "seeker", "content": "Goodbye."},
                ],
            }
        ]

        def fake_stats(texts, _lexicon, _lemmatizer):
            return {
                "total_turns": len(texts),
                "total_words": len(texts),
                "avg_words_per_turn": 1.0,
                "freqs": {category: 0.1 for category in NRC_CATEGORIES},
                "top_matched_words": [],
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            reference_path = Path(temp_dir) / "esconv_val.json"
            reference_path.write_text(
                json.dumps({
                    "problem_type": "work",
                    "situation": "My job is uncertain.",
                    "dialog": [
                        {"speaker": "sys", "text": "Hi there."},
                        {"speaker": "usr", "text": "Hello."},
                        {"speaker": "sys", "text": "What is happening?"},
                        {"speaker": "usr", "text": "I worry I may lose my job."},
                        {"speaker": "usr", "text": "Goodbye."},
                    ],
                }) + "\n",
                encoding="utf-8",
            )
            with patch("eval_nrc.compute_nrc_stats", side_effect=fake_stats):
                report = evaluate_validation_references(
                    source_records,
                    str(reference_path),
                    lexicon={},
                    lemmatizer=None,
                    mainbody_only=True,
                )

        self.assertEqual(report["n_generated_seeker_turns"], 1)
        self.assertEqual(
            report["mainbody_filter"]["generated_excluded"]["sft"],
            {"greeting_turns": 1, "closing_turns": 1},
        )
        self.assertEqual(
            report["mainbody_filter"]["human_excluded"],
            {"greeting_turns": 1, "closing_turns": 1},
        )

    def test_normalizes_base_only_validation_rollouts(self):
        source_records = [
            {
                "id": 4,
                "base_seeker_transcript": [
                    {"speaker": "seeker", "content": "Base opening."},
                    {"speaker": "supporter", "content": "Support."},
                    {"speaker": "seeker", "content": "Base reply."},
                ],
            }
        ]

        self.assertEqual(
            normalize_live_rollouts(source_records),
            [
                {"base_response": "Base opening."},
                {"base_response": "Base reply."},
            ],
        )

    def test_normalizes_rollouts_using_only_the_mainbody(self):
        source_records = [
            {
                "id": 5,
                "sft_seeker_transcript": [
                    {"speaker": "seeker", "content": "Hello."},
                    {"speaker": "supporter", "content": "What brings you here?"},
                    {"speaker": "seeker", "content": "I am worried about work."},
                    {"speaker": "supporter", "content": "Have a good day."},
                    {"speaker": "seeker", "content": "Goodbye."},
                ],
            }
        ]

        self.assertEqual(
            normalize_live_rollouts(source_records, mainbody_only=True),
            [{"sft_response": "I am worried about work."}],
        )

    def test_validation_reference_comparison_reports_base_and_sft(self):
        source_records = [
            {
                "source_index": 0,
                "problem": "work",
                "situation": "My job is uncertain.",
                "base_seeker_transcript": [
                    {"speaker": "seeker", "content": "Base reply."},
                ],
                "sft_seeker_transcript": [
                    {"speaker": "seeker", "content": "SFT reply."},
                ],
            }
        ]

        def fake_stats(texts, _lexicon, _lemmatizer):
            return {
                "total_turns": len(texts),
                "total_words": len(texts),
                "avg_words_per_turn": 1.0,
                "freqs": {category: 0.1 for category in NRC_CATEGORIES},
                "top_matched_words": [],
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            reference_path = Path(temp_dir) / "esconv_val.json"
            reference_path.write_text(
                json.dumps({
                    "problem_type": "work",
                    "situation": "My job is uncertain.",
                    "dialog": [{"speaker": "usr", "text": "Human response."}],
                }) + "\n",
                encoding="utf-8",
            )
            with patch("eval_nrc.compute_nrc_stats", side_effect=fake_stats):
                report = evaluate_validation_references(
                    source_records,
                    str(reference_path),
                    lexicon={},
                    lemmatizer=None,
                )

        self.assertEqual(
            set(report["nrc"]["comparisons"]),
            {"base", "sft"},
        )
        self.assertEqual(report["generated_seeker_turns_by_mode"], {
            "base": 1,
            "sft": 1,
        })

    def test_normalizes_baseline_pairs_and_preserves_all_conditions(self):
        source_records = [
            {
                "human_response": "I feel overwhelmed.",
                "generated": {
                    "base_vanilla": "That sounds difficult.",
                    "sft_vanilla": "I understand.",
                    "sft_no_short": "I understand why that feels difficult.",
                    "sft_persona_elaborate": "I feel worried, and it has been hard.",
                },
            }
        ]

        records, conditions = normalize_verbosity_ablation(source_records)

        self.assertEqual(
            set(conditions),
            {
                "base_vanilla",
                "sft_vanilla",
                "sft_no_short",
                "sft_persona_elaborate",
            },
        )
        self.assertEqual(
            records,
            [
                {
                    "human_response": "I feel overwhelmed.",
                    "base_response": "That sounds difficult.",
                    "sft_response": "I understand.",
                }
            ],
        )

    def test_rejects_mismatched_condition_sets(self):
        source_records = [
            {
                "human_response": "A target.",
                "generated": {
                    "base_vanilla": "Base.",
                    "sft_vanilla": "SFT.",
                },
            },
            {
                "human_response": "Another target.",
                "generated": {"base_vanilla": "Base."},
            },
        ]

        with self.assertRaisesRegex(ValueError, "inconsistent generated conditions"):
            normalize_verbosity_ablation(source_records)

    def test_uses_moderate_conditions_as_overall_baseline_when_available(self):
        source_records = [
            {
                "human_response": "Human target.",
                "generated": {
                    "base_brief": "Brief base.",
                    "base_moderate": "Moderate base.",
                    "base_elaborate": "Elaborate base.",
                    "sft_brief": "Brief SFT.",
                    "sft_moderate": "Moderate SFT.",
                    "sft_elaborate": "Elaborate SFT.",
                },
            }
        ]

        records, conditions = normalize_verbosity_ablation(source_records)

        self.assertEqual(len(conditions), 6)
        self.assertEqual(
            records[0]["base_response"], "Moderate base."
        )
        self.assertEqual(
            records[0]["sft_response"], "Moderate SFT."
        )

    def test_evaluates_every_ablation_condition_against_inline_human_targets(self):
        source_records = [
            {
                "human_response": "Human target.",
                "generated": {
                    "base_vanilla": "Base reply.",
                    "sft_vanilla": "SFT reply.",
                    "sft_no_short": "Longer SFT reply.",
                    "sft_persona_elaborate": "Persona reply.",
                },
            }
        ]

        def fake_stats(texts, _lexicon, _lemmatizer):
            self.assertEqual(_lexicon, {})
            self.assertIsNone(_lemmatizer)
            return {
                "total_turns": len(texts),
                "total_words": len(texts),
                "avg_words_per_turn": 1.0,
                "freqs": {category: 0.1 for category in NRC_CATEGORIES},
                "top_matched_words": [],
            }

        with patch("eval_nrc.compute_nrc_stats", side_effect=fake_stats):
            report = evaluate_verbosity_ablation(
                source_records,
                list(source_records[0]["generated"]),
                lexicon={},
                lemmatizer=None,
            )

        self.assertEqual(report["n"], 1)
        self.assertEqual(
            set(report["conditions"]),
            set(source_records[0]["generated"]),
        )
        self.assertEqual(report["human_reference"]["total_turns"], 1)


if __name__ == "__main__":
    unittest.main()
