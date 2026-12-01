import unittest
from unittest.mock import patch

from eval_nrc import (
    NRC_CATEGORIES,
    evaluate_verbosity_ablation,
    normalize_verbosity_ablation,
)


class VerbosityAblationEvaluationTests(unittest.TestCase):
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
