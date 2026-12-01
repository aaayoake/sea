import random
import unittest

from prepare_esconv import (
    GENERATED_SUPPORTER_STRATEGIES,
    sample_supporter_strategy,
)
from prepare_esconv_supporter import build_strategy_conditioned_examples


class StrategyConditionedSupporterDataTests(unittest.TestCase):
    def test_stage_strategy_sampling_respects_zero_frequency_labels(self):
        counts = {strategy: 0 for strategy in GENERATED_SUPPORTER_STRATEGIES}
        counts["Information"] = 1

        strategy = sample_supporter_strategy(
            "opening", {"opening": counts}, random.Random(7)
        )

        self.assertEqual(strategy, "Information")
        with self.assertRaisesRegex(ValueError, "Invalid strategy frequencies"):
            sample_supporter_strategy(
                "opening",
                {"opening": {strategy: 0 for strategy in GENERATED_SUPPORTER_STRATEGIES}},
                random.Random(7),
            )

    def test_keeps_consecutive_labeled_supporter_turns_as_separate_targets(self):
        dialogue = {
            "dialog": [
                {"speaker": "usr", "text": "I have been feeling overwhelmed."},
                {
                    "speaker": "sys",
                    "text": "What has been weighing on you most?",
                    "strategy": "Question",
                },
                {
                    "speaker": "sys",
                    "text": "It sounds like a lot has piled up.",
                    "strategy": "Reflection of feelings",
                },
                {"speaker": "usr", "text": "Work has been especially difficult."},
                {
                    "speaker": "sys",
                    "text": "You have been handling a lot.",
                    "strategy": "Affirmation and Reassurance",
                },
            ]
        }

        examples = build_strategy_conditioned_examples(dialogue)

        self.assertEqual(len(examples), 3)
        self.assertEqual(
            [example["strategy"] for example in examples],
            [
                "Question",
                "Reflection of feelings",
                "Affirmation and Reassurance",
            ],
        )
        self.assertEqual(
            [example["stage"] for example in examples],
            ["opening", "early", "late"],
        )
        self.assertIn("Strategy focus: Question", examples[0]["messages"][0]["content"])
        self.assertEqual(
            examples[1]["messages"][-2]["content"],
            "What has been weighing on you most?",
        )
        self.assertEqual(
            examples[2]["messages"][-2]["role"],
            "user",
        )
        self.assertEqual(
            examples[2]["messages"][-2]["content"],
            "Work has been especially difficult.",
        )

    def test_fails_when_a_supporter_strategy_is_missing(self):
        with self.assertRaisesRegex(ValueError, "Unknown or missing"):
            build_strategy_conditioned_examples(
                {
                    "dialog": [
                        {"speaker": "usr", "text": "Hello."},
                        {"speaker": "sys", "text": "Hi there."},
                    ]
                }
            )


if __name__ == "__main__":
    unittest.main()
