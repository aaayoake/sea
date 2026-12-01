import unittest

from generate_supporter_strategy_eval import (
    build_comparison_report,
    build_validation_examples,
    select_examples,
)


class SupporterStrategyValidationTests(unittest.TestCase):
    def test_builds_matched_examples_from_context_before_the_labeled_turn(self):
        dialogues = [
            {
                "dialog": [
                    {"speaker": "usr", "text": "I am worried about work."},
                    {
                        "speaker": "sys",
                        "text": "What has been happening?",
                        "strategy": "Question",
                    },
                    {"speaker": "usr", "text": "My manager changed my schedule."},
                    {
                        "speaker": "sys",
                        "text": "That change sounds unsettling.",
                        "strategy": "Reflection of feelings",
                    },
                ]
            }
        ]

        examples = build_validation_examples(
            dialogues, ("Reflection of feelings",)
        )

        self.assertEqual(len(examples), 1)
        example = examples[0]
        self.assertEqual(
            (example["source_index"], example["turn_index"]),
            (0, 3),
        )
        self.assertEqual(example["stage"], "early")
        self.assertEqual(example["strategy"], "Reflection of feelings")
        self.assertEqual(
            example["messages"][-2]["content"],
            "My manager changed my schedule.",
        )
        self.assertEqual(
            example["human_response"], "That change sounds unsettling."
        )
        self.assertNotIn(
            example["human_response"],
            [message["content"] for message in example["messages"][:-1]],
        )

    def test_cell_sampling_is_reproducible_and_report_compares_lengths(self):
        examples = [
            {
                "source_index": index,
                "turn_index": index,
                "stage": "early",
                "strategy": "Information",
            }
            for index in range(5)
        ]

        first = select_examples(examples, max_per_cell=2, seed=7)
        second = select_examples(examples, max_per_cell=2, seed=7)
        report = build_comparison_report(
            [
                {
                    "stage": "early",
                    "strategy": "Information",
                    "human_response": "A useful detail is here.",
                    "generated_response": "Here is one detail.",
                }
            ]
        )

        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)
        cell = report["by_stage_strategy"]["early|Information"]
        self.assertEqual(cell["human"]["mean_words"], 5)
        self.assertEqual(cell["generated"]["mean_words"], 4)
        self.assertEqual(
            report["by_strategy"]["Information"]["human"]["n"], 1
        )
        self.assertIn("not semantic quality", report["note"])


if __name__ == "__main__":
    unittest.main()
