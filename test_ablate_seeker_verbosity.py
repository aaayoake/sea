import unittest

from ablate_seeker_verbosity import (
    CONDITIONS,
    VERBOSITY_GUIDANCE,
    build_prompt_variants,
    summarize_lengths,
)


class SeekerVerbosityAblationTests(unittest.TestCase):
    def setUp(self):
        self.messages = [
            {
                "role": "system",
                "content": (
                    "You are simulating a real human seeker.\n"
                    "Problem Category: work\n"
                    "Primary Emotion: anxiety\n"
                    "Backstory (reveal gradually, do NOT dump all at once): "
                    "I am worried about returning to work.\n"
                    "Only share specific backstory details when directly prompted "
                    "or relevant. Keep responses conversational, usually 1-2 short "
                    "sentences."
                ),
            },
            {"role": "user", "content": "What has been going on?"},
        ]

    def test_builds_paired_brief_moderate_and_elaborate_prompts(self):
        variants = build_prompt_variants(self.messages)

        self.assertEqual(set(variants), set(CONDITIONS))
        for style in ("brief", "moderate", "elaborate"):
            self.assertEqual(
                variants[f"base_{style}"], variants[f"sft_{style}"]
            )
            self.assertIn(
                VERBOSITY_GUIDANCE[style],
                variants[f"sft_{style}"][0]["content"],
            )
        self.assertNotEqual(
            variants["sft_brief"][0]["content"],
            variants["sft_moderate"][0]["content"],
        )
        self.assertNotEqual(
            variants["sft_moderate"][0]["content"],
            variants["sft_elaborate"][0]["content"],
        )
        self.assertTrue(self.messages[0]["content"].endswith("sentences."))
        self.assertIn("usually 1-2 short sentences", self.messages[0]["content"])

    def test_summary_reports_word_length_and_paired_differences(self):
        records = [
            {
                "human_word_count": 12,
                "word_counts": {
                    "base_brief": 8,
                    "base_moderate": 12,
                    "base_elaborate": 20,
                    "sft_brief": 4,
                    "sft_moderate": 6,
                    "sft_elaborate": 10,
                },
            },
            {
                "human_word_count": 16,
                "word_counts": {
                    "base_brief": 10,
                    "base_moderate": 14,
                    "base_elaborate": 22,
                    "sft_brief": 5,
                    "sft_moderate": 8,
                    "sft_elaborate": 12,
                },
            },
        ]

        summary = summarize_lengths(records)

        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["conditions"]["sft_moderate"]["avg_words"], 7)
        self.assertEqual(
            summary["paired_mean_word_differences_vs_sft_moderate"]["sft_brief"],
            -2.5,
        )
        self.assertEqual(
            summary["paired_mean_word_differences_vs_sft_moderate"][
                "sft_elaborate"
            ],
            4,
        )
        self.assertEqual(
            summary["conditions"]["sft_moderate"]["share_at_most_3_words"], 0
        )


if __name__ == "__main__":
    unittest.main()
