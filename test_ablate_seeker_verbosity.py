import unittest

from ablate_seeker_verbosity import (
    CONDITIONS,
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

    def test_builds_paired_prompt_conditions_and_fixed_elaborate_persona(self):
        variants, persona = build_prompt_variants(self.messages, record_seed=17)

        self.assertEqual(set(variants), set(CONDITIONS))
        self.assertEqual(variants["base_vanilla"], variants["sft_vanilla"])
        self.assertEqual(persona.verbosity, "elaborate")
        self.assertIn(
            "Keep responses conversational.",
            variants["sft_no_short"][0]["content"],
        )
        self.assertNotIn(
            "usually 1-2 short sentences",
            variants["sft_no_short"][0]["content"],
        )
        self.assertIn(
            "Use elaborate responses: 2-3 concise sentences.",
            variants["sft_persona_elaborate"][0]["content"],
        )
        self.assertTrue(self.messages[0]["content"].endswith("sentences."))
        self.assertIn("usually 1-2 short sentences", self.messages[0]["content"])

    def test_summary_reports_word_length_and_paired_differences(self):
        records = [
            {
                "human_word_count": 12,
                "word_counts": {
                    "base_vanilla": 20,
                    "sft_vanilla": 6,
                    "sft_no_short": 10,
                    "sft_persona_elaborate": 8,
                },
            },
            {
                "human_word_count": 16,
                "word_counts": {
                    "base_vanilla": 18,
                    "sft_vanilla": 4,
                    "sft_no_short": 12,
                    "sft_persona_elaborate": 6,
                },
            },
        ]

        summary = summarize_lengths(records)

        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["conditions"]["sft_vanilla"]["avg_words"], 5)
        self.assertEqual(
            summary["paired_mean_word_differences_vs_sft_vanilla"]["sft_no_short"],
            6,
        )
        self.assertEqual(
            summary["conditions"]["sft_vanilla"]["share_at_most_3_words"], 0
        )


if __name__ == "__main__":
    unittest.main()
