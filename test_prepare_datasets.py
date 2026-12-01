import json
import tempfile
import unittest
from pathlib import Path

from compare_seeker_sft_adapters import validate_paired_validation_records
from prepare_datasets import process_esconv
from prepare_esconv import FULLER_RESPONSE_GUIDANCE, build_system_prompt


class FullerResponseDatasetTests(unittest.TestCase):
    def test_baseline_prompt_is_unchanged_and_fuller_prompt_is_contextual(self):
        baseline = build_system_prompt("anxiety", "work", "My job is uncertain.")
        moderate = build_system_prompt(
            "anxiety", "work", "My job is uncertain.", response_style="moderate"
        )
        elaborate = build_system_prompt(
            "anxiety", "work", "My job is uncertain.", response_style="elaborate"
        )
        fuller = build_system_prompt(
            "anxiety", "work", "My job is uncertain.", response_style="fuller"
        )

        self.assertIn("usually 1-2 short sentences", baseline)
        self.assertNotIn(FULLER_RESPONSE_GUIDANCE, baseline)
        self.assertIn("usually 2 concise sentences", moderate)
        self.assertIn("usually 2-3 concise sentences", elaborate)
        self.assertIn(FULLER_RESPONSE_GUIDANCE, fuller)
        self.assertNotIn("usually 1-2 short sentences", fuller)
        with self.assertRaisesRegex(ValueError, "response_style"):
            build_system_prompt(
                "anxiety", "work", "My job is uncertain.", response_style="unknown"
            )

    def test_preprocessing_keeps_dialogue_targets_and_writes_separate_splits(self):
        dialogues = [
            {
                "problem_type": "work",
                "emotion_type": "anxiety",
                "situation": "My hours were reduced.",
                "dialog": [
                    {"speaker": "usr", "text": "I am worried about work."},
                    {"speaker": "sys", "text": "What worries you most?"},
                    {"speaker": "usr", "text": "I may not pay rent."},
                ],
            },
            {
                "problem_type": "family",
                "emotion_type": "sadness",
                "situation": "My family is arguing.",
                "dialog": [
                    {"speaker": "usr", "text": "I feel caught between them."},
                    {"speaker": "sys", "text": "That sounds difficult."},
                    {"speaker": "usr", "text": "I wish they would listen."},
                ],
            },
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "esconv_train.json"
            input_path.write_text(
                "".join(json.dumps(dialogue) + "\n" for dialogue in dialogues),
                encoding="utf-8",
            )
            process_esconv(
                input_path=str(input_path),
                output_dir=str(root),
                val_ratio=0.5,
                seed=42,
                response_style="baseline",
            )
            process_esconv(
                input_path=str(input_path),
                output_dir=str(root),
                val_ratio=0.5,
                seed=42,
                response_style="fuller",
            )

            for split in ("train", "val"):
                baseline_path = root / f"esconv_sft_{split}.jsonl"
                fuller_path = root / f"esconv_sft_fuller_{split}.jsonl"
                baseline_records = [
                    json.loads(line)
                    for line in baseline_path.read_text(encoding="utf-8").splitlines()
                ]
                fuller_records = [
                    json.loads(line)
                    for line in fuller_path.read_text(encoding="utf-8").splitlines()
                ]
                self.assertEqual(len(baseline_records), len(fuller_records))
                validate_paired_validation_records(
                    baseline_records, fuller_records
                )
                self.assertEqual(
                    [r["messages"][-1]["content"] for r in baseline_records],
                    [r["messages"][-1]["content"] for r in fuller_records],
                )


if __name__ == "__main__":
    unittest.main()
