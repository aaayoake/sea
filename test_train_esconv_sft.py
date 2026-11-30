import unittest

from generation_utils import llama3_eos_token_ids
from sft_data import tokenize_with_response_mask


class CharacterTokenizer:
    eos_token_id = 1
    unk_token_id = 0

    def apply_chat_template(
        self, messages, tokenize: bool, add_generation_prompt: bool
    ) -> str:
        if tokenize:
            raise ValueError("This test tokenizer only renders text templates.")
        rendered = "".join(
            f"<{message['role']}>{message['content']}" for message in messages
        )
        if add_generation_prompt:
            rendered += "<assistant>"
        return rendered

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        if add_special_tokens:
            raise ValueError("The test expects explicit chat-template tokens.")
        return {"input_ids": [ord(character) for character in text]}

    def convert_tokens_to_ids(self, token: str) -> int:
        if token != "<|eot_id|>":
            return self.unk_token_id
        return 2


class SFTSequencePreparationTests(unittest.TestCase):
    def test_trims_old_turns_and_preserves_complete_target(self):
        tokenizer = CharacterTokenizer()
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "old context " * 20},
            {"role": "assistant", "content": "old response " * 20},
            {"role": "user", "content": "latest context"},
            {"role": "assistant", "content": "complete target response"},
        ]
        minimal_messages = [messages[0], messages[-2], messages[-1]]
        minimal_full_text = tokenizer.apply_chat_template(
            minimal_messages, tokenize=False, add_generation_prompt=False
        )

        result = tokenize_with_response_mask(
            messages, tokenizer, max_seq_len=len(minimal_full_text)
        )
        decoded_input = "".join(chr(token) for token in result["input_ids"].tolist())

        self.assertEqual(result["dropped_context_turns"], 1)
        self.assertIn("latest context", decoded_input)
        self.assertIn("complete target response", decoded_input)
        self.assertNotIn("old context", decoded_input)
        self.assertEqual(
            sum(result["response_mask"].tolist()),
            len("complete target response"),
        )

    def test_fails_instead_of_truncating_target_when_minimal_prompt_does_not_fit(self):
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "current context"},
            {"role": "assistant", "content": "complete target response"},
        ]
        with self.assertRaisesRegex(ValueError, "refusing to truncate the target"):
            tokenize_with_response_mask(messages, CharacterTokenizer(), max_seq_len=8)

    def test_llama_stop_ids_include_eos_and_end_of_turn(self):
        self.assertEqual(llama3_eos_token_ids(CharacterTokenizer()), [1, 2])

    def test_llama_stop_ids_fail_when_end_of_turn_token_is_missing(self):
        tokenizer = CharacterTokenizer()
        tokenizer.unk_token_id = 2
        with self.assertRaisesRegex(ValueError, "Llama 3 <\\|eot_id\\|>"):
            llama3_eos_token_ids(tokenizer)


if __name__ == "__main__":
    unittest.main()
