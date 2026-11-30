import torch


def tokenize_with_response_mask(
    messages: list[dict], tokenizer, max_seq_len: int
) -> dict:
    """
    Tokenizes a multi-turn conversation and masks loss to the final assistant turn.
    Oldest complete user/assistant turns are removed before the target if needed.
    """
    assert messages[-1]["role"] == "assistant", "Final target turn must have the assistant role."
    if max_seq_len < 1:
        raise ValueError("max_seq_len must be positive")

    retained_messages = list(messages)
    dropped_context_turns = 0
    while True:
        prompt_text = tokenizer.apply_chat_template(
            retained_messages[:-1],
            tokenize=False,
            add_generation_prompt=True,
        )
        full_text = tokenizer.apply_chat_template(
            retained_messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

        shared_length = min(len(prompt_ids), len(full_ids))
        if prompt_ids[:shared_length] != full_ids[:shared_length]:
            raise ValueError(
                "Chat-template tokenization does not preserve the prompt as a prefix "
                "of the full conversation; cannot safely construct the response loss mask."
            )
        if len(prompt_ids) > len(full_ids):
            raise ValueError("The tokenized prompt is longer than the full conversation.")
        if len(full_ids) <= max_seq_len:
            break

        system_offset = 1 if retained_messages[0]["role"] == "system" else 0
        history_start = system_offset
        has_complete_oldest_turn = (
            len(retained_messages) - history_start >= 3
            and retained_messages[history_start]["role"] == "user"
            and retained_messages[history_start + 1]["role"] == "assistant"
        )
        if not has_complete_oldest_turn:
            raise ValueError(
                "The target assistant response and required prompt exceed "
                f"max_seq_len={max_seq_len}; refusing to truncate the target."
            )

        del retained_messages[history_start : history_start + 2]
        dropped_context_turns += 1

    prompt_len = len(prompt_ids)
    response_mask = [0] * prompt_len + [1] * (len(full_ids) - prompt_len)
    attention_mask = [1] * len(full_ids)

    return {
        "input_ids": torch.tensor(full_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "response_mask": torch.tensor(response_mask, dtype=torch.long),
        "dropped_context_turns": dropped_context_turns,
    }


def build_sft_example(messages: list[dict], tokenizer, max_seq_len: int) -> dict:
    example = tokenize_with_response_mask(messages, tokenizer, max_seq_len)
    labels = example["input_ids"].clone()
    labels[example["response_mask"] == 0] = -100
    return {
        "input_ids": example["input_ids"],
        "attention_mask": example["attention_mask"],
        "labels": labels,
        "dropped_context_turns": example["dropped_context_turns"],
    }
