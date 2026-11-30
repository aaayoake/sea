from typing import Any


def llama3_eos_token_ids(tokenizer: Any) -> list[int]:
    eos_token_id = tokenizer.eos_token_id
    eot_token_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    unknown_token_id = tokenizer.unk_token_id

    if (
        eos_token_id is None
        or eot_token_id is None
        or eot_token_id == unknown_token_id
    ):
        raise ValueError(
            "The tokenizer must define both EOS and Llama 3 <|eot_id|> tokens."
        )

    return list(dict.fromkeys((eos_token_id, eot_token_id)))
