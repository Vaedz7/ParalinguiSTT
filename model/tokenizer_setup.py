from __future__ import annotations

from data.tag_schema import all_special_tokens


def setup_tokenizer_and_model(model_name: str):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name)

    new_tokens = all_special_tokens()
    num_added = processor.tokenizer.add_special_tokens(
        {"additional_special_tokens": new_tokens}
    )
    if num_added:
        model.resize_token_embeddings(len(processor.tokenizer))
        print(f"Added {num_added} tag special tokens; embeddings resized to {len(processor.tokenizer)}")
    else:
        print("Tag special tokens already present; no resize needed")

    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    return processor, model
