"""
Adds the shared tag vocabulary to Whisper's tokenizer/processor as special
tokens and resizes the model's embedding table to match, so tags are single
tokens the decoder can learn to emit reliably rather than spelling out
"[SIGH]" character-by-character.
"""
from __future__ import annotations

from data.tag_schema import all_special_tokens


def setup_tokenizer_and_model(model_name: str):
    """Returns (processor, model) with tag tokens registered.

    PAUSE is registered as the bare marker "[PAUSE" (no closing bracket) per
    data/tag_schema.py:all_special_tokens — the rest of ":1.2s]" is generated
    as ordinary tokens, since a token per distinct duration value would blow
    up the vocabulary. model/inference.py's tag parser expects exactly this
    "[PAUSE" + ":<digits>.<digit>s]" shape.
    """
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
