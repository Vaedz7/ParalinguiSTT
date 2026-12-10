import pytest

from data.tag_schema import all_special_tokens
from model.inference import gate_tokens, reconstruct_tag_confidences

@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.WhisperTokenizer.from_pretrained("openai/whisper-small", local_files_only=True)
    except OSError:
        pytest.skip("openai/whisper-small tokenizer is not in the local cache")
    tok.add_special_tokens({"additional_special_tokens": all_special_tokens()})
    return tok

def _decode(tokenizer, text, probs=None):
    ids = tokenizer(text).input_ids
    return reconstruct_tag_confidences(tokenizer, ids, probs or [1.0] * len(ids))

def test_tags_survive_and_control_tokens_are_removed(tokenizer):
    tokens = _decode(tokenizer, "I guess [BREATH] it's fine. [EMOTION:SAD]")
    assert " ".join(t.text for t in tokens) == "I guess [BREATH] it's fine. [EMOTION:SAD]"
    assert [t.text for t in tokens if t.is_tag] == ["[BREATH]", "[EMOTION:SAD]"]

def test_tag_confidence_aligns_with_its_own_token(tokenizer):
    ids = tokenizer("Okay [LAUGH] sure [EMOTION:HAPPY]").input_ids
    prompt_len = 2
    probs = [0.99] * (len(ids) - prompt_len)
    for token, p in (("[LAUGH]", 0.3), ("[EMOTION:HAPPY]", 0.8)):
        probs[ids.index(tokenizer.convert_tokens_to_ids(token)) - prompt_len] = p
    tokens = reconstruct_tag_confidences(tokenizer, ids, probs)
    assert {t.text: t.probability for t in tokens if t.is_tag} == {"[LAUGH]": 0.3, "[EMOTION:HAPPY]": 0.8}
    assert gate_tokens(tokens, 0.5) == "Okay sure [EMOTION:HAPPY]"

def test_pause_tag_is_reassembled(tokenizer):
    tokens = _decode(tokenizer, "I guess [PAUSE:1.2s] it's fine")
    assert [t.text for t in tokens if t.is_tag] == ["[PAUSE:1.2s]"]
    assert tokens[-1].text == "fine"

def test_unterminated_pause_marker_is_dropped(tokenizer):
    tokens = _decode(tokenizer, "wait [PAUSE")
    assert [t.text for t in tokens] == ["wait"]
