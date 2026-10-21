"""
Golden test cases for postprocess/textualize.py.

Every case here asserts an EXACT output string. This module is required to
pass 100% of these before it (or anything downstream of it) is considered
done — see the Textualization Module success criterion in the project spec.
"""
from postprocess.textualize import TagParseError, textualize


# ---------------------------------------------------------------------------
# The required example, reproduced character-for-character.
# ---------------------------------------------------------------------------

def test_required_example_verbatim():
    assert (
        textualize("[SIGH] I guess [PAUSE:1.2s] it's fine [EMOTION:flat]")
        == "I guess... it's fine."
    )


# ---------------------------------------------------------------------------
# One case per pause bucket.
# ---------------------------------------------------------------------------

def test_pause_below_perceptual_threshold_no_punctuation():
    assert (
        textualize("Hi [PAUSE:0.2s] there [EMOTION:neutral]")
        == "Hi there."
    )


def test_pause_short_bucket_comma():
    assert (
        textualize("Well [PAUSE:0.5s] maybe [EMOTION:neutral]")
        == "Well, maybe."
    )


def test_pause_medium_bucket_ellipsis():
    assert (
        textualize("Wait [PAUSE:0.9s] what [EMOTION:neutral]")
        == "Wait... what."
    )


def test_pause_long_bucket_ellipsis_and_extra_spacing():
    assert (
        textualize("I don't know [PAUSE:2.0s] really [EMOTION:sad]")
        == "I don't know...  really..."
    )


# ---------------------------------------------------------------------------
# One case per emotion tag.
# ---------------------------------------------------------------------------

def test_emotion_excited():
    assert textualize("That's great [EMOTION:excited]") == "That's great!"


def test_emotion_angry():
    assert textualize("Get out [EMOTION:angry]") == "Get out!"


def test_emotion_happy():
    assert textualize("I got the job [EMOTION:happy]") == "I got the job!"


def test_emotion_sad():
    assert textualize("I miss him [EMOTION:sad]") == "I miss him..."


def test_emotion_anxious():
    assert textualize("What if it fails [EMOTION:anxious]") == "What if it fails..."


def test_emotion_flat():
    assert textualize("Sure [EMOTION:flat]") == "Sure."


def test_emotion_neutral():
    assert (
        textualize("The meeting is at three [EMOTION:neutral]")
        == "The meeting is at three."
    )


# ---------------------------------------------------------------------------
# Multiple tags in one utterance: adjacent tags must not double up on
# punctuation.
# ---------------------------------------------------------------------------

def test_leading_nonverbal_then_pause_no_spurious_punctuation():
    # LAUGH is a no-op in natural mode, so the PAUSE that immediately follows
    # has nothing sensible to attach to and must be dropped, not glued to
    # the start of the sentence.
    assert (
        textualize("[LAUGH] [PAUSE:1.0s] That's hilarious [EMOTION:happy]")
        == "That's hilarious!"
    )


def test_pause_then_emotion_no_double_terminal_punctuation():
    # Without the double-up guard this would render as
    # "I don't know......" (pause ellipsis + emotion ellipsis both applied).
    assert (
        textualize("I don't know [PAUSE:1.0s] [EMOTION:sad]")
        == "I don't know..."
    )


def test_adjacent_nonverbal_tags_descriptive_mode_spacing():
    assert (
        textualize(
            "[SIGH] [LAUGH] That's absurd [EMOTION:excited]", mode="descriptive"
        )
        == "(sighs) (laughs) That's absurd!"
    )


# ---------------------------------------------------------------------------
# Descriptive mode.
# ---------------------------------------------------------------------------

def test_descriptive_mode_required_example():
    assert (
        textualize(
            "[SIGH] I guess [PAUSE:1.2s] it's fine [EMOTION:flat]",
            mode="descriptive",
        )
        == "(sighs) I guess... it's fine."
    )


def test_descriptive_mode_cry_and_cough():
    assert (
        textualize("[COUGH] Sorry [CRY] I can't [EMOTION:sad]", mode="descriptive")
        == "(coughs) Sorry (crying) I can't..."
    )


# ---------------------------------------------------------------------------
# Edge cases.
# ---------------------------------------------------------------------------

def test_no_tags_no_forced_terminal_punctuation():
    assert textualize("Hello there") == "Hello there"


def test_silence_only_natural_mode_is_empty():
    assert textualize("[SILENCE]") == ""


def test_silence_only_descriptive_mode():
    assert textualize("[SILENCE]", mode="descriptive") == "(silence)"


def test_unknown_tag_raises():
    try:
        textualize("[NOT_A_TAG] hello [EMOTION:neutral]")
    except TagParseError:
        pass
    else:
        raise AssertionError("expected TagParseError for an unrecognized tag")
