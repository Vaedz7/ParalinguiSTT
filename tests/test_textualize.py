from postprocess.textualize import TagParseError, textualize

def test_required_example_verbatim():
    assert (
        textualize("[SIGH] I guess [PAUSE:1.2s] it's fine [EMOTION:flat]")
        == "I guess... it's fine."
    )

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

def test_leading_nonverbal_then_pause_no_spurious_punctuation():
    assert (
        textualize("[LAUGH] [PAUSE:1.0s] That's hilarious [EMOTION:happy]")
        == "That's hilarious!"
    )

def test_pause_then_emotion_no_double_terminal_punctuation():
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

def test_no_tags_no_forced_terminal_punctuation():
    assert textualize("Hello there") == "Hello there"

def test_silence_only_natural_mode_is_empty():
    assert textualize("[SILENCE]") == ""

def test_silence_only_descriptive_mode():
    assert textualize("[SILENCE]", mode="descriptive") == "(silence)"

def test_existing_period_is_replaced_not_stacked():
    assert textualize("Have a wonderful day. [EMOTION:angry]") == "Have a wonderful day!"

def test_existing_question_mark_is_kept():
    assert textualize("You know? [EMOTION:sad]") == "You know?"

def test_unknown_tag_raises():
    try:
        textualize("[NOT_A_TAG] hello [EMOTION:neutral]")
    except TagParseError:
        pass
    else:
        raise AssertionError("expected TagParseError for an unrecognized tag")
