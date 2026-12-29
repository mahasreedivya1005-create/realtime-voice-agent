import pytest

from voice_agent.textmix import (
    ClauseSegmenter,
    Script,
    SegmenterConfig,
    code_mix_index,
    detect_script,
    is_romanized_telugu,
    split_clauses,
    tag_tokens,
)


@pytest.mark.parametrize(
    "token,expected",
    [
        ("నమస్కారం", Script.TELUGU),
        ("hello", Script.LATIN),
        ("SIMకార్డ్", Script.MIXED),
        ("2,450", Script.DIGIT),
        ("?!", Script.PUNCT),
        ("ఉంది?", Script.TELUGU),
        ("कैसे", Script.OTHER),
    ],
)
def test_detect_script(token, expected):
    assert detect_script(token) is expected


def test_romanized_telugu_heuristic():
    assert is_romanized_telugu("cheppandi")
    assert is_romanized_telugu("Ekkada,")
    assert is_romanized_telugu("vastundi")  # via suffix rule, not the word list
    for english in ("order", "address", "Hindi", "please", "under", "help"):
        assert not is_romanized_telugu(english), english


def test_tag_tokens_languages():
    tags = tag_tokens("Naa order ekkada undi? నా balance 300")
    langs = [t.lang for t in tags]
    assert langs == ["te", "en", "te", "te", "te", "en", "univ"]


def test_code_mix_index():
    assert code_mix_index("please check my order") == 0.0
    assert code_mix_index("నా బ్యాలెన్స్ ఎంత") == 0.0
    assert code_mix_index("naa order ekkada please") == pytest.approx(50.0)
    assert code_mix_index("123 !!") == 0.0


def test_first_clause_released_early_at_comma_then_sentence_ends():
    seg = ClauseSegmenter()
    out = seg.feed("Sare andi, mee order ippude dispatch ayyindi, ")
    assert out == ["Sare andi,"]
    out += seg.feed("tomorrow vastundi. Inka emaina kavala? ")
    out += seg.flush()
    assert out == ["Sare andi,", "mee order ippude dispatch ayyindi, tomorrow vastundi.", "Inka emaina kavala?"]


def test_short_first_clause_is_not_split_at_comma():
    assert split_clauses("Ok, thanks. Bye")[0] == "Ok, thanks."


def test_no_split_on_decimals_or_abbreviations():
    clauses = split_clauses("Mee bill Rs. 499.50 undi, Dr. Rao tho appointment fix ayyindi. Thanks")
    assert clauses == ["Mee bill Rs. 499.50 undi,", "Dr. Rao tho appointment fix ayyindi.", "Thanks"]


def test_streaming_feed_matches_batch_split():
    text = "మీ బ్యాలెన్స్ 2,450 రూపాయలు ఉంది. Last transaction was a UPI payment of 300 rupees yesterday."
    batch = split_clauses(text)
    seg = ClauseSegmenter()
    streamed = []
    for ch in text:
        streamed += seg.feed(ch)
    streamed += seg.flush()
    assert streamed == batch
    assert batch[0] == "మీ బ్యాలెన్స్ 2,450 రూపాయలు ఉంది."


def test_first_clause_word_cap_without_punctuation():
    seg = ClauseSegmenter(SegmenterConfig(first_max_words=4))
    assert seg.feed("one two three ") == []
    assert seg.feed("four ") == ["one two three four"]
    assert seg.feed("five six seven eight nine ") == []


def test_long_clause_forced_split_at_whitespace():
    cfg = SegmenterConfig(first_min_chars=5, first_max_words=100, max_chars=20)
    seg = ClauseSegmenter(cfg)
    seg.feed("start. ")
    out = seg.feed("aaaa bbbb cccc dddd eeee ffff")
    assert out and all(len(c) <= 20 for c in out)


def test_segmenter_config_validation():
    with pytest.raises(ValueError):
        SegmenterConfig(first_min_chars=50, max_chars=10)
