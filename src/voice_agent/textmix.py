"""Code-mixed Telugu-English text utilities.

* per-token script detection (Telugu Unicode block vs Latin),
* a romanized-Telugu heuristic (word list plus conservative suffix rules),
* the Code-Mixing Index of Das and Gambäck (2014),
* a streaming clause segmenter that releases the first clause early so TTS can
  start before the LLM has finished the sentence.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from enum import Enum

TELUGU_START, TELUGU_END = 0x0C00, 0x0C7F
_JOINERS = {"‌", "‍"}


class Script(str, Enum):
    TELUGU = "telugu"
    LATIN = "latin"
    MIXED = "mixed"
    DIGIT = "digit"
    PUNCT = "punct"
    OTHER = "other"


def _char_script(ch: str) -> Script | None:
    cp = ord(ch)
    if TELUGU_START <= cp <= TELUGU_END or ch in _JOINERS:
        return Script.TELUGU
    if ch.isdigit():
        return Script.DIGIT
    if ch.isalpha():
        return Script.LATIN if cp < 0x0250 else Script.OTHER
    if ch.isspace():
        return None
    return Script.PUNCT


def detect_script(token: str) -> Script:
    """Classify a token by the scripts of its characters."""
    kinds = {k for k in map(_char_script, token) if k is not None}
    letters = kinds & {Script.TELUGU, Script.LATIN, Script.OTHER}
    if Script.TELUGU in letters and Script.LATIN in letters:
        return Script.MIXED
    if len(letters) == 1:
        return letters.pop()
    if letters:
        return Script.OTHER
    if Script.DIGIT in kinds:
        return Script.DIGIT
    return Script.PUNCT


ROMANIZED_TELUGU = frozenset(
    """
    nenu naa na nuvvu nee meeru mee memu manam ee aa vaadu aame vaaru idi adi ivi avi ikkada akkada ekkada
    emi enti em ela elaa enduku endhuku eppudu ippudu appudu repu ninna ivala ivvala
    entha enta chala chaala koncham baaga bagundi baagundi bagunnara bagunnaru
    avunu avnu kaadu kadu ledu leru undi unnadi unnaru unnanu unna kavali kaavali
    vaddu cheppu cheppandi cheyyandi chesanu chesaru chestanu chestaru vastanu vachanu
    velthanu veltanu tinnava tinnara cheyyali kani mari inka inkaa kuda kooda ante
    sare saree andi garu amma anna akka thammudu chelli babu dhanyavadalu dhanyavaadalu
    namaskaram emaina emanna evaru evari naaku naku meeku maaku miku daggara tho lo ki
    ayyindi aipoyindi poyindi raledu rala randi kurchondi chudandi chudu vinandi
    """.split()
)

_ROMANIZED_SUFFIXES = (
    "andi", "undi", "unnadi", "unnanu", "unnaru", "aledu", "ledu", "ayyindi",
    "indi", "tanu", "thanu", "taru", "tharu", "ochu", "inchandi", "inchu", "aali", "avali",
)

ENGLISH_GUARD = frozenset(
    "hindi indie candi sandi undo fondue under kandi india indian windi".split()
)


def is_romanized_telugu(word: str) -> bool:
    """Heuristic: True if a Latin-script word is likely romanized Telugu."""
    w = word.lower().strip(".,!?;:'\"()")
    if not w.isascii() or not w.isalpha():
        return False
    if w in ROMANIZED_TELUGU:
        return True
    if len(w) < 5 or w in ENGLISH_GUARD:
        return False
    return w.endswith(_ROMANIZED_SUFFIXES)


@dataclass(frozen=True)
class TokenTag:
    token: str
    script: Script
    lang: str  # "te", "en" or "univ" (language-independent: digits, punctuation)


_TOKEN_RE = re.compile(r"\S+")
_WORD_WITH_SPACE = re.compile(r"\s*\S+\s+")


def tag_tokens(text: str) -> list[TokenTag]:
    tags: list[TokenTag] = []
    for token in _TOKEN_RE.findall(text):
        script = detect_script(token)
        if script in (Script.TELUGU, Script.MIXED):
            lang = "te"
        elif script is Script.LATIN:
            lang = "te" if is_romanized_telugu(token) else "en"
        elif script is Script.OTHER:
            lang = "other"
        else:
            lang = "univ"
        tags.append(TokenTag(token, script, lang))
    return tags


def code_mix_index(text: str) -> float:
    """CMI = 100 * (1 - max_lang / (n - u)); 0 for monolingual text."""
    tags = tag_tokens(text)
    counts = Counter(t.lang for t in tags if t.lang != "univ")
    n_lang = sum(counts.values())
    if n_lang == 0:
        return 0.0
    return 100.0 * (1.0 - max(counts.values()) / n_lang)


STRONG_BREAKS = frozenset(".?!।॥")
WEAK_BREAKS = frozenset(",;:")
ABBREVIATIONS = frozenset("dr mr mrs ms st rs vs etc e.g i.e no approx".split())


@dataclass(frozen=True)
class SegmenterConfig:
    first_min_chars: int = 10
    first_max_words: int = 8
    max_chars: int = 160

    def __post_init__(self) -> None:
        if self.first_min_chars < 1 or self.first_max_words < 1:
            raise ValueError("first_min_chars and first_max_words must be >= 1")
        if self.max_chars < self.first_min_chars:
            raise ValueError("max_chars must be >= first_min_chars")


class ClauseSegmenter:
    """Incremental text segmenter for LLM token streams.

    The first clause is released at a comma, semicolon or colon once it holds
    ``first_min_chars``, or after ``first_max_words`` words with no punctuation,
    so TTS starts early. Later clauses wait for sentence ends (or ``max_chars``)
    because longer inputs give better prosody. A break is only confirmed once
    the following character is whitespace, so "3.5" and "Rs. 500" stay intact.
    """

    def __init__(self, config: SegmenterConfig | None = None) -> None:
        self.config = config or SegmenterConfig()
        self._buf = ""
        self.emitted = 0

    def feed(self, text: str) -> list[str]:
        self._buf += text
        out: list[str] = []
        while (clause := self._next_clause()) is not None:
            if clause:
                out.append(clause)
                self.emitted += 1
        return out

    def flush(self) -> list[str]:
        rest, self._buf = self._buf.strip(), ""
        if not rest:
            return []
        self.emitted += 1
        return [rest]

    def _next_clause(self) -> str | None:
        buf = self._buf
        first = self.emitted == 0
        for i in range(len(buf) - 1):
            ch = buf[i]
            if not buf[i + 1].isspace():
                continue
            if ch in STRONG_BREAKS and not self._is_abbreviation(buf, i):
                return self._cut(i + 1)
            if first and ch in WEAK_BREAKS and len(buf[: i + 1].strip()) >= self.config.first_min_chars:
                return self._cut(i + 1)
        if first:
            words = _WORD_WITH_SPACE.findall(buf)
            if len(words) >= self.config.first_max_words:
                return self._cut(sum(map(len, words[: self.config.first_max_words])))
        if len(buf) > self.config.max_chars:
            cut = buf.rfind(" ", 0, self.config.max_chars)
            return self._cut(cut if cut > 0 else self.config.max_chars)
        return None

    def _cut(self, end: int) -> str:
        clause, self._buf = self._buf[:end].strip(), self._buf[end:].lstrip()
        return clause

    @staticmethod
    def _is_abbreviation(buf: str, i: int) -> bool:
        if buf[i] != ".":
            return False
        start = i
        while start > 0 and not buf[start - 1].isspace():
            start -= 1
        word = buf[start:i].lower()
        return word in ABBREVIATIONS or (len(word) == 1 and word.isalpha())


def split_clauses(text: str, config: SegmenterConfig | None = None) -> list[str]:
    seg = ClauseSegmenter(config)
    return seg.feed(text) + seg.flush()
