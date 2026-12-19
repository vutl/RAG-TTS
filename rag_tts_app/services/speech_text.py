"""Turn LLM answer text (often Markdown) into plain text that a TTS model can read.

LLMs answer with Markdown: ``**bold**``, ``- bullets``, ``### headings``,
``[links](url)``, ``code``. A TTS model either reads the symbols aloud
("sao sao") or produces odd prosody around them. The UI still shows the raw
answer; only the text sent to TTS goes through :func:`to_speech_text`.

The cleaner works on one segment at a time (segments come from
``StreamingTextAggregator``), so it must not rely on seeing a whole document.
"""

from __future__ import annotations

from pathlib import Path
import re

_FENCE = re.compile(r"```[^\n]*")  # ``` or ```python
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_URL = re.compile(r"https?://\S+")
# Image/display tags the RAG service puts in the context and the LLM sometimes echoes:
# "[Ảnh 1 - ID: IMG_1]", "[DISPLAY_IMAGES: IMG_1]". Read aloud they are noise.
_IMAGE_TAG = re.compile(r"\[\s*(?:Ảnh|Hình ảnh|Image|DISPLAY_IMAGES)\b[^\]]*\]", re.IGNORECASE)
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE)
_QUOTE = re.compile(r"^\s{0,3}>\s?", re.MULTILINE)
_BULLET = re.compile(r"^\s*[-*+•]\s+", re.MULTILINE)
_NUMBERED = re.compile(r"^\s*(\d{1,3})[.)]\s+", re.MULTILINE)
_HR = re.compile(r"^\s*(?:[-*_]\s*){3,}$", re.MULTILINE)
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$", re.MULTILINE)
_EMPHASIS = re.compile(r"(\*{1,3}|_{2,3})")  # single "_" is left alone (snake_case, file names)
_BACKTICK = re.compile(r"`+")
_PIPE = re.compile(r"\s*\|\s*")
_SPACES = re.compile(r"[ \t]+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?])")
_REPEATED_PUNCT = re.compile(r"([,.;:])(?:\s*[,.;:])+")


Lexicon = list[tuple[str, str]]


def parse_lexicon(text: str) -> Lexicon:
    """Pronunciation lexicon, one ``written = spoken`` entry per line, ``#`` comments.

    For names the Vietnamese text normalizer spells letter by letter or reads the
    English way, e.g. ``ACME = ác mi`` (otherwise read letter by letter). The spoken
    form is ordinary Vietnamese text, so it still goes through VieNeu's own
    normalizer and G2P. (VieNeu's ``phoneme_dict`` cannot do this: its keys are
    matched after normalization, when "ACME" is already spelled out.)
    """
    entries: Lexicon = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if "=" not in line:
            continue
        written, spoken = (part.strip() for part in line.split("=", 1))
        if written and spoken:
            entries.append((written, spoken))
    return sorted(entries, key=lambda e: -len(e[0]))  # longest first


def load_lexicon(path: str | Path) -> Lexicon:
    return parse_lexicon(Path(path).read_text(encoding="utf-8"))


def apply_lexicon(text: str, lexicon: Lexicon) -> str:
    """Replace whole words (any case) by their spoken form."""
    for written, spoken in lexicon:
        pattern = r"(?<!\w)" + r"\s+".join(map(re.escape, written.split())) + r"(?!\w)"
        text = re.sub(pattern, lambda _m, s=spoken: s, text, flags=re.IGNORECASE)
    return text


def to_speech_text(text: str, lexicon: Lexicon | None = None) -> str:
    """Strip Markdown syntax and return text suitable for TTS.

    - headings, block quotes, horizontal rules, code fences: markers removed
    - list items: bullet removed (``1.`` becomes ``1,``); each item ends with a pause (``.``) when it
      has no closing punctuation, so items are not read as one run-on sentence
    - ``**bold**`` / ``*italic*`` / ``__bold__`` / backticks: markers removed
    - ``[text](url)`` -> ``text``; images, image tags (``[Ảnh 1 - ID: IMG_1]``) and bare URLs dropped
    - table rows: cells joined with commas, separator rows dropped
    - ``lexicon`` (optional): domain words replaced by how they should be said
    """
    if not text:
        return ""
    s = text.replace("\r\n", "\n")
    s = _FENCE.sub(" ", s)
    s = _IMAGE_TAG.sub(" ", s)
    s = _IMAGE.sub(r"\1", s)
    s = _LINK.sub(r"\1", s)
    s = _URL.sub(" ", s)
    s = _TABLE_SEP.sub("", s)
    s = _HR.sub("", s)
    s = _HEADING.sub("", s)
    s = _QUOTE.sub("", s)
    s = _BULLET.sub("", s)
    s = _NUMBERED.sub(r"\1, ", s)
    s = _EMPHASIS.sub("", s)
    s = _BACKTICK.sub("", s)

    lines = []
    for line in s.split("\n"):
        line = line.strip()
        if "|" in line:
            line = ", ".join(cell for cell in _PIPE.split(line.strip("| ")) if cell)
        if line:
            lines.append(line)
    # Each Markdown line (list item, heading, table row) becomes its own
    # sentence-ish unit so the TTS model pauses between them.
    parts = []
    for i, line in enumerate(lines):
        if i < len(lines) - 1 and line[-1] not in ".,;:!?…":
            line += "."
        parts.append(line)
    s = " ".join(parts)

    s = _SPACES.sub(" ", s)
    s = _SPACE_BEFORE_PUNCT.sub(r"\1", s)
    s = _REPEATED_PUNCT.sub(r"\1", s)
    if lexicon:
        s = apply_lexicon(s, lexicon)
    return s.strip()
