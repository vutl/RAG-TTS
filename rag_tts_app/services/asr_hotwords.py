"""Domain terms for the Zipformer ASR: contextual biasing plus canonical spelling.

The Vietnamese Zipformer was trained on Vietnamese speech, so product names such
as "CloudDesk" come out as whatever Vietnamese/English pieces sound closest
("lau đét", "cloud đếch"). Two cheap fixes, both driven by one terms file:

1. Biasing: each term is given to sherpa-onnx as a hotword, which adds a bonus to
   beam-search paths that spell it. This needs ``modified_beam_search`` and a wide
   enough beam: sherpa adds the bonus only to candidates already in the beam, so
   with 4 paths the first piece of the term may never enter it and the hotword has no effect. 32 paths is
   enough for the test set and costs about 70-110 ms per utterance on CPU.
2. Canonical spelling: the model writes "cloud desk"; retrieval and the answer
   are better with the spelling used in the documents ("CloudDesk").

File format, one term per line, ``#`` starts a comment::

    CloudDesk                  # spoken form derived: "cloud desk"
    OTP | ô tê pê | otp        # explicit spoken forms, separated by "|"

The first field is the canonical spelling. The spoken forms (lowercase words, as
the model writes them) are biased and replaced by the canonical spelling. With no
explicit spoken form, it is derived by splitting CamelCase and digits.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class AsrTerm:
    canonical: str
    spoken: tuple[str, ...]


def spoken_form(canonical: str) -> str:
    """"CloudDesk" -> "cloud desk"; "Wifi6" -> "wifi 6"; "HOẠCH" stays one word."""
    out: list[str] = []
    prev = ""
    for ch in canonical.replace("-", " ").replace("_", " "):
        if prev and (
            (prev.islower() and ch.isupper())
            or (prev.isalpha() and ch.isdigit())
            or (prev.isdigit() and ch.isalpha())
        ):
            out.append(" ")
        out.append(ch)
        prev = ch
    return " ".join("".join(out).lower().split())


def parse_terms(text: str) -> list[AsrTerm]:
    terms: list[AsrTerm] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = [f.strip() for f in line.split("|") if f.strip()]
        canonical = fields[0]
        spoken = [" ".join(f.lower().split()) for f in fields[1:]] or [spoken_form(canonical)]
        terms.append(AsrTerm(canonical, tuple(dict.fromkeys(spoken))))
    return terms


def load_terms(path: Path) -> list[AsrTerm]:
    return parse_terms(Path(path).read_text(encoding="utf-8"))


def sherpa_hotword_lines(terms: list[AsrTerm]) -> list[str]:
    """Hotwords in the model's own case (its BPE vocabulary is uppercase)."""
    return list(dict.fromkeys(s.upper() for t in terms for s in t.spoken))


def apply_canonical(text: str, terms: list[AsrTerm]) -> str:
    """Replace each spoken form (whole words, any case) by its canonical spelling.
    Longer spoken forms go first so "cloud desk pro" wins over "cloud desk"."""
    pairs = sorted(((s, t.canonical) for t in terms for s in t.spoken), key=lambda p: -len(p[0]))
    for spoken, canonical in pairs:
        pattern = r"(?<!\w)" + r"\s+".join(map(re.escape, spoken.split())) + r"(?!\w)"
        text = re.sub(pattern, canonical, text, flags=re.IGNORECASE)
    return text


def write_bpe_vocab(bpe_model: Path, out: Path) -> Path:
    """sherpa-onnx encodes hotwords with a text vocabulary ("piece score" per line),
    not with ``bpe.model``. Export it once next to the weights."""
    if out.exists() and out.stat().st_mtime >= Path(bpe_model).stat().st_mtime:
        return out
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=str(bpe_model))
    out.write_text(
        "".join(f"{sp.id_to_piece(i)} {sp.get_score(i)}\n" for i in range(sp.vocab_size())),
        encoding="utf-8",
    )
    return out
