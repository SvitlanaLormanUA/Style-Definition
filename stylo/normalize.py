"""Text normalisation: remove traces of the *edition* so models see only the *author*."""

import re
import unicodedata

APOSTROPHE = "ʼ"  # U+02BC, a letter-like apostrophe, so it stays inside words

_DASHES = re.compile(r"\s*(?:--+|[–—―])\s*")
_HYPHENS = re.compile(r"[‐‑]")
_APOSTROPHE_IN_WORD = re.compile(r"(?<=[^\W\d_])['’‘`´ʼ](?=[^\W\d_])")
_QUOTES = re.compile(r"[\"“”„«»‘’'`´‹›]")
_JUNK = re.compile(r"[*\[\]<>=/\\�§°|]")
_WORD = re.compile(r"[^\W\d_]+(?:[-ʼ][^\W\d_]+)*")

# Latin letters that look identical to Ukrainian ones.
_LATIN = "aceiopxyABCEHIKMOPTXï"
_CYRILLIC = "асеіорхуАВСЕНІКМОРТХї"
_HOMOGLYPHS = str.maketrans(_LATIN, _CYRILLIC)
_CYRILLIC_WORD = re.compile(r"[Ѐ-ӿʼ-]+")
_CYRILLIC_LETTER = re.compile(r"[Ѐ-ӿ]")
_STANDALONE_I = re.compile(r"(?<=[Ѐ-ӿ,;:.!?—] )i(?= [Ѐ-ӿ])")


def _fix_word(match: re.Match) -> str:
    word = match[0]
    if not _CYRILLIC_LETTER.search(word):
        return word  # a genuine foreign word, e.g. "Boa"
    fixed = word.translate(_HOMOGLYPHS)
    return fixed if _CYRILLIC_WORD.fullmatch(fixed) else word


def _fix_homoglyphs(text: str) -> str:
    """Latin look-alikes -> Cyrillic, only where the result is a fully Cyrillic word."""
    return _STANDALONE_I.sub("і", _WORD.sub(_fix_word, text))


def normalize(text: str, lang: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u0301", "").replace("\u00ad", "")  # stress marks, soft hyphens
    text = text.replace("…", "...")
    text = _APOSTROPHE_IN_WORD.sub(APOSTROPHE, text)
    text = _QUOTES.sub("", text)
    text = _JUNK.sub(" ", text)
    text = _HYPHENS.sub("-", text)
    text = _DASHES.sub(" — ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r" (?=[,.;:!?])", "", text)  # some editions print "слово ;"
    if lang == "uk":
        text = _fix_homoglyphs(text)
    return text


def words(text: str) -> list[str]:
    """Lower-cased word tokens; expects normalised text."""
    return _WORD.findall(text.lower())
