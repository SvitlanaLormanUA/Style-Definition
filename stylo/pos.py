"""POS tagging with spaCy, cached on disk because it is the slow step."""

import hashlib
import json

import spacy

from .corpus import ROOT

CACHE = ROOT / "data" / "pos"
MODELS = {"uk": "uk_core_news_sm", "en": "en_core_web_sm"}


def tag(texts: list[str], lang: str) -> list[str]:
    """Each text -> its universal POS tags joined by spaces."""
    key = hashlib.sha256(json.dumps([MODELS[lang], texts]).encode()).hexdigest()[:16]
    path = CACHE / f"{lang}-{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    nlp = spacy.load(MODELS[lang], exclude=["ner", "lemmatizer"])
    tagged = [
        " ".join(token.pos_ for token in doc if not token.is_space)
        for doc in nlp.pipe((t.replace("\n", " ") for t in texts), batch_size=16)
    ]
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tagged))
    return tagged
