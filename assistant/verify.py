"""Citation check without any model: the quote must really be in the cited article."""

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from assistant.corpus import Article

MIN_QUOTE_WORDS = 4  # a shorter quote proves nothing


@dataclass(frozen=True)
class Citation:
    article_id: str
    quote: str


def normalize(text: str) -> str:
    """Ignore case, accents, punctuation and line breaks, but not words."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"\w+", text))


def is_valid(citation: Citation, articles: dict[str, Article]) -> bool:
    article = articles.get(citation.article_id)
    quote = normalize(citation.quote)
    if article is None or len(quote.split()) < MIN_QUOTE_WORDS:
        return False
    return f" {quote} " in f" {normalize(article.text)} "


def keep_valid(citations: Iterable[Citation], articles: Iterable[Article]) -> list[Citation]:
    by_id = {a.id: a for a in articles}
    return [c for c in citations if is_valid(c, by_id)]
