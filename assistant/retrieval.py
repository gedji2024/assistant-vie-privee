"""Article-level retrieval: BM25, multilingual embeddings (FAISS) and their fusion.

Articles are cut into passages at paragraph boundaries. Each method ranks the
passages, and an article takes the score of its best passage.
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

import faiss
import numpy as np
import snowballstemmer
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from assistant.corpus import LAW_NAMES, Article, Lang

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"  # MIT licence
EMBEDDING_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
PASSAGE_CHARS = 1000
RRF_K = 60  # usual constant of reciprocal rank fusion
Method = Literal["bm25", "dense", "hybrid"]

STOPWORDS: dict[Lang, set[str]] = {
    "fr": set(
        "a à au aux avec ce ces cette d dans de des du elle en est et il ils je l la le les leur lui on ou où par pas "
        "pour qu que quel quelle quels quelles qui s sa se ses si son sont sur t un une y peut doit être".split()
    ),
    "en": set(
        "a an and are as at be by can do does for from has have how i if in is it its my of on or our that the their "
        "they this to was we what when where which who with you your must may".split()
    ),
}


@dataclass(frozen=True)
class Passage:
    article: Article
    text: str


@dataclass(frozen=True)
class Hit:
    article: Article
    score: float
    passages: list[str]  # best passages first


def split_article(article: Article, max_chars: int = PASSAGE_CHARS) -> list[Passage]:
    """Group consecutive lines until max_chars is reached. A long line stays whole."""
    passages, current = [], ""
    for line in article.text.split("\n"):
        if current and len(current) + len(line) > max_chars:
            passages.append(current)
            current = ""
        current = f"{current}\n{line}" if current else line
    passages.append(current)
    return [Passage(article, text) for text in passages]


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


class LanguageIndex:
    """Index of all the articles in one language."""

    def __init__(self, articles: list[Article], lang: Lang, encoder: SentenceTransformer) -> None:
        self.lang = lang
        self.encoder = encoder
        self.stemmer = snowballstemmer.stemmer("french" if lang == "fr" else "english")
        self.passages = [p for a in articles if a.lang == lang for p in split_article(a)]
        # The law and the title are added so that "RGPD" or "PIPEDA" in a question helps.
        texts = [f"{LAW_NAMES[p.article.law, lang]} {p.article.title}\n{p.text}" for p in self.passages]
        self.bm25 = BM25Okapi([self.tokens(t) for t in texts])
        vectors = encoder.encode([f"passage: {t}" for t in texts], normalize_embeddings=True)
        self.faiss = faiss.IndexFlatIP(vectors.shape[1])  # inner product = cosine here
        self.faiss.add(np.asarray(vectors, dtype="float32"))

    def tokens(self, text: str) -> list[str]:
        words = [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS[self.lang]]
        return [strip_accents(w) for w in self.stemmer.stemWords(words)]

    def passage_scores(self, question: str, method: Method) -> np.ndarray:
        if method == "bm25":
            return np.asarray(self.bm25.get_scores(self.tokens(question)))
        if method == "dense":
            vector = self.encoder.encode([f"query: {question}"], normalize_embeddings=True)
            similarities, order = self.faiss.search(np.asarray(vector, dtype="float32"), len(self.passages))
            scores = np.empty(len(self.passages))
            scores[order[0]] = similarities[0]
            return scores
        # Hybrid: reciprocal rank fusion of the two rankings.
        fused = np.zeros(len(self.passages))
        for part in ("bm25", "dense"):
            order = np.argsort(-self.passage_scores(question, part), kind="stable")  # type: ignore[arg-type]
            fused[order] += 1 / (RRF_K + 1 + np.arange(len(order)))
        return fused

    def search(self, question: str, method: Method = "hybrid", k: int = 5) -> list[Hit]:
        scores = self.passage_scores(question, method)
        found: dict[str, Hit] = {}
        for i in np.argsort(-scores, kind="stable"):
            passage = self.passages[i]
            hit = found.get(passage.article.id)
            if hit:
                hit.passages.append(passage.text)
            else:
                found[passage.article.id] = Hit(passage.article, float(scores[i]), [passage.text])
        return list(found.values())[:k]


class Retriever:
    def __init__(self, articles: list[Article]) -> None:
        encoder = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device="cpu")
        self.indexes: dict[Lang, LanguageIndex] = {
            "fr": LanguageIndex(articles, "fr", encoder),
            "en": LanguageIndex(articles, "en", encoder),
        }

    def search(self, question: str, lang: Lang, method: Method = "hybrid", k: int = 5) -> list[Hit]:
        return self.indexes[lang].search(question, method, k)
