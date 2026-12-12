"""NLP engine for the Nexus Help Center AI Support Assistant.

Fully offline: NLTK provides the preprocessing pipeline and scikit-learn
provides TF-IDF vectorisation plus cosine-similarity matching. No external
APIs, keys, or paid services are used anywhere in this module.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Union

import nltk

# --- NLTK imports are guarded so a broken install degrades gracefully --------
try:
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize

    _NLTK_IMPORTS_OK = True
except Exception:  # pragma: no cover - only hit on a broken NLTK install
    _NLTK_IMPORTS_OK = False

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Resources required by the preprocessing pipeline.
NLTK_PACKAGES: Sequence[str] = ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4")

# Intent modifiers that must survive stopword removal so negations and
# question words keep their meaning ("I canNOT cancel" != "I can cancel").
PRESERVE_WORDS = frozenset(
    {
        "not", "no", "never", "how", "what", "when", "where", "why",
        "can", "cannot", "reset", "cancel", "refund",
    }
)

# Minimal stopword set used only if the NLTK corpus is unavailable.
_FALLBACK_STOPWORDS = frozenset(
    {
        "i", "me", "my", "we", "our", "you", "your", "he", "she", "it", "they",
        "them", "is", "are", "was", "were", "be", "been", "being", "am", "do",
        "does", "did", "a", "an", "the", "and", "or", "but", "if", "then",
        "of", "at", "by", "for", "with", "about", "to", "in", "on", "from",
        "this", "that", "these", "those", "as", "so", "my", "mine", "please",
    }
)


class _SimpleLemmatizer:
    """Rule-based lemmatizer used when WordNet data is unavailable.

    Keeps the app fully functional (and the preprocessing pipeline meaningful)
    on a machine that cannot download NLTK corpora.
    """

    _SUFFIX_RULES = (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("s", ""))

    def lemmatize(self, word: str, pos: str = "n") -> str:  # noqa: ARG002
        if len(word) <= 3:
            return word
        for suffix, replacement in self._SUFFIX_RULES:
            if not word.endswith(suffix):
                continue
            if suffix == "s" and word.endswith(("ss", "us", "is")):
                continue
            stem = word[: len(word) - len(suffix)]
            if len(stem) < 3:
                continue
            if replacement:
                return stem + replacement
            if len(stem) > 3 and stem[-1] == stem[-2]:  # collapse doubled consonant
                stem = stem[:-1]
            return stem
        return word


def _ensure_nltk_data() -> None:
    """Best-effort download of the NLTK corpora the engine depends on.

    Never raises: if the download fails (offline machine, restricted network,
    read-only cache) the engine falls back to lightweight replacements so the
    application can never crash with ``LookupError``.
    """
    # Prefer a bundled local cache if one ships with the project.
    local_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nltk_data")
    if os.path.isdir(local_dir) and local_dir not in nltk.data.path:
        nltk.data.path.insert(0, local_dir)

    for package in NLTK_PACKAGES:
        try:
            nltk.download(package, quiet=True)
        except Exception:
            # Ignore any individual download failure; fallbacks cover it.
            continue


class FAQChatbotEngine:
    """TF-IDF + cosine-similarity matching engine over a FAQ knowledge base."""

    DEFAULT_THRESHOLD = 0.22

    def __init__(
        self,
        faq_source: Union[str, Sequence[Dict[str, Any]]],
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self.threshold = float(threshold)
        self._prep_cache: Dict[str, str] = {}

        self.faqs: List[Dict[str, Any]] = self._load_faqs(faq_source)
        if not self.faqs:
            raise ValueError("FAQChatbotEngine requires at least one FAQ entry.")

        self._setup_language_tools()
        self._build_index()

    # ------------------------------------------------------------------ load
    @staticmethod
    def _load_faqs(source: Union[str, Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        if isinstance(source, (list, tuple)):
            return [dict(item) for item in source]

        if isinstance(source, dict):
            data = source.get("faqs", list(source.values())[0] if source else [])
            return [dict(item) for item in data]

        if isinstance(source, str):
            if not os.path.isfile(source):
                raise FileNotFoundError(f"FAQ file not found: {source}")
            with open(source, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, dict):
                data = data.get("faqs", [])
            return [dict(item) for item in data]

        raise TypeError("Unsupported FAQ source type; expected path, list, or dict.")

    # --------------------------------------------------------------- language
    def _setup_language_tools(self) -> None:
        _ensure_nltk_data()

        # Stopwords ----------------------------------------------------------
        self.stopwords = set(_FALLBACK_STOPWORDS)
        if _NLTK_IMPORTS_OK:
            try:
                self.stopwords = set(stopwords.words("english"))
            except Exception:
                self.stopwords = set(_FALLBACK_STOPWORDS)

        # Lemmatizer ---------------------------------------------------------
        self.lemmatizer: Any = _SimpleLemmatizer()
        if _NLTK_IMPORTS_OK:
            try:
                candidate = WordNetLemmatizer()
                candidate.lemmatize("tests")  # smoke-test the WordNet data
                self.lemmatizer = candidate
            except Exception:
                self.lemmatizer = _SimpleLemmatizer()

    def _tokenize(self, text: str) -> List[str]:
        if _NLTK_IMPORTS_OK:
            try:
                return word_tokenize(text)
            except Exception:
                pass
        return re.findall(r"[a-z0-9]+", text)

    def _lemmatize(self, token: str) -> str:
        lemma = self.lemmatizer.lemmatize(token)  # noun form first
        if lemma == token:
            lemma = self.lemmatizer.lemmatize(token, pos="v")  # then verb form
        return lemma

    # ------------------------------------------------------------- preprocess
    def preprocess(self, text: Optional[str]) -> str:
        """Normalise text: lowercase -> strip symbols -> tokenize -> drop
        stopwords (keeping intent modifiers) -> lemmatize.

        Returns a single space-joined string ready for TF-IDF vectorisation.
        """
        if text is None:
            return ""
        raw = str(text).strip()
        if not raw:
            return ""

        cached = self._prep_cache.get(raw)
        if cached is not None:
            return cached

        lowered = raw.lower()
        # Strip punctuation and symbols while keeping alphanumerics and spaces.
        cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)

        tokens: List[str] = []
        for token in self._tokenize(cleaned):
            if not token.strip():
                continue
            if token in self.stopwords and token not in PRESERVE_WORDS:
                continue
            tokens.append(self._lemmatize(token))

        result = " ".join(tokens)
        self._prep_cache[raw] = result
        return result

    # ------------------------------------------------------------------ index
    def _build_index(self) -> None:
        corpus: List[str] = []
        for faq in self.faqs:
            keywords = faq.get("keywords", [])
            if isinstance(keywords, str):
                keywords = [keywords]
            combined = f"{faq.get('question', '')} {' '.join(keywords)}"
            corpus.append(self.preprocess(combined))

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            tokenizer=str.split,   # we preprocess upstream; split on spaces
            preprocessor=None,
            token_pattern=None,    # silence the unused-token_pattern warning
            lowercase=False,
        )
        self.matrix = self.vectorizer.fit_transform(corpus)

        self.categories: List[str] = []
        for faq in self.faqs:
            category = faq.get("category", "Uncategorised")
            if category not in self.categories:
                self.categories.append(category)

    # ------------------------------------------------------------------ query
    def _scope_indices(self, category: Optional[str]) -> List[int]:
        if not category or str(category).strip().lower() in ("", "all", "all categories", "any"):
            return list(range(len(self.faqs)))
        wanted = str(category).strip().lower()
        indices = [i for i, faq in enumerate(self.faqs) if str(faq.get("category", "")).lower() == wanted]
        return indices or list(range(len(self.faqs)))

    def _related(self, sims: Any, indices: List[int], exclude: Optional[int] = None, top_k: int = 3) -> List[Dict[str, Any]]:
        ranked = sorted(indices, key=lambda i: sims[i], reverse=True)
        related: List[Dict[str, Any]] = []
        for idx in ranked:
            if exclude is not None and idx == exclude:
                continue
            faq = self.faqs[idx]
            related.append(
                {
                    "id": faq.get("id"),
                    "question": faq.get("question"),
                    "category": faq.get("category"),
                    "similarity": round(float(sims[idx]), 4),
                }
            )
            if len(related) >= top_k:
                break
        return related

    def match(
        self,
        query: Optional[str],
        category: Optional[str] = None,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Return the best FAQ match for ``query`` plus related questions.

        Falls back gracefully (``matched=False``) when the query is empty or the
        best cosine similarity sits below ``threshold``.
        """
        active_threshold = self.threshold if threshold is None else float(threshold)
        cleaned = self.preprocess(query)

        result: Dict[str, Any] = {
            "query": query if query is not None else "",
            "cleaned_query": cleaned,
            "matched": False,
            "fallback": True,
            "answer": None,
            "faq_id": None,
            "question": None,
            "category": None,
            "similarity": 0.0,
            "confidence": 0.0,
            "threshold": active_threshold,
            "related": [],
        }

        scope = self._scope_indices(category)

        # Empty / whitespace / gibberish-with-no-tokens -> graceful fallback.
        if not cleaned:
            result["related"] = self._related([0.0] * len(self.faqs), self._scope_indices(None), top_k=3)
            return result

        query_vector = self.vectorizer.transform([cleaned])
        sims = cosine_similarity(query_vector, self.matrix).flatten()

        best_index = max(scope, key=lambda i: sims[i])
        best_similarity = float(sims[best_index])

        result["similarity"] = round(best_similarity, 4)
        result["confidence"] = round(best_similarity * 100, 1)

        if best_similarity >= active_threshold:
            faq = self.faqs[best_index]
            result.update(
                {
                    "matched": True,
                    "fallback": False,
                    "answer": faq.get("answer"),
                    "faq_id": faq.get("id"),
                    "question": faq.get("question"),
                    "category": faq.get("category"),
                }
            )
            result["related"] = self._related(sims, scope, exclude=best_index, top_k=3)
        else:
            # Below threshold: surface the closest guesses instead of an answer.
            result["related"] = self._related(sims, scope, exclude=None, top_k=3)

        return result

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _norm(value: Optional[str]) -> str:
        return (value or "").strip().lower()

    def list_faqs(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        if not category or self._norm(category) in ("", "all", "all categories"):
            return list(self.faqs)
        wanted = self._norm(category)
        return [faq for faq in self.faqs if self._norm(faq.get("category")) == wanted]

    def search_faqs(self, text: str, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """Simple deterministic keyword search used by the directory tab."""
        pool = self.list_faqs(category)
        needle = self._norm(text)
        if not needle:
            return pool
        results = []
        for faq in pool:
            haystack = " ".join(
                [
                    str(faq.get("question", "")),
                    str(faq.get("answer", "")),
                    " ".join(faq.get("keywords", []) or []),
                    str(faq.get("category", "")),
                ]
            ).lower()
            if needle in haystack:
                results.append(faq)
        return results

    def stats(self) -> Dict[str, Any]:
        return {
            "total_articles": len(self.faqs),
            "categories": len(self.categories),
            "vector_dimensions": int(self.matrix.shape[1]),
            "vocabulary_size": len(self.vectorizer.vocabulary_),
            "default_threshold": self.threshold,
        }
