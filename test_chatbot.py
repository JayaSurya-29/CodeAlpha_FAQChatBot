"""Unit tests for the Nexus Help Center FAQ chatbot engine.

Run with:  pytest test_chatbot.py -v
"""

from __future__ import annotations

import os

import pytest

from nlp_engine import FAQChatbotEngine

FAQ_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faqs.json")


@pytest.fixture(scope="module")
def engine() -> FAQChatbotEngine:
    return FAQChatbotEngine(FAQ_PATH, threshold=0.22)


# --------------------------------------------------------------------------- #
# Preprocessing pipeline
# --------------------------------------------------------------------------- #
def test_preprocessing_strips_punctuation_and_stopwords(engine: FAQChatbotEngine) -> None:
    tokens = engine.preprocess("How do I reset the password for my account?").split()
    assert "?" not in " ".join(tokens)
    assert "the" not in tokens          # stopword removed
    assert "my" not in tokens           # stopword removed
    assert "password" in tokens
    assert "account" in tokens


def test_preprocessing_preserves_intent_modifiers(engine: FAQChatbotEngine) -> None:
    tokens = engine.preprocess("Why can I not cancel my subscription?").split()
    for modifier in ("why", "can", "not", "cancel"):
        assert modifier in tokens, f"intent modifier '{modifier}' was dropped"


def test_preprocessing_lemmatizes_tokens(engine: FAQChatbotEngine) -> None:
    tokens = engine.preprocess("resetting subscriptions").split()
    assert "reset" in tokens            # resetting -> reset
    assert "subscription" in tokens     # subscriptions -> subscription


def test_preprocessing_handles_none_and_empty(engine: FAQChatbotEngine) -> None:
    assert engine.preprocess(None) == ""
    assert engine.preprocess("") == ""
    assert engine.preprocess("   ") == ""


# --------------------------------------------------------------------------- #
# Matching behaviour
# --------------------------------------------------------------------------- #
def test_exact_match(engine: FAQChatbotEngine) -> None:
    exact = next(faq for faq in engine.list_faqs() if faq["id"] == "ACC-001")
    result = engine.match(exact["question"])
    assert result["matched"] is True
    assert result["faq_id"] == "ACC-001"
    assert result["confidence"] > 50


def test_paraphrased_query_matches_semantically(engine: FAQChatbotEngine) -> None:
    result = engine.match("I forgot my password and can't log in")
    assert result["matched"] is True
    assert result["category"] == "Account & Access"


def test_keyword_only_query_matches(engine: FAQChatbotEngine) -> None:
    result = engine.match("SSO SAML Okta identity provider")
    assert result["matched"] is True
    assert result["category"] == "Security & Compliance"


def test_category_filter_restricts_scope(engine: FAQChatbotEngine) -> None:
    result = engine.match("Can I get a refund?", category="Billing & Subscriptions")
    assert result["matched"] is True
    assert result["category"] == "Billing & Subscriptions"

    # A billing query scoped to an unrelated category must never leak billing.
    restricted = engine.match("Can I get a refund?", category="Account & Access")
    assert restricted["category"] in (None, "Account & Access")


# --------------------------------------------------------------------------- #
# Fallbacks & safe handling
# --------------------------------------------------------------------------- #
def test_low_confidence_triggers_fallback(engine: FAQChatbotEngine) -> None:
    result = engine.match("zxqv flurble wobbletron quantum banana")
    assert result["matched"] is False
    assert result["fallback"] is True
    assert result["answer"] is None
    assert len(result["related"]) == 3


def test_high_threshold_forces_fallback(engine: FAQChatbotEngine) -> None:
    result = engine.match("How do I reset my account password?", threshold=0.99)
    assert result["matched"] is False
    assert result["fallback"] is True
    assert len(result["related"]) == 3


def test_empty_input_returns_graceful_fallback(engine: FAQChatbotEngine) -> None:
    for value in ("", "   ", None):
        result = engine.match(value)
        assert result["matched"] is False
        assert result["fallback"] is True
        assert result["answer"] is None
        assert 1 <= len(result["related"]) <= 3


def test_related_questions_never_exceed_three(engine: FAQChatbotEngine) -> None:
    result = engine.match("How do I update my billing information?")
    assert len(result["related"]) <= 3
    assert result["faq_id"] not in {rel["id"] for rel in result["related"]}


# --------------------------------------------------------------------------- #
# Dataset integrity
# --------------------------------------------------------------------------- #
def test_dataset_has_25_articles_across_5_categories(engine: FAQChatbotEngine) -> None:
    stats = engine.stats()
    assert stats["total_articles"] == 25
    assert stats["categories"] == 5
    assert stats["vector_dimensions"] > 0


def test_every_faq_has_required_fields(engine: FAQChatbotEngine) -> None:
    required = {"id", "category", "question", "keywords", "answer", "last_updated"}
    for faq in engine.list_faqs():
        assert required.issubset(faq.keys())
        assert faq["keywords"], f"{faq['id']} has no keywords"
