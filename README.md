# 🛟 Nexus Help Center — AI FAQ Support Portal & Chatbot

![Python](https://img.shields.io/badge/Python-3.10%2B-2563EB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40-2563EB?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-F7931E?logo=scikitlearn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-NLP-154F5B?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Offline](https://img.shields.io/badge/100%25-Offline%20%C2%B7%20No%20APIs-10B981)

An **official, enterprise-grade AI Support Portal & Chatbot** that answers customer
questions by matching them against a curated knowledge base using classic NLP —
**no external APIs, no API keys, no paid services**. Everything runs locally with
`nltk` + `scikit-learn`.

> Built for the **CodeAlpha AI Internship — Task 2**.

---

## ✨ Feature Highlights

- **🧠 Offline NLP engine** — lowercase → strip symbols → tokenize → stopword removal
  (preserving intent modifiers) → WordNet lemmatization, followed by
  **TF-IDF (1,2)-grams** + **cosine similarity**.
- **🎯 Confident answers with related questions** — returns the best article plus the
  top three related topics.
- **🛡️ Graceful fallback** — if similarity falls below the confidence threshold (or the
  input is empty/gibberish), the assistant apologises and offers clickable related
  articles instead of hallucinating.
- **💬 AI Support Assistant workspace** — chat stream with branded user/assistant
  bubbles, category badges, confidence pills, and full source transparency
  ("View matched source & similarity").
- **📚 FAQ Directory workspace** — live keyword search + category filter across all
  official articles in clean accordion expanders.
- **📊 Executive sidebar** — knowledge-base metrics, category scope, confidence-threshold
  slider, and a live engine inspector.
- **⚡ Instant responses** — the TF-IDF index is built once at startup via
  `@st.cache_resource` (sub-50 ms queries).
- **🎨 Official portal design** — branded header, green "engine online" status pill,
  Plus Jakarta Sans typography, and zero default Streamlit clutter.

---

## 🏗️ Architecture

```
                 ┌────────────────────────┐
   User query ─▶ │  app.py (Streamlit UI) │
                 └───────────┬────────────┘
                             │  match(query, category, threshold)
                             ▼
                 ┌──────────────────────────────────────┐
                 │      nlp_engine.FAQChatbotEngine      │
                 │  ─ NLTK preprocessing pipeline        │
                 │  ─ TF-IDF vectorizer (1,2)-grams      │
                 │  ─ cosine similarity + threshold      │
                 │  ─ related-question retrieval         │
                 └───────────┬──────────────────────────┘
                             │ loads
                             ▼
                      faqs.json  (25 articles · 5 categories)
```

| Layer | Responsibility |
| --- | --- |
| `app.py` | Presentation: header, tabs, chat, directory, sidebar, state management. |
| `nlp_engine.py` | Domain logic: preprocessing, vectorisation, matching, fallbacks, caching. |
| `faqs.json` | Data: the 25-article official knowledge base. |
| `test_chatbot.py` | Verification: preprocessing, matching, filtering, fallbacks. |

---

## 📁 Folder Tree

```
CodeAlpha_FAQChatbot/
├── .streamlit/
│   └── config.toml        # Enterprise light theme (#2563EB / #F8FAFC / #0F172A)
├── app.py                 # Streamlit application (chat + directory + sidebar)
├── nlp_engine.py          # FAQChatbotEngine (offline NLP + TF-IDF matching)
├── faqs.json              # 25 official FAQs across 5 categories
├── test_chatbot.py        # pytest suite (13 tests)
├── requirements.txt       # Pinned: streamlit, scikit-learn, nltk, pytest
└── README.md
```

### Knowledge base categories

| Category | Articles |
| --- | --- |
| 🔐 Account & Access | 5 |
| 💳 Billing & Subscriptions | 5 |
| 🧩 Platform & Features | 5 |
| 🛡️ Security & Compliance | 5 |
| 🛠️ Troubleshooting | 5 |

---

## 🚀 Setup & Run

```bash
# 1. (Recommended) create a virtual environment
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the portal
streamlit run app.py
```

The first launch may download small NLTK corpora (`punkt`, `stopwords`, `wordnet`).
Downloads are wrapped in a safe `try/except` with `quiet=True`, and the engine
degrades gracefully (regex tokenizer + fallback stopwords) if the machine is offline —
the app **never** crashes with `LookupError`.

---

## 🧪 Tests

```bash
pytest test_chatbot.py -v
```

Covers: preprocessing (punctuation, stopwords, intent-modifier preservation,
lemmatization), exact matches, paraphrased queries, keyword-only matches, category
filtering, low-confidence fallback, forced-threshold fallback, empty input, and
dataset integrity.

---

## 🧩 How the Matching Works

1. **Preprocess** both the knowledge base and the incoming query with the same pipeline.
2. **Vectorise** using `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` fitted on
   `question + keywords`.
3. **Score** with cosine similarity; optionally restrict candidates to a category.
4. **Decide** — above the threshold (default `0.22`) return the best answer + top 3
   related questions; below it, show the graceful fallback with the closest topics.

---

## 📄 License

Released for educational use as part of the CodeAlpha AI Internship (Task 2).

<div align="center"><sub>Nexus Help Center · AI FAQ Support Portal & Chatbot · Offline NLP: NLTK + scikit-learn TF-IDF</sub></div>
