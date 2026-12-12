"""Nexus Help Center — Support Knowledge Base & AI Assistant.

An offline, enterprise-style customer support portal. The assistant is powered
locally by :class:`nlp_engine.FAQChatbotEngine` (NLTK pre-processing plus
scikit-learn TF-IDF / cosine similarity). No external APIs or keys are used.

The interface is built from three workspaces:
    * Ask the assistant  — conversational help with source citations.
    * Knowledge base     — searchable, sortable directory of every article.
    * Support & status   — service status, contact channels and response policy.
"""

from __future__ import annotations

import html
import os
from collections import Counter
from typing import Any, Dict, List, Optional

import streamlit as st

from nlp_engine import FAQChatbotEngine

# --------------------------------------------------------------------------- #
# Page configuration
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Nexus Help Center",
    page_icon=":material/support_agent:",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FAQ_PATH = os.path.join(BASE_DIR, "faqs.json")

ALL_TOPICS = "All topics"

# Editorial metadata for each knowledge-base category.
CATEGORY_META: List[Dict[str, str]] = [
    {"name": "Account & Access", "icon": "key", "material": ":material/key:",
     "blurb": "Sign-in, passwords, profiles and teams"},
    {"name": "Billing & Subscriptions", "icon": "card", "material": ":material/credit_card:",
     "blurb": "Plans, invoices, payments and refunds"},
    {"name": "Platform & Features", "icon": "grid", "material": ":material/dashboard:",
     "blurb": "Workspaces, settings and integrations"},
    {"name": "Security & Compliance", "icon": "shield", "material": ":material/shield:",
     "blurb": "SSO, privacy, audits and certifications"},
    {"name": "Troubleshooting", "icon": "tool", "material": ":material/build:",
     "blurb": "Errors, performance and known fixes"},
]
CATEGORY_ICON = {m["name"]: m["icon"] for m in CATEGORY_META}
CATEGORY_MATERIAL = {m["name"]: m["material"] for m in CATEGORY_META}

# Curated entry points shown before the first question is asked.
STARTER_QUESTIONS = [
    (":material/lock_reset:", "How do I reset my account password?"),
    (":material/payments:", "Can I get a refund for my subscription?"),
    (":material/vpn_key:", "How do I enable single sign-on (SSO) for my organization?"),
    (":material/bug_report:", "Why is the dashboard failing to load or showing a blank screen?"),
]


# --------------------------------------------------------------------------- #
# Icon system — a single, consistent stroke set used across the interface
# --------------------------------------------------------------------------- #
_ICONS: Dict[str, str] = {
    "key": '<circle cx="7.5" cy="15.5" r="4.5"/><path d="M10.7 12.3 21 2"/>'
           '<path d="m17 6 3 3"/><path d="m14 9 3 3"/>',
    "card": '<rect x="2" y="5" width="20" height="14" rx="2"/><path d="M2 10h20"/>',
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1.5"/>'
            '<rect x="14" y="3" width="7" height="7" rx="1.5"/>'
            '<rect x="14" y="14" width="7" height="7" rx="1.5"/>'
            '<rect x="3" y="14" width="7" height="7" rx="1.5"/>',
    "shield": '<path d="M12 3 5 6v5.5c0 4.6 3.1 7.9 7 9.5 3.9-1.6 7-4.9 7-9.5V6z"/>'
              '<path d="m9 12 2 2 4-4"/>',
    "tool": '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.8-3.8a6 6 0 0 1-7.9 7.9'
            'l-6.9 6.9a2.1 2.1 0 0 1-3-3l6.9-6.9a6 6 0 0 1 7.9-7.9z"/>',
    "bolt": '<path d="M13 2 4.5 13H11l-1 9 8.5-11H12z"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.5 2"/>',
    "check": '<path d="M22 11.1V12a10 10 0 1 1-5.9-9.1"/><path d="m22 4-10 10-3-3"/>',
    "alert": '<circle cx="12" cy="12" r="9"/><path d="M12 8v4"/><path d="M12 16h.01"/>',
    "mail": '<rect x="2" y="4" width="20" height="16" rx="2"/><path d="m22 6-10 7L2 6"/>',
    "phone": '<path d="M22 16.9v3a2 2 0 0 1-2.2 2 19.8 19.8 0 0 1-8.6-3.1 19.5 19.5 0 0 1-6-6'
             'A19.8 19.8 0 0 1 2.1 4.2 2 2 0 0 1 4.1 2h3a2 2 0 0 1 2 1.7c.1 1 .4 1.9.7 2.8'
             'a2 2 0 0 1-.5 2.1L8.1 9.9a16 16 0 0 0 6 6l1.3-1.3a2 2 0 0 1 2.1-.4c.9.3 1.8.6 2.8.7'
             'a2 2 0 0 1 1.7 2z"/>',
    "tag": '<path d="M20.6 13.4 12 22l-9-9V4h9z"/><path d="M7.5 7.5h.01"/>',
    "lifebuoy": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="3.5"/>'
                '<path d="m5.6 5.6 3.9 3.9"/><path d="m14.5 14.5 3.9 3.9"/>'
                '<path d="m18.4 5.6-3.9 3.9"/><path d="m9.5 14.5-3.9 3.9"/>',
}


def icon(name: str, size: int = 18, stroke: float = 2.0, css: str = "") -> str:
    """Return an inline SVG for the named icon (stroke follows text colour)."""
    body = _ICONS.get(name, "")
    cls = f' class="{css}"' if css else ""
    return (
        f'<svg{cls} width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="{stroke}" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{body}</svg>'
    )


# --------------------------------------------------------------------------- #
# Engine (built once per session)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def load_engine(path: str) -> FAQChatbotEngine:
    return FAQChatbotEngine(path)


engine = load_engine(FAQ_PATH)
engine_stats = engine.stats()
CATEGORY_COUNTS = Counter(f.get("category", "") for f in engine.faqs)


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending_prompt", None)
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("feedback", {"up": 0, "down": 0})
st.session_state.setdefault("voted", {})
st.session_state.setdefault("stats", {"asked": 0, "found": 0})


def queue_prompt(prompt: str) -> None:
    """Stage a question to be answered on the next rerun (prevents duplicates)."""
    st.session_state.pending_prompt = prompt


def topic_filter(selection: str) -> Optional[str]:
    """Turn the friendly 'All topics' option into a real category filter."""
    if not selection or selection.lower().startswith("all"):
        return None
    return selection


def reset_session() -> None:
    st.session_state.messages = []
    st.session_state.pending_prompt = None
    st.session_state.last_result = None
    st.session_state.feedback = {"up": 0, "down": 0}
    st.session_state.voted = {}
    st.session_state.stats = {"asked": 0, "found": 0}


# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root{
  --bg:#F5F7FA; --card:#FFFFFF; --line:#E5E9F0; --line2:#EEF2F7;
  --ink:#0F172A; --ink2:#475569; --ink3:#7C8798;
  --blue:#2563EB; --blue-d:#1E40AF; --blue-t:#EEF4FF;
  --green:#047857; --green-t:#E8F8F1;
  --amber:#B45309; --amber-t:#FFF6E6;
}

html, body, .stApp, button, input, textarea, [class*="css"]{
  font-family:'Plus Jakarta Sans','Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
}
#MainMenu, footer { visibility:hidden; }
[data-testid="stDecoration"] { display:none; }
header[data-testid="stHeader"] { background:transparent; }
.stApp { background:var(--bg); }
.block-container { max-width:1040px; padding-top:1.2rem; padding-bottom:3rem; }

/* ---------- Header ---------- */
.nx-top{
  display:flex; align-items:center; justify-content:space-between; gap:1rem; flex-wrap:wrap;
  background:var(--card); border:1px solid var(--line); border-radius:14px;
  padding:.9rem 1.15rem; box-shadow:0 1px 2px rgba(15,23,42,.04);
}
.nx-brand{ display:flex; align-items:center; gap:.8rem; }
.nx-logo{
  width:42px; height:42px; flex:0 0 42px; border-radius:11px;
  display:flex; align-items:center; justify-content:center;
  background:linear-gradient(140deg,#2B6EF6,#1D4ED8); color:#fff;
  box-shadow:0 4px 12px rgba(37,99,235,.24);
}
.nx-name{ font-size:1.1rem; font-weight:800; color:var(--ink); letter-spacing:-.01em; line-height:1.2; }
.nx-tagline{ font-size:.79rem; color:var(--ink3); font-weight:500; margin-top:1px; }
.nx-status{
  display:inline-flex; align-items:center; gap:.45rem; white-space:nowrap;
  background:var(--green-t); color:var(--green); border:1px solid #B7EBD5;
  border-radius:999px; padding:.33rem .7rem; font-size:.73rem; font-weight:600;
}
.nx-dot{ width:7px; height:7px; border-radius:50%; background:#10B981;
  animation:nx-pulse 2.2s infinite; }
@keyframes nx-pulse{
  0%{ box-shadow:0 0 0 0 rgba(16,185,129,.5); }
  70%{ box-shadow:0 0 0 6px rgba(16,185,129,0); }
  100%{ box-shadow:0 0 0 0 rgba(16,185,129,0); }
}

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"]{ gap:.2rem; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"]{ height:46px; padding:0 .85rem; font-weight:600;
  color:var(--ink3); background:transparent; }
.stTabs [data-baseweb="tab"]:hover{ color:var(--ink2); }
.stTabs [aria-selected="true"]{ color:var(--blue) !important; }
.stTabs [data-baseweb="tab-highlight"]{ background:var(--blue); height:2px; }

/* ---------- Buttons ---------- */
.stButton > button, [data-testid="stFormSubmitButton"] button{
  border-radius:10px; border:1px solid var(--line); background:var(--card); color:var(--ink);
  font-weight:600; font-size:.85rem; padding:.5rem .8rem;
  box-shadow:0 1px 1px rgba(15,23,42,.03); transition:all .15s ease;
  justify-content:flex-start; text-align:left;
}
.stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover{
  border-color:#BFD3F7; background:#F8FAFF; color:var(--blue-d);
}
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"]{
  background:var(--blue); border-color:var(--blue); color:#fff;
  justify-content:center; text-align:center;
}
.stButton > button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] button[kind="primary"]:hover{
  background:var(--blue-d); border-color:var(--blue-d); color:#fff;
}
.stButton > button [data-testid="stIconMaterial"],
[data-testid="stFormSubmitButton"] button [data-testid="stIconMaterial"]{ font-size:1.02rem; }

/* ---------- Inputs ---------- */
[data-testid="stTextInput"] input{
  border-radius:10px !important; font-size:.88rem; color:var(--ink);
}
[data-testid="stTextInput"] input:focus{
  border-color:var(--blue) !important; box-shadow:0 0 0 3px rgba(37,99,235,.12) !important;
}
[data-baseweb="select"] > div{ border-radius:10px !important; font-size:.86rem; }
[data-testid="stWidgetLabel"] p{ font-size:.78rem; font-weight:600; color:var(--ink2); }

/* ---------- Expanders ---------- */
[data-testid="stExpander"]{ border:1px solid var(--line) !important; border-radius:12px !important;
  background:var(--card); }
[data-testid="stExpander"] summary{ font-weight:600; font-size:.86rem; color:var(--ink); }
[data-testid="stExpander"] summary:hover{ color:var(--blue); }

/* ---------- Section label ---------- */
.nx-label{ font-size:.71rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase;
  color:#94A3B8; margin:.3rem 0 .55rem; }

/* ---------- Hero ---------- */
.nx-hero{ background:var(--card); border:1px solid var(--line); border-radius:14px;
  padding:1.2rem 1.3rem; margin-bottom:.9rem; }
.nx-hero h2{ margin:0 0 .3rem; font-size:1.12rem; font-weight:800; color:var(--ink); }
.nx-hero p{ margin:0; color:var(--ink2); font-size:.87rem; line-height:1.6; }

/* ---------- Topic tiles ---------- */
.nx-grid{ display:grid; grid-template-columns:repeat(auto-fit,minmax(195px,1fr)); gap:.55rem;
  margin-bottom:.3rem; }
.nx-tile{ display:flex; align-items:center; gap:.7rem; background:var(--card);
  border:1px solid var(--line); border-radius:12px; padding:.65rem .75rem; }
.nx-tile .ic{ width:34px; height:34px; flex:0 0 34px; border-radius:9px; display:flex;
  align-items:center; justify-content:center; background:var(--blue-t); color:var(--blue); }
.nx-tile .nm{ font-size:.82rem; font-weight:700; color:var(--ink); line-height:1.25; }
.nx-tile .sb{ font-size:.71rem; color:var(--ink3); font-weight:500; }

/* ---------- Chat ---------- */
.nx-user{ display:flex; justify-content:flex-end; margin:.55rem 0 .15rem; }
.nx-user .b{ background:var(--blue-t); border:1px solid #DBE6FB; color:var(--ink);
  border-radius:12px 12px 3px 12px; padding:.6rem .9rem; max-width:76%;
  font-size:.88rem; line-height:1.55; }
.nx-ai{ display:flex; gap:.6rem; margin:.3rem 0 .1rem; align-items:flex-start; }
.nx-av{ width:32px; height:32px; flex:0 0 32px; border-radius:9px; color:#fff;
  background:linear-gradient(140deg,#2B6EF6,#1D4ED8); display:flex; align-items:center;
  justify-content:center; box-shadow:0 3px 8px rgba(37,99,235,.22); }
.nx-card{ background:var(--card); border:1px solid var(--line); border-radius:3px 12px 12px 12px;
  padding:.8rem 1rem; max-width:86%; box-shadow:0 1px 2px rgba(15,23,42,.04); }
.nx-card .who{ font-size:.71rem; font-weight:700; color:var(--blue); margin-bottom:.3rem; }
.nx-card .txt{ font-size:.88rem; line-height:1.62; color:#1E293B; }
.nx-card.warn{ border-color:#F3D9A6; background:#FFFCF3; }
.nx-card.warn .who{ color:var(--amber); }

/* ---------- Meta chips ---------- */
.nx-meta{ display:flex; flex-wrap:wrap; gap:.35rem; margin:.5rem 0 .1rem 2.5rem; }
.nx-chip{ display:inline-flex; align-items:center; gap:.3rem; background:#F1F5F9;
  color:#334155; border:1px solid var(--line2); border-radius:999px;
  padding:.14rem .55rem; font-size:.7rem; font-weight:600; }
.nx-pill{ display:inline-flex; align-items:center; gap:.3rem; border-radius:999px;
  padding:.14rem .55rem; font-size:.7rem; font-weight:700; border:1px solid transparent; }
.nx-g{ background:var(--green-t); color:var(--green); border-color:#B7EBD5; }
.nx-a{ background:var(--amber-t); color:var(--amber); border-color:#F3D9A6; }
.nx-s{ background:#F1F5F9; color:#475569; border-color:var(--line2); }

/* ---------- Info cards (support tab) ---------- */
.nx-cards{ display:grid; grid-template-columns:repeat(auto-fit,minmax(215px,1fr)); gap:.6rem; }
.nx-info{ background:var(--card); border:1px solid var(--line); border-radius:12px;
  padding:.85rem .9rem; }
.nx-info .hd{ display:flex; align-items:center; gap:.55rem; margin-bottom:.35rem; }
.nx-info .hd .ic{ width:32px; height:32px; flex:0 0 32px; border-radius:9px; display:flex;
  align-items:center; justify-content:center; background:var(--blue-t); color:var(--blue); }
.nx-info .tt{ font-size:.85rem; font-weight:700; color:var(--ink); }
.nx-info .bd{ font-size:.8rem; color:var(--ink2); line-height:1.55; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"]{ background:var(--card); border-right:1px solid var(--line); }
.nx-sb-brand{ display:flex; align-items:center; gap:.6rem; }
.nx-sb-name{ font-weight:800; color:var(--ink); font-size:.96rem; line-height:1.2; }
.nx-sb-sub{ color:var(--ink3); font-size:.74rem; margin:.1rem 0 .8rem; }
.nx-metric{ background:var(--card); border:1px solid var(--line); border-radius:11px;
  padding:.55rem .5rem; text-align:center; }
.nx-metric .v{ font-size:1.18rem; font-weight:800; color:var(--ink); line-height:1.15; }
.nx-metric .l{ font-size:.63rem; font-weight:600; color:var(--ink3); text-transform:uppercase;
  letter-spacing:.05em; }
[data-testid="stSidebar"] .stButton > button{ justify-content:center; text-align:center; }
[data-testid="stSidebar"] .nx-label{ margin-top:.2rem; }

.nx-foot{ text-align:center; color:#9AA5B5; font-size:.72rem; margin-top:2rem; line-height:1.7; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Small rendering helpers
# --------------------------------------------------------------------------- #
def esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def esc_multiline(value: Any) -> str:
    return esc(value).replace("\n", "<br>")


def chip(text: Any, icon_name: Optional[str] = None) -> str:
    svg = f"<span style='display:inline-flex'>{icon(icon_name, 12, 2.2)}</span>" if icon_name else ""
    return f'<span class="nx-chip">{svg}{esc(text)}</span>'


def confidence_pill(confidence: float) -> str:
    cls = "nx-g" if confidence >= 50 else ("nx-a" if confidence >= 22 else "nx-s")
    return (
        f'<span class="nx-pill {cls}">{icon("check", 12, 2.4)}Confidence {confidence:.0f}%</span>'
    )


def render_header() -> None:
    st.markdown(
        f"""
        <div class="nx-top">
          <div class="nx-brand">
            <div class="nx-logo">
              <svg width="24" height="24" viewBox="0 0 34 34" fill="none"
                   xmlns="http://www.w3.org/2000/svg">
                <path d="M10 25V9l14 16V9" stroke="#FFFFFF" stroke-width="2.8"
                      stroke-linecap="round" stroke-linejoin="round"/>
              </svg>
            </div>
            <div>
              <div class="nx-name">Nexus Help Center</div>
              <div class="nx-tagline">Support knowledge base &amp; AI assistant</div>
            </div>
          </div>
          <div class="nx-status"><span class="nx-dot"></span>
            All systems operational</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_topic_grid() -> None:
    tiles = "".join(
        f'<div class="nx-tile"><span class="ic">{icon(meta["icon"], 18, 2.1)}</span>'
        f'<span><span class="nm">{esc(meta["name"])}</span><br>'
        f'<span class="sb">{CATEGORY_COUNTS.get(meta["name"], 0)} articles</span></span></div>'
        for meta in CATEGORY_META
    )
    st.markdown(f'<div class="nx-grid">{tiles}</div>', unsafe_allow_html=True)


def render_empty_state() -> None:
    st.markdown(
        f"""
        <div class="nx-hero">
          <h2>How can we help you today?</h2>
          <p>Ask a question in your own words. The assistant searches all
             {engine_stats['total_articles']} help articles across
             {engine_stats['categories']} topics and returns the closest answer with its source.</p>
        </div>
        <div class="nx-label">Browse by topic</div>
        """,
        unsafe_allow_html=True,
    )
    render_topic_grid()
    st.markdown('<div class="nx-label" style="margin-top:1rem">Popular questions</div>',
                unsafe_allow_html=True)
    left, right = st.columns(2)
    for index, (mr_icon, question) in enumerate(STARTER_QUESTIONS):
        target = left if index % 2 == 0 else right
        with target:
            st.button(
                question,
                key=f"starter_{index}",
                icon=mr_icon,
                on_click=queue_prompt,
                args=(question,),
                use_container_width=True,
            )


def render_related(result: Dict[str, Any], msg_index: int) -> None:
    related = result.get("related") or []
    if not related:
        return
    label = "Related questions" if result.get("matched") else "You might be looking for"
    st.markdown(f'<div class="nx-label" style="margin-top:.7rem">{label}</div>',
                unsafe_allow_html=True)
    for rel_index, rel in enumerate(related):
        st.button(
            rel.get("question"),
            key=f"related_{msg_index}_{rel_index}",
            icon=":material/subdirectory_arrow_right:",
            on_click=queue_prompt,
            args=(rel.get("question"),),
            use_container_width=True,
        )


def render_assistant_result(result: Dict[str, Any], msg_index: int) -> None:
    matched = bool(result.get("matched"))

    if matched:
        body = esc_multiline(result.get("answer"))
        card_class, who = "nx-card", "Nexus Assistant"
    else:
        body = esc_multiline(
            "I couldn't find a confident answer in our help articles, so I won't guess. "
            "The closest articles are listed below, or reach our support team — "
            "details are on the Support &amp; status tab."
        )
        card_class, who = "nx-card warn", "Nexus Assistant"

    st.markdown(
        f"""
        <div class="nx-ai">
          <div class="nx-av">{icon('bolt', 17, 2.2)}</div>
          <div class="{card_class}">
            <div class="who">{esc(who)}</div>
            <div class="txt">{body}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if matched:
        meta = (
            '<div class="nx-meta">'
            f'{chip(result.get("category"), CATEGORY_ICON.get(result.get("category"), "tag"))}'
            f'{confidence_pill(float(result.get("confidence", 0.0)))}'
            f'{chip("Article " + str(result.get("faq_id")), "tag")}'
            '</div>'
        )
    else:
        meta = (
            '<div class="nx-meta">'
            f'<span class="nx-pill nx-s">{icon("alert", 12, 2.4)}No confident match</span>'
            '</div>'
        )
    st.markdown(meta, unsafe_allow_html=True)

    if matched:
        with st.expander("Where this answer came from", icon=":material/menu_book:"):
            st.markdown(f"**Source article:** {esc(result.get('question'))}")
            st.progress(min(max(float(result.get("similarity", 0.0)), 0.0), 1.0))
            st.caption(
                f"Match confidence {float(result.get('confidence', 0.0)):.0f}% "
                f"· Article {esc(result.get('faq_id'))}"
            )

    render_related(result, msg_index)

    voted = st.session_state.voted.get(msg_index)
    up_col, down_col, _ = st.columns([1.05, 1.3, 5.65])
    with up_col:
        if st.button("Helpful", key=f"up_{msg_index}", icon=":material/thumb_up:"):
            if msg_index not in st.session_state.voted:
                st.session_state.voted[msg_index] = "up"
                st.session_state.feedback["up"] += 1
            st.toast("Thanks — glad this helped.", icon=":material/check_circle:")
    with down_col:
        if st.button("Not helpful", key=f"down_{msg_index}", icon=":material/thumb_down:"):
            if msg_index not in st.session_state.voted:
                st.session_state.voted[msg_index] = "down"
                st.session_state.feedback["down"] += 1
            st.toast("Thanks — your feedback helps us improve.", icon=":material/check_circle:")
    if voted:
        st.caption("Marked as helpful." if voted == "up" else "Marked as not helpful.")


def render_chat_stream() -> None:
    for msg_index, message in enumerate(st.session_state.messages):
        if message["role"] == "user":
            st.markdown(
                f'<div class="nx-user"><div class="b">{esc_multiline(message["content"])}</div></div>',
                unsafe_allow_html=True,
            )
        else:
            render_assistant_result(message["result"], msg_index)


def append_exchange(query: str, category_filter: Optional[str], threshold: float) -> None:
    st.session_state.messages.append({"role": "user", "content": query})
    result = engine.match(query, category=category_filter, threshold=threshold)
    st.session_state.messages.append({"role": "assistant", "result": result})
    st.session_state.last_result = result
    st.session_state.stats["asked"] += 1
    if result.get("matched"):
        st.session_state.stats["found"] += 1
    if len(st.session_state.messages) > 40:
        st.session_state.messages = st.session_state.messages[-40:]


def build_transcript() -> str:
    lines = ["Nexus Help Center — conversation transcript", "=" * 46, ""]
    for message in st.session_state.messages:
        if message["role"] == "user":
            lines.append(f"You: {message['content']}")
        else:
            result = message["result"]
            answer = result.get("answer") if result.get("matched") else "No confident answer found."
            lines.append(f"Assistant: {answer}")
            if result.get("matched"):
                lines.append(
                    f"    Source: {result.get('question')} ({result.get('faq_id')}) · "
                    f"confidence {float(result.get('confidence', 0.0)):.0f}%"
                )
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown(
        f"""
        <div class="nx-sb-brand">
          <div class="nx-logo" style="width:36px;height:36px;flex:0 0 36px;border-radius:9px">
            <svg width="20" height="20" viewBox="0 0 34 34" fill="none"
                 xmlns="http://www.w3.org/2000/svg">
              <path d="M10 25V9l14 16V9" stroke="#FFFFFF" stroke-width="2.8"
                    stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </div>
          <div class="nx-sb-name">Nexus Help Center</div>
        </div>
        <div class="nx-sb-sub">Support assistant</div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2 = st.columns(2)
    m1.markdown(
        f'<div class="nx-metric"><div class="v">{engine_stats["total_articles"]}</div>'
        f'<div class="l">Articles</div></div>',
        unsafe_allow_html=True,
    )
    m2.markdown(
        f'<div class="nx-metric"><div class="v">{engine_stats["categories"]}</div>'
        f'<div class="l">Topics</div></div>',
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown('<div class="nx-label">Answer scope</div>', unsafe_allow_html=True)
    category_scope = st.selectbox(
        "Topic",
        [ALL_TOPICS, *engine.categories],
        help="Search a single topic, or keep 'All topics' to search everything.",
    )

    st.markdown('<div class="nx-label">Confidence threshold</div>', unsafe_allow_html=True)
    threshold = st.slider(
        "Minimum confidence",
        min_value=0.10, max_value=0.60, value=float(engine.DEFAULT_THRESHOLD), step=0.01,
        help="Below this score the assistant suggests articles instead of guessing.",
    )
    st.caption(f"Answers are given only when the match is at least {threshold * 100:.0f}%.")

    st.divider()
    st.markdown('<div class="nx-label">This session</div>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    s1.markdown(
        f'<div class="nx-metric"><div class="v">{st.session_state.stats["asked"]}</div>'
        f'<div class="l">Asked</div></div>',
        unsafe_allow_html=True,
    )
    s2.markdown(
        f'<div class="nx-metric"><div class="v">{st.session_state.stats["found"]}</div>'
        f'<div class="l">Answered</div></div>',
        unsafe_allow_html=True,
    )
    s3.markdown(
        f'<div class="nx-metric"><div class="v">{st.session_state.feedback["up"]}</div>'
        f'<div class="l">Helpful</div></div>',
        unsafe_allow_html=True,
    )

    st.download_button(
        "Export conversation",
        data=build_transcript(),
        file_name="nexus-support-transcript.txt",
        mime="text/plain",
        icon=":material/download:",
        use_container_width=True,
        disabled=not st.session_state.messages,
    )
    if st.button("Start a new conversation", icon=":material/restart_alt:",
                 use_container_width=True):
        reset_session()
        st.rerun()

    with st.expander("How matching works", icon=":material/insights:"):
        st.caption(
            "Your question is normalised (lower-cased, punctuation removed, filler words dropped) "
            "and compared against every article using TF-IDF and cosine similarity."
        )
        i1, i2 = st.columns(2)
        i1.markdown(
            f'<div class="nx-metric"><div class="v">{engine_stats["vector_dimensions"]}</div>'
            f'<div class="l">Features</div></div>',
            unsafe_allow_html=True,
        )
        i2.markdown(
            f'<div class="nx-metric"><div class="v">{engine_stats["vocabulary_size"]}</div>'
            f'<div class="l">Terms</div></div>',
            unsafe_allow_html=True,
        )
        last = st.session_state.last_result
        if last:
            st.divider()
            st.markdown(f"**Last question:** {esc(last.get('query'))}")
            st.markdown(f"**Prepared text:** `{last.get('cleaned_query') or '—'}`")
            st.markdown(f"**Best score:** {float(last.get('similarity', 0.0)) * 100:.1f}%")
            st.markdown(
                f"**Result:** {'Answer found' if last.get('matched') else 'No confident answer'}"
            )

    st.caption("Runs fully offline · No external APIs or keys")


# --------------------------------------------------------------------------- #
# Header and workspaces
# --------------------------------------------------------------------------- #
render_header()

chat_tab, kb_tab, support_tab = st.tabs(
    ["Ask the assistant", "Knowledge base", "Support & status"]
)

# ------------------------------------------------------------------ Tab 1 ---
with chat_tab:
    queued = st.session_state.get("pending_prompt")
    if queued:
        st.session_state.pending_prompt = None
        append_exchange(str(queued), topic_filter(category_scope), threshold)

    if not st.session_state.messages:
        render_empty_state()
    else:
        render_chat_stream()

    st.write("")
    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_input(
            "Your question",
            placeholder="e.g. How do I update my billing information?",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Send", type="primary", icon=":material/send:")
    st.caption("Tip: press Enter to send. Answers cite the source article so you can verify them.")
    if submitted and user_input and user_input.strip():
        append_exchange(user_input.strip(), topic_filter(category_scope), threshold)
        st.rerun()

# ------------------------------------------------------------------ Tab 2 ---
with kb_tab:
    st.markdown('<div class="nx-label">Knowledge base</div>', unsafe_allow_html=True)

    search_col, topic_col, sort_col = st.columns([2.2, 1.3, 1.2])
    with search_col:
        search_text = st.text_input(
            "Search articles",
            placeholder="Search by keyword, topic or question…",
        )
    with topic_col:
        directory_scope = st.selectbox(
            "Topic",
            [ALL_TOPICS, *engine.categories],
            key="kb_topic",
        )
    with sort_col:
        sort_choice = st.selectbox(
            "Sort by",
            ["Recently updated", "Title (A–Z)", "Category"],
            key="kb_sort",
        )

    faqs = engine.search_faqs(search_text, category=topic_filter(directory_scope))
    if sort_choice == "Recently updated":
        faqs = sorted(faqs, key=lambda f: str(f.get("last_updated", "")), reverse=True)
    elif sort_choice == "Title (A–Z)":
        faqs = sorted(faqs, key=lambda f: str(f.get("question", "")).lower())
    else:
        faqs = sorted(faqs, key=lambda f: (str(f.get("category", "")), str(f.get("question", ""))))

    st.caption(f"Showing {len(faqs)} of {engine_stats['total_articles']} articles.")

    if not faqs:
        st.info("No articles matched your search. Try another keyword or choose 'All topics'.")
    else:
        for faq in faqs:
            cat = faq.get("category", "")
            with st.expander(faq.get("question"), icon=CATEGORY_MATERIAL.get(cat, ":material/article:")):
                st.markdown(
                    f'{chip(cat, CATEGORY_ICON.get(cat, "tag"))} '
                    f'{chip("Updated " + str(faq.get("last_updated")), "clock")}',
                    unsafe_allow_html=True,
                )
                st.write(faq.get("answer"))
                st.button(
                    "Ask the assistant about this",
                    key=f"ask_{faq.get('id')}",
                    icon=":material/chat:",
                    on_click=queue_prompt,
                    args=(faq.get("question"),),
                )

# ------------------------------------------------------------------ Tab 3 ---
with support_tab:
    st.markdown('<div class="nx-label">Support &amp; status</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="nx-hero" style="margin-bottom:.7rem">
          <h2>All systems operational</h2>
          <p>Every service is running normally. The assistant answers from
             {engine_stats['total_articles']} reviewed help articles and updates as the
             knowledge base changes.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="nx-cards">'
        f'<div class="nx-info"><div class="hd"><span class="ic">{icon("mail", 17, 2.1)}</span>'
        '<span class="tt">Email support</span></div>'
        '<div class="bd">support@nexus.example<br>Replies within 4 business hours.</div></div>'
        f'<div class="nx-info"><div class="hd"><span class="ic">{icon("phone", 17, 2.1)}</span>'
        '<span class="tt">Phone</span></div>'
        '<div class="bd">+1 (800) 555-0142<br>Monday–Friday, 08:00–18:00 UTC.</div></div>'
        f'<div class="nx-info"><div class="hd"><span class="ic">{icon("lifebuoy", 17, 2.1)}</span>'
        '<span class="tt">Priority incidents</span></div>'
        '<div class="bd">Severity-1 outages are acknowledged within 30 minutes.</div></div>'
        f'<div class="nx-info"><div class="hd"><span class="ic">{icon("shield", 17, 2.1)}</span>'
        '<span class="tt">Data &amp; privacy</span></div>'
        '<div class="bd">Processed fully offline; no question leaves this machine.</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="nx-label" style="margin-top:1rem">Response commitments</div>',
                unsafe_allow_html=True)
    r1, r2, r3 = st.columns(3)
    for col, value, label in (
        (r1, "4h", "Email first reply"),
        (r2, "30m", "Incident ack"),
        (r3, "24/7", "Status page"),
    ):
        col.markdown(
            f'<div class="nx-metric" style="padding:.8rem .6rem">'
            f'<div class="v">{value}</div><div class="l">{label}</div></div>',
            unsafe_allow_html=True,
        )

    with st.expander("Escalation policy", icon=":material/priority_high:"):
        st.markdown(
            "**1. Self-service** — search this portal; the assistant cites the source article.\n\n"
            "**2. Support ticket** — if no article resolves the issue, email support; include the "
            "article ID and any error messages.\n\n"
            "**3. Escalation** — unresolved tickets are escalated to a specialist team and tracked "
            "until closure."
        )

st.markdown(
    '<div class="nx-foot">Nexus Help Center · Support Knowledge Base &amp; AI Assistant<br>'
    'Runs fully offline · CodeAlpha AI Internship, Task 2</div>',
    unsafe_allow_html=True,
)
