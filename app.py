"""Streamlit interface for the Bhagavad Gita AI Guide."""
import html

import streamlit as st

from config import ASSETS_DIR, MAX_HISTORY_TURNS, OLLAMA_MODEL, TOP_K
from src.daily_verse import get_daily_verse
from src.data_loader import DatasetError, theme_list
from src.emotion import CATEGORY_LABELS
from src.llm import is_ollama_running
from src.rag_pipeline import GitaGuide

st.set_page_config(page_title="Bhagavad Gita AI Guide", page_icon="🕉️", layout="centered")

SUGGESTIONS = [
    "I'm scared of failing my exams",
    "I feel stuck in my career",
    "How do I stop procrastinating?",
    "I'm struggling with a difficult relationship",
    "How do I make a hard decision?",
]


def load_css():
    css_path = ASSETS_DIR / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading verses...")
def get_guide():
    return GitaGuide()


@st.cache_data(ttl=30)
def ollama_status():
    return is_ollama_running()


def verse_card_html(verse, title=None):
    """Build one verse card. All dataset text is escaped before it reaches the page."""
    esc = html.escape
    ref = title or f"Bhagavad Gita {verse['verse_id']}"
    themes = " · ".join(t.title() for t in theme_list(verse["themes"]))
    score = verse.get("score")
    score_html = f'<span class="relevance">Relevance {score:.2f}</span>' if score is not None else ""
    return "".join([
        '<div class="verse-card">',
        f'<div class="verse-ref">{esc(ref)}</div>',
        f'<div class="verse-sanskrit">{esc(str(verse["sanskrit"]))}</div>',
        f'<div class="verse-meaning">{esc(str(verse["english_meaning"]))}</div>',
        '<div class="verse-footer">',
        f'<span>{esc(themes)}</span>{score_html}',
        '</div></div>',
    ])


def render_assistant(content, verses=None, note=None, crisis=False, categories=None):
    if crisis:
        st.warning(content)
    else:
        st.markdown(content)
    if categories:
        labels = ", ".join(CATEGORY_LABELS[c] for c in categories)
        st.caption(f"Detected topics: {labels}")
    for verse in verses or []:
        st.markdown(verse_card_html(verse), unsafe_allow_html=True)
    if note:
        st.caption(f"ℹ️ {note}")


def build_history(messages):
    recent = messages[-(MAX_HISTORY_TURNS * 2):]
    return [{"role": m["role"], "content": m["content"]} for m in recent]


def main():
    load_css()

    try:
        guide = get_guide()
    except DatasetError as exc:
        st.error(f"Could not load the verse dataset: {exc}")
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        use_llm = st.toggle("Llama 3 answers (Ollama)", value=True,
                            help="Turn off to see retrieved verses only.")
        top_k = st.slider("Verses to retrieve", 1, 5, TOP_K)
        ollama_ok = ollama_status()
        st.markdown(
            f"**Ollama:** {'🟢 connected' if ollama_ok else '🔴 not running'}  \n"
            f"**Model:** `{OLLAMA_MODEL}`  \n"
            f"**Retrieval:** {'Semantic (FAISS)' if guide.retriever.mode == 'semantic' else 'Keyword + topic'}"
        )
        if guide.index_status:
            st.caption(guide.index_status)
        if guide.retriever.fallback_reason:
            st.caption(guide.retriever.fallback_reason)
        st.caption(f"Knowledge base: {len(guide.df)} verses")
        st.divider()
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()

    st.markdown(
        '<div class="hero"><div class="om">ॐ</div>'
        "<h1>Bhagavad Gita AI Guide</h1>"
        "<p>Timeless verses for modern questions: exams, career, fear, relationships and more.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    with st.expander("🌅 Verse of the Day"):
        daily = get_daily_verse(guide.df)
        st.markdown(verse_card_html(daily, title=f"Verse of the Day · {daily['verse_id']}"),
                    unsafe_allow_html=True)

    chat_prompt = st.chat_input("Ask about exams, career, fear, relationships...")
    prompt = chat_prompt or st.session_state.pop("pending_prompt", None)

    if not st.session_state.messages and not prompt:
        st.markdown("**Start with a question, or tap one of these:**")
        cols = st.columns(2)
        for i, suggestion in enumerate(SUGGESTIONS):
            if cols[i % 2].button(suggestion, key=f"suggest_{i}"):
                st.session_state["pending_prompt"] = suggestion
                st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_assistant(msg["content"], msg.get("verses"), msg.get("note"),
                                 msg.get("crisis", False), msg.get("categories"))

    if prompt:
        history = build_history(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Reflecting on the verses..."):
                    resp = guide.ask(prompt, history=history, use_llm=use_llm, top_k=top_k)
            except ValueError as exc:
                st.warning(str(exc))
                st.stop()
            except Exception as exc:
                st.error(f"Something went wrong while answering: {exc}")
                st.stop()
            render_assistant(resp.answer, resp.verses, resp.note, resp.crisis, resp.categories)

        st.session_state.messages.append({
            "role": "assistant",
            "content": resp.answer,
            "verses": resp.verses,
            "note": resp.note,
            "crisis": resp.crisis,
            "categories": resp.categories,
        })

    st.markdown(
        '<p class="disclaimer">This guide offers reflections on the Bhagavad Gita. It is not a substitute '
        "for professional mental health, medical, legal or financial advice.</p>",
        unsafe_allow_html=True,
    )


main()
