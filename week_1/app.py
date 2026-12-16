"""Streamlit frontend for the Mutual Fund Holdings RAG chatbot. Logic lives in backend.py."""
import streamlit as st

from backend import (
    DEFAULT_PDF,
    GROQ_MODELS,
    RAGIndex,
    TOP_K,
    build_search_query,
    format_context,
    get_api_key,
    stream_answer,
)

st.set_page_config(page_title="MF Holdings Chatbot", page_icon="📈", layout="wide")


@st.cache_resource(show_spinner="Loading model and indexing document...")
def load_index(pdf_bytes: bytes) -> RAGIndex:
    return RAGIndex(pdf_bytes)


st.title("📈 Mutual Fund Holdings Chatbot")
st.caption("Ask questions about the top 25 equity holdings of Indian fund houses (Oct 2026). "
           "Powered by RAG + Groq.")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    api_key = get_api_key()
    if api_key:
        st.caption("🔑 Groq API key loaded from .env")
    else:
        st.error("GROQ_API_KEY not found. Add it to the .env file and restart the app.")
    model = st.selectbox("Groq model", GROQ_MODELS)
    show_ctx = st.toggle("Show retrieved context", value=False)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------- index
if not DEFAULT_PDF.exists():
    st.error(f"PDF not found. Place it at `data/{DEFAULT_PDF.name}`.")
    st.stop()

index = load_index(DEFAULT_PDF.read_bytes())
if not index.funds:
    st.error("Couldn't parse any fund houses from this PDF.")
    st.stop()

with st.sidebar:
    st.success(f"Indexed {len(index.funds)} fund houses · {len(index.chunks)} chunks")
    with st.expander("Fund houses"):
        st.write(", ".join(index.funds))

# ---------------------------------------------------------------- chat
if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown("**Try asking:**")
    examples = [
        "Which stocks are held by the most fund houses?",
        "What are the top 5 holdings of Parag Parikh?",
        "Which fund houses hold Eternal and at what rank?",
    ]
    for col, ex in zip(st.columns(3), examples):
        if col.button(ex, use_container_width=True):
            st.session_state.pending = ex
            st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Ask about the holdings...") or st.session_state.pop("pending", None)

if prompt:
    if not api_key:
        st.warning("Add your GROQ_API_KEY to the .env file and restart the app.")
        st.stop()

    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    results = index.retrieve(build_search_query(prompt, history), k=TOP_K)
    context = format_context(results)

    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(stream_answer(api_key, model, prompt, context, history))
        except Exception as e:
            answer = f"⚠️ Groq request failed: {e}"
            st.error(answer)
        if show_ctx:
            with st.expander("Retrieved context"):
                for c, s in results:
                    st.markdown(f"**{c['title']}** ({c['type']}, score {s:.2f})")
                    st.text(c["text"])

    st.session_state.messages.append({"role": "assistant", "content": answer})