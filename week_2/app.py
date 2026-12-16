"""Streamlit UI: upload a holdings PDF -> ingest -> chat / compare fund houses / inspect data / monitor.

Run:  streamlit run app.py

This file only wires widgets to the real logic:
  documents.py  PDF parsing + vector store (the knowledge base)
  data.py       stock prices (Yahoo Finance) and mutual-fund NAVs (AMFI / mfapi.in)
  assistant.py  question understanding, retrieval, guardrails, answers
  common.py     settings, logging, metrics
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

import common
from assistant import Assistant, llm_available
from common import metrics, setup_logging
from data import MarketService, NavService, TickerResolver
from documents import VectorStore, file_hash, ingest_pdf, list_docs, load_doc, save_doc

setup_logging()
st.set_page_config(page_title="Investment Research Assistant", page_icon="📈", layout="wide")


# ---------------------------------------------------------------- shared objects and helpers
@st.cache_resource
def services():
    """Created once and shared by every browser session -> one stock-data cache and one NAV cache for all users."""
    return VectorStore(), MarketService(), TickerResolver(), NavService()


@st.cache_resource
def get_assistant(doc_id: str) -> Assistant:
    store, market, tickers, nav = services()
    doc = load_doc(doc_id)
    store.index(doc)  # no-op if already embedded
    return Assistant(doc, store, market, tickers, nav=nav)


def ingest(data: bytes, name: str) -> str | None:
    """Parse + embed a PDF. Returns the new doc_id, or None (after showing the error) if it could not be processed."""
    store = services()[0]
    try:
        with st.spinner("Extracting, cleaning and embedding…"):
            doc = ingest_pdf(data, name)
            save_doc(doc, data)
            store.index(doc)
    except Exception as exc:
        st.sidebar.error(f"Could not process PDF: {exc}")
        return None
    st.sidebar.success(f"Indexed {len(doc.funds())} fund houses / {len(doc.holdings)} holdings")
    for w in doc.warnings:
        st.sidebar.warning(w)
    return doc.doc_id


def switch_doc(doc_id: str) -> None:
    """Make `doc_id` the active document and start a fresh conversation."""
    st.session_state.doc_id = doc_id
    st.session_state.messages, st.session_state.pending = [], None


def show_table(df: pd.DataFrame, container=st) -> None:
    container.dataframe(df, width="stretch", hide_index=True)


def show_tables(tables: dict[str, pd.DataFrame], expanded: bool) -> None:
    for title, df in tables.items():
        with st.expander(title, expanded=expanded):
            show_table(df)


def nav_or_holdings(use_nav: bool, nav_call, holdings_call):
    """Run the NAV-based calculation; if NAV data is unavailable say so and use the holdings-based one instead.

    Returns (result, whether_NAV_was_used).
    """
    if use_nav:
        try:
            return nav_call(), True
        except Exception as exc:
            st.error(f"NAV data unavailable ({str(exc)[:200]}). Showing holdings-based returns instead.")
    return holdings_call(), False


# ---------------------------------------------------------------- sidebar: choose / upload a document
st.sidebar.title("📈 Research Assistant")
up = st.sidebar.file_uploader("Upload a fund-house holdings PDF", type=["pdf"])
if up is not None:
    data = up.getvalue()
    if st.session_state.get("last_upload") != file_hash(data):  # Streamlit reruns the script; ingest each file once
        st.session_state.last_upload = file_hash(data)
        new_id = ingest(data, up.name)
        if new_id:
            switch_doc(new_id)

docs = list_docs()
if not docs and common.SAMPLE_PDF.exists() and st.sidebar.button("Load the sample PDF"):
    new_id = ingest(common.SAMPLE_PDF.read_bytes(), common.SAMPLE_PDF.name)
    if new_id:
        switch_doc(new_id)
        st.rerun()
    docs = list_docs()
if docs:
    ids = [d["doc_id"] for d in docs]
    labels = {d["doc_id"]: f"{d['filename']} ({d['holdings']} holdings)" for d in docs}
    cur = st.session_state.get("doc_id", ids[0])
    choice = st.sidebar.selectbox("Active document", ids, index=ids.index(cur) if cur in ids else 0,
                                  format_func=labels.get)
    if choice != st.session_state.get("doc_id"):
        switch_doc(choice)
st.sidebar.caption(f"Answer mode: {'LLM + guardrails' if llm_available() else 'deterministic (set GROQ_API_KEY for LLM phrasing)'}")
st.sidebar.caption("Stock prices: Yahoo Finance via yfinance (NSE data may be delayed ~15 min).")
st.sidebar.caption("Fund returns: end-of-day NAV from AMFI via mfapi.in (Direct-Growth equity schemes).")

if "doc_id" not in st.session_state:
    st.title("Context-Aware Investment Research Assistant")
    st.info("Upload a holdings PDF in the sidebar (or load the sample) to begin.")
    st.stop()

bot = get_assistant(st.session_state.doc_id)
st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending", None)  # a clarifying question waiting for the user's answer
tab_chat, tab_cmp, tab_data, tab_mon = st.tabs(["💬 Chat", "📊 Compare fund houses", "🗂 Document data", "🩺 Monitoring"])

# ---------------------------------------------------------------- chat
with tab_chat:
    st.caption("Ask about a company or fund house, e.g. “1 year return of Zomato”, “Does SBI hold Infosys?”, “Paytm price today”, "
               "“Which fund house gave the most return last week?”, “What is the best weekly return we can get?”.")
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            show_tables(m.get("tables", {}), expanded=False)
            if m.get("sources"):
                with st.expander("Sources & trace"):
                    st.json({"sources": m["sources"], "trace": m.get("trace", {})})
    if prompt := st.chat_input("Ask a question…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving data (the first NAV question fetches many schemes and can take a minute; later ones are cached)…"):
                ans = bot.ask(prompt, st.session_state.pending)
            st.markdown(ans.text)
            show_tables(ans.tables, expanded=True)
        st.session_state.pending = ans.pending if ans.clarification else None
        st.session_state.messages.append({"role": "assistant", "content": ans.text, "tables": ans.tables,
                                          "sources": ans.sources, "trace": ans.trace})

# ---------------------------------------------------------------- compare fund houses
with tab_cmp:
    c1, c2 = st.columns([1, 3])
    basis = c1.radio("Basis", ["NAV return (mutual-fund schemes)", "Holdings-based (stock prices)"])
    use_nav = basis.startswith("NAV")
    period = c1.selectbox("Period", ["1W", "1M", "3M", "6M", "1Y", "3Y", "5Y", "YTD", "YEARLY"], index=4)
    chosen = c1.multiselect("Fund houses (blank = all)", list(bot.doc.funds()))
    if c1.button("Compare returns", type="primary"):
        with st.spinner("Fetching shared data (parallel + cached)…"):
            (df, notes), was_nav = nav_or_holdings(use_nav, lambda: bot.compare_funds_nav(period, chosen or None),
                                                   lambda: bot.compare_funds(period, chosen or None))
        st.session_state.cmp = (df, notes, period, was_nav)  # kept so the table survives Streamlit reruns
    if "cmp" in st.session_state:
        df, notes, p, was_nav = st.session_state.cmp
        col = "Avg NAV return %" if was_nav else "Avg return %"
        c2.subheader(f"{'NAV-based' if was_nav else 'Holdings-based'} returns — {p}")
        show_table(df, c2)
        if p != "YEARLY" and col in df.columns and df[col].notna().any():
            c2.bar_chart(df.set_index("Fund house")[col])
        for n in notes:
            c2.caption("⚠️ " + n)

    fund = st.selectbox("Drill into one fund house", list(bot.doc.funds()))
    if st.button("Show per-scheme / per-holding returns") and period != "YEARLY":
        (dfh, agg, _), _ = nav_or_holdings(use_nav, lambda: bot.nav.fund_schemes(fund, period),
                                           lambda: bot.fund_returns(fund, period))
        show_table(dfh)
        st.caption(f"Coverage {agg['n']}/{agg['total']} · equal-weighted avg {agg['avg']}%")

# ---------------------------------------------------------------- extracted document data
with tab_data:
    show_table(pd.DataFrame([{"Fund house": h.fund, "Rank": h.rank, "Company": h.company, "Page": h.page}
                             for h in bot.doc.holdings]))
    st.download_button("Download extracted data (JSON)", bot.doc.to_json(), file_name="holdings.json", mime="application/json")
    for w in bot.doc.warnings:
        st.warning(w)

# ---------------------------------------------------------------- monitoring (counters, latency, recent log lines)
with tab_mon:
    snap = metrics.snapshot()
    c = snap["counters"]
    a, b, d, e = st.columns(4)
    a.metric("Queries", c.get("queries", 0))
    b.metric("API calls", c.get("api_calls", 0))
    d.metric("Cache hit ratio", f"{100 * c['cache_hit_ratio']:.0f}%" if c.get("cache_hit_ratio") is not None else "—")
    e.metric("Guardrail triggers", c.get("guardrail_trigger", 0))
    st.json(snap)
    log_file = common.LOG_DIR / "app.log"
    if log_file.exists():
        st.caption(f"Recent log events ({log_file})")
        st.code("\n".join(log_file.read_text(encoding="utf-8").splitlines()[-25:]), language="json")