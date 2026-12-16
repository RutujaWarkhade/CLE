"""
Backend for the Mutual Fund Holdings RAG chatbot.
No Streamlit code here: PDF parsing, chunking, embeddings, retrieval, Groq generation.
"""
import io
import os
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np
from dotenv import load_dotenv
from pypdf import PdfReader

# Load GROQ_API_KEY from the .env file next to this script
load_dotenv(Path(__file__).parent / ".env")

DEFAULT_PDF = Path(__file__).parent / "data" / "mutual_fund_holdings.pdf"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # runs on ONNX via fastembed (no PyTorch needed)
TOP_K = 8  # chunks retrieved per question
# Groq retired llama-3.3-70b-versatile and llama-3.1-8b-instant; these are the replacements.
# Check https://console.groq.com/docs/models for the current list if a model returns 404.
GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]
ITEM_RE = re.compile(r"^(\d+)\.\s+(.+)$")

SYSTEM_PROMPT = """You are an assistant that answers questions about Indian mutual fund \
equity holdings using ONLY the context provided below.

Rules:
- The source lists HOLDINGS (top 25 per fund house, October 2026), not monthly purchases \
or sales. Never describe a holding as a "buy" or "recent purchase".
- Rank 1 means the largest reported holding by value in that fund house's list.
- Only the top 25 holdings per fund house are disclosed, so if a stock is not listed for a \
fund house, say it is not in that fund's top 25 - not that the fund doesn't own it.
- If the answer is not in the context, say you can't find it in the document. Do not guess \
or use outside knowledge.
- For counting or comparison questions, list the items so the user can verify them.
- Be concise and use bullet points or a small table where it helps."""


def get_api_key() -> str:
    """Groq API key from the .env file (or the environment). Empty string if missing."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    return "" if key.startswith("gsk_your_key") else key


# ----------------------------------------------------------------------------
# 1. Parse the PDF
# ----------------------------------------------------------------------------
def clean_name(name: str) -> str:
    return name.replace("L&T;", "L&T").strip()


def parse_pdf(pdf_bytes: bytes) -> dict[str, list[str]]:
    """Return {fund_house: [holding_rank1, holding_rank2, ...]}."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    funds: dict[str, list[str]] = {}
    for page in reader.pages:
        lines = [l.strip() for l in (page.extract_text() or "").splitlines() if l.strip()]
        name, holdings = None, []
        for i, line in enumerate(lines):
            m = ITEM_RE.match(line)
            if not m:
                continue
            if name is None and i > 0:
                name = lines[i - 1]  # fund-house heading sits right above "1."
            holdings.append(clean_name(m.group(2)))
        if name and holdings:
            funds[name] = holdings
    return funds


# ----------------------------------------------------------------------------
# 2. Build chunks
# ----------------------------------------------------------------------------
def build_chunks(funds: dict[str, list[str]]) -> list[dict]:
    chunks = [{
        "type": "overview",
        "title": "Document overview",
        "text": (
            "Document overview: Top 25 disclosed equity holdings by Indian mutual fund house, "
            "October 2026 (AMC monthly portfolio disclosures). This lists holdings, not monthly "
            "purchases. Fund houses covered: " + ", ".join(funds) + "."
        ),
    }]

    stock_map = defaultdict(list)
    for fund, holdings in funds.items():
        body = "\n".join(f"{i}. {h}" for i, h in enumerate(holdings, 1))
        chunks.append({
            "type": "fund",
            "title": fund,
            "text": f"{fund} - top {len(holdings)} equity holdings (Oct 2026), ranked by holding value:\n{body}",
        })
        for rank, h in enumerate(holdings, 1):
            stock_map[h].append((fund, rank))

    # Reverse index: one chunk per stock, so cross-fund questions work
    for stock, entries in stock_map.items():
        listing = "; ".join(f"{f} (rank {r})" for f, r in entries)
        chunks.append({
            "type": "stock",
            "title": stock,
            "text": f"{stock} appears in the top 25 holdings of {len(entries)} fund house(s): {listing}.",
        })

    ranked = sorted(stock_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    top = "\n".join(f"- {s}: held by {len(e)} fund houses" for s, e in ranked[:25])
    chunks.append({
        "type": "summary",
        "title": "Most commonly held stocks",
        "text": "Most commonly held stocks across all fund houses (by number of fund houses "
                "listing them in their top 25):\n" + top,
    })
    return chunks


# ----------------------------------------------------------------------------
# 3. Embeddings + retrieval
# ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=EMBED_MODEL)


def _normalize(vectors) -> np.ndarray:
    arr = np.asarray(list(vectors), dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def _aliases(chunk: dict) -> set[str]:
    """Lower-case names a user might type for a fund or stock chunk."""
    if chunk["type"] not in ("fund", "stock"):
        return set()
    title = chunk["title"]
    names = {title.lower(), re.sub(r"\s*\(.*?\)", "", title).strip().lower()}
    names.update(m.lower() for m in re.findall(r"\((.*?)\)", title))  # e.g. Paytm, IndiGo, PPFAS
    return {n for n in names if n}


class RAGIndex:
    """Holds parsed funds, chunks and their vectors.

    EMBED_BACKEND in .env:
      - "tfidf"     (default) instant, no model download; character n-gram TF-IDF
      - "fastembed" neural embeddings; downloads a ~66 MB model once, then cached
    """

    def __init__(self, pdf_bytes: bytes):
        self.backend = os.getenv("EMBED_BACKEND", "tfidf").strip().lower()
        self.funds = parse_pdf(pdf_bytes)
        self.chunks = build_chunks(self.funds)
        if not self.funds:
            return
        self._aliases = [_aliases(c) for c in self.chunks]
        texts = [c["text"] for c in self.chunks]
        if self.backend == "fastembed":
            self.vectors = _normalize(get_embedder().embed(texts))
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._tfidf = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, lowercase=True
            )
            self.vectors = self._tfidf.fit_transform(texts).toarray()  # rows are L2-normalised

    def _embed_query(self, query: str) -> np.ndarray:
        if self.backend == "fastembed":
            return _normalize(get_embedder().query_embed([query]))[0]
        return self._tfidf.transform([query]).toarray()[0]

    def retrieve(self, query: str, k: int = TOP_K) -> list[tuple[dict, float]]:
        scores = self.vectors @ self._embed_query(query)
        # Hybrid boost: if the question names a fund house or stock, make sure its chunk is retrieved
        q = query.lower()
        for i, names in enumerate(self._aliases):
            if any(re.search(rf"\b{re.escape(n)}\b", q) for n in names):
                scores[i] += 1.0
        idx = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in idx]


def build_search_query(question: str, history: list[dict]) -> str:
    """Prepend the previous user turn so follow-ups like 'and Nippon?' still retrieve well."""
    prev = [m["content"] for m in history if m["role"] == "user"]
    return f"{prev[-1]} {question}" if prev else question


def format_context(results: list[tuple[dict, float]]) -> str:
    return "\n\n".join(c["text"] for c, _ in results)


# ----------------------------------------------------------------------------
# 4. Groq generation
# ----------------------------------------------------------------------------
def stream_answer(
    api_key: str, model: str, question: str, context: str, history: list[dict]
) -> Iterator[str]:
    from groq import Groq

    client = Groq(api_key=api_key)
    messages = [{"role": "system", "content": SYSTEM_PROMPT + "\n\nCONTEXT:\n" + context}]
    messages += history[-6:]  # last few turns for follow-ups
    messages.append({"role": "user", "content": question})
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.1,
        stream=True,
        extra_body={"reasoning_effort": "low"},  # gpt-oss models: faster answers
    )
    for event in stream:
        delta = event.choices[0].delta.content
        if delta:
            yield delta