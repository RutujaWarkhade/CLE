# Mutual Fund Holdings RAG Chatbot

Streamlit chatbot that answers questions about the top 25 equity holdings of 11 Indian
fund houses (Oct 2026), using retrieval-augmented generation with a Groq LLM.

## Project structure
```
mf_rag_chatbot/
├── app.py            # Streamlit frontend only
├── backend.py        # PDF parsing, chunking, embeddings, retrieval, Groq calls
├── data/
│   └── mutual_fund_holdings.pdf   # the document the bot answers from
├── .env              # your GROQ_API_KEY (not committed)
├── .env.example      # template for .env
├── requirements.txt
└── README.md
```

## Setup
```bash
python -m venv venv
venv\Scripts\activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Get a free key at https://console.groq.com, then open `.env` and set it:
```
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxx
```
No quotes, no spaces around `=`. Don't share or commit `.env` (it's in `.gitignore`).

## Run
```bash
streamlit run app.py
```
Restart the app after changing `.env`. If `streamlit` is not recognised on Windows, use `python -m streamlit run app.py`.

## How it works
1. **Parse** - `pypdf` extracts each page; the heading above "1." is the fund house, numbered lines are holdings.
2. **Chunk** - one chunk per fund house, one per stock (which funds hold it and at what rank), plus an overview and a "most commonly held stocks" summary. The per-stock and summary chunks make cross-fund questions answerable.
3. **Embed / retrieve** - set `EMBED_BACKEND` in `.env`: `tfidf` (default, instant, no download) or `fastembed` (`BAAI/bge-small-en-v1.5`, neural, ONNX, one-time ~66 MB download then cached). Cosine search with NumPy. No PyTorch needed either way.
4. **Generate** - top-k chunks go into the prompt for a Groq model (default `openai/gpt-oss-120b`; the model list is `GROQ_MODELS` in `backend.py`), which is told to answer only from the context and to treat the data as holdings, not purchases.

## Sidebar options
Groq model, show retrieved context (for debugging), clear chat. The number of retrieved chunks is `TOP_K` in `backend.py`.