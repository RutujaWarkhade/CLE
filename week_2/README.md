# Context-Aware Investment Research Assistant

Upload a mutual-fund holdings PDF and ask questions about it in plain English. The assistant answers from the document
(who holds what) and pairs it with live market data (stock prices from Yahoo Finance, fund returns from AMFI NAVs).
Every answer shows where each number came from, and an optional LLM can only rephrase facts it was given, never invent them.

> Informational research tool, not investment advice. Prices and NAVs come from third-party sources and may be delayed.

## What you can ask

| Question | What happens |
|---|---|
| *Does SBI hold Infosys?* / *Which fund houses hold Eternal?* | Answered from the PDF only |
| *1 year return of Zomato* / *Yearly performance of Reliance Industries* | PDF facts plus stock-price returns |
| *Paytm price today* | Last price, day range and change (delayed about 15 minutes) |
| *Quant fund 1y return* | Per-scheme NAV returns of one fund house |
| *Which fund house gave the most return last week?* | Fund-house leaderboard from mutual-fund NAVs |
| *What is the best weekly return we can get?* | Best individual schemes by NAV return |
| *Best stock last week* | Best-performing companies in the document |
| *Compare holdings-based returns across all fund houses* | Uses the stock prices of each fund's holdings instead of NAVs |

It also handles typos (*infosis*), aliases (*Zomato* = Eternal, *Paytm* = One 97 Communications), and ambiguous names
(*HDFC*, *SBI*, *Tata*): it asks which one you mean instead of guessing. Questions like *should I buy X?* get facts, not advice.

## Architecture

![Architecture diagram](https://raw.githubusercontent.com/RutujaWarkhade/CLE/main/week_2/Architecture%20Diagram/architecture.svg)

**Request flow**

1. **Understand** (`assistant.py`): finds fund houses and companies in the question (aliases, typos, ambiguity), plus the intent, period (1W, 1Y, YTD, yearly…) and ranking (best / worst).
2. **Retrieve** (`documents.py`): looks up the matching holdings in a ChromaDB vector store built from the PDF.
3. **Fetch facts** (`data.py`): gets stock prices (Yahoo Finance) or fund NAVs (AMFI scheme list plus mfapi.in history) through a shared, cached, retrying service.
4. **Answer** (`assistant.py`): every fact gets a tag (`[DOC-1]`, `[MKT-2]`). With a Groq key, an LLM phrases the answer; a guardrail then checks that every sentence cites a known tag, every number exists in the facts, and there is no advice or prediction language. If any check fails, the app silently falls back to a deterministic template answer.

**Design choices worth knowing**

- One `MarketService` and one `NavService` are shared by all browser sessions, so the second user asking the same question is served from cache.
- Stock history for ~150 tickers is fetched in a few batched requests, not one call per stock.
- If a live fetch fails, the last cached copy is shown and clearly marked as stale. Nothing is ever invented.
- A fund house's NAV return is the equal-weighted average of its Direct-Plan, Growth-option **equity** schemes (the PDF has no portfolio weights).

## Project structure

```
investment-research-assistant/
├── app.py              Streamlit UI: upload, chat, compare, data, monitoring tabs
├── assistant.py        Question understanding, retrieval, guardrails, answer building
├── data.py             Stock prices (Yahoo) and mutual-fund NAVs (AMFI / mfapi.in), caching, return maths
├── documents.py        PDF parsing, chunking, embeddings, ChromaDB vector store
├── common.py           Settings (.env), JSON logging, metrics, text normalisation
├── sample_holdings.pdf Example input document
├── requirements.txt    Python dependencies
├── Architecture Diagram/architecture.svg
├── data/               Created at runtime: parsed documents, ChromaDB, caches
└── logs/app.log        Created at runtime: JSON log lines
```

## Setup

Requires Python 3.10 or newer.

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

(On macOS / Linux use `source venv/bin/activate`.)

Open http://localhost:8501, then either upload a holdings PDF or press **Load the sample PDF** in the sidebar.

### PDF format

The PDF must contain selectable text (scanned PDFs need OCR and are not supported). Each fund house is a heading
followed by a numbered list, normally 25 holdings:

```
Parag Parikh (PPFAS)
1. HDFC Bank
2. Reliance Industries
...
```

Problems (a missing heading, a list that is not 25 long, duplicate names) are shown as warnings after upload.

## Configuration

Create a `.env` file next to `app.py`. Everything is optional.

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | empty | Enables LLM phrasing. Without it answers use deterministic templates |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model name |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Used only if `sentence-transformers` is installed; otherwise a built-in hashing embedder is used |
| `DATA_DIR`, `LOG_DIR` | `./data`, `./logs` | Where caches and logs are stored |
| `INTRADAY_TTL_SECONDS` | 60 | Live-price cache lifetime |
| `HISTORY_TTL_SECONDS` | 21600 | Stock-history cache lifetime (6 h) |
| `NAV_TTL_SECONDS` / `AMFI_TTL_SECONDS` | 10800 / 43200 | NAV and scheme-list cache lifetimes |
| `NEGATIVE_TTL_SECONDS` | 300 | How long a "no data" result is remembered |
| `BATCH_SIZE` | 40 | Tickers per Yahoo request |
| `NAV_WORKERS` | 8 | Parallel mfapi.in requests |
| `MAX_SCHEMES_PER_FUND` | 0 | Cap schemes per fund house (0 = all) |
| `MAX_COMPANIES_PER_QUERY` | 5 | Limit on companies processed in one question |

## Monitoring and logs

The **Monitoring** tab shows query count, API calls, cache-hit ratio and guardrail triggers, and the most recent log lines.
Everything is also written as JSON lines to `logs/app.log` (query, intent, latency, API failures, guardrail rejections).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `AMFI scheme list contained no Direct-Growth equity schemes` | AMFI returned something other than the NAV file. Delete `data/amfi_navall.txt` and restart. The app tries two AMFI hosts and the error text now shows what came back |
| `llm_failure` in the log | The Groq call failed. Open `logs/app.log`, find `llm_failure` and read its `error` (invalid key, rate limit or wrong `GROQ_MODEL`). The app keeps working with template answers |
| `embedder_fallback` warning | `sentence-transformers` is not installed, so the lexical hashing embedder is used. Harmless for this kind of lookup |
| First NAV question takes a minute | It fetches every Direct-Growth equity scheme of every fund house once; later questions are cached |
| "No listed market ticker" | The company is unlisted, or its stock symbol could not be found |

## Known limitations

- Holdings are a single snapshot of each fund's top disclosed positions with no weights, so holdings-based returns are an equal-weighted proxy and apply today's holdings to past periods (look-ahead bias). NAV-based returns are the better measure of what investors earned.
- Stocks are NSE symbols (`.NS`) via Yahoo Finance; NAV data covers Direct-Plan Growth equity schemes only.
- Short windows (a week is about 5 trading days) are noisy, and rankings describe the past only.
