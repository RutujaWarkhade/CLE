# Investment Research Assistant

Upload a PDF that lists the top holdings of several mutual-fund houses, then ask questions in plain English.
It answers from **the PDF** (who holds what) plus **live market data** (stock prices and mutual-fund NAVs), and always says which is which.

## Example questions
| Ask | You get |
|---|---|
| Does SBI hold Infosys? / Which fund houses hold Eternal? | Answer from the PDF, with page number |
| Zomato price today | Last price, day range, delay warning |
| 1 year return of Reliance | Stock price return (split/dividend adjusted) |
| **Which fund house gave the most return last week?** | Fund houses ranked by NAV return |
| **What is the best weekly return we can get?** | Best mutual-fund schemes over the past week (past performance only) |
| best stock last week | Best stocks among the PDF's holdings |
| Compare holdings-based returns of all fund houses | Older stock-price proxy instead of NAV |

## Run it
```bash
# 1. create a virtual environment (once)
python -m venv venv

# 2. activate it (every new terminal)
venv\Scripts\activate            # Windows (Command Prompt / PowerShell)
source venv/bin/activate         # macOS / Linux
# Git Bash on Windows: source venv/Scripts/activate
# you should now see (venv) at the start of the prompt

# 3. install packages (once)
pip install -r requirements.txt

# 4. start the app, then upload your PDF in the sidebar
streamlit run app.py

# 5. run the tests (offline: all data is faked)
pytest -q
```
To leave the environment later, run `deactivate`.

## Files (read in this order)
| File | What it does |
|---|---|
| `app.py` | Streamlit screens: chat, fund-house comparison, extracted data, monitoring |
| `assistant.py` | The brain: understands the question → fetches facts → writes the answer. Three parts: (1) question understanding, (2) guardrails + LLM, (3) orchestration and fund analytics |
| `data.py` | All outside data. Part 1: Yahoo Finance stock prices. Part 2: mutual-fund NAVs (AMFI scheme list + mfapi.in history) |
| `documents.py` | PDF → clean list of holdings → embeddings → ChromaDB search |
| `common.py` | Settings, logging, metrics |
| `tickers.json` | Company name → Yahoo ticker (edit this to fix a wrong symbol) |
| `test_app.py` | All tests |

## How an answer is built
1. `assistant.py` reads the question: which fund house / company, what period, "best" or "worst", and which intent.
2. It collects **tagged facts**: `DOC-n` from the PDF, `MKT-n` from market/NAV data, `NOTE-n` for caveats.
3. The answer is built from those facts only. If an LLM is enabled, its draft is rejected (and the plain template used) if it cites unknown sources, invents numbers, or gives buy/sell advice.
4. Ambiguous names (e.g. "HDFC", "Tata") trigger a clarifying question instead of a guess.

## Important definitions
* **Fund-house NAV return** = equal-weighted average NAV return of that house's *Direct-Plan, Growth, equity* schemes (list from AMFI).
  The PDF has holdings per fund house, not per scheme, so this is the closest meaningful definition.
* NAV is **end-of-day**: "last week" = latest NAV vs about 7 days earlier. A week is ~5 trading days, so rankings are noisy.
* The first NAV question fetches every scheme (hundreds of requests, up to ~1 minute). Results are then cached for 3 hours.
* Holdings-based returns are a **proxy** (today's holdings applied to the past); NAV returns are what investors actually earned.
* Nothing here is investment advice, and rankings never predict the future.

## Troubleshooting
* Look at `logs/app.log` (JSON lines). `amfi_loaded` = scheme list OK; `api_failure` = a data source failed.
* If AMFI or mfapi.in is down the app falls back to the holdings-based proxy and says so in the answer.
* Wrong or missing price for a company → fix its symbol in `tickers.json`.
