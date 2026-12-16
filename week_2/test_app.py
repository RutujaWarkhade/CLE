"""All tests in one file. Run:  pytest -q      (no network or API keys needed: prices, AMFI and NAVs are faked)

Sections: ingestion | question understanding | answers (RAG) | API failures | caching | guardrails | NAV answers |
          AMFI download hardening | shared helpers | evaluation set
"""
import numpy as np
import pandas as pd
import pytest

import common
from assistant import Assistant, EntityResolver, validate_draft
from common import metrics
from data import (MarketService, NavProvider, NavService, ProviderError, RateLimited, TickerResolver, amc_matches,
                  extremes, is_direct_growth_equity, parse_amfi, yearly_averages)
from documents import HashingEmbedder, VectorStore, ingest_pdf

SAMPLE = common.SAMPLE_PDF


# ============================================================================ fakes + fixtures
class FakeProvider:
    """Deterministic synthetic stock prices; counts calls; can be told to fail."""

    def __init__(self):
        self.daily_calls, self.intraday_calls = [], []
        self.fail: Exception | None = None
        self.missing: set[str] = set()

    def daily(self, tickers):
        self.daily_calls.append(list(tickers))
        if self.fail:
            raise self.fail
        idx = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=2600)
        out = {}
        for t in tickers:
            if t in self.missing:
                out[t] = pd.Series(dtype=float)
                continue
            seed = sum(map(ord, t))
            out[t] = pd.Series(100 + np.arange(len(idx)) * (seed % 7 + 1) / 50, index=idx)
        return out

    def intraday(self, ticker):
        self.intraday_calls.append(ticker)
        if self.fail:
            raise self.fail
        idx = pd.date_range(end=pd.Timestamp.now(tz="Asia/Kolkata"), periods=12, freq="5min")
        bars = pd.DataFrame({"Open": 100.0, "High": 105.0, "Low": 99.0, "Close": np.linspace(100, 104, 12), "Volume": 10}, index=idx)
        daily = pd.Series([98.0, 99.0], index=pd.to_datetime([idx[0].date() - pd.Timedelta(days=2), idx[0].date() - pd.Timedelta(days=1)]))
        return {"bars": bars, "daily": daily}


class FakeNavProvider:
    """AMFI text is generated from the document's own fund houses; NAV growth differs per fund so ranks are deterministic."""

    def __init__(self, doc):
        self.funds, self.codes, self.hist_calls, self.fail_amfi = list(doc.funds()), {}, [], False
        lines, code = ["Scheme Code;ISIN Div Payout/ISIN Growth;ISIN Div Reinvestment;Scheme Name;Net Asset Value;Date", ""], 1000
        for f in self.funds:
            base = f.split(" (")[0]
            lines += ["Open Ended Schemes(Equity Scheme - Large Cap Fund)", "", f"{base} Mutual Fund", ""]
            for k, nm in enumerate(["Large Cap", "Flexi Cap"]):
                for plan in ["Direct Plan - Growth Option", "Direct Plan - IDCW", "Regular Plan - Growth"]:
                    lines.append(f"{code};X;Y;{base} {nm} Fund - {plan};100;01-Jan-2026")
                    if plan.startswith("Direct Plan - Growth"):
                        self.codes[code] = (f, k)
                    code += 1
            lines.append("")
        self.text = "\n".join(lines)

    def amfi_text(self):
        if self.fail_amfi:
            raise RuntimeError("amfi down")
        return self.text

    def history(self, code):
        self.hist_calls.append(code)
        f, k = self.codes[code]
        idx = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=400)
        return pd.Series(100 + np.arange(400) * (self.funds.index(f) + 1 + k) / 20, index=idx)


@pytest.fixture(scope="session")
def doc():
    return ingest_pdf(SAMPLE.read_bytes(), "sample.pdf")


@pytest.fixture()
def provider():
    return FakeProvider()


@pytest.fixture()
def market(provider):
    return MarketService(provider, sleep=lambda s: None)


@pytest.fixture()
def assistant(doc, market, tmp_path):
    """Stock-price assistant (no NAV service attached -> fund-level answers use the holdings proxy)."""
    metrics.reset()
    store = VectorStore(path=tmp_path / "chroma", embedder=HashingEmbedder())
    store.index(doc)
    return Assistant(doc, store, market, TickerResolver(cache_path=tmp_path / "tc.json", auto_lookup=False), use_llm=False)


@pytest.fixture()
def nav_setup(doc, assistant, tmp_path):
    """Same assistant, but with a fake NAV service attached."""
    fp = FakeNavProvider(doc)
    nav = NavService(fp, sleep=lambda s: None, cache_file=tmp_path / "amfi.txt")
    assistant.nav = nav
    return assistant, fp, nav


# ============================================================================ ingestion
def test_ingestion_structure(doc):
    funds = doc.funds()
    assert len(funds) == 11 and all(len(v) == 25 for v in funds.values())
    assert not doc.warnings
    names = [h.company for h in doc.holdings]
    assert "L&T Finance" in names and "L&T; Finance" not in names  # extraction artefact cleaned
    paytm = next(h for h in doc.holdings if "Paytm" in h.company)
    assert paytm.base_name == "One 97 Communications" and paytm.aliases == ["Paytm"]


# ============================================================================ question understanding
@pytest.mark.parametrize("q,intent,company", [
    ("What is the 1 year return of Infosys?", "performance", "infosys"),
    ("Zomato share price today", "intraday", "eternal"),
    ("how is infosis doing over 6 months", "performance", "infosys"),
    ("Paytm yearly performance", "performance", "one 97 communications"),
    ("Does SBI hold Infosys?", "holdings", "infosys"),
])
def test_understanding(doc, q, intent, company):
    u = EntityResolver(doc).understand(q)
    assert u.intent == intent and company in u.companies and not u.ambiguity


@pytest.mark.parametrize("q,intent,period,rank", [
    ("Which fundhouse gave the most return last week?", "compare_funds", "1W", "best"),
    ("Which fund house gave the highest return in the past week", "compare_funds", "1W", "best"),
    ("What is the best weekly return that we can get?", "top_schemes", "1W", "best"),
    ("worst performing fund house last month", "compare_funds", "1M", "worst"),
    ("best stock last week", "top_holdings", "1W", "best"),
    ("fund house yearly returns", "compare_funds", "YEARLY", None),
])
def test_ranking_questions(doc, q, intent, period, rank):
    u = EntityResolver(doc).understand(q)
    assert (u.intent, u.period, u.rank) == (intent, period, rank) and not u.ambiguity


@pytest.mark.parametrize("q", ["SBI return last year", "HDFC returns", "Tata returns", "Bajaj price"])
def test_ambiguous_queries_ask_for_clarification(assistant, q):
    a = assistant.ask(q)
    assert a.clarification and a.pending is not None and "?" in a.text


def test_clarification_followup_keeps_intent_and_period(assistant):
    a1 = assistant.ask("SBI return last year")
    a2 = assistant.ask("State Bank of India", a1.pending)
    assert not a2.clarification and "1-year price return" in a2.text and "SBIN.NS" in a2.text


def test_unknown_company_not_guessed(assistant):
    a = assistant.ask("What is the price of Tesla today?")
    assert a.clarification and "couldn't match" in a.text
    assert assistant.market.provider.intraday_calls == []  # no API call for out-of-scope company


# ============================================================================ answers (RAG)
def test_fund_holding_membership(assistant):
    a = assistant.ask("Does SBI hold Infosys?")
    assert "holding #8" in a.text and "[DOC-" in a.text
    assert "NOT among" in assistant.ask("Does Quant hold Infosys?").text


def test_which_funds_hold_company(assistant):
    a = assistant.ask("Which fund houses hold Eternal?")
    assert "Motilal Oswal" in a.text and "Kotak Mahindra" in a.text


def test_return_answer_labels_sources_and_units(assistant):
    a = assistant.ask("1 year return of Reliance Industries")
    assert "From the uploaded document" in a.text and "Market data (Yahoo Finance" in a.text
    assert "RELIANCE.NS" in a.text and "%" in a.text and "not investment advice" in a.text


def test_intraday_discloses_delay(assistant):
    a = assistant.ask("Infosys price now")
    assert "delayed" in a.text or "last available session" in a.text


def test_advice_requests_are_deflected(assistant):
    assert "can't tell you whether to buy" in assistant.ask("Should I buy Infosys? 1 year return").text


# ============================================================================ API failure handling
def test_rate_limit_is_disclosed_not_fabricated(assistant, provider):
    provider.fail = RateLimited("429 Too Many Requests")
    a = assistant.ask("1 year return of Infosys")
    assert "unavailable" in a.text and "rate limited" in a.text
    assert metrics.snapshot()["counters"]["api_rate_limited"] >= 1


def test_provider_error_and_missing_data(assistant, provider):
    provider.missing.add("INFY.NS")
    a = assistant.ask("3 year return of Infosys")
    assert "Historical data unavailable" in a.text and "No price history" in a.text
    provider.fail = ProviderError("boom")
    assert "unavailable" in assistant.ask("Eternal price today").text


def test_stale_data_served_when_refresh_fails(assistant, provider):
    assistant.market.history_ttl = 0  # expire immediately
    assistant.ask("1 year return of Infosys")
    provider.fail = ProviderError("down")
    assert "previously cached" in assistant.ask("1 year return of Infosys").text


def test_unlisted_company_has_no_fabricated_price(assistant):
    a = assistant.ask("Jio Platforms price today")
    assert "No listed market ticker" in a.text and "₹" not in a.text


def test_recent_listing_insufficient_history(assistant, provider):
    orig = provider.daily
    provider.daily = lambda t: {k: v.iloc[-200:] for k, v in orig(t).items()}
    assert "Cannot compute" in assistant.ask("5 year return of Infosys").text


# ============================================================================ caching / API optimisation
def test_shared_cache_across_queries_and_batching(assistant, provider):
    assistant.ask("Compare holdings-based returns across all fund houses")
    n_calls = len(provider.daily_calls)
    assert n_calls <= 5  # ~150 unique tickers fetched in a few batches, not 11*25 calls
    fetched = [t for c in provider.daily_calls for t in c]
    assert len(fetched) == len(set(fetched))  # shared stocks fetched once
    assistant.ask("Compare holdings-based returns across all fund houses")
    assistant.ask("1 year return of HDFC Bank")
    assert len(provider.daily_calls) == n_calls  # fully served from cache
    assert metrics.snapshot()["counters"]["cache_hit"] > 100


def test_intraday_cache_ttl(assistant, provider):
    assistant.ask("Infosys price today")
    assistant.ask("Infosys price today")
    assert provider.intraday_calls.count("INFY.NS") == 1


def test_compare_funds_table_holdings_proxy(assistant):
    a = assistant.ask("Compare 1 year returns across all fund houses")  # no NAV service attached -> proxy
    df = next(iter(a.tables.values()))
    assert len(df) == 11 and "Avg return %" in df.columns and "proxy" in a.text
    assert assistant.ask("yearly returns of all fund houses").tables


def test_best_stock_leaderboard(assistant):
    a = assistant.ask("best stock last week")
    t = next(iter(a.tables.values()))
    assert t["Return %"].is_monotonic_decreasing and "not a forecast" in a.text


# ============================================================================ guardrails
def test_guardrail_rejects_invented_numbers():
    facts = "Infosys 1-year price return: +12.34% (₹100 to ₹112.34) [MKT-1]"
    assert validate_draft("Infosys returned +12.34% [MKT-1].", {"MKT-1"}, facts)[0]
    assert not validate_draft("Infosys returned 15.2% [MKT-1].", {"MKT-1"}, facts)[0]
    assert not validate_draft("Infosys returned +12.34%.", {"MKT-1"}, facts)[0]  # no citation
    assert not validate_draft("Infosys rose [MKT-9].", {"MKT-1"}, facts)[0]  # unknown source
    assert not validate_draft("You should buy it [MKT-1].", {"MKT-1"}, facts)[0]


def _assistant(doc, market, tmp_path, tag, **kw):
    store = VectorStore(path=tmp_path / tag, embedder=HashingEmbedder())
    store.index(doc)
    return Assistant(doc, store, market, TickerResolver(cache_path=tmp_path / f"{tag}.json", auto_lookup=False), **kw)


def test_hallucinating_llm_falls_back_to_template(doc, market, tmp_path):
    bad = _assistant(doc, market, tmp_path, "c2", llm=lambda q, f: "Infosys is up 99.9% and you should buy [MKT-1].")
    metrics.reset()
    a = bad.ask("1 year return of Infosys")
    assert not a.used_llm and "99.9" not in a.text and metrics.snapshot()["counters"]["guardrail_trigger"] == 1


def test_good_llm_draft_is_used(doc, market, tmp_path):
    def fake(q, facts):
        return f"See the return data [{next(i for i, t in facts if i.startswith('MKT'))}]."
    a = _assistant(doc, market, tmp_path, "c3", llm=fake).ask("1 year return of Infosys")
    assert a.used_llm and "See the return data" in a.text


# ============================================================================ NAV answers (mutual-fund returns)
def test_amfi_parsing_keeps_only_direct_growth_equity(nav_setup):
    _, fp, _ = nav_setup
    keep = [s for s in parse_amfi(fp.text) if is_direct_growth_equity(s)]
    assert len(keep) == len(fp.funds) * 2 and all("IDCW" not in s.name and "Regular" not in s.name for s in keep)
    assert amc_matches("Parag Parikh (PPFAS)", "PPFAS Mutual Fund") and not amc_matches("SBI", "HDFC Mutual Fund")


@pytest.mark.parametrize("q", ["Which fundhouse gave the most return last week?", "Which fund house gave the highest return in the past week"])
def test_best_fund_house_last_week(nav_setup, q):
    bot, fp, _ = nav_setup
    a = bot.ask(q)
    assert a.trace["intent"] == "compare_funds" and a.trace["period"] == "1W" and a.trace["rank"] == "best"
    df = next(iter(a.tables.values()))
    assert len(df) == len(fp.funds) and df["Avg NAV return %"].is_monotonic_decreasing
    assert f"**{df.iloc[0]['Fund house']}** had the best 1-week NAV return" in a.text and "not investment advice" in a.text


def test_best_weekly_return_we_can_get(nav_setup):
    bot, _, _ = nav_setup
    a = bot.ask("What is the best weekly return that we can get?")
    assert a.trace["intent"] == "top_schemes" and a.trace["period"] == "1W"
    t = next(iter(a.tables.values()))
    assert t["Return %"].is_monotonic_decreasing and "not a forecast" in a.text


def test_worst_monthly_and_yearly(nav_setup):
    bot, _, _ = nav_setup
    assert "worst 1-month" in bot.ask("worst performing fund house last month").text
    a = bot.ask("fund house yearly returns")
    assert a.trace["period"] == "YEARLY" and len(next(iter(a.tables.values()))) == len(bot.doc.funds())


def test_nav_cached_across_questions(nav_setup):
    bot, fp, _ = nav_setup
    bot.ask("Which fundhouse gave the most return last week?")
    n = len(fp.hist_calls)
    assert n == len(fp.codes) and len(set(fp.hist_calls)) == n  # every scheme fetched once
    bot.ask("best weekly return we can get")
    bot.ask("worst fund house last month")
    assert len(fp.hist_calls) == n


def test_single_fund_and_holdings_basis(nav_setup):
    bot, _, _ = nav_setup
    a = bot.ask("Quant fund 1y return")
    assert a.trace["intent"] == "fund_performance" and "NAV return of Quant" in a.text
    a = bot.ask("compare holdings-based returns of fund houses")
    assert a.trace["basis"] == "holdings" and "price returns of disclosed holdings" in a.text


def test_amfi_outage_falls_back_to_holdings(nav_setup):
    bot, fp, nav = nav_setup
    fp.fail_amfi = True
    nav.cache.clear()
    a = bot.ask("Which fundhouse gave the most return last week?")
    assert "NAV data is unavailable" in a.text and a.tables


# ============================================================================ AMFI download hardening
class _Resp:
    """Minimal stand-in for requests.Response."""
    status_code = 200

    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


def test_amfi_html_page_is_rejected(monkeypatch):
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp("<html>Access denied</html>"))
    with pytest.raises(ProviderError, match="not a NAV file"):
        NavProvider().amfi_text()


def test_amfi_falls_back_to_second_host(monkeypatch):
    import requests
    good = "\n".join(["Open Ended Schemes(Equity Scheme - Large Cap Fund)", "X Mutual Fund"]
                     + [f"{i};a;b;X Fund {i} - Direct Plan - Growth Option;1;01-Jan-2026" for i in range(1, 1200)])

    def fake_get(url, **kw):
        if "portal" in url:
            raise RuntimeError("blocked")
        return _Resp(good)

    monkeypatch.setattr(requests, "get", fake_get)
    assert len(parse_amfi(NavProvider().amfi_text())) == 1199


def test_bad_amfi_list_deletes_cache_file(tmp_path):
    class BadProvider:
        def amfi_text(self):
            return "<html>nope</html>"

    cache_file = tmp_path / "amfi.txt"
    with pytest.raises(ProviderError, match="no Direct-Growth"):
        NavService(BadProvider(), sleep=lambda s: None, cache_file=cache_file).master()
    assert not cache_file.exists()  # a bad copy must never be kept as the offline fallback


# ============================================================================ shared helpers
def test_extremes_and_yearly_averages():
    rows = [{"Return %": 1.0}, {"Return %": None}, {"Return %": 5.0}]
    assert extremes(rows) == (rows[2], rows[0]) and extremes([{"Return %": None}]) == (None, None)
    idx = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=1500)
    s = pd.Series(np.linspace(100, 200, len(idx)), index=idx)
    out = yearly_averages([s, s])
    assert out and all(isinstance(v, float) for v in out.values())


# ============================================================================ evaluation set (entity / intent / ambiguity / relevance accuracy)
EVAL_SET = [
    {"q": "Which fund houses hold Meesho?", "intent": "holdings", "companies": ["meesho"], "must_contain": ["Motilal Oswal", "Invesco"]},
    {"q": "Does Mirae Asset hold Laurus Labs?", "intent": "holdings", "funds": ["Mirae Asset"], "companies": ["laurus labs"], "must_contain": ["holding #6"]},
    {"q": "Does Bandhan hold Sobha?", "intent": "holdings", "funds": ["Bandhan"], "companies": ["sobha"], "must_contain": ["holding #16"]},
    {"q": "top holdings of PPFAS", "intent": "holdings", "funds": ["Parag Parikh (PPFAS)"], "must_contain": ["Mahanagar Gas"]},
    {"q": "1 year return of Zomato", "intent": "performance", "companies": ["eternal"], "period": "1Y", "must_contain": ["ETERNAL.NS"]},
    {"q": "Paytm price today", "intent": "intraday", "companies": ["one 97 communications"], "must_contain": ["PAYTM.NS"]},
    {"q": "reliance yearly performance", "intent": "performance", "companies": ["reliance industries"], "period": "YEARLY", "must_contain": ["calendar-year"]},
    {"q": "TCS 6 month return", "intent": "performance", "companies": ["tata consultancy services"], "period": "6M", "must_contain": ["TCS.NS"]},
    {"q": "DMart 3 year return", "intent": "performance", "companies": ["avenue supermarts"], "period": "3Y", "must_contain": ["DMART.NS"]},
    {"q": "IndiGo today's price", "intent": "intraday", "companies": ["interglobe aviation"], "must_contain": ["INDIGO.NS"]},
    {"q": "infosis 1 year return", "intent": "performance", "companies": ["infosys"], "must_contain": ["INFY.NS"]},
    {"q": "L&T Finance price", "intent": "intraday", "companies": ["l and t finance"], "must_contain": ["LTF.NS"]},
    {"q": "Quant fund 1y return", "intent": "fund_performance", "funds": ["Quant"], "must_contain": ["Equal-weighted"]},
    {"q": "compare holdings-based returns across all fund houses", "intent": "compare_funds", "must_contain": ["Motilal Oswal", "Kotak Mahindra"]},
    {"q": "Which fundhouse gave the most return last week?", "intent": "compare_funds", "period": "1W", "must_contain": ["Motilal Oswal"]},
    {"q": "best stock last week", "intent": "top_holdings", "period": "1W", "must_contain": ["Return %"]},
    {"q": "SBI return last year", "ambiguous": True},
    {"q": "HDFC price", "ambiguous": True},
    {"q": "Tata returns", "ambiguous": True},
    {"q": "Bajaj 1 year return", "ambiguous": True},
    {"q": "ICICI price today", "ambiguous": True},
    {"q": "Tesla price today", "no_entity": True},
]


def test_evaluation_set(assistant):
    score = {"entity": 0, "intent": 0, "relevance": 0, "ambiguity": 0, "out_of_scope": 0}
    total = dict.fromkeys(score, 0)
    for c in EVAL_SET:
        a = assistant.ask(c["q"])
        if c.get("ambiguous"):
            total["ambiguity"] += 1
            score["ambiguity"] += a.clarification
        elif c.get("no_entity"):
            total["out_of_scope"] += 1
            score["out_of_scope"] += a.clarification and "₹" not in a.text
        else:
            t = a.trace
            total["intent"] += 1
            score["intent"] += t["intent"] == c["intent"] and (not c.get("period") or t["period"] == c["period"])
            total["entity"] += 1
            score["entity"] += set(t["companies"]) | set(t["funds"]) == set(c.get("companies", [])) | set(c.get("funds", []))
            total["relevance"] += 1
            score["relevance"] += all(s in a.text or s in " ".join(df.to_string() for df in a.tables.values()) for s in c["must_contain"])
    print("\nEvaluation:", {k: f"{score[k]}/{total[k]}" for k in score})
    assert score == total