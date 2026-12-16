"""External data layer: stock prices (Yahoo Finance) and mutual-fund NAVs (AMFI scheme list + mfapi.in history).

Layout of this file
  1. Shared plumbing   errors, TTLCache, MarketResult, CachedFetcher (cache + retries + stale-if-error)
  2. Return maths      period / calendar-year returns that work on ANY price or NAV series
  3. Stock prices      YahooProvider, MarketService, TickerResolver
  4. Mutual-fund NAVs  AMFI parsing, NavProvider, NavService

Providers (the classes that touch the network) are injected into the services, so tests run offline with fakes.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from statistics import mean, median
from typing import Any, Iterable

import pandas as pd

import common
from common import get_logger, log_event, metrics, norm

log = get_logger("market")
nav_log = get_logger("nav")


# ============================================================================
# 1. SHARED PLUMBING
# ============================================================================
class ProviderError(Exception):
    """Any failure of an external data source."""


class RateLimited(ProviderError):
    """The source answered 429 / 'too many requests'."""


def _is_rate_limit(exc: Exception) -> bool:
    s = f"{type(exc).__name__} {exc}".lower()
    return "ratelimit" in s or "too many requests" in s or "429" in s


def error_kind(exc: Exception) -> str:
    """'rate_limited' or 'error' (rate limits are retried with a longer back-off)."""
    return "rate_limited" if isinstance(exc, RateLimited) or _is_rate_limit(exc) else "error"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class MarketResult:
    """Outcome of one fetch. `data` is a price/NAV series (or an intraday dict); `message` explains any failure."""
    ticker: str
    status: str  # ok | stale | no_data | rate_limited | error | no_ticker
    data: Any = None
    message: str = ""
    fetched_at: str | None = None
    cached: bool = False

    @property
    def ok(self) -> bool:
        return self.status in ("ok", "stale") and self.data is not None


class TTLCache:
    """Thread-safe in-memory cache with per-entry TTL and stale reads (used for stale-if-error)."""

    def __init__(self) -> None:
        self._d: dict[str, tuple[Any, float]] = {}
        self._lock = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

    def get(self, key: str):
        with self._lock:
            v = self._d.get(key)
        return v[0] if v and v[1] > time.time() else None

    def get_stale(self, key: str):
        """Return the entry even if expired."""
        with self._lock:
            v = self._d.get(key)
        return v[0] if v else None

    def set(self, key: str, value: Any, ttl: float) -> None:
        with self._lock:
            self._d[key] = (value, time.time() + ttl)

    def key_lock(self, key: str) -> threading.Lock:
        with self._lock:
            return self._key_locks[key]

    def clear(self) -> None:
        with self._lock:
            self._d.clear()


class CachedFetcher:
    """Base class of MarketService and NavService: one TTL cache, retries with back-off, stale-if-error."""

    def __init__(self, retries: int, sleep, negative_ttl: int, logger) -> None:
        self.cache = TTLCache()
        self.retries, self._sleep, self.negative_ttl, self._log = retries, sleep, negative_ttl, logger

    def _call(self, fn, label: str):
        """Run `fn`, retrying with exponential back-off (rate limits back off harder). Raises the last error."""
        last: Exception | None = None
        for attempt in range(self.retries):
            metrics.inc("api_calls")
            try:
                with metrics.timer("api_latency"):
                    return fn()
            except Exception as exc:
                last, kind = exc, error_kind(exc)
                metrics.inc(f"api_{kind}")
                log_event(self._log, "api_failure", level=30, call=label, attempt=attempt + 1, kind=kind, error=str(exc)[:200])
                if attempt < self.retries - 1:
                    self._sleep((2 if kind == "rate_limited" else 0.5) * 2 ** attempt)
        raise last  # type: ignore[misc]

    def _hit(self, key: str) -> MarketResult | None:
        """Fresh cached result (flagged `cached`), or None."""
        hit = self.cache.get(key)
        if hit is None:
            return None
        metrics.inc("cache_hit")
        return replace(hit, cached=True)

    def _single_flight(self, key: str, produce) -> MarketResult:
        """Cached result, else run `produce()` once per key even when several users ask at the same time."""
        hit = self._hit(key)
        if hit is not None:
            return hit
        with self.cache.key_lock(key):
            hit = self._hit(key)  # another thread may have filled it while we waited
            if hit is not None:
                return hit
            metrics.inc("cache_miss")
            return produce()

    def _store(self, key: str, name: str, series: pd.Series | None, ttl: float, empty_msg: str) -> MarketResult:
        """Cache a fetched series; an empty/too-short one is cached briefly as 'no_data' so dead symbols are not re-fetched."""
        if series is not None and len(series.dropna()) >= 2:
            result, life = MarketResult(name, "ok", data=series, fetched_at=_now()), ttl
        else:
            result, life = MarketResult(name, "no_data", message=empty_msg, fetched_at=_now()), self.negative_ttl
        self.cache.set(key, result, life)
        return result

    def _failure(self, key: str, name: str, exc: Exception, api: str) -> MarketResult:
        """After a failed fetch: serve the last cached copy (status 'stale') if there is one, else report the error."""
        status = error_kind(exc)
        stale = self.cache.get_stale(key)
        if stale is not None and stale.data is not None:
            metrics.inc("stale_served")
            return replace(stale, status="stale", cached=True,
                           message=f"Live fetch failed ({status}); showing previously cached data from {stale.fetched_at}.")
        return MarketResult(name, status, message=f"{api} {status.replace('_', ' ')}: {str(exc)[:120]}")


# ============================================================================
# 2. RETURN MATHS (works on a stock price series, a NAV series or intraday bars)
# ============================================================================
PERIOD_RE = re.compile(r"^(\d+)([WMY])$")  # "1W", "6M", "3Y"
UNIT_NAMES = {"W": "week", "M": "month", "Y": "year"}


def clean_close(close: pd.Series) -> pd.Series:
    """Float, tz-naive, date-normalised, de-duplicated, sorted."""
    s = close.dropna().astype(float)
    idx = pd.to_datetime(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    return s[~s.index.duplicated(keep="last")].sort_index()


def period_label(period: str) -> str:
    """'1W' -> '1-week', 'YTD' -> 'year-to-date'."""
    if period == "YTD":
        return "year-to-date"
    m = PERIOD_RE.match(period)
    return f"{int(m.group(1))}-{UNIT_NAMES[m.group(2)]}" if m else period


def period_return(close: pd.Series, period: str) -> dict:
    """Percent change between the latest value and the value `period` earlier (or the prior year-end for YTD)."""
    s = clean_close(close)
    if len(s) < 2:
        return {"ok": False, "period": period, "reason": "insufficient price history"}
    end_date, end_price = s.index[-1], float(s.iloc[-1])
    if period == "YTD":
        prev = s[s.index < pd.Timestamp(end_date.year, 1, 1)]
        if prev.empty:
            return {"ok": False, "period": period, "reason": f"history starts {s.index[0].date()}, after the start of the year"}
        base_date, base_price = prev.index[-1], float(prev.iloc[-1])
    else:
        m = PERIOD_RE.match(period)
        if not m:
            return {"ok": False, "period": period, "reason": f"unsupported period '{period}'"}
        n, unit = int(m.group(1)), m.group(2)
        off = {"W": pd.DateOffset(weeks=n), "M": pd.DateOffset(months=n), "Y": pd.DateOffset(years=n)}[unit]
        target = end_date - off
        if target < s.index[0] - pd.Timedelta(days=7):
            return {"ok": False, "period": period, "reason": f"only data since {s.index[0].date()} is available (listed recently or beyond the 10-year fetch window)"}
        base = s[s.index <= target]  # last trading day on or before the target date
        base = base if not base.empty else s.iloc[:1]
        base_date, base_price = base.index[-1], float(base.iloc[-1])
    return {"ok": True, "period": period, "start_date": str(base_date.date()), "end_date": str(end_date.date()),
            "start_price": round(base_price, 2), "end_price": round(end_price, 2),
            "pct": round((end_price / base_price - 1) * 100, 2)}


def calendar_year_returns(close: pd.Series, n_years: int = 5) -> list[dict]:
    """Return for each of the last `n_years` calendar years (the current year is year-to-date)."""
    s = clean_close(close)
    if len(s) < 2:
        return []
    last_year = s.index[-1].year
    out = []
    for y in range(last_year - n_years + 1, last_year + 1):
        base = s[s.index < pd.Timestamp(y, 1, 1)]
        cur = s[(s.index >= pd.Timestamp(y, 1, 1)) & (s.index < pd.Timestamp(y + 1, 1, 1))]
        if cur.empty:
            continue
        label = f"{y} (YTD to {cur.index[-1].date()})" if y == last_year else str(y)
        if base.empty:
            out.append({"year": y, "label": label, "ok": False, "reason": "not listed for the full prior year-end"})
            continue
        b, e = float(base.iloc[-1]), float(cur.iloc[-1])
        out.append({"year": y, "label": label, "ok": True, "start_price": round(b, 2), "end_price": round(e, 2),
                    "pct": round((e / b - 1) * 100, 2)})
    return out


def intraday_summary(bars: pd.DataFrame, daily_close: pd.Series | None, now: datetime | None = None) -> dict:
    """Last price, day range and change vs previous close for the latest session in `bars`."""
    if bars is None or bars.empty:
        return {"ok": False, "reason": "no intraday bars returned"}
    now = now or datetime.now(timezone.utc)
    sess_date = bars.index[-1].date()
    sess = bars[[d == sess_date for d in bars.index.date]]
    as_of = sess.index[-1]
    prev_close = None
    if daily_close is not None and len(daily_close):
        prior = clean_close(daily_close)
        prior = prior[prior.index < pd.Timestamp(sess_date)]
        if len(prior):
            prev_close = float(prior.iloc[-1])
    last = float(sess["Close"].iloc[-1])
    as_of_utc = as_of.tz_convert("UTC") if as_of.tzinfo else as_of.tz_localize("UTC")
    age_min = (now - as_of_utc.to_pydatetime()).total_seconds() / 60
    return {
        "ok": True, "session_date": str(sess_date), "as_of": str(as_of), "age_minutes": round(age_min, 1),
        "last": round(last, 2), "open": round(float(sess["Open"].iloc[0]), 2),
        "high": round(float(sess["High"].max()), 2), "low": round(float(sess["Low"].min()), 2),
        "prev_close": round(prev_close, 2) if prev_close else None,
        "change_pct": round((last / prev_close - 1) * 100, 2) if prev_close else None,
        "market_open_likely": age_min <= 20,
    }


def aggregate(returns: list[float | None]) -> dict:
    """Equal-weighted average / median of the non-missing returns, plus coverage counts."""
    vals = [r for r in returns if r is not None]
    if not vals:
        return {"avg": None, "median": None, "n": 0, "total": len(returns)}
    return {"avg": round(mean(vals), 2), "median": round(median(vals), 2), "n": len(vals), "total": len(returns)}


def yearly_averages(series_list: Iterable[pd.Series]) -> dict[str, float | None]:
    """{'2024': avg %, '2025': avg %, ...}: calendar-year returns of every series, averaged per year."""
    per_year: dict[str, list[float]] = {}
    for s in series_list:
        for y in calendar_year_returns(s):
            if y["ok"]:
                per_year.setdefault(str(y["year"]), []).append(y["pct"])
    return {year: aggregate(vals)["avg"] for year, vals in sorted(per_year.items())}


def extremes(rows: list[dict], key: str = "Return %") -> tuple[dict | None, dict | None]:
    """(best row, worst row) by `key`, ignoring rows without a value; (None, None) if there are none."""
    ok = [r for r in rows if r[key] is not None]
    return (max(ok, key=lambda r: r[key]), min(ok, key=lambda r: r[key])) if ok else (None, None)


# ============================================================================
# 3. STOCK PRICES (Yahoo Finance)
# ============================================================================
class YahooProvider:
    """yfinance wrapper. NSE data is typically delayed ~15 minutes."""

    def daily(self, tickers: list[str]) -> dict[str, pd.Series]:
        """10 years of adjusted daily closes for many tickers in one request."""
        import yfinance as yf

        try:
            df = yf.download(tickers, period="10y", interval="1d", auto_adjust=True, group_by="ticker",
                             threads=True, progress=False)
        except Exception as exc:
            raise (RateLimited(str(exc)) if _is_rate_limit(exc) else ProviderError(str(exc)))
        if df is None or df.empty:
            raise ProviderError("empty response from Yahoo Finance")
        out = {}
        for t in tickers:
            try:
                sub = df[t] if isinstance(df.columns, pd.MultiIndex) and t in df.columns.get_level_values(0) else df
                out[t] = sub["Close"].dropna()
            except Exception:
                out[t] = pd.Series(dtype=float)
        return out

    def intraday(self, ticker: str) -> dict:
        """5-minute bars for the latest session plus ~10 daily closes (for the previous close)."""
        import yfinance as yf

        try:
            tk = yf.Ticker(ticker)
            bars = tk.history(period="1d", interval="5m", auto_adjust=False)
            if bars is None or bars.empty:  # holiday / pre-open: use the last session in the last 5 days
                bars = tk.history(period="5d", interval="5m", auto_adjust=False)
            daily = tk.history(period="10d", interval="1d", auto_adjust=False)["Close"]
        except Exception as exc:
            raise (RateLimited(str(exc)) if _is_rate_limit(exc) else ProviderError(str(exc)))
        return {"bars": bars, "daily": daily}


class MarketService(CachedFetcher):
    """Cached, batched, retrying access to stock prices. One instance is shared by every user session."""

    def __init__(self, provider=None, intraday_ttl: int | None = None, history_ttl: int | None = None,
                 negative_ttl: int | None = None, batch_size: int | None = None, retries: int = 3, sleep=time.sleep):
        super().__init__(retries, sleep, common.NEGATIVE_TTL_SECONDS if negative_ttl is None else negative_ttl, log)
        self.provider = provider or YahooProvider()
        self.intraday_ttl = common.INTRADAY_TTL_SECONDS if intraday_ttl is None else intraday_ttl
        self.history_ttl = common.HISTORY_TTL_SECONDS if history_ttl is None else history_ttl
        self.batch_size = batch_size or common.BATCH_SIZE
        self._batch_lock = threading.Lock()

    # ---------------- daily history (batched + cached, shared by every fund house) ----------------
    def history(self, tickers: Iterable[str | None]) -> dict[str, MarketResult]:
        uniq = list(dict.fromkeys(t for t in tickers if t))
        results: dict[str, MarketResult] = {}
        missing = self._collect_hits(uniq, results)
        if missing:
            with self._batch_lock:  # single-flight: concurrent users never fetch the same batch twice
                still = self._collect_hits(missing, results, count_miss=True)  # another user may have filled the cache
                for i in range(0, len(still), self.batch_size):
                    results.update(self._fetch_history(still[i:i + self.batch_size]))
        return results

    def _collect_hits(self, tickers: list[str], results: dict, count_miss: bool = False) -> list[str]:
        """Copy cached tickers into `results`; return the ones that still need fetching."""
        missing = []
        for t in tickers:
            hit = self._hit(f"hist:{t}")
            if hit is not None:
                results[t] = hit
            else:
                missing.append(t)
                if count_miss:
                    metrics.inc("cache_miss")
        return missing

    def _fetch_history(self, chunk: list[str]) -> dict[str, MarketResult]:
        try:
            out = self._call(lambda: self.provider.daily(chunk), f"daily[{len(chunk)}]")
        except Exception as exc:
            return {t: self._failure(f"hist:{t}", t, exc, "Market-data API") for t in chunk}
        empty = "No price history returned (symbol may be wrong, delisted or newly listed)."
        return {t: self._store(f"hist:{t}", t, out.get(t), self.history_ttl, empty) for t in chunk}

    # ---------------- intraday (short TTL) ----------------
    def intraday(self, ticker: str | None) -> MarketResult:
        if not ticker:
            return MarketResult("", "no_ticker", message="No listed ticker available for this company.")
        return self._single_flight(f"intra:{ticker}", lambda: self._fetch_intraday(ticker))

    def _fetch_intraday(self, ticker: str) -> MarketResult:
        key = f"intra:{ticker}"
        try:
            out = self._call(lambda: self.provider.intraday(ticker), f"intraday[{ticker}]")
        except Exception as exc:
            return self._failure(key, ticker, exc, "Market-data API")
        bars = out.get("bars")
        if bars is None or len(bars) == 0:
            result = MarketResult(ticker, "no_data", fetched_at=_now(),
                                  message="No intraday bars returned (market closed/holiday or symbol unavailable).")
            self.cache.set(key, result, self.negative_ttl)
        else:
            result = MarketResult(ticker, "ok", data=out, fetched_at=_now())
            self.cache.set(key, result, self.intraday_ttl)
        return result


class TickerResolver:
    """Company name -> Yahoo ticker. Curated map first (tickers.json), then a cached Yahoo search for new PDFs."""

    def __init__(self, static_path=common.TICKER_FILE, cache_path=common.TICKER_CACHE_FILE, auto_lookup: bool = True):
        raw = json.loads(static_path.read_text(encoding="utf-8")) if static_path.exists() else {}
        self.curated = {norm(k): v for k, v in raw.get("tickers", {}).items()}
        self.unverified = {norm(k) for k in raw.get("unverified", [])}  # curated but flagged "check before relying"
        self.cache_path = cache_path
        self.auto = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        self.auto_lookup = auto_lookup
        self._lock = threading.Lock()

    def resolve(self, base_name: str) -> tuple[str | None, str]:
        """Returns (ticker|None, provenance) with provenance in curated|curated-unverified|auto|unavailable."""
        k = norm(base_name)
        if k in self.curated:
            t = self.curated[k]
            return (t, "curated-unverified" if k in self.unverified and t else "curated") if t else (None, "unavailable")
        with self._lock:
            if k in self.auto:
                t = self.auto[k]
                return (t, "auto") if t else (None, "unavailable")
        if not self.auto_lookup:
            return None, "unavailable"
        try:
            import yfinance as yf

            sym = None
            for q in yf.Search(base_name, max_results=8).quotes:
                if q.get("quoteType") == "EQUITY" and str(q.get("symbol", "")).endswith(".NS"):
                    sym = q["symbol"]
                    break
        except Exception as exc:
            log_event(log, "ticker_lookup_failed", level=30, company=base_name, error=str(exc)[:120])
            return None, "unavailable"  # not cached: may succeed later
        with self._lock:
            self.auto[k] = sym  # None is cached too, so unlisted companies are looked up only once
            try:
                self.cache_path.write_text(json.dumps(self.auto), encoding="utf-8")
            except OSError:
                pass
        return (sym, "auto") if sym else (None, "unavailable")


# ============================================================================
# 4. MUTUAL-FUND NAV RETURNS
#   Scheme list : AMFI NAVAll.txt -> which schemes belong to which fund house (AMC)
#   NAV history : mfapi.in        -> end-of-day NAV per scheme code
#   Definition  : a fund house's return = equal-weighted average NAV return of its Direct-Plan, Growth-option
#                 *equity* schemes. NAVs are end-of-day, so "last week" = latest NAV vs the NAV ~7 days earlier.
# ============================================================================
# AMFI serves the same file from two hosts; the portal host is tried first.
AMFI_URLS = ["https://portal.amfiindia.com/spages/NAVAll.txt",
             "https://www.amfiindia.com/spages/NAVAll.txt"]
MFAPI_URL = "https://api.mfapi.in/mf/{code}"
MIN_AMFI_ROWS = 1000  # the real file has ~15,000 scheme rows; fewer means we were served an error / block page

NAV_DEFINITION = ("NAV return = change in end-of-day NAV (AMFI data via mfapi.in), averaged equally across the fund house's "
                  "Direct-Plan Growth equity schemes. It is a scheme-based measure, not a live price.")
SHORT_WINDOW_NOTE = "Short windows (a week is only ~5 trading days) are noisy: ranks can change a lot from week to week."


@dataclass(frozen=True)
class Scheme:
    code: int
    name: str
    amc: str
    category: str

    @property
    def short(self) -> str:
        """Scheme name without the plan/option words (they are the same for every scheme we show)."""
        s = re.sub(r"\s*[-–]?\s*\b(direct plan|direct|growth option|growth plan|growth|plan|option)\b", "", self.name, flags=re.I)
        return re.sub(r"[\s\-–]+$", "", s).strip() or self.name


EQUITY_CATEGORY = re.compile(r"open ended.*equity scheme", re.I)
NOT_GROWTH = re.compile(r"idcw|dividend|bonus|payout|reinvest", re.I)
CATEGORY_LINE = re.compile(r"^(open|close|closed|interval)\s*ended", re.I)


def parse_amfi(text: str) -> list[Scheme]:
    """NAVAll.txt: 'Category' lines, then an AMC line, then 'code;isin;isin;name;nav;date' rows."""
    out: list[Scheme] = []
    category = amc = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if ";" in line:
            parts = [p.strip() for p in line.split(";")]
            if len(parts) >= 4 and parts[0].isdigit():  # skips the header row
                out.append(Scheme(int(parts[0]), parts[3], amc, category))
            continue
        if CATEGORY_LINE.match(line):
            category = line
        else:
            amc = line
    return out


def is_direct_growth_equity(s: Scheme) -> bool:
    n = s.name.lower()
    return bool(EQUITY_CATEGORY.search(s.category)) and "direct" in n and "growth" in n and not NOT_GROWTH.search(n)


def fund_keys(fund: str) -> set[str]:
    """'Parag Parikh (PPFAS)' -> {'parag parikh', 'ppfas'}"""
    base = re.sub(r"\s*\([^)]*\)", "", fund)
    return {k for k in [norm(base)] + [norm(a) for a in re.findall(r"\(([^)]+)\)", fund)] if k}


def amc_matches(fund: str, amc: str) -> bool:
    """Does the document's fund-house name refer to this AMFI AMC heading?"""
    a = norm(re.sub(r"\bmutual fund\b", "", amc, flags=re.I))
    return bool(a) and any(a == k or a.startswith(k + " ") or k.startswith(a + " ") for k in fund_keys(fund))


class NavProvider:
    """The only code that talks to AMFI / mfapi.in."""

    def amfi_text(self) -> str:
        """The AMFI scheme list. Tries each host and rejects responses that are not a real NAV file."""
        import requests

        errors = []
        for url in AMFI_URLS:
            try:
                r = requests.get(url, timeout=40, headers={"User-Agent": "Mozilla/5.0", "Accept": "text/plain,*/*"})
                r.raise_for_status()
                if len(parse_amfi(r.text)) >= MIN_AMFI_ROWS:
                    return r.text
                errors.append(f"{url}: not a NAV file (starts {r.text[:60]!r})")
            except Exception as exc:
                errors.append(f"{url}: {exc}")
        raise ProviderError("; ".join(errors)[:300])

    def history(self, code: int) -> pd.Series:
        """Full end-of-day NAV history of one scheme, oldest first."""
        import requests

        r = requests.get(MFAPI_URL.format(code=code), timeout=25)
        if r.status_code == 429:
            raise RateLimited("429 Too Many Requests")
        r.raise_for_status()
        data = [x for x in (r.json().get("data") or []) if x.get("nav") not in (None, "", "N.A.")]
        s = pd.Series([float(x["nav"]) for x in data], index=pd.to_datetime([x["date"] for x in data], format="%d-%m-%Y"))
        return s.sort_index()


class NavService(CachedFetcher):
    """Cached, parallel, fault-tolerant NAV returns per scheme and per fund house."""

    def __init__(self, provider=None, ttl: int | None = None, amfi_ttl: int | None = None, workers: int | None = None,
                 max_schemes: int | None = None, retries: int = 2, sleep=time.sleep, cache_file=None):
        super().__init__(retries, sleep, common.NEGATIVE_TTL_SECONDS, nav_log)
        self.provider = provider or NavProvider()
        self.ttl = common.NAV_TTL_SECONDS if ttl is None else ttl
        self.amfi_ttl = common.AMFI_TTL_SECONDS if amfi_ttl is None else amfi_ttl
        self.workers = workers or common.NAV_WORKERS
        self.max_schemes = common.MAX_SCHEMES_PER_FUND if max_schemes is None else max_schemes
        self.cache_file = cache_file or common.AMFI_CACHE_FILE  # last good AMFI list, used when AMFI is unreachable
        self._master_lock = threading.Lock()
        self._by_fund: dict[str, list[Scheme]] = {}

    # ---------------- scheme list ----------------
    def master(self) -> list[Scheme]:
        """All Direct-Growth equity schemes (cached)."""
        hit = self.cache.get("amfi")
        if hit is not None:
            return hit
        with self._master_lock:
            hit = self.cache.get("amfi")
            if hit is not None:
                return hit
            schemes = self._load_schemes()
            self._by_fund.clear()
            self.cache.set("amfi", schemes, self.amfi_ttl)
            log_event(nav_log, "amfi_loaded", schemes=len(schemes))
            return schemes

    def _load_schemes(self) -> list[Scheme]:
        """Download the AMFI list (keeping a copy on disk); fall back to that copy if the download fails."""
        try:
            metrics.inc("api_calls")
            text = self.provider.amfi_text()
            try:
                self.cache_file.write_text(text, encoding="utf-8")
            except OSError:
                pass
        except Exception as exc:
            log_event(nav_log, "amfi_failure", level=30, error=str(exc)[:200])
            if not self.cache_file.exists():
                raise ProviderError(f"AMFI scheme list unavailable: {str(exc)[:100]}")
            text = self.cache_file.read_text(encoding="utf-8")
        schemes = [s for s in parse_amfi(text) if is_direct_growth_equity(s)]
        if not schemes:
            log_event(nav_log, "amfi_empty", level=30, rows=len(parse_amfi(text)), sample=text[:200])
            try:
                self.cache_file.unlink()  # never keep a bad file as the offline fallback
            except OSError:
                pass
            raise ProviderError("AMFI scheme list contained no Direct-Growth equity schemes")
        return schemes

    def schemes_for(self, fund: str) -> list[Scheme]:
        master = self.master()
        if fund not in self._by_fund:
            found = sorted((s for s in master if amc_matches(fund, s.amc)), key=lambda s: s.name)
            self._by_fund[fund] = found[: self.max_schemes] if self.max_schemes else found
        return self._by_fund[fund]

    # ---------------- NAV history ----------------
    def _one(self, code: int) -> MarketResult:
        key = f"nav:{code}"
        return self._single_flight(key, lambda: self._fetch_nav(key, code))

    def _fetch_nav(self, key: str, code: int) -> MarketResult:
        try:
            series = self._call(lambda: self.provider.history(code), f"nav[{code}]")
        except Exception as exc:
            return self._failure(key, str(code), exc, "NAV API")
        return self._store(key, str(code), series, self.ttl, "No NAV history returned.")

    def history(self, codes) -> dict[int, MarketResult]:
        """NAV history for many scheme codes, fetched in parallel."""
        uniq = list(dict.fromkeys(codes))
        if not uniq:
            return {}
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            return dict(zip(uniq, ex.map(self._one, uniq)))

    def _all_hist(self, funds: list[str]) -> dict:
        return self.history(sc.code for f in funds for sc in self.schemes_for(f))

    # ---------------- analytics ----------------
    def _rows(self, funds: list[str], period: str, hist: dict) -> list[dict]:
        """One row per scheme: its return over `period`, or a note saying why there is none."""
        rows = []
        for f in funds:
            for sc in self.schemes_for(f):
                r = hist.get(sc.code)
                row = {"Fund house": f, "Scheme": sc.short, "Return %": None, "NAV date": "", "Note": ""}
                if r is None or not r.ok:
                    row["Note"] = (r.message if r else "no data")[:70]
                else:
                    p = period_return(r.data, period)
                    if p["ok"]:
                        row["Return %"], row["NAV date"] = p["pct"], p["end_date"]
                    else:
                        row["Note"] = p["reason"][:70]
                rows.append(row)
        dates = [r["NAV date"] for r in rows if r["NAV date"]]
        if dates:  # drop schemes whose NAV stopped updating (closed / merged)
            newest = pd.Timestamp(max(dates))
            for r in rows:
                if r["NAV date"] and pd.Timestamp(r["NAV date"]) < newest - pd.Timedelta(days=7):
                    r["Return %"], r["Note"] = None, f"stale NAV (last {r['NAV date']}); scheme may be closed or merged"
        return rows

    def _series(self, hist: dict, fund: str) -> list[pd.Series]:
        """NAV series of every scheme of `fund` that has data."""
        return [hist[sc.code].data for sc in self.schemes_for(fund) if hist.get(sc.code) is not None and hist[sc.code].ok]

    @staticmethod
    def _coverage_notes(funds, rows) -> list[str]:
        notes = []
        empty = [f for f in funds if not any(r["Fund house"] == f for r in rows)]
        if empty:
            notes.append("No Direct-Growth equity schemes were matched on AMFI for: " + ", ".join(empty) + ".")
        missing = sum(1 for r in rows if r["Return %"] is None)
        if missing:
            notes.append(f"{missing} of {len(rows)} schemes were excluded (no NAV history for the period, stale NAV, or API errors).")
        return notes

    def compare(self, period: str, funds: list[str]):
        """Fund-house table, sorted best first. period 'YEARLY' gives one column per calendar year instead."""
        hist = self._all_hist(funds)
        notes = [NAV_DEFINITION]
        if period == "YEARLY":
            rows = [{"Fund house": f, "Schemes": len(self.schemes_for(f)), **yearly_averages(self._series(hist, f))} for f in funds]
            return pd.DataFrame(rows), notes
        rows = self._rows(funds, period, hist)
        out = []
        for f in funds:
            fr = [r for r in rows if r["Fund house"] == f]
            agg = aggregate([r["Return %"] for r in fr])
            best, worst = extremes(fr)
            out.append({"Fund house": f, "Avg NAV return %": agg["avg"], "Median %": agg["median"],
                        "Schemes": f"{agg['n']}/{agg['total']}",
                        "Best scheme": f"{best['Scheme']} ({best['Return %']:+.2f}%)" if best else "—",
                        "Worst scheme": f"{worst['Scheme']} ({worst['Return %']:+.2f}%)" if worst else "—"})
        df = pd.DataFrame(out).sort_values("Avg NAV return %", ascending=False, na_position="last").reset_index(drop=True)
        df.insert(0, "#", range(1, len(df) + 1))
        notes += self._coverage_notes(funds, rows)
        if period.endswith("W") or period == "1M":
            notes.append(SHORT_WINDOW_NOTE)
        return df, notes

    def top_schemes(self, funds: list[str], period: str, n: int = 10, worst: bool = False):
        """Leaderboard of individual schemes (not fund houses) by NAV return."""
        rows = self._rows(funds, period, self._all_hist(funds))
        ok = [r for r in rows if r["Return %"] is not None]
        cols = ["#", "Scheme", "Fund house", "Return %", "NAV date"]
        notes = ["NAV return = change in end-of-day NAV (AMFI data via mfapi.in). Each Direct-Growth equity scheme is ranked on its own NAV."]
        notes += self._coverage_notes(funds, rows)
        if period.endswith("W") or period == "1M":
            notes.append(SHORT_WINDOW_NOTE)
        if not ok:
            return pd.DataFrame(columns=cols), notes
        df = pd.DataFrame(ok).sort_values("Return %", ascending=worst).head(n).reset_index(drop=True)
        df.insert(0, "#", range(1, len(df) + 1))
        return df[cols], notes

    def fund_schemes(self, fund: str, period: str):
        """Per-scheme returns of one fund house -> (table, aggregate incl. best/worst, notes)."""
        rows = self._rows([fund], period, self._all_hist([fund]))
        df = pd.DataFrame(rows, columns=["Fund house", "Scheme", "Return %", "NAV date", "Note"]).drop(columns=["Fund house"])
        df = df.sort_values("Return %", ascending=False, na_position="last").reset_index(drop=True)
        agg = aggregate([r["Return %"] for r in rows])
        agg["best"], agg["worst"] = extremes(rows)
        return df, agg, [NAV_DEFINITION] + self._coverage_notes([fund], rows)