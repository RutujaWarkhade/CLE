"""Shared foundation imported by every other module: settings, JSON logging, metrics and the norm() text helper.

Nothing in here imports another project module, so it can never create an import cycle.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass


# ============================================================================
# SETTINGS (environment-driven: set them in .env or the shell; every value has a default)
# ============================================================================
ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
DOC_DIR = DATA_DIR / "docs"
CHROMA_DIR = DATA_DIR / "chroma"
LOG_DIR = Path(os.getenv("LOG_DIR", ROOT / "logs"))
SAMPLE_PDF = ROOT / "sample_holdings.pdf"
TICKER_FILE = ROOT / "tickers.json"
TICKER_CACHE_FILE = DATA_DIR / "ticker_cache.json"
AMFI_CACHE_FILE = DATA_DIR / "amfi_navall.txt"  # last good copy of AMFI's scheme list (offline fallback)

# Optional LLM phrasing of answers. Without a key the app answers from deterministic templates.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Cache lifetimes / API limits (see data.py)
INTRADAY_TTL_SECONDS = int(os.getenv("INTRADAY_TTL_SECONDS", "60"))
HISTORY_TTL_SECONDS = int(os.getenv("HISTORY_TTL_SECONDS", str(6 * 3600)))
NEGATIVE_TTL_SECONDS = int(os.getenv("NEGATIVE_TTL_SECONDS", "300"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "40"))
MAX_COMPANIES_PER_QUERY = int(os.getenv("MAX_COMPANIES_PER_QUERY", "5"))

# ---- mutual-fund NAV data (AMFI scheme list + mfapi.in history) ----
NAV_TTL_SECONDS = int(os.getenv("NAV_TTL_SECONDS", str(3 * 3600)))       # NAVs change once a day
AMFI_TTL_SECONDS = int(os.getenv("AMFI_TTL_SECONDS", str(12 * 3600)))    # scheme list
NAV_WORKERS = int(os.getenv("NAV_WORKERS", "8"))                         # parallel mfapi.in requests
MAX_SCHEMES_PER_FUND = int(os.getenv("MAX_SCHEMES_PER_FUND", "0"))       # 0 = every Direct-Growth equity scheme

for _d in (UPLOAD_DIR, DOC_DIR, CHROMA_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ============================================================================
# LOGGING + METRICS
# ============================================================================
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="seconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update(getattr(record, "event", {}) or {})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def setup_logging(level: int = logging.INFO) -> None:
    """Idempotent: JSON lines to logs/app.log (rotating) + console."""
    root = logging.getLogger("ira")
    if root.handlers:
        return
    root.setLevel(level)
    fh = RotatingFileHandler(LOG_DIR / "app.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(JsonFormatter())
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(fh)
    root.addHandler(sh)
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"ira.{name}")


def log_event(logger: logging.Logger, name: str, level: int = logging.INFO, **fields) -> None:
    logger.log(level, name, extra={"event": {"event": name, **fields}})


class Metrics:
    """Thread-safe counters and latency summaries."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: Counter = Counter()
        self._timings: dict[str, deque] = defaultdict(lambda: deque(maxlen=500))

    def inc(self, name: str, n: int = 1) -> None:
        with self._lock:
            self.counters[name] += n

    def observe(self, name: str, seconds: float) -> None:
        with self._lock:
            self._timings[name].append(seconds)

    @contextmanager
    def timer(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.observe(name, time.perf_counter() - t0)

    def snapshot(self) -> dict:
        with self._lock:
            timings = {}
            for k, v in self._timings.items():
                s = sorted(v)
                timings[k] = {
                    "count": len(s),
                    "avg_ms": round(1000 * sum(s) / len(s), 1),
                    "p95_ms": round(1000 * s[min(len(s) - 1, int(0.95 * len(s)))], 1),
                }
            c = dict(self.counters)
        hits, misses = c.get("cache_hit", 0), c.get("cache_miss", 0)
        c["cache_hit_ratio"] = round(hits / (hits + misses), 3) if hits + misses else None
        return {"counters": c, "timings": timings}

    def reset(self) -> None:
        with self._lock:
            self.counters.clear()
            self._timings.clear()


metrics = Metrics()


# ============================================================================
# TEXT HELPER
# ============================================================================
def norm(s: str) -> str:
    """Canonical form for matching names: lower-case, no punctuation/'Ltd' suffixes, '&' -> 'and'."""
    s = s.lower().replace("’", "").replace("'", "").replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\b(ltd|limited|pvt|private|inc)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()