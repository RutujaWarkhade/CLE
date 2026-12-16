"""PDF -> clean structured holdings -> embeddings -> ChromaDB (the 'knowledge base')."""
from __future__ import annotations

import hashlib
import html
import io
import json
import re
import unicodedata
import zlib
from collections import OrderedDict, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

import common
from common import get_logger, log_event, metrics, norm

log = get_logger("documents")


# ============================================================================
# 1. INGESTION: extract text -> clean -> parse fund houses and ranked holdings
# ============================================================================
ITEM = re.compile(r"^(\d{1,3})[.)]\s+(.+)$")
SKIP = re.compile(r"^(source:|page\s*\d+$|\d+\s*/\s*\d+$)", re.I)


@dataclass
class Holding:
    fund: str
    rank: int
    company: str  # as printed (cleaned), e.g. "One 97 Communications (Paytm)"
    base_name: str  # without bracketed alias
    aliases: list[str]
    page: int


@dataclass
class ParsedDocument:
    doc_id: str
    filename: str
    source_label: str
    holdings: list[Holding]
    warnings: list[str]

    def funds(self) -> "OrderedDict[str, list[Holding]]":
        out: OrderedDict[str, list[Holding]] = OrderedDict()
        for h in self.holdings:
            out.setdefault(h.fund, []).append(h)
        return out

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "ParsedDocument":
        d = json.loads(s)
        d["holdings"] = [Holding(**h) for h in d["holdings"]]
        return cls(**d)


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def clean_text(s: str) -> str:
    """Normalise unicode/entities/whitespace and repair extraction artefacts."""
    s = unicodedata.normalize("NFKC", s)
    s = html.unescape(s)
    s = re.sub(r"&([A-Za-z]{1,4});", r"&\1", s)  # "L&T; Finance" -> "L&T Finance"
    s = re.sub(r"[\u200b-\u200d\ufeff]", "", s).replace("\u00a0", " ")
    return re.sub(r"\s+", " ", s).strip()


def _table_lines(page) -> list[str]:
    out: list[str] = []
    for tbl in page.extract_tables() or []:
        for row in tbl:
            cells = [clean_text(c or "") for c in row]
            if len(cells) >= 2 and cells[0].isdigit() and cells[1]:
                out.append(f"{cells[0]}. {cells[1]}")
    return out


def extract_pages(data: bytes) -> list[list[str]]:
    """Return cleaned text lines per page; falls back to table cells when text has no numbered items."""
    import pdfplumber

    pages: list[list[str]] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            lines = [l for l in (clean_text(x) for x in (page.extract_text() or "").splitlines()) if l]
            if not any(ITEM.match(l) for l in lines):
                tl = _table_lines(page)
                if tl:
                    lines = [l for l in lines if not ITEM.match(l)] + tl
            pages.append(lines)
    return pages


def _make_holding(fund: str, rank: int, name: str, page: int) -> Holding:
    name = clean_text(name)
    aliases = [a.strip() for a in re.findall(r"\(([^)]+)\)", name)]
    base = re.sub(r"\s*\([^)]*\)", "", name).strip()
    return Holding(fund=fund, rank=rank, company=name, base_name=base, aliases=aliases, page=page)


def parse_holdings(pages: list[list[str]]) -> tuple[list[Holding], list[str], str]:
    """State machine: the last non-numbered line before a '1.' item is the fund-house heading."""
    holdings: list[Holding] = []
    warnings: list[str] = []
    fund: str | None = None
    pending: list[str] = []
    source_label = ""
    for pno, lines in enumerate(pages, 1):
        for line in lines:
            if line.lower().startswith("source:"):
                source_label = source_label or re.sub(r"\s*Page\s*\d+\s*$", "", line, flags=re.I).strip()
            if SKIP.match(line):
                continue
            m = ITEM.match(line)
            if not m:
                pending.append(line)
                continue
            rank, name = int(m.group(1)), m.group(2)
            if rank == 1:
                heading = pending[-1] if pending else f"Unknown fund house {len({h.fund for h in holdings}) + 1}"
                if not pending:
                    warnings.append(f"Page {pno}: no heading found before rank 1; used placeholder name")
                fund = clean_text(heading)
            elif fund is None:
                warnings.append(f"Page {pno}: item {rank} before any fund heading ignored")
                pending = []
                continue
            elif pending and holdings and holdings[-1].fund == fund:  # wrapped company name
                prev = holdings[-1]
                holdings[-1] = _make_holding(fund, prev.rank, prev.company + " " + " ".join(pending), prev.page)
            pending = []
            holdings.append(_make_holding(fund, rank, name, pno))
    return holdings, warnings, source_label


def ingest_pdf(data: bytes, filename: str) -> ParsedDocument:
    pages = extract_pages(data)
    if not any(pages):
        raise ValueError("The PDF has no extractable text layer (scanned PDFs need OCR, which is not supported).")
    holdings, warnings, label = parse_holdings(pages)
    if not holdings:
        raise ValueError("No numbered holdings lists were found. Expected fund-house headings followed by '1. Company' lines.")
    doc = ParsedDocument(file_hash(data), filename, label or filename, holdings, warnings)
    for fund, hs in doc.funds().items():
        if len(hs) != 25:
            doc.warnings.append(f"{fund}: found {len(hs)} holdings (expected 25)")
        ranks = [h.rank for h in hs]
        if ranks != list(range(1, len(hs) + 1)):
            doc.warnings.append(f"{fund}: rank sequence is not contiguous")
        names = [h.base_name.lower() for h in hs]
        if len(set(names)) != len(names):
            doc.warnings.append(f"{fund}: duplicate company names")
    log_event(log, "pdf_ingested", doc_id=doc.doc_id, file=filename, pages=len(pages),
              funds=len(doc.funds()), holdings=len(holdings), warnings=len(doc.warnings))
    return doc


# ---- persistence of parsed docs (so restarts do not need re-parsing) ----
def save_doc(doc: ParsedDocument, pdf_bytes: bytes | None = None) -> None:
    (common.DOC_DIR / f"{doc.doc_id}.json").write_text(doc.to_json(), encoding="utf-8")
    if pdf_bytes:
        (common.UPLOAD_DIR / f"{doc.doc_id}.pdf").write_bytes(pdf_bytes)


def load_doc(doc_id: str) -> ParsedDocument:
    return ParsedDocument.from_json((common.DOC_DIR / f"{doc_id}.json").read_text(encoding="utf-8"))


def list_docs() -> list[dict]:
    out = []
    for p in sorted(common.DOC_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append({"doc_id": d["doc_id"], "filename": d["filename"], "holdings": len(d["holdings"])})
        except Exception:  # corrupt file: ignore
            continue
    return out


# ============================================================================
# 2. VECTOR STORE: chunking, embeddings, ChromaDB
# ============================================================================
class HashingEmbedder:
    """Dependency-free fallback: hashed word + char-trigram features (lexical, not semantic)."""

    tag = "hash384"
    dim = 384

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            for tok in re.findall(r"[a-z0-9&]+", t.lower()):
                feats = [tok] + [tok[i:i + 3] for i in range(max(1, len(tok) - 2))]
                for f in feats:
                    h = zlib.crc32(f.encode())
                    v[h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
            n = np.linalg.norm(v)
            out.append((v / n if n else v).tolist())
        return out


class SentenceTransformerEmbedder:
    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(name)
        self.tag = "st-" + re.sub(r"[^a-z0-9]+", "-", name.split("/")[-1].lower())[:30]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()


@lru_cache(maxsize=1)
def get_embedder():
    try:
        e = SentenceTransformerEmbedder(common.EMBEDDING_MODEL)
        log_event(log, "embedder_loaded", model=common.EMBEDDING_MODEL)
        return e
    except Exception as exc:  # not installed / offline
        log_event(log, "embedder_fallback", level=30, reason=str(exc)[:200])
        return HashingEmbedder()


def build_chunks(doc: ParsedDocument) -> list[dict]:
    """Three chunk granularities: holding, fund summary, company cross-fund summary."""
    chunks: list[dict] = []
    label = re.sub(r"^source:\s*", "", doc.source_label, flags=re.I)
    funds = doc.funds()
    by_company: dict[str, list] = defaultdict(list)
    for fund, hs in funds.items():
        n = len(hs)
        for h in hs:
            key = norm(h.base_name)
            by_company[key].append(h)
            chunks.append({
                "id": f"h|{fund}|{h.rank}",
                "text": f"{fund} lists {h.company} as holding #{h.rank} of its top {n} disclosed holdings "
                        f"({label}, page {h.page}).",
                "meta": {"type": "holding", "fund": fund, "key": key, "company": h.company, "page": h.page, "rank": h.rank},
            })
        listing = "; ".join(f"{h.rank}. {h.company}" for h in hs)
        chunks.append({
            "id": f"f|{fund}",
            "text": f"{fund} top {n} disclosed holdings ({label}, page {hs[0].page}): {listing}.",
            "meta": {"type": "fund", "fund": fund, "key": "", "company": "", "page": hs[0].page, "rank": 0},
        })
    for key, hs in by_company.items():
        name = hs[0].company
        held = "; ".join(f"{h.fund} (#{h.rank}, page {h.page})" for h in hs)
        chunks.append({
            "id": f"c|{key}",
            "text": f"{name} appears in the top disclosed holdings of {len(hs)} fund house(s): {held}. "
                    f"Source: {label}.",
            "meta": {"type": "company", "fund": "", "key": key, "company": name, "page": hs[0].page, "rank": 0},
        })
    return chunks


def make_where(**conds):
    items = [{k: v} for k, v in conds.items() if v not in (None, "")]
    if not items:
        return None
    return items[0] if len(items) == 1 else {"$and": items}


class VectorStore:
    def __init__(self, path=None, embedder=None):
        import chromadb

        self.client = chromadb.PersistentClient(path=str(path or common.CHROMA_DIR))
        self.embedder = embedder or get_embedder()

    def _name(self, doc_id: str) -> str:
        return f"doc_{doc_id}_{self.embedder.tag}"[:63].strip("-_.")

    def _col(self, doc_id: str):
        return self.client.get_or_create_collection(self._name(doc_id), metadata={"hnsw:space": "cosine"})

    def index(self, doc: ParsedDocument) -> bool:
        """Embed + store chunks. Returns False if the document was already indexed."""
        col = self._col(doc.doc_id)
        if col.count() > 0:
            return False
        chunks = build_chunks(doc)
        with metrics.timer("embed_index"):
            for i in range(0, len(chunks), 128):
                part = chunks[i:i + 128]
                col.add(ids=[c["id"] for c in part], documents=[c["text"] for c in part],
                        metadatas=[c["meta"] for c in part], embeddings=self.embedder.embed([c["text"] for c in part]))
        log_event(log, "indexed", doc_id=doc.doc_id, chunks=len(chunks), embedder=self.embedder.tag)
        return True

    def search(self, doc_id: str, query: str, k: int = 5, where: dict | None = None) -> list[dict]:
        col = self._col(doc_id)
        with metrics.timer("retrieval"):
            res = col.query(query_embeddings=self.embedder.embed([query]), n_results=max(1, k), where=where)
        metrics.inc("retrievals")
        out = []
        for cid, text, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            out.append({"id": cid, "text": text, "meta": meta, "score": round(1 - float(dist), 4)})
        return out