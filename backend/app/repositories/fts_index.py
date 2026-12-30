"""Lightweight SQLite FTS5 authorized workspace metadata/headings relevance probe.

Provides a fast (<5ms) lexical supporting signal across ANY uploaded domain without duplicating
the full Qdrant dense+sparse+reranker pipeline. Automatically falls back to normalized SQL
`LIKE` metadata matching if SQLite was built without the FTS5 extension.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{2,48}")
_FTS_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "what",
        "when",
        "where",
        "which",
        "who",
        "how",
        "why",
        "does",
        "did",
        "are",
        "was",
        "were",
        "can",
        "could",
        "should",
        "would",
        "our",
        "your",
        "this",
        "that",
        "these",
        "those",
        "about",
        "into",
        "please",
        "thanks",
        "thank",
        "hello",
        "today",
        "current",
        "latest",
        "now",
        "apa",
        "apakah",
        "berapa",
        "yang",
        "dan",
        "atau",
        "untuk",
        "dengan",
        "dalam",
        "pada",
        "saya",
        "aku",
        "anda",
        "awak",
        "kau",
        "kamu",
        "boleh",
        "tidak",
        "tak",
        "ada",
        "hai",
        "helo",
        "salam",
        "tolong",
        "sila",
        "pasal",
        "tentang",
        "mengenai",
        "semasa",
        "terkini",
        "sekarang",
        "bagitau",
        "beritahu",
        "tahu",
        "kan",
        "sikit",
        "saja",
        "nak",
        "mau",
        "mahu",
        "punya",
        "kadar",
        "hari",
        "ini",
        "itu",
        "jadi",
        "selamat",
    }
)


@dataclass(frozen=True)
class WorkspaceProbeHit:
    """Single authorized workspace document hit from FTS5 or fallback probe."""

    doc_id: str
    collection_id: str
    filename: str
    score: float


@dataclass(frozen=True)
class WorkspaceProbeResult:
    """Result & timing metadata from an authorized workspace relevance probe."""

    hits: list[WorkspaceProbeHit]
    backend: str
    latency_ms: int


def sanitize_fts_query(raw_query: str, *, max_terms: int = 8) -> str:
    """Convert arbitrary user text into a safe, parameterized FTS5 MATCH OR-expression."""
    tokens = [
        tok.lower()
        for tok in _FTS_TOKEN_RE.findall(raw_query)
        if tok.lower() not in _FTS_STOPWORDS
    ]
    deduped = list(dict.fromkeys(tokens))[:max_terms]
    if not deduped:
        return ""
    # Quote every token so FTS5 operators (AND, OR, NOT, NEAR, :, ^, *) stay literal.
    return " OR ".join(f'"{tok}"' for tok in deduped)


async def detect_fts5_available(conn: AsyncConnection) -> bool:
    """Probe whether the active SQLite runtime supports the FTS5 virtual table module."""
    try:
        rows = (await conn.execute(text("PRAGMA compile_options"))).all()
        if any("FTS5" in str(r[0]).upper() for r in rows):
            return True
        await conn.execute(
            text("CREATE VIRTUAL TABLE IF NOT EXISTS _fts5_probe USING fts5(x)")
        )
        await conn.execute(text("DROP TABLE IF EXISTS _fts5_probe"))
        return True
    except Exception:
        return False


async def ensure_fts5_table(conn: AsyncConnection) -> bool:
    """Create the lightweight `workspace_docs_fts` virtual table if FTS5 is available."""
    if not await detect_fts5_available(conn):
        return False
    await conn.execute(
        text(
            "CREATE VIRTUAL TABLE IF NOT EXISTS workspace_docs_fts USING fts5("
            "doc_id UNINDEXED, "
            "collection_id UNINDEXED, "
            "filename, "
            "section_headers, "
            "content_preview, "
            "tokenize='unicode61 remove_diacritics 2'"
            ")"
        )
    )
    return True


async def sync_document_fts(
    conn: AsyncConnection,
    *,
    doc_id: str,
    collection_id: str,
    filename: str,
    section_headers: str,
    content_preview: str,
    fts_enabled: bool,
) -> None:
    """Upsert (delete + insert) a single document's metadata/headings row in FTS5."""
    if not fts_enabled:
        return
    await conn.execute(
        text("DELETE FROM workspace_docs_fts WHERE doc_id = :doc_id"),
        {"doc_id": doc_id},
    )
    await conn.execute(
        text(
            "INSERT INTO workspace_docs_fts "
            "(doc_id, collection_id, filename, section_headers, content_preview) "
            "VALUES (:doc_id, :collection_id, :filename, :section_headers, :content_preview)"
        ),
        {
            "doc_id": doc_id,
            "collection_id": collection_id,
            "filename": filename.replace("_", " ").replace("-", " "),
            "section_headers": section_headers[:2000],
            "content_preview": content_preview[:2500],
        },
    )


async def delete_document_fts(
    conn: AsyncConnection,
    *,
    doc_id: str,
    fts_enabled: bool,
) -> None:
    if not fts_enabled:
        return
    await conn.execute(
        text("DELETE FROM workspace_docs_fts WHERE doc_id = :doc_id"),
        {"doc_id": doc_id},
    )


async def delete_collection_fts(
    conn: AsyncConnection,
    *,
    collection_id: str,
    fts_enabled: bool,
) -> None:
    if not fts_enabled:
        return
    await conn.execute(
        text("DELETE FROM workspace_docs_fts WHERE collection_id = :collection_id"),
        {"collection_id": collection_id},
    )


async def query_workspace_relevance(
    conn: AsyncConnection,
    *,
    query: str,
    allowed_collection_ids: list[str] | None = None,
    limit: int = 5,
    fts_enabled: bool = True,
) -> WorkspaceProbeResult:
    """Search authorized document metadata/headings via FTS5 with safe LIKE fallback."""
    t0 = time.perf_counter()
    if allowed_collection_ids is not None and len(allowed_collection_ids) == 0:
        return WorkspaceProbeResult(hits=[], backend="empty_scope", latency_ms=0)

    safe_fts = sanitize_fts_query(query)
    if not safe_fts:
        return WorkspaceProbeResult(
            hits=[],
            backend="fts5" if fts_enabled else "like_fallback",
            latency_ms=max(int((time.perf_counter() - t0) * 1000), 0),
        )

    params: dict[str, object] = {"limit": max(1, min(limit, 20))}
    scope_clause = ""
    if allowed_collection_ids is not None:
        placeholders = []
        for idx, cid in enumerate(allowed_collection_ids):
            key = f"cid_{idx}"
            placeholders.append(f":{key}")
            params[key] = cid
        scope_clause = f" AND collection_id IN ({', '.join(placeholders)})"

    if fts_enabled:
        params["q"] = safe_fts
        sql = (
            "SELECT doc_id, collection_id, filename, bm25(workspace_docs_fts) AS rank "
            "FROM workspace_docs_fts "
            f"WHERE workspace_docs_fts MATCH :q{scope_clause} "
            "ORDER BY rank ASC LIMIT :limit"
        )
        pg = conn.dialect.name == "postgresql"
        if pg:
            terms = safe_fts.replace('"', '').split(" OR ")
            params.pop("q")
            expressions = []
            for i, term in enumerate(terms):
                params[f"term{i}"] = term
                expressions.append(f"plainto_tsquery('simple', :term{i})")
            tsquery = "(" + " || ".join(expressions) + ")"
            sql = (
                "SELECT doc_id, collection_id, filename, ts_rank(tokens, "
                f"{tsquery}) AS rank FROM workspace_docs_fts "
                f"WHERE tokens @@ {tsquery}{scope_clause} ORDER BY rank DESC, doc_id LIMIT :limit"
            )
        try:
            rows = (await conn.execute(text(sql), params)).all()
            hits = [
                WorkspaceProbeHit(
                    doc_id=str(r[0]),
                    collection_id=str(r[1]),
                    filename=str(r[2]),
                    score=round(abs(float(r[3] or 0.0)), 4),
                )
                for r in rows
            ]
            return WorkspaceProbeResult(
                hits=hits,
                backend="tsvector" if pg else "fts5",
                latency_ms=max(int((time.perf_counter() - t0) * 1000), 0),
            )
        except Exception:
            if pg:
                raise

    # Fallback: normalized LIKE match against documents table metadata
    terms = [
        tok.lower()
        for tok in _FTS_TOKEN_RE.findall(query)
        if tok.lower() not in _FTS_STOPWORDS
    ][:6]
    if not terms:
        return WorkspaceProbeResult(
            hits=[],
            backend="like_fallback",
            latency_ms=max(int((time.perf_counter() - t0) * 1000), 0),
        )
    like_clauses = []
    like_params: dict[str, object] = {"limit": max(1, min(limit, 20))}
    for idx, term in enumerate(terms):
        k = f"term_{idx}"
        like_clauses.append(f"LOWER(filename) LIKE :{k}")
        like_params[k] = f"%{term}%"
    like_scope = ""
    if allowed_collection_ids is not None:
        phs = []
        for idx, cid in enumerate(allowed_collection_ids):
            k = f"cid_{idx}"
            phs.append(f":{k}")
            like_params[k] = cid
        like_scope = f" AND collection_id IN ({', '.join(phs)})"
    fb_sql = (
        "SELECT doc_id, collection_id, filename FROM documents "
        f"WHERE ({' OR '.join(like_clauses)}){like_scope} LIMIT :limit"
    )
    rows = (await conn.execute(text(fb_sql), like_params)).all()
    hits = [
        WorkspaceProbeHit(
            doc_id=str(r[0]),
            collection_id=str(r[1]),
            filename=str(r[2]),
            score=1.0,
        )
        for r in rows
    ]
    return WorkspaceProbeResult(
        hits=hits,
        backend="like_fallback",
        latency_ms=max(int((time.perf_counter() - t0) * 1000), 0),
    )
