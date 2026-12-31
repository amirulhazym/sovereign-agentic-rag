"""Read-only, tenant-isolated tool definitions and executor for Level 3 Agentic Mode."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from app.agents.evidence_registry import EvidenceRegistry, EvidenceSnapshot
from app.agents.retrieval_query import expand_retrieval_query
from app.providers.embeddings import EmbeddingProvider, RerankerProvider, ScoredParent
from app.repositories.qdrant_repo import VectorRepository
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import DocumentStatus, ParentChunkRecord, TabularDatasetRecord
from app.services.parsers.tabular_query import TabularQuerySpec, execute_tabular_query

AGENTIC_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_kb_documents",
            "description": (
                "List indexed documents and structured tables available inside the active "
                "collection scope. Call this first when you need to discover filenames, doc_ids, "
                "or spreadsheet table names."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "collection_id": {
                        "type": "string",
                        "description": "Optional collection ID filter within allowed scope.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hybrid_search",
            "description": (
                "Run Qdrant Dense+Sparse RRF hybrid search with cross-encoder reranking across "
                "documents in the active collection scope and return top grounded passages."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Targeted semantic and keyword search query.",
                    },
                    "collection_id": {
                        "type": "string",
                        "description": "Optional collection ID filter within allowed scope.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Maximum ranked passages to return (1-8).",
                    },
                    "doc_type": {
                        "type": "string",
                        "description": (
                            "Optional format filter (pdf, docx, xlsx, csv, md, txt, png, jpg)."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_document_section",
            "description": (
                "Read full parent chunks for a specific document ID and starting page number "
                "when you need exact clause wording or deeper context."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "string",
                        "description": (
                            "Document identifier from list_kb_documents or hybrid_search."
                        ),
                    },
                    "page_number": {
                        "type": "integer",
                        "description": "1-based page number to inspect.",
                    },
                    "max_pages": {
                        "type": "integer",
                        "description": "Number of consecutive pages to read (1-3).",
                    },
                },
                "required": ["doc_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_tabular_data",
            "description": (
                "Run exact deterministic aggregations (sum, avg, min, max, count, list) with "
                "optional equality filters and group_by on indexed CSV/XLSX tables."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "string",
                        "description": "Optional document ID containing the table.",
                    },
                    "table_name": {
                        "type": "string",
                        "description": "Optional sheet or table name.",
                    },
                    "metric": {
                        "type": "string",
                        "enum": ["sum", "avg", "min", "max", "count", "list"],
                        "description": "Deterministic aggregation operation.",
                    },
                    "column": {
                        "type": "string",
                        "description": "Target numeric column name for sum/avg/min/max.",
                    },
                    "filters": {
                        "type": "object",
                        "description": "Optional column-value equality filters.",
                    },
                    "group_by": {
                        "type": "string",
                        "description": "Optional column name for grouped aggregations.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max sample rows returned (default 10).",
                    },
                },
                "required": ["metric"],
            },
        },
    },
]


class AgenticToolBox:
    """Executes strictly read-only KB tools while enforcing collection boundaries and provenance."""

    def __init__(
        self,
        *,
        sqlite_repo: SQLiteRepository,
        vector_repo: VectorRepository,
        embedding_provider: EmbeddingProvider,
        reranker_provider: RerankerProvider,
        allowed_collection_ids: list[str],
        language_filter: str | None = None,
        doc_type_filter: str | None = None,
        tau_high: float = 0.65,
        search_timeout_seconds: float | None = None,
    ) -> None:
        self._sqlite = sqlite_repo
        self._vectors = vector_repo
        self._embedder = embedding_provider
        self._reranker = reranker_provider
        self._allowed = list(dict.fromkeys(allowed_collection_ids))
        self._language_filter = language_filter
        self._doc_type_filter = doc_type_filter
        self._tau_high = float(tau_high)
        self._search_timeout_seconds = search_timeout_seconds
        self.evidence_registry = EvidenceRegistry(
            prefix="S",
            allowed_collection_ids=self._allowed,
        )
        self._request_search_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.searched_collections: list[str] = []

    @property
    def collected_parents(self) -> list[ScoredParent]:
        """Return unique evidence parents collected across all tool calls sorted by score."""
        return self.evidence_registry.ranked_parents()

    @property
    def evidence_snapshot(self) -> EvidenceSnapshot:
        """Return immutable turn-scoped evidence alias bindings."""
        return self.evidence_registry.snapshot()

    def _record_parent(self, parent: ParentChunkRecord, score: float, *, revision: str = "") -> str:
        alias = self.evidence_registry.register(parent, score, revision=revision)
        return alias or ""

    def _resolve_scope(self, requested_col: str | None) -> list[str]:
        if requested_col and requested_col in self._allowed:
            return [requested_col]
        return list(self._allowed)

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Dispatch a tool call by name and return a bounded JSON string."""
        if tool_name == "list_kb_documents":
            payload = await self._list_kb_documents(arguments)
        elif tool_name == "hybrid_search":
            payload = await self._hybrid_search(arguments)
        elif tool_name == "read_document_section":
            payload = await self._read_document_section(arguments)
        elif tool_name == "query_tabular_data":
            payload = await self._query_tabular_data(arguments)
        else:
            payload = {"error": f"Unknown tool '{tool_name}'. Use only declared read-only tools."}

        serialized = json.dumps(payload, ensure_ascii=False)
        if len(serialized) > 3600:
            return serialized[:3560] + '... "truncated": true}'
        return serialized

    async def _list_kb_documents(self, args: dict[str, Any]) -> dict[str, Any]:
        scope = self._resolve_scope(args.get("collection_id"))
        docs_out: list[dict[str, Any]] = []
        tables_out: list[dict[str, Any]] = []
        for col_id in scope:
            if col_id not in self.searched_collections:
                self.searched_collections.append(col_id)
            docs = await self._sqlite.list_collection_documents(col_id)
            for doc in docs:
                if doc.status != DocumentStatus.READY:
                    continue
                docs_out.append(
                    {
                        "doc_id": doc.doc_id,
                        "collection_id": doc.collection_id,
                        "filename": doc.filename,
                        "doc_type": doc.doc_type,
                        "language": doc.language,
                        "page_count": doc.page_count,
                    }
                )
            tables = await self._sqlite.list_collection_tables(col_id)
            for tbl in tables:
                tables_out.append(
                    {
                        "table_id": tbl.table_id,
                        "doc_id": tbl.doc_id,
                        "collection_id": tbl.collection_id,
                        "table_name": tbl.table_name,
                        "columns": tbl.columns,
                        "row_count": tbl.row_count,
                    }
                )
        return {
            "collections": scope,
            "documents": docs_out[:40],
            "tables": tables_out[:25],
        }

    async def _hybrid_search(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            return {"error": "query parameter is required."}
        scope = self._resolve_scope(args.get("collection_id"))
        top_k = max(1, min(int(args.get("top_k") or 5), 8))
        doc_type = args.get("doc_type") or self._doc_type_filter

        # Request-local memoization keyed strictly by authorized scope + filters + query
        cache_key = (
            tuple(sorted(scope)),
            self._language_filter,
            doc_type,
            top_k,
            query.lower(),
        )
        cached = self._request_search_cache.get(cache_key)
        if cached is not None:
            return cached

        effective_query = expand_retrieval_query(query)
        # Single dense+sparse embedding reused across ALL collections in scope
        dense_vecs, sparse_vecs = await asyncio.gather(
            self._embedder.embed_dense([effective_query]),
            self._embedder.embed_sparse([effective_query]),
        )
        dense_vec = dense_vecs[0]
        sparse_vec = sparse_vecs[0]

        per_collection_hits: dict[str, list[Any]] = {}
        timed_out_collections: list[str] = []
        per_col_limit = max(top_k * 3, 12)

        for col_id in scope:
            if col_id not in self.searched_collections:
                self.searched_collections.append(col_id)
            coro = self._vectors.hybrid_search(
                collection_id=col_id,
                dense_vector=dense_vec,
                sparse_vector=sparse_vec,
                top_k=per_col_limit,
                language=self._language_filter,
                doc_type=doc_type,
            )
            try:
                if self._search_timeout_seconds is not None:
                    hits = await asyncio.wait_for(coro, timeout=self._search_timeout_seconds)
                else:
                    hits = await coro
            except TimeoutError:
                timed_out_collections.append(col_id)
                hits = []
            per_collection_hits[col_id] = list(hits)

        # Fair round-robin interleaving across collections BEFORE capping at 20 unique parents
        # so collection order NEVER starves strong hits in later collections (Step 7).
        max_candidates = 20
        interleaved_parent_ids: list[str] = []
        seen_identity: set[tuple[str, str, str]] = set()
        queues = [list(per_collection_hits.get(cid, [])) for cid in scope]
        while len(interleaved_parent_ids) < max_candidates and any(queues):
            for q in queues:
                if not q:
                    continue
                hit = q.pop(0)
                if hit.collection_id not in scope:
                    continue
                identity = (hit.collection_id, hit.doc_id, hit.parent_id)
                if identity in seen_identity:
                    continue
                seen_identity.add(identity)
                interleaved_parent_ids.append(hit.parent_id)
                if len(interleaved_parent_ids) >= max_candidates:
                    break

        if not interleaved_parent_ids:
            empty_result: dict[str, Any] = {
                "query": query,
                "hits": [],
                "search_incomplete": bool(timed_out_collections),
                "timed_out_collections": timed_out_collections,
            }
            if not timed_out_collections:
                self._request_search_cache[cache_key] = empty_result
            return empty_result

        raw_parents = await self._sqlite.get_parent_chunks_by_ids(interleaved_parent_ids)
        # Re-verify collection authorization, READY status, and revision before ranking/hydration
        ready_revisions: dict[str, str] = {}
        for col_id in scope:
            for d in await self._sqlite.list_collection_documents(col_id):
                if d.status == DocumentStatus.READY:
                    ready_revisions[d.doc_id] = d.content_hash
        parents = [
            p for p in raw_parents if p.collection_id in scope and p.doc_id in ready_revisions
        ]
        if not parents:
            return {
                "query": query,
                "hits": [],
                "search_incomplete": bool(timed_out_collections),
                "timed_out_collections": timed_out_collections,
            }

        ranked = await self._reranker.rerank(query, parents, top_k=len(parents))
        top_pass1_score = ranked[0].score if ranked else 0.0

        # Conditional 2nd rerank pass ONLY when expansion differs AND pass 1 is below tau_high
        def _rank_key(sp: ScoredParent) -> tuple[float, str, str, str]:
            return (
                -sp.score,
                sp.parent.collection_id,
                sp.parent.doc_id,
                sp.parent.parent_id,
            )

        if effective_query != query and top_pass1_score < self._tau_high:
            expanded_ranked = await self._reranker.rerank(
                effective_query, parents, top_k=len(parents)
            )
            best_by_pid = {sp.parent.parent_id: sp for sp in ranked}
            for sp in expanded_ranked:
                pid = sp.parent.parent_id
                if pid not in best_by_pid or sp.score > best_by_pid[pid].score:
                    best_by_pid[pid] = sp
            ranked = sorted(best_by_pid.values(), key=_rank_key)
        else:
            ranked = sorted(ranked, key=_rank_key)
        ranked = ranked[:top_k]

        hits_out: list[dict[str, Any]] = []
        for sp in ranked:
            alias = self._record_parent(
                sp.parent,
                sp.score,
                revision=ready_revisions.get(sp.parent.doc_id, ""),
            )
            if not alias:
                continue
            snippet = sp.parent.content.strip()
            if len(snippet) > 420:
                snippet = snippet[:417].rstrip() + "..."
            hits_out.append(
                {
                    "source_alias": alias,
                    "doc_id": sp.parent.doc_id,
                    "collection_id": sp.parent.collection_id,
                    "filename": sp.parent.filename,
                    "page": sp.parent.page_number,
                    "score": round(sp.score, 4),
                    "breadcrumb": sp.parent.breadcrumb,
                    "snippet": snippet,
                }
            )
        result_payload: dict[str, Any] = {
            "query": query,
            "hits": hits_out,
            "search_incomplete": bool(timed_out_collections),
            "timed_out_collections": timed_out_collections,
        }
        if not timed_out_collections:
            self._request_search_cache[cache_key] = result_payload
        return result_payload

    async def _read_document_section(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_id = str(args.get("doc_id") or "").strip()
        if not doc_id:
            return {"error": "doc_id is required."}
        try:
            doc = await self._sqlite.get_document(doc_id)
        except Exception:
            return {"error": f"Document '{doc_id}' not found."}

        if doc.collection_id not in self._allowed:
            return {"error": "Access denied: document is outside the active collection scope."}
        if doc.status != DocumentStatus.READY:
            return {"error": f"Document '{doc_id}' is not ready for citation."}

        if doc.collection_id not in self.searched_collections:
            self.searched_collections.append(doc.collection_id)

        start_page = max(1, int(args.get("page_number") or 1))
        max_pages = max(1, min(int(args.get("max_pages") or 2), 3))
        pairs = [(doc_id, p) for p in range(start_page, start_page + max_pages)]
        parents = await self._sqlite.get_parent_chunks_by_doc_pages(pairs)

        sections: list[dict[str, Any]] = []
        for parent in parents[:4]:
            alias = self._record_parent(parent, 0.92, revision=doc.content_hash)
            if not alias:
                continue
            sections.append(
                {
                    "source_alias": alias,
                    "doc_id": parent.doc_id,
                    "filename": parent.filename,
                    "page": parent.page_number,
                    "breadcrumb": parent.breadcrumb,
                    "content": parent.content[:900],
                }
            )
        return {"doc_id": doc_id, "filename": doc.filename, "sections": sections}

    async def _query_tabular_data(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_id = str(args.get("doc_id") or "").strip() or None
        table_name = str(args.get("table_name") or "").strip() or None
        metric = str(args.get("metric") or "list").strip().lower()
        if metric not in {"sum", "avg", "min", "max", "count", "list"}:
            return {"error": f"Unsupported metric '{metric}'."}
        column = str(args.get("column") or "").strip() or None
        group_by = str(args.get("group_by") or "").strip() or None
        raw_filters = args.get("filters") or {}
        filters = (
            {str(k): str(v) for k, v in raw_filters.items()}
            if isinstance(raw_filters, dict)
            else {}
        )
        limit = max(1, min(int(args.get("limit") or 10), 25))

        candidates: list[TabularDatasetRecord] = []
        if doc_id:
            try:
                doc = await self._sqlite.get_document(doc_id)
            except Exception:
                return {"error": f"Document '{doc_id}' not found."}
            if doc.collection_id not in self._allowed:
                return {"error": "Access denied: table is outside the active collection scope."}
            candidates = await self._sqlite.list_document_tables(doc_id)
        else:
            for col_id in self._allowed:
                if col_id not in self.searched_collections:
                    self.searched_collections.append(col_id)
                candidates.extend(await self._sqlite.list_collection_tables(col_id))

        if not candidates:
            return {"error": "No structured CSV/XLSX tables are indexed in the active scope."}

        selected = self._select_best_table(
            candidates, table_name=table_name, column=column, filters=filters
        )
        agg_map = {"list": "rows"}
        agg_mode = agg_map.get(metric, metric)
        try:
            result = execute_tabular_query(
                selected,
                TabularQuerySpec(
                    table_name=selected.table_name,
                    aggregation=agg_mode,  # type: ignore[arg-type]
                    metric_column=column,
                    filters=filters,
                    group_by=group_by,
                    limit=limit,
                ),
            )
        except ValueError as exc:
            return {
                "error": str(exc),
                "table_name": selected.table_name,
                "available_columns": selected.columns,
            }

        # Record provenance as a ParentChunk so the final answer receives verified citations
        try:
            doc = await self._sqlite.get_document(selected.doc_id)
            filename = doc.filename
        except Exception:
            filename = f"{selected.table_name}.csv"

        grouped_values = (
            {str(r["group"]): r["value"] for r in result.rows if "group" in r}
            if result.group_by
            else {}
        )
        # A currency suffix on the metric column supplies the scalar's unit.
        unit = (result.metric_column or "").rsplit("_", 1)[-1].upper()
        currency = ""
        if unit in {"MYR", "USD", "SGD", "GBP", "EUR"} and result.aggregation != "count":
            currency = unit + " "
        provenance_parent = ParentChunkRecord(
            parent_id=f"{selected.table_id}_query",
            doc_id=selected.doc_id,
            collection_id=selected.collection_id,
            filename=filename,
            page_number=1,
            section_header=f"Table: {selected.table_name}",
            breadcrumb=f"{filename} > Table: {selected.table_name}",
            content=(
                f"Deterministic tabular query on {selected.table_name} "
                f"(metric={result.aggregation}, column={result.metric_column}, filters={filters}): "
                f"value={currency}{result.scalar_value}, grouped={grouped_values}, "
                f"matched_rows={result.matched_row_count}."
            ),
            token_count=48,
        )
        alias = self._record_parent(provenance_parent, 0.96)
        return {
            "source_alias": alias,
            "doc_id": selected.doc_id,
            "filename": filename,
            "table_name": result.table_name,
            "metric": result.aggregation,
            "column": result.metric_column,
            "row_count": result.matched_row_count,
            "value": result.scalar_value,
            "grouped_values": grouped_values,
            "sample_rows": result.rows[:5],
        }

    @staticmethod
    def _select_best_table(
        candidates: list[TabularDatasetRecord],
        *,
        table_name: str | None,
        column: str | None,
        filters: dict[str, str],
    ) -> TabularDatasetRecord:
        if table_name:
            lowered = table_name.lower()
            for tbl in candidates:
                if tbl.table_name.lower() == lowered or lowered in tbl.table_name.lower():
                    return tbl

        wanted_cols = {c.lower() for c in filters}
        if column:
            wanted_cols.add(column.lower())
        if wanted_cols:
            best = max(
                candidates,
                key=lambda t: len(wanted_cols.intersection({c.lower() for c in t.columns})),
            )
            return best
        return candidates[0]
