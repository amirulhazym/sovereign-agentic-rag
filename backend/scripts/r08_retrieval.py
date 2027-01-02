"""Offline retrieval-only comparison. Run with PYTHONPATH=<backend> python r08_retrieval.py <cache>.
Use the same script for both trees. Only rewrite, grader and generator are scripted.
Cache layout follows the three model repositories under the supplied local directory.
"""

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import AsyncQdrantClient

from app.agents.graph import AgenticRAGWorkflow
from app.providers.base import StreamChunk
from app.providers.embeddings import (
    FastEmbedProvider,
    ONNXRerankerProvider,
    _ensure_bge_m3_registered,
)
from app.repositories.qdrant_repo import QdrantHybridRepository, VectorChunkUpsert
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import (
    ChildChunkRecord,
    CollectionCreate,
    DocumentCreate,
    DocumentStatus,
    ParentChunkRecord,
)

CASES = [
    ("space", "Official reimbursement limit for space tourism travel?", None, None),
    ("missing", "What is the company adoption leave allowance?", None, None),
    ("ot", "What is the public holiday overtime rate?", "hr_policy", None),
    (
        "bm",
        "Berapakah kadar kerja lebih masa pada hari cuti umum?",
        "hr_policy",
        "Public holiday overtime rate",
    ),
    ("sku", "ZQX-900 thermal cutoff temperature?", "zqx_ops", None),
    ("rewrite", "Suhu pemotongan haba ZQX-900?", "zqx_ops", "ZQX-900 thermal cutoff temperature"),
    ("indirect", "Bila suis S4 putuskan bekalan?", "zqx_ops", "ZQX-900 thermal cutoff switch S4"),
]


def observe(obj, name, log):
    orig = getattr(obj, name)

    async def measured(*args, **kw):
        t = time.perf_counter()
        result = await orig(*args, **kw)
        row = dict(op=name, ms=round(1000 * (time.perf_counter() - t), 2), n=len(result))
        if name == "rerank":
            row["scores"] = [(x.parent.doc_id, x.score) for x in result]
        if name == "hybrid_search":
            row["collection"] = kw["collection_id"]
        log.append(row)
        return result

    setattr(obj, name, measured)


class Control:
    def __init__(self, query, log):
        self.query, self.log = query, log

    async def generate_structured(self, messages, schema, **kw):
        self.log.append(dict(op=schema.__name__))
        if schema.__name__ == "RewriterOutput":
            return schema(queries=[self.query])
        return schema(is_sufficient=False, approved_parent_ids=[])

    async def stream_answer(self, *a, **kw):
        yield StreamChunk(delta="Evidence [1].")
        yield StreamChunk(delta="", is_final=True)


async def run(folder, cache):
    _ensure_bge_m3_registered()

    def opts(repo):
        return dict(threads=1, specific_model_path=str(cache / repo), local_files_only=True)

    emb = FastEmbedProvider(
        dense_loader=lambda: TextEmbedding("BAAI/bge-m3", **opts("Xenova/bge-m3")),
        sparse_loader=lambda: SparseTextEmbedding("Qdrant/bm25", **opts("Qdrant/bm25")),
    )
    rerank = ONNXRerankerProvider(
        model_loader=lambda: TextCrossEncoder(
            "BAAI/bge-reranker-v2-m3-int8", **opts("onnx-community/bge-reranker-v2-m3-ONNX")
        ),
        normalize_logits=True,
    )
    client = AsyncQdrantClient(location=":memory:")
    vec = QdrantHybridRepository(client)
    repo = SQLiteRepository(f"sqlite+aiosqlite:///{folder}/probe.db")
    await repo.init_schema()
    await vec.ensure_collection()
    log = []
    for obj, fn in [
        (emb, "embed_dense"),
        (emb, "embed_sparse"),
        (rerank, "rerank"),
        (vec, "hybrid_search"),
    ]:
        observe(obj, fn, log)
    await repo.create_collection(CollectionCreate(id="col_hr", name="HR", description="HR"))
    await repo.create_collection(CollectionCreate(id="col_ops", name="Ops", description="Ops"))
    for col_id, doc_id, pid, content in [
        ("col_hr", "hr_policy", "p_hr", "Public holiday overtime rate is 2.0x hourly wage."),
        ("col_ops", "zqx_ops", "p_ops", "ZQX-900 thermal cutoff triggers at 85C via switch S4."),
    ]:
        await repo.create_document(
            DocumentCreate(
                doc_id=doc_id,
                collection_id=col_id,
                filename=f"{doc_id}.md",
                doc_type="md",
                content_hash=f"h_{doc_id}".ljust(64, "0"),
            )
        )
        p = ParentChunkRecord(
            parent_id=pid,
            doc_id=doc_id,
            collection_id=col_id,
            filename=f"{doc_id}.md",
            page_number=1,
            section_header="Main",
            breadcrumb=f"{doc_id}.md > p1",
            content=content,
            token_count=20,
        )
        await repo.upsert_parent_chunks([p])
        await repo.update_document_status(doc_id, DocumentStatus.READY, page_count=1, chunk_count=1)
        await vec.upsert_chunks(
            [
                VectorChunkUpsert(
                    chunk=ChildChunkRecord(
                        child_id=f"c_{pid}",
                        parent_id=pid,
                        doc_id=doc_id,
                        collection_id=col_id,
                        filename=f"{doc_id}.md",
                        page_number=1,
                        language="en",
                        doc_type="md",
                        breadcrumb=p.breadcrumb,
                        content=content,
                        token_count=20,
                    ),
                    dense_vector=(await emb.embed_dense([content]))[0],
                    sparse_vector=(await emb.embed_sparse([content]))[0],
                )
            ]
        )
    print(json.dumps(dict(setup=log)), flush=True)
    for iteration in range(4):
        for key, q, expected, rewrite in CASES:
            log.clear()
            wf = AgenticRAGWorkflow(
                sqlite_repo=repo,
                vector_repo=vec,
                embedding_provider=emb,
                reranker_provider=rerank,
                llm_provider=Control(rewrite or q, log),
                max_retries=2,
            )
            start = time.perf_counter()
            async for event in wf.astream_run(
                question=q, collection_id="col_hr", requested_scope="auto"
            ):
                if event.event_type == "done":
                    used = sorted(
                        {
                            p.doc_id
                            for a in event.attempt_traces
                            for p in a.reranker_candidates
                            if p.used
                        }
                    )
                    print(
                        json.dumps(
                            dict(
                                case=key,
                                iteration=iteration,
                                ms=round((time.perf_counter() - start) * 1000, 2),
                                steps=log,
                                used=used,
                                expected=expected,
                                refused=event.refusal_triggered,
                                attempts=len(event.attempt_traces),
                            )
                        ),
                        flush=True,
                    )
    await repo.close()
    await client.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        asyncio.run(run(folder, Path(sys.argv[1]).resolve()))
