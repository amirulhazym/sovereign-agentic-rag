"""Authorized, versioned dynamic workspace discovery and starter-question generator (Step 5).

Replaces reliance on hardcoded frontend starters with server-derived metadata strictly filtered
to authorized READY documents. Zero LLM calls run on page load: demo collections receive
curated beginner/technical examples, and any unfamiliar company collection dynamically derives
safe starter questions from permitted document titles and extracted section headings.
"""

from __future__ import annotations

import hashlib
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.agents.nodes import friendly_collection_name
from app.repositories.sqlite_repo import SQLiteRepository
from app.schemas.workspace import DocumentStatus


class StarterQuestion(BaseModel):
    """Single discoverable starter prompt grounded in authorized workspace metadata."""

    model_config = ConfigDict(frozen=True)

    title: str
    prompt: str
    collection_id: str
    audience: Literal["beginner", "technical"] = "beginner"
    suggested_followup: str = ""


class DocumentDiscoveryItem(BaseModel):
    """Sanitized public document metadata for workspace exploration."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    collection_id: str
    filename: str
    title: str
    doc_type: str
    language: str
    page_count: int
    headings: list[str] = Field(default_factory=list)


class CollectionDiscoveryCard(BaseModel):
    """Authorized collection overview with safe topic summary and READY document inventory."""

    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    description: str
    document_count: int
    topic_summary: str
    documents: list[DocumentDiscoveryItem] = Field(default_factory=list)


class WorkspaceDiscoveryResponse(BaseModel):
    """Versioned authorized workspace discovery envelope (`GET /api/v1/workspace/discovery`)."""

    model_config = ConfigDict(frozen=True)

    revision_hash: str
    scope: str
    total_collections: int
    total_ready_documents: int
    collections: list[CollectionDiscoveryCard] = Field(default_factory=list)
    beginner_starters: list[StarterQuestion] = Field(default_factory=list)
    technical_starters: list[StarterQuestion] = Field(default_factory=list)


def _humanize_filename(filename: str) -> str:
    stem = re.sub(r"\.[a-zA-Z0-9]{1,8}$", "", filename)
    cleaned = re.sub(r"[_\-]+", " ", stem).strip()
    if not cleaned:
        return filename
    words = []
    for tok in cleaned.split():
        if tok.upper() in {"HR", "IT", "SOP", "SOPS", "PDPA", "NVME", "DR", "MY", "RPO", "RTO"}:
            words.append(tok.upper())
        else:
            words.append(tok.capitalize())
    return " ".join(words)


def _doc_corpus_text(documents: list[DocumentDiscoveryItem]) -> str:
    parts: list[str] = []
    for d in documents:
        parts.append(d.filename)
        parts.append(d.title)
        parts.extend(d.headings)
    return " ".join(parts).lower()


def _curated_demo_starters(
    collection_id: str,
    documents: list[DocumentDiscoveryItem],
) -> tuple[list[StarterQuestion], list[StarterQuestion]]:
    corpus = _doc_corpus_text(documents)

    def _matches(keywords: tuple[str, ...]) -> bool:
        return any(kw in corpus for kw in keywords)

    if collection_id == "malaysian_enterprise_policy":
        beg_candidates = [
            (
                ("overtime", "hr", "handbook", "leave", "policy"),
                StarterQuestion(
                    title="Overtime claims",
                    prompt="How do I claim overtime for working on a public holiday?",
                    collection_id=collection_id,
                    audience="beginner",
                    suggested_followup=(
                        "Explain the eligibility conditions simply in Bahasa Melayu."
                    ),
                ),
            ),
            (
                ("travel", "allowance", "mileage", "claim", "hr", "handbook"),
                StarterQuestion(
                    title="Travel allowances (BM)",
                    prompt=(
                        "Berapakah elaun makan, hotel, dan perbatuan mileage bagi "
                        "perjalanan luar kawasan?"
                    ),
                    collection_id=collection_id,
                    audience="beginner",
                ),
            ),
        ]
        tech_candidates = [
            (
                ("pdpa", "privacy", "data protection", "personal data"),
                StarterQuestion(
                    title="PDPA confidential tiers",
                    prompt=(
                        "Which inference mode is permitted for CONFIDENTIAL NRIC/salary "
                        "records under PDPA?"
                    ),
                    collection_id=collection_id,
                    audience="technical",
                ),
            ),
            (
                ("pdpa", "privacy", "data protection", "personal data"),
                StarterQuestion(
                    title="PDPA Section 12B deadline",
                    prompt=(
                        "What is the notification deadline under PDPA Section 12B for a "
                        "personal data breach?"
                    ),
                    collection_id=collection_id,
                    audience="technical",
                ),
            ),
        ]
        return (
            [q for kws, q in beg_candidates if _matches(kws)],
            [q for kws, q in tech_candidates if _matches(kws)],
        )
    if collection_id == "it_infra_sops":
        beg_candidates = [
            (
                ("disaster", "recovery", "rpo", "rto", "dr", "sop"),
                StarterQuestion(
                    title="Disaster recovery targets",
                    prompt="What are the RPO and RTO targets for Tier-1 Critical workloads?",
                    collection_id=collection_id,
                    audience="beginner",
                    suggested_followup="What about Tier-3?",
                ),
            ),
            (
                ("nvme", "hardware", "drive", "storage", "bay"),
                StarterQuestion(
                    title="NVMe hot-swap safety",
                    prompt=(
                        "List the three mandatory safety pre-conditions before hot-swapping "
                        "a failed U.2 NVMe bay."
                    ),
                    collection_id=collection_id,
                    audience="beginner",
                ),
            ),
        ]
        tech_candidates = [
            (
                ("nvme", "hardware", "drive", "storage", "bay"),
                StarterQuestion(
                    title="Compare NVMe drive specs",
                    prompt=(
                        "Compare the capacity and max case temperature of "
                        "Boot-M2-Enterprise-480 versus Enterprise-NVMe-U2-3840."
                    ),
                    collection_id=collection_id,
                    audience="technical",
                ),
            ),
            (
                ("nvme", "hardware", "drive", "storage", "bay"),
                StarterQuestion(
                    title="ERR_NVME_0x04 resolution",
                    prompt=(
                        "What does error code ERR_NVME_0x04 indicate and how should "
                        "engineers resolve it?"
                    ),
                    collection_id=collection_id,
                    audience="technical",
                ),
            ),
        ]
        return (
            [q for kws, q in beg_candidates if _matches(kws)],
            [q for kws, q in tech_candidates if _matches(kws)],
        )
    return ([], [])


async def build_workspace_discovery(
    *,
    sqlite_repo: SQLiteRepository,
    collection_id: str | None = None,
    allowed_collection_ids: list[str] | None = None,
) -> WorkspaceDiscoveryResponse:
    """Build authorized, revision-hashed workspace discovery metadata with zero LLM calls."""
    all_cols = await sqlite_repo.list_collections()
    allowed_set = (
        set(allowed_collection_ids) if allowed_collection_ids is not None else None
    )
    scoped_cols = [
        c
        for c in all_cols
        if (allowed_set is None or c.id in allowed_set)
        and (
            not collection_id
            or collection_id in {"auto", "all"}
            or c.id == collection_id
        )
    ]

    cards: list[CollectionDiscoveryCard] = []
    beginner_starters: list[StarterQuestion] = []
    technical_starters: list[StarterQuestion] = []
    hash_parts: list[str] = [collection_id or "auto"]
    total_ready_docs = 0

    for col in scoped_cols:
        col_title = friendly_collection_name(col.id, col.name)
        docs = await sqlite_repo.list_collection_documents(col.id)
        ready_docs = [d for d in docs if d.status == DocumentStatus.READY]
        doc_items: list[DocumentDiscoveryItem] = []
        hash_parts.append(f"col:{col.id}:{len(ready_docs)}")

        for doc in ready_docs:
            total_ready_docs += 1
            parents = await sqlite_repo.list_document_parent_chunks(doc.doc_id)
            seen_headings: list[str] = []
            for p in parents:
                hdr = (p.section_header or "").strip()
                if hdr and hdr.lower() not in {"document overview", "cited section"}:
                    if hdr not in seen_headings:
                        seen_headings.append(hdr[:90])
                if len(seen_headings) >= 4:
                    break
            friendly_title = _humanize_filename(doc.filename)
            doc_items.append(
                DocumentDiscoveryItem(
                    doc_id=doc.doc_id,
                    collection_id=col.id,
                    filename=doc.filename,
                    title=friendly_title,
                    doc_type=doc.doc_type,
                    language=doc.language,
                    page_count=doc.page_count,
                    headings=seen_headings,
                )
            )
            hash_parts.append(
                f"doc:{doc.doc_id}:{doc.content_hash}:{doc.page_count}:{doc.chunk_count}"
            )

        topic_summary = (
            col.description.strip()
            if col.description.strip()
            else (
                f"Covers {', '.join(d.title for d in doc_items[:3])}"
                if doc_items
                else "No indexed documents in this collection yet."
            )
        )
        cards.append(
            CollectionDiscoveryCard(
                id=col.id,
                title=col_title,
                description=col.description,
                document_count=len(ready_docs),
                topic_summary=topic_summary[:220],
                documents=doc_items,
            )
        )

        if not ready_docs:
            continue

        cur_beg, cur_tech = _curated_demo_starters(col.id, doc_items)
        if cur_beg:
            beginner_starters.extend(cur_beg)
        if cur_tech:
            technical_starters.extend(cur_tech)
        if not cur_beg or not cur_tech:
            # Dynamically derive missing beginner/technical starters from actual READY docs
            first_doc = doc_items[0]
            if first_doc.headings:
                first_heading = first_doc.headings[0]
                if not cur_beg:
                    beginner_starters.append(
                        StarterQuestion(
                            title=first_heading[:36],
                            prompt=f"What does {first_doc.title} say about {first_heading}?",
                            collection_id=col.id,
                            audience="beginner",
                        )
                    )
                if not cur_tech:
                    technical_starters.append(
                        StarterQuestion(
                            title=f"Details: {first_heading[:28]}",
                            prompt=(
                                f"List the exact rules, thresholds, or steps under "
                                f"{first_heading} in {first_doc.title}."
                            ),
                            collection_id=col.id,
                            audience="technical",
                        )
                    )
            else:
                if not cur_beg:
                    beginner_starters.append(
                        StarterQuestion(
                            title=first_doc.title[:36],
                            prompt=f"Summarize the main points in {first_doc.title}.",
                            collection_id=col.id,
                            audience="beginner",
                        )
                    )
                if not cur_tech:
                    technical_starters.append(
                        StarterQuestion(
                            title=f"Key figures: {first_doc.title[:24]}",
                            prompt=(
                                f"List the key limits, figures, or requirements in "
                                f"{first_doc.title}."
                            ),
                            collection_id=col.id,
                            audience="technical",
                        )
                    )

    revision_hash = hashlib.sha256("|".join(hash_parts).encode("utf-8")).hexdigest()[:16]
    return WorkspaceDiscoveryResponse(
        revision_hash=revision_hash,
        scope=collection_id or "auto",
        total_collections=len(cards),
        total_ready_documents=total_ready_docs,
        collections=cards,
        beginner_starters=beginner_starters[:6],
        technical_starters=technical_starters[:6],
    )
