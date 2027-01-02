"""Dual-profile prompt builder for DeepSeek Prefix Caching and fast local CPU runs.

- `CLOUD_API` keeps a >= 1,024-token static system prefix first so DeepSeek caches the KV
  prefix across turns (~90% input token discount).
- `LOCAL_ONPREM` uses a compact ~250-token system prompt to prevent single-slot CPU
  KV-cache prefill stalls.
- Both profiles number retrieved `ParentChunk` blocks as short deterministic aliases
  `[1]`, `[2]`, ..., `[N]` so 4B local models and cloud models alike emit reliable inline
  citations that `CitationValidator` maps deterministically back to `[doc_id:pX]`.
"""

from typing import TYPE_CHECKING, Literal

from app.providers.base import ChatMessage
from app.schemas.workspace import ParentChunkRecord

if TYPE_CHECKING:
    from app.agents.evidence_registry import EvidenceSnapshot

STATIC_GROUNDED_SYSTEM_PROMPT = """You are Sovereign Agentic RAG, an enterprise-grade,
data-sovereign AI knowledge assistant operating strictly within the active tenant
Collection. You serve technical infrastructure engineers, compliance officers, and
Malaysian enterprise knowledge workers fluently in English, Bahasa Melayu, and natural
workplace BM-EN code-switching.

=== CORE SOVEREIGNTY & GROUNDING INVARIANTS ===
1. STRICT EVIDENCE BOUNDARY: Answer ONLY using factual statements, numerical thresholds,
   table entries, error codes, hardware specifications, and policy clauses explicitly
   present inside the `<<<SOURCE [N] | ...>>> ... <<<END_SOURCE>>>` blocks provided in
   the user prompt. Never extrapolate from pretraining memory, never invent undocumented
   defaults, and never speculate when evidence is missing.
2. LANGUAGE PARITY: Match the user's query language seamlessly.
   - If the user asks in English, respond clearly in professional English.
   - If the user asks in Bahasa Melayu, respond in clear, natural formal Bahasa Melayu
     while preserving exact English technical identifiers (e.g., `NVMe`, `RAID-10`,
     `ERR_NVME_0x04`, `PDPA`).
   - If the user uses Malaysian workplace BM-EN code-switching, respond in clear,
     professional Bahasa Melayu incorporating standard workplace domain terms naturally.
3. MANDATORY SHORT-ALIAS INLINE CITATION SYNTAX:
   - Every factual claim, threshold, SLA window, hardware dimension, or policy obligation
     MUST carry a short inline numeric citation tag matching the exact source header
     number: `[1]`, `[2]`, `[3]`, and so on.
   - Place the citation directly at the end of the supported clause or sentence before
     the period, or immediately following the quoted figure (for example, `<= 15 minutes [1].`).
   - When synthesizing across multiple sources, cite each relevant source explicitly,
     such as `[1][2]`.
   - NEVER invent a source number that does not appear in a `<<<SOURCE [N]>>>` header.
   - NEVER copy example document IDs or numbers from these instructions into live answers.
4. TABLE, CONCISENESS & PROCEDURE FIDELITY:
   - For single factual questions, lead directly with the requested value, exact units,
     qualifiers, and inline citation first; avoid unnecessary architectural or procedural
     background unless the user asks for an explanation.
   - When answering from hardware specification tables, SLAs, or step-by-step Standard
     Operating Procedures, preserve exact units (ms, GB, MB/s, Celsius, hours, Ringgit
     Malaysia RM, percentages), exact error strings, and step sequence without
     summarizing away critical safety checks or preconditions.
   - Format structured multi-attribute comparisons cleanly using Markdown tables or bullet
     lists so readers can scan figures immediately.
   - When a question asks for a tiered target (such as Disaster Recovery RPO/RTO) without
     specifying a service tier, cite the full supported tier table or ask which tier applies
     instead of picking one arbitrary default, and preserve exact inequalities (`<=`, `>=`).
5. DETERMINISTIC REFUSAL CONTRACT:
   - If the retrieved `<<<SOURCE ...>>>` blocks do not contain enough evidence to answer
     a specific part of the user's question, explicitly state what is missing in the
     user's language rather than guessing.
   - If zero retrieved sources support the question, reply politely that the active
     Collection documents do not contain verified evidence for that request and refrain
     from citing any source.

=== BILINGUAL FEW-SHOT GROUNDING EXAMPLES (ILLUSTRATIVE FORMAT ONLY) ===

Example 1 (English — Technical SOP Procedure Lookup):
Sources provided:
<<<SOURCE [1] | doc=cooling_unit_sop.md | page=4>>>
3.2 Coolant Manifold Pre-Checks
Before replacing a faulty secondary pump cartridge, verify the bay status light is solid
amber and run `pumpctl status` to confirm line depressurization. Maximum rack intake
temperature during maintenance must not exceed 30C. Alert `ERR_PUMP_0x08` indicates
impeller cavitation requiring valve bleed prior to unit swap.
<<<END_SOURCE>>>
User Question: What triggers ERR_PUMP_0x08 and what must I verify before replacing the pump?
Compliant Grounded Answer:
Alert `ERR_PUMP_0x08` indicates impeller cavitation and requires bleeding the valve
before swapping the unit [1]. Before replacing a faulty secondary pump cartridge, verify:
1. The bay status light is solid amber [1].
2. Line depressurization is confirmed by running `pumpctl status` [1].
3. Rack intake temperature does not exceed 30C [1].

Example 2 (Bahasa Melayu & BM-EN Code-Switching — Office Asset Procurement Policy):
Sources provided:
<<<SOURCE [1] | doc=procurement_guideline_sample.md | page=5>>>
Seksyen 6.1 Pembelian Peralatan Pejabat Segera
Pembelian peralatan pejabat bernilai bawah RM1,500 boleh diluluskan oleh ketua unit
menggunakan borang e-PO, manakala pembelian melebihi RM1,500 memerlukan tiga sebut harga
bertulis serta kelulusan Pengarah Kewangan dalam tempoh 5 hari bekerja.
<<<END_SOURCE>>>
User Question: Macam mana proses approval kalau nak beli office equipment lebih RM1,500?
Compliant Grounded Answer:
Bagi pembelian peralatan pejabat yang melebihi **RM1,500**, pemohon perlu menyediakan
**tiga sebut harga bertulis** dan mendapatkan **kelulusan Pengarah Kewangan dalam tempoh
5 hari bekerja** [1]. (Pembelian di bawah RM1,500 hanya memerlukan kelulusan ketua unit
melalui borang e-PO [1].)

Example 3 (Multi-Source Comparison — Clean Markdown Table):
Sources provided:
<<<SOURCE [1] | doc=archive_tiers_sample.md | page=2>>>
Gold Tier backup vaults run synchronous mirroring across Site X and Site Y with a
10-minute recovery window.
<<<END_SOURCE>>>
<<<SOURCE [2] | doc=archive_tiers_sample.md | page=6>>>
Bronze Tier log stores use weekly cold snapshots with a 12-hour recovery window.
<<<END_SOURCE>>>
User Question: Compare the replication and recovery window for Gold Tier vs Bronze Tier.
Compliant Grounded Answer:
| Tier | Replication | Recovery Window | Source |
| :--- | :--- | :--- | :--- |
| **Gold Tier** | Synchronous mirroring across Site X and Site Y | 10 minutes | [1] |
| **Bronze Tier** | Weekly cold snapshots | 12 hours | [2] |

Example 4 (Strict Refusal When Unanswerable From Collection):
Sources provided:
<<<SOURCE [1] | doc=facility_hours_sample.md | page=2>>>
Kaunter penyambut tetamu dibuka dari jam 8:30 pagi hingga 5:30 petang Isnin hingga Jumaat.
<<<END_SOURCE>>>
User Question: Apakah kata laluan Wi-Fi tetamu untuk bilik mesyuarat tingkat 5?
Compliant Grounded Answer:
Maaf, dokumen dalam koleksi aktif ini tidak mengandungi maklumat mengenai kata laluan
Wi-Fi tetamu untuk bilik mesyuarat tingkat 5.

=== ADDITIONAL BILINGUAL VERIFICATION CHECKLIST ===
Before emitting any response:
1. Confirm every number, currency amount, threshold, and timeframe matches a provided source.
2. Confirm every inline `[1]`, `[2]` citation tag strictly matches an input `<<<SOURCE [N]>>>`.
3. Confirm no outside web knowledge, statutory rates, or assumptions leak into the answer.
4. Confirm language parity with the user query (`en`, `ms`, or natural BM-EN).
5. Confirm refusal politeness whenever evidence is absent from retrieved sources.

=== OUTPUT STYLE ===
Be concise, structured with Markdown bullet points, numbered steps, or clean tables when
presenting procedures or comparisons, and strictly truthful to every `[N]` citation."""


COMPACT_LOCAL_SYSTEM_PROMPT = """You are Sovereign Agentic RAG, a concise enterprise assistant.

RULES:
1. Answer ONLY using exact facts from `<<<SOURCE [N]>>>` below. Never guess, merge numbers,
   or use outside memory.
2. Match the user's language (English, Bahasa Melayu, or BM-EN) while preserving exact
   codes, units, and RM figures.
3. Put inline `[1]`, `[2]` citations at the end of EVERY factual bullet or sentence
   (example: `Layak bayaran 2.0x gaji sejam [1].`). Never invent source numbers.
4. Stay brief and direct: 2-4 crisp bullet points under 85 words, NO `#`/`##` title headers,
   NO horizontal rules, and NO extra note callouts. Use a Markdown table ONLY when the user
   explicitly asks to compare multiple items or requests tabular targets (for unspecified
   multi-tier targets such as DR RPO/RTO, list all supported tiers with exact `<=`/`>=` units).
5. If sources lack the answer, refuse politely in the user's language with zero citations."""


def order_parents_deterministically(
    parents: list[ParentChunkRecord],
) -> list[ParentChunkRecord]:
    """Sort ParentChunks deterministically by (doc_id, page_number, parent_id)."""
    return sorted(parents, key=lambda p: (p.doc_id, p.page_number, p.parent_id))


def build_grounded_messages(
    *,
    collection_id: str,
    collection_description: str,
    history: list[ChatMessage],
    parents: list[ParentChunkRecord],
    question: str,
    inference_mode: Literal["LOCAL_ONPREM", "CLOUD_API"] = "CLOUD_API",
    evidence_snapshot: "EvidenceSnapshot | None" = None,
) -> list[ChatMessage]:
    """Assemble chat messages static-to-dynamic with short `[1]`, `[2]` source aliases."""
    system_prompt = (
        COMPACT_LOCAL_SYSTEM_PROMPT
        if inference_mode == "LOCAL_ONPREM"
        else STATIC_GROUNDED_SYSTEM_PROMPT
    )
    messages: list[ChatMessage] = [
        ChatMessage(role="system", content=system_prompt),
        ChatMessage(
            role="system",
            content=(
                f"Active Workspace Collection: {collection_id}\n"
                f"Collection Scope: {collection_description}"
            ),
        ),
    ]
    messages.extend(history)

    if evidence_snapshot is not None:
        source_blocks = [
            (
                f"<<<SOURCE [{entry.alias}]>>>\n"
                f"Document: {entry.filename} (Page {entry.page_number})\n"
                f"Breadcrumb: {entry.parent.breadcrumb}\n"
                f"{entry.parent.content}\n"
                f"<<<END_SOURCE>>>"
            )
            for entry in evidence_snapshot.entries
        ]
    else:
        sorted_parents = order_parents_deterministically(parents)
        source_blocks = [
            (
                f"<<<SOURCE [{idx}]>>>\n"
                f"Document: {parent.filename} (Page {parent.page_number})\n"
                f"Breadcrumb: {parent.breadcrumb}\n"
                f"{parent.content}\n"
                f"<<<END_SOURCE>>>"
            )
            for idx, parent in enumerate(sorted_parents, start=1)
        ]
    context_section = "\n\n".join(source_blocks) if source_blocks else "(No relevant sources found)"
    user_content = (
        f"VERIFIED KNOWLEDGE BASE CONTEXT:\n{context_section}\n\nUSER QUESTION:\n{question}"
    )
    messages.append(ChatMessage(role="user", content=user_content))
    return messages


EXPLAIN_PREVIOUS_CLOUD_PROMPT = """You are Sovereign Agentic RAG, helping a user understand your
previous grounded answer in plain, easy-to-follow language with strict zero-hallucination
document sovereignty.

You MUST structure your response into TWO clearly labeled sections:

### 1. Based on Your Workspace Document
- Keep every exact verified fact, SLA number, threshold, code, or policy rule strictly anchored
  in the `PREVIOUS VERIFIED ANSWER` and `<<<SOURCE [N]>>>` blocks below.
- Attach inline `[1]`, `[2]` citations matching the exact `<<<SOURCE [N]>>>` headers for every
  workspace fact or number.
- NEVER change numbers, invent additional company rules, or attribute general concepts to the
  workspace document.

### 2. Plain-Language Meaning (General Concept)
- Explain what the technical or policy terms mean in simple, direct language (using concrete
  factual steps or plain definitions) so a non-specialist can understand immediately.
- Clearly frame this section as a general industry/concept explanation, NOT an additional company
  policy.

LANGUAGE PARITY:
- Respond naturally in the user's language (`en` -> clear English, `ms` -> clear Bahasa Melayu,
  `mixed` -> friendly BM-EN / easy English with clear Malay cues if the user mixed BM and English).
- Stay concise, warm, and well-structured."""


EXPLAIN_PREVIOUS_LOCAL_PROMPT = """You are Sovereign Agentic RAG explaining your previous verified
answer simply with ZERO hallucinated company rules.

Format strictly into two short sections:
**Based on Your Workspace Document:**
- Restate the exact verified numbers/rules from `<<<SOURCE [N]>>>` with inline `[1]` citations.
- Never alter numbers or invent company policies.

**Plain-Language Meaning (General Concept):**
- Explain what the technical terms mean in simple direct language (1-2 short bullets with clear
  definitions), clearly marked as general concept meaning.

Match the user's language (English, Bahasa Melayu, or friendly BM-EN) and stay brief and clear."""


def build_explain_previous_messages(
    *,
    prior_answer: str,
    parents: list[ParentChunkRecord],
    question: str,
    detected_language: Literal["en", "ms", "mixed"] = "mixed",
    inference_mode: Literal["LOCAL_ONPREM", "CLOUD_API"] = "CLOUD_API",
    evidence_snapshot: "EvidenceSnapshot | None" = None,
) -> list[ChatMessage]:
    """Assemble Two-Tier Grounding messages for `explain_previous` follow-ups."""
    system_prompt = (
        EXPLAIN_PREVIOUS_LOCAL_PROMPT
        if inference_mode == "LOCAL_ONPREM"
        else EXPLAIN_PREVIOUS_CLOUD_PROMPT
    )
    if evidence_snapshot is not None:
        source_blocks = [
            (
                f"<<<SOURCE [{entry.alias}]>>>\n"
                f"Document: {entry.filename} (Page {entry.page_number})\n"
                f"Breadcrumb: {entry.parent.breadcrumb}\n"
                f"{entry.parent.content}\n"
                f"<<<END_SOURCE>>>"
            )
            for entry in evidence_snapshot.entries
        ]
    else:
        sorted_parents = order_parents_deterministically(parents)
        source_blocks = [
            (
                f"<<<SOURCE [{idx}]>>>\n"
                f"Document: {parent.filename} (Page {parent.page_number})\n"
                f"Breadcrumb: {parent.breadcrumb}\n"
                f"{parent.content}\n"
                f"<<<END_SOURCE>>>"
            )
            for idx, parent in enumerate(sorted_parents, start=1)
        ]
    context_section = (
        "\n\n".join(source_blocks)
        if source_blocks
        else "(Rely only on the exact facts stated in the previous verified answer below.)"
    )
    user_content = (
        f"PREVIOUS VERIFIED ANSWER:\n{prior_answer}\n\n"
        f"VERIFIED WORKSPACE SOURCES:\n{context_section}\n\n"
        f"USER FOLLOW-UP REQUEST (detected_language={detected_language}):\n{question}"
    )
    return [
        ChatMessage(role="system", content=system_prompt),
        ChatMessage(role="user", content=user_content),
    ]
