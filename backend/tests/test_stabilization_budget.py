from types import SimpleNamespace

from app.services.chat_service import ChatService


def test_semantic_first_respects_explicit_refusal():
    service = SimpleNamespace(_semantic_routing_mode="semantic_first")
    decision = SimpleNamespace(action="out_of_scope", script_class="supported")
    assert not ChatService._should_invoke_semantic(service, decision)


def test_local_receipt():
    from app.providers.local_onprem import local_receipt

    r = local_receipt(
        {"ttft_ms": 3, "total_ms": 8}, retrieval_ms=4, rerank_ms=2, cold_start=False, elapsed_ms=15
    )
    assert r["total_ms"] == 15 and r["provider_total_ms"] == 8
    assert r["cold_start"] is False and r["generation_ms"] is None


def test_conflicting_example_and_domain_are_metered_before_discovery():
    from app.agents.conversation_router import decide_conversation_action

    d = decide_conversation_action("Bagi contoh soalan temu duga untuk polisi HR")
    assert d.action == "clarify"
    assert ChatService._should_invoke_semantic(SimpleNamespace(_semantic_routing_mode="hybrid"), d)
