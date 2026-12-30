import pytest

from app.agents.conversation_router import decide_conversation_action as route


@pytest.mark.parametrize(
    "prompt",
    [
        "Can you code a calculator for my overtime?",
        "Build an overtime calculator",
        "Tolong buat kalkulator untuk bayaran OT",
        "Boleh karang e-mel untuk saya?",
        "Which city is the capital of Japan?",
        "Write a short wedding toast speech for my cousin.",
    ],
)
def test_refuse_task_even_if_domain_nouns_are_present(prompt):
    d = route(prompt)
    assert d.action == "out_of_scope"
    assert not d.needs_evidence and not d.needs_workspace_probe


@pytest.mark.parametrize(
    "prompt",
    [
        "Which files can I ask about?",
        "Dokumen apa je yang kau simpan dalam sistem ni?",
        "Fail apa yang awak simpan?",
    ],
)
def test_authorized_catalogue_without_document_search(prompt):
    assert route(prompt).action == "workspace_metadata"


@pytest.mark.parametrize(
    "prompt",
    [
        "Does the overtime policy mention a calculator?",
        "How do I claim overtime on a public holiday?",
        "Apakah kadar OT pada cuti umum?",
    ],
)
def test_answer_document_questions_with_similar_nouns(prompt):
    assert route(prompt).action == "retrieve"
