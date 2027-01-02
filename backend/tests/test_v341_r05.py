import pytest

from app.agents.validators import StreamingCitationGuard, validate_and_normalize_citations
from app.schemas.workspace import ParentChunkRecord


@pytest.fixture
def hr():
    return ParentChunkRecord(
        parent_id="a",
        collection_id="policies",
        doc_id="hr",
        page_number=2,
        content="Holiday overtime is 2.0x.",
        token_count=8,
        section_header="Pay",
        filename="hr.md",
        breadcrumb="Pay",
    )


@pytest.mark.parametrize(
    "bad",
    [
        "Bonus is 9.0x [hr:p2].",
        "Bonus is 9.0x.",
        "Bonus is **9.0x** [99].",
        "Bonus is 9.0x [1",
        "| Bonus | 9.0x | [1] |",
        "- Bonus is 9.0x [1].",
        "Bonus is 9.0x. [1]",
        "Bonus is 9.0x [hr:p2][1].",
    ],
)
def test_no_unsupported_delta_or_final_claim(hr, bad):
    text = "Holiday overtime is 2.0x [1].\n" + bad
    answer, sources = validate_and_normalize_citations(text, [hr])
    assert "9.0" not in answer
    assert "2.0x [hr:p2]" in answer
    assert [s.citation_key for s in sources] == ["[hr:p2]"]
    for size in (1, 7, len(text)):
        guard = StreamingCitationGuard([hr])
        result = "".join(guard.feed(text[i : i + size]) for i in range(0, len(text), size))
        assert (result + guard.flush()).strip() == answer


def test_release_completed_claim_before_end_and_hold_next(hr):
    g = StreamingCitationGuard([hr])
    assert g.feed("Holiday overtime is 2.0x [") == ""
    assert g.feed("1]. Bonus is 9.0x").strip() == "Holiday overtime is 2.0x [hr:p2]."
    assert not g.feed(" [1].")
    assert not g.flush().strip()


@pytest.mark.parametrize("separator", [". ", " and ", ", but ", "; ", "\n- "])
def test_supported_part_survives_bad_second_claim(hr, separator):
    text = "Holiday overtime is 2.0x [1]" + separator + "Bonus is 9.0x [1]."
    answer, refs = validate_and_normalize_citations(text, [hr])
    assert "2.0x" in answer and "9.0x" not in answer and len(refs) == 1
    guard = StreamingCitationGuard([hr])
    assert ("".join(guard.feed(c) for c in text) + guard.flush()).strip() == answer


def test_overlong_unit_never_leaks_its_tail(hr):
    guard = StreamingCitationGuard([hr])
    assert guard.feed("a" * 4100) == ""
    assert guard.feed("9.0x [1].\n") == ""
    assert guard.feed("Holiday overtime is 2.0x [1].\n").strip().endswith("[hr:p2].")
