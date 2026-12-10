"""Tests for integrate_page (cognilens.core.integrate) with a scripted fake LLM."""

from __future__ import annotations

from typing import Any

import pytest

from cognilens.config import LLMConfig, LLMProvider
from cognilens.core.integrate import (
    IntegratePageError,
    integrate_page,
    split_sections,
    uncited_blocks,
)
from cognilens.llm.base import ContextWindowExceededError, LLMClient, LLMResponse


class ScriptedLLM(LLMClient):
    """Returns a fixed content / finish_reason and records every call."""

    def __init__(
        self,
        content: str = "<<<DONE>>>\n",
        finish_reason: str | None = "stop",
        raises: Exception | None = None,
    ) -> None:
        self.content = content
        self.finish_reason = finish_reason
        self.raises = raises
        self.calls: list[dict[str, Any]] = []

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.7,
        model: str | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {"prompt": prompt, "max_tokens": max_tokens, "model": model, "temperature": temperature}
        )
        if self.raises is not None:
            raise self.raises
        return LLMResponse(
            content=self.content,
            model=model or "scripted",
            tokens_used=0,
            finish_reason=self.finish_reason,
        )

    async def count_tokens(self, text: str) -> int:
        return len(text) // 4

    async def health_check(self) -> bool:
        return True


CONFIG = LLMConfig(provider=LLMProvider.MOCK, model="light", context_window=98304)

PAGE = (
    "Intro line. (src: s1)\n"
    "\n"
    "# Alpha\n"
    "\n"
    "Alpha claim A. (src: s1#msg-1)\n"
    "\n"
    "Alpha claim B. (src: s1#msg-2)\n"
    "\n"
    "# Beta\n"
    "\n"
    "```\n"
    "# not a heading\n"
    "```\n"
    "\n"
    "Beta text. (src: s1)\n"
)
SRC = [{"key": "s2", "content": "New fact about alpha from msg-9."}]


async def run(llm: ScriptedLLM, page: str = PAGE, **kw: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        "existing_page": page,
        "sources": SRC,
        "schema": "",
        "topic": "Alpha and Beta",
        "known_keys": ["s1"] if page else [],
    }
    args.update(kw)
    return await integrate_page(llm, kw.pop("config", CONFIG), **args)


async def fails(code: str, llm: ScriptedLLM, **kw: Any) -> IntegratePageError:
    with pytest.raises(IntegratePageError) as ei:
        await run(llm, **kw)
    assert ei.value.code == code, str(ei.value)
    assert str(ei.value).startswith(f"integrate_page:{code}: ")
    return ei.value


# ---------------------------------------------------------------- sections


def test_split_sections_roundtrip_and_fence() -> None:
    secs = split_sections(PAGE)
    assert [s.id for s in secs] == ["S0", "S1", "S2"]
    assert "".join(s.text for s in secs) == PAGE
    assert "# not a heading" in secs[2].text


def test_split_sections_no_s0_when_page_starts_with_heading() -> None:
    secs = split_sections("# A\nx\n# B\ny\n")
    assert [s.id for s in secs] == ["S1", "S2"]
    assert split_sections("") == []


# ---------------------------------------------------------------- T1..T3


async def test_t1_empty_page_builds_cited_page() -> None:
    llm = ScriptedLLM(
        "<<<EDIT op=insert_after id=END>>>\n# Alpha\n\nFact one. (src: s2#msg-9)\n\n"
        "- item (src: s2)\n<<<DONE>>>\n"
    )
    r = await run(llm, page="")
    assert r["updated_page"] == "# Alpha\n\nFact one. (src: s2#msg-9)\n\n- item (src: s2)\n"
    assert r["used_sources"] == ["s2"]
    assert r["conflicts"] == []
    assert r["finish_reason"] == "stop"
    assert r["edits"] == [{"op": "insert_after", "section": "END"}]
    assert "quality_score" not in r


async def test_empty_page_refuses_section_ids() -> None:
    llm = ScriptedLLM("<<<EDIT op=append id=S0>>>\nx (src: s2)\n<<<DONE>>>\n")
    await fails("invalid_edit", llm, page="")


async def test_untouched_sections_are_byte_identical() -> None:
    """T2: no conflict -- untouched sections survive byte for byte, conflicts empty."""
    llm = ScriptedLLM("<<<EDIT op=append id=S1>>>\nAlpha claim C. (src: s2#msg-9)\n<<<DONE>>>\n")
    r = await run(llm)
    secs = split_sections(PAGE)
    page = r["updated_page"]
    assert page.startswith(secs[0].text + secs[1].text)  # S0 and S1 kept as prefix
    assert page.endswith(secs[2].text)  # S2 untouched
    assert "Alpha claim C. (src: s2#msg-9)" in page
    assert r["conflicts"] == []
    assert r["used_sources"] == ["s2"]
    assert len(page) > len(PAGE)


async def test_t3_replace_with_conflict_returns_before() -> None:
    llm = ScriptedLLM(
        "<<<EDIT op=replace id=S1>>>\n# Alpha\n\nAlpha claim A2. (src: s2#msg-9)\n\n"
        "Alpha claim B. (src: s1#msg-2)\n"
        "<<<CONFLICT section=S1>>>\nclaim: A\nexisting: Alpha claim A.\n"
        "incoming: Alpha claim A2.\nsource_ref: s2#msg-9\n<<<DONE>>>\n"
    )
    r = await run(llm)
    secs = split_sections(PAGE)
    assert r["conflicts"] == [
        {
            "section": "S1",
            "claim": "A",
            "existing": "Alpha claim A.",
            "incoming": "Alpha claim A2.",
            "source_ref": "s2#msg-9",
        }
    ]
    assert r["edits"] == [{"op": "replace", "section": "S1", "before": secs[1].text}]
    assert r["used_sources"] == ["s2"]  # s1 is cited but is a known key, not a new source
    assert r["conflict_sources"] == ["s2"]
    assert r["updated_page"].startswith(secs[0].text)
    assert r["updated_page"].endswith(secs[2].text)
    assert "Alpha claim B. (src: s1#msg-2)" in r["updated_page"]


async def test_conflict_only_key_is_not_in_used_sources() -> None:
    llm = ScriptedLLM(
        "<<<CONFLICT section=S1>>>\nclaim: A\nexisting: a\nincoming: b\n"
        "source_ref: s2\n<<<DONE>>>\n"
    )
    r = await run(llm)
    assert r["updated_page"] == PAGE
    assert r["used_sources"] == []
    assert r["conflict_sources"] == ["s2"]


# ---------------------------------------------------------------- T4 completion


@pytest.mark.parametrize("reason", ["length", "content_filter", None])
async def test_t4_non_stop_finish_reason_is_incomplete(reason: str | None) -> None:
    llm = ScriptedLLM("<<<EDIT op=append id=S1>>>\nx (src: s2)\n<<<DONE>>>\n", reason)
    err = await fails("incomplete", llm)
    assert repr(reason) in err.detail


async def test_t4_missing_terminator_is_incomplete() -> None:
    await fails("incomplete", ScriptedLLM("<<<EDIT op=append id=S1>>>\nx (src: s2)\n"))


# ---------------------------------------------------------------- T5 / T7 budget


async def test_t5_budget_is_not_a_fraction_of_input() -> None:
    llm = ScriptedLLM()
    await run(llm)
    page_tokens = len(PAGE) // 4
    src_tokens = len(SRC[0]["content"]) // 4
    assert llm.calls[0]["max_tokens"] == page_tokens + src_tokens + 1024
    assert llm.calls[0]["max_tokens"] > page_tokens
    assert llm.calls[0]["model"] == "light"
    assert llm.calls[0]["temperature"] == 0.2


async def test_t7_input_too_long_does_not_call_generate() -> None:
    llm = ScriptedLLM()
    small = LLMConfig(provider=LLMProvider.MOCK, model="light", context_window=2000)
    with pytest.raises(IntegratePageError) as ei:
        await integrate_page(
            llm,
            small,
            existing_page=PAGE,
            sources=[{"key": "s2", "content": "x" * 8000}],
            schema="",
            topic="t",
            known_keys=["s1"],
        )
    assert ei.value.code == "input_too_long"
    assert llm.calls == []


async def test_backend_context_window_error_is_input_too_long() -> None:
    exc = ContextWindowExceededError(
        input_tokens=1, context_window=1, safety_margin=0, model="light"
    )
    await fails("input_too_long", ScriptedLLM(raises=exc))


async def test_backend_failure_is_backend_error() -> None:
    await fails("backend_error", ScriptedLLM(raises=RuntimeError("boom")))


# ---------------------------------------------------------------- T6 grammar


@pytest.mark.parametrize(
    "content",
    [
        "preamble\n<<<DONE>>>\n",
        "<<<EDIT op=append id=S1>>>\nx (src: s2)\n<<<DONE>>>\ntrailing\n",
        "<<<EDIT op=append id=S1>>>\nx (src: s2)\n<<<DONE>>>\n<<<EDIT op=append id=S2>>>\n",
        "<<<EDIT op=append id=S1>>>\n<<<not a delimiter\n<<<DONE>>>\n",
        "<<<EDIT op=delete id=S1>>>\n<<<DONE>>>\n",
        "```\n<<<DONE>>>\n```\n",
    ],
)
async def test_t6_grammar_violations_are_malformed(content: str) -> None:
    await fails("malformed_output", ScriptedLLM(content))


@pytest.mark.parametrize(
    "fields",
    [
        "claim: a\nexisting: b\nincoming: c\n",  # missing
        "claim: a\nclaim: a\nexisting: b\nincoming: c\nsource_ref: s2\n",  # duplicate
        "claim: a\nexisting: b\nincoming: c\nsource_ref: s2\nnote: x\n",  # unknown
        "claim: a\nexisting: \nincoming: c\nsource_ref: s2\n",  # empty
    ],
)
async def test_t6_conflict_fields_must_be_exactly_four(fields: str) -> None:
    content = f"<<<CONFLICT section=S1>>>\n{fields}<<<DONE>>>\n"
    await fails("malformed_output", ScriptedLLM(content))


async def test_conflict_unknown_section_is_invalid_edit() -> None:
    content = (
        "<<<CONFLICT section=S9>>>\nclaim: a\nexisting: b\nincoming: c\n"
        "source_ref: s2\n<<<DONE>>>\n"
    )
    await fails("invalid_edit", ScriptedLLM(content))


async def test_replace_without_conflict_is_refused() -> None:
    llm = ScriptedLLM("<<<EDIT op=replace id=S1>>>\n# Alpha\n\nnew (src: s2)\n<<<DONE>>>\n")
    await fails("invalid_edit", llm)


@pytest.mark.parametrize(
    "content",
    [
        "<<<EDIT op=append id=S9>>>\nx (src: s2)\n<<<DONE>>>\n",  # unknown id
        "<<<EDIT op=append id=END>>>\nx (src: s2)\n<<<DONE>>>\n",  # END only for insert_after
        "<<<EDIT op=append id=S1>>>\n\n<<<DONE>>>\n",  # empty body
        # two replaces on one id
        (
            "<<<EDIT op=replace id=S1>>>\na (src: s2)\n<<<EDIT op=replace id=S1>>>\nb (src: s2)\n"
            "<<<CONFLICT section=S1>>>\nclaim: a\nexisting: b\nincoming: c\nsource_ref: s2\n"
            "<<<DONE>>>\n"
        ),
        # append + replace on one id
        (
            "<<<EDIT op=append id=S1>>>\na (src: s2)\n<<<EDIT op=replace id=S1>>>\nb (src: s2)\n"
            "<<<CONFLICT section=S1>>>\nclaim: a\nexisting: b\nincoming: c\nsource_ref: s2\n"
            "<<<DONE>>>\n"
        ),
    ],
)
async def test_t6_invalid_edits(content: str) -> None:
    await fails("invalid_edit", ScriptedLLM(content))


# ---------------------------------------------------------------- sources


async def test_unknown_key_in_edit_body() -> None:
    await fails(
        "unknown_source_key",
        ScriptedLLM("<<<EDIT op=append id=S1>>>\nx (src: s7)\n<<<DONE>>>\n"),
    )


async def test_unknown_key_in_conflict_source_ref() -> None:
    content = (
        "<<<CONFLICT section=S1>>>\nclaim: a\nexisting: b\nincoming: c\n"
        "source_ref: s1#msg-1\n<<<DONE>>>\n"
    )
    await fails("unknown_source_key", ScriptedLLM(content))  # s1 is known, not a new source


async def test_known_key_may_be_cited_in_edit_body() -> None:
    llm = ScriptedLLM("<<<EDIT op=append id=S1>>>\nx (src: s1#msg-2; s2)\n<<<DONE>>>\n")
    r = await run(llm)
    assert r["used_sources"] == ["s2"]


async def test_known_keys_overlapping_sources_is_invalid_input() -> None:
    await fails("invalid_input", ScriptedLLM(), known_keys=["s1", "s2"])


async def test_existing_page_citing_unregistered_key_is_invalid_input() -> None:
    llm = ScriptedLLM()
    await fails("invalid_input", llm, known_keys=[])
    assert llm.calls == []


@pytest.mark.parametrize(
    "body",
    [
        "paragraph without citation",
        "- item one (src: s2)\n- item two",
        "| h |\n|---|\n| row (src: s2) |\n| row two |",
        "line one (src: s2)\n\nline two",
    ],
)
async def test_unsourced_claim(body: str) -> None:
    content = f"<<<EDIT op=append id=S1>>>\n{body}\n<<<DONE>>>\n"
    await fails("unsourced_claim", ScriptedLLM(content))


def test_uncited_blocks_units() -> None:
    body = (
        "## Heading\n"
        "wrapped paragraph\ncontinues here (src: s2)\n\n"
        "- item\n  continuation (src: s2)\n\n"
        "| h1 | h2 |\n|----|----|\n| a | b (src: s2) |\n\n"
        "```\ncode without citation\n```\n\n"
        "---\n"
    )
    assert uncited_blocks(body) == []


# ---------------------------------------------------------------- frontmatter


async def test_frontmatter_in_input_is_refused() -> None:
    llm = ScriptedLLM()
    await fails("invalid_input", llm, page="﻿\n---\ntitle: x\n---\n# A\n")
    assert llm.calls == []


async def test_frontmatter_in_output_is_refused() -> None:
    llm = ScriptedLLM(
        "<<<EDIT op=insert_after id=END>>>\n---\ntitle: x (src: s2)\n---\n# A\n\nx (src: s2)\n"
        "<<<DONE>>>\n"
    )
    await fails("invalid_edit", llm, page="")


# ---------------------------------------------------------------- input


@pytest.mark.parametrize(
    "kw",
    [
        {"topic": ""},
        {"topic": "two\nlines"},
        {"sources": []},
        {"sources": [{"key": "s2", "content": ""}]},
        {"sources": [{"key": "bad key", "content": "x"}]},
        {"sources": [{"key": "s2", "content": "x"}, {"key": "s2", "content": "y"}]},
    ],
)
async def test_invalid_input(kw: dict[str, Any]) -> None:
    llm = ScriptedLLM()
    await fails("invalid_input", llm, **kw)
    assert llm.calls == []


# ---------------------------------------------------------------- PR-gate round 1


def test_table_without_outer_pipes_checks_each_data_row() -> None:
    body = "Name | Value\n--- | ---\nFirst | supported (src: s2)\nSecond | unsupported\n"
    assert uncited_blocks(body) == ["Second | unsupported"]


def test_table_without_outer_pipes_all_rows_cited() -> None:
    body = "Name | Value\n:--|--:\nFirst | a (src: s2)\nSecond | b (src: s2)\n\nAfter. (src: s2)\n"
    assert uncited_blocks(body) == []


def test_table_with_outer_pipes_checks_each_data_row() -> None:
    body = "| h1 | h2 |\n|----|----|\n| a | b (src: s2) |\n| c | d |\n"
    assert uncited_blocks(body) == ["| c | d |"]


def test_table_interrupting_paragraph_checks_rows() -> None:
    body = "Lead text. (src: s2)\nName | Value\n--- | ---\nFirst | x\n"
    assert uncited_blocks(body) == ["First | x"]


# ---------------------------------------------------------------- PR-gate round 2


def test_list_after_table_keeps_list_item_citation() -> None:
    body = (
        "Name | Value\n--- | ---\nFirst | supported (src: s2)\n"
        "- Supported item\n  continuation with its citation (src: s2)\n"
    )
    assert uncited_blocks(body) == []


def test_list_after_table_uncited_item_is_reported() -> None:
    body = "Name | Value\n--- | ---\nFirst | a (src: s2)\n- Bare item\n"
    assert uncited_blocks(body) == ["- Bare item"]


@pytest.mark.parametrize("line", ["> quoted", "***", "1. numbered"])
def test_other_blocks_end_table(line: str) -> None:
    body = f"Name | Value\n--- | ---\nFirst | a (src: s2)\n{line}\nmore (src: s2)\n"
    assert uncited_blocks(body) == []


def test_heading_after_table_ends_it_and_next_rows_are_paragraph() -> None:
    body = "A | B\n--- | ---\nx | y (src: s2)\n# H\nplain\nline (src: s2)\n"
    assert uncited_blocks(body) == []


async def test_list_after_table_edit_succeeds() -> None:
    body = (
        "Name | Value\n--- | ---\nFirst | supported (src: s2)\n"
        "- Supported item\n  continuation with its citation (src: s2)"
    )
    content = f"<<<EDIT op=append id=S1>>>\n{body}\n<<<DONE>>>\n"
    result = await run(ScriptedLLM(content))
    assert "- Supported item" in result["updated_page"]


async def test_unpiped_table_with_uncited_row_is_unsourced_claim() -> None:
    body = "Name | Value\n--- | ---\nFirst | supported (src: s2)\nSecond | unsupported"
    content = f"<<<EDIT op=append id=S1>>>\n{body}\n<<<DONE>>>\n"
    await fails("unsourced_claim", ScriptedLLM(content))


@pytest.mark.parametrize("op", ["append", "replace", "insert_after"])
async def test_edit_leaving_fence_open_is_refused(op: str) -> None:
    head = "# Alpha\n\n" if op == "replace" else ""
    conflict = (
        "<<<CONFLICT section=S1>>>\nclaim: c\nexisting: e\nincoming: i\nsource_ref: s2\n"
        if op == "replace"
        else ""
    )
    content = (
        f"<<<EDIT op={op} id=S1>>>\n{head}Added fact. (src: s2)\n\n```\n{conflict}<<<DONE>>>\n"
    )
    err = await fails("invalid_edit", ScriptedLLM(content))
    assert "code fence open" in err.detail


async def test_end_insert_leaving_fence_open_is_refused() -> None:
    content = "<<<EDIT op=insert_after id=END>>>\n# New\n\nText. (src: s2)\n\n~~~\n<<<DONE>>>\n"
    await fails("invalid_edit", ScriptedLLM(content))


async def test_append_after_section_ending_in_open_fence_is_refused() -> None:
    page = "# Alpha\n\nA. (src: s1)\n\n# Beta\n\n```\nunclosed code\n"
    content = "<<<EDIT op=append id=S2>>>\nAdded. (src: s2)\n<<<DONE>>>\n"
    err = await fails("invalid_edit", ScriptedLLM(content), page=page)
    assert "inside an open code fence" in err.detail


async def test_balanced_fence_in_edit_keeps_next_section_a_heading() -> None:
    content = (
        "<<<EDIT op=append id=S1>>>\nAdded fact. (src: s2)\n\n```\ncode\n```\n<<<DONE>>>\n"
    )
    out = await run(ScriptedLLM(content))
    ids = [s.id for s in split_sections(out["updated_page"])]
    assert ids == ["S0", "S1", "S2"]
    assert split_sections(out["updated_page"])[2].text == split_sections(PAGE)[2].text


class CountFailsLLM(ScriptedLLM):
    """count_tokens raises on the ``fail_on``-th call (1-based)."""

    def __init__(self, fail_on: int, content: str) -> None:
        super().__init__(content)
        self.fail_on = fail_on
        self.counts = 0

    async def count_tokens(self, text: str) -> int:
        self.counts += 1
        if self.counts == self.fail_on:
            raise RuntimeError("tokenizer down")
        return len(text) // 4


async def test_count_tokens_failure_before_generation_is_backend_error() -> None:
    llm = CountFailsLLM(1, "<<<EDIT op=append id=S1>>>\nX. (src: s2)\n<<<DONE>>>\n")
    err = await fails("backend_error", llm)
    assert "count_tokens" in err.detail
    assert llm.calls == []


async def test_count_tokens_failure_after_generation_is_backend_error() -> None:
    content = "<<<EDIT op=append id=S1>>>\nX. (src: s2)\n<<<DONE>>>\n"
    ok = CountFailsLLM(0, content)
    await run(ok)
    llm = CountFailsLLM(ok.counts, content)  # fail on the last count: response.content
    err = await fails("backend_error", llm)
    assert "count_tokens" in err.detail
    assert len(llm.calls) == 1


# ---------------------------------------------------------------- PR-gate (#10) round 1


def test_blockquote_paragraphs_are_checked_separately() -> None:
    body = "> Supported paragraph. (src: s2)\n>\n> Unsupported paragraph.\n"
    assert uncited_blocks(body) == ["Unsupported paragraph."]


async def test_blockquote_uncited_paragraph_is_unsourced_claim() -> None:
    body = "> Supported paragraph. (src: s2)\n>\n> Unsupported paragraph."
    await fails(
        "unsourced_claim", ScriptedLLM(f"<<<EDIT op=append id=S1>>>\n{body}\n<<<DONE>>>\n")
    )


def test_blockquote_paragraphs_each_cited() -> None:
    body = "> First. (src: s2)\n>\n> Second\n> wrapped. (src: s2)\n"
    assert uncited_blocks(body) == []


def test_blockquote_interrupting_paragraph_is_checked_on_its_own() -> None:
    body = "Lead. (src: s2)\n> Quoted claim.\n"
    assert uncited_blocks(body) == ["Quoted claim."]


def test_blockquote_lazy_continuation_joins_paragraph() -> None:
    body = "> Quoted claim\ncontinued lazily. (src: s2)\n"
    assert uncited_blocks(body) == []


def test_blockquote_lazy_line_not_after_blank_quote_line() -> None:
    body = "> Quoted. (src: s2)\n>\nOutside paragraph.\n"
    assert uncited_blocks(body) == ["Outside paragraph."]


def test_nested_blockquote_and_list_inside_quote() -> None:
    body = "> > Deep. (src: s2)\n> >\n> > Deeper bare.\n> - item (src: s2)\n> - bare item\n"
    assert uncited_blocks(body) == ["Deeper bare.", "- bare item"]


def test_fence_inside_blockquote_is_not_checked_and_does_not_swallow() -> None:
    body = "> ```\n> code\n> ```\n> After fence bare.\n"
    assert uncited_blocks(body) == ["After fence bare."]


# ---------------------------------------------------------------- PR-gate (#11) round 1


def test_lazy_line_after_quoted_heading_is_checked_on_its_own() -> None:
    body = "> # Heading\nUnsupported outside claim.\n> Supported quoted claim. (src: s2)\n"
    assert uncited_blocks(body) == ["Unsupported outside claim."]


async def test_lazy_line_after_quoted_heading_is_unsourced_claim() -> None:
    body = "> # Heading\nUnsupported outside claim.\n> Supported quoted claim. (src: s2)"
    await fails(
        "unsourced_claim", ScriptedLLM(f"<<<EDIT op=append id=S1>>>\n{body}\n<<<DONE>>>\n")
    )


@pytest.mark.parametrize(
    "quoted",
    [
        "> ***",  # horizontal rule
        "> ```\n> code\n> ```",  # closed fence
        "> Title (src: s2)\n> ===",  # setext heading
        "> | a | b |\n> |---|---|\n> | c (src: s2) | d (src: s2) |",  # table row
        ">     indented code (src: s2)",  # indented code (itself checked as text)
        "> > # Nested heading",  # heading inside a nested quote
    ],
)
def test_lazy_line_after_non_paragraph_quote_content_is_checked_on_its_own(quoted: str) -> None:
    body = f"{quoted}\nUnsupported outside claim.\n> Supported quoted claim. (src: s2)\n"
    assert uncited_blocks(body) == ["Unsupported outside claim."]


@pytest.mark.parametrize(
    "quoted",
    [
        ">   # Heading (src: s2)",  # the gate's example: 2 spaces after "> "
        "> #\tTab heading (src: s2)",  # tab after the hashes
        "> #",  # empty heading
        "> >    ### Nested indented heading (src: s2)",  # 3 spaces, nested quote
    ],
)
def test_lazy_line_after_indented_quoted_heading_is_checked_on_its_own(quoted: str) -> None:
    body = f"{quoted}\nUnsupported outside claim.\n> Supported quoted claim. (src: s2)\n"
    assert uncited_blocks(body) == ["Unsupported outside claim."]


async def test_lazy_line_after_indented_quoted_heading_is_unsourced_claim() -> None:
    body = ">   # Heading (src: s2)\nUnsupported outside claim.\n> Supported quoted claim. (src: s2)"
    await fails(
        "unsourced_claim", ScriptedLLM(f"<<<EDIT op=append id=S1>>>\n{body}\n<<<DONE>>>\n")
    )


def test_line_after_indented_heading_is_checked_on_its_own() -> None:
    body = "   # Heading (src: s2)\nUnsupported claim.\n"
    assert uncited_blocks(body) == ["Unsupported claim."]


def test_four_space_hash_line_is_still_paragraph_text() -> None:
    # 4+ spaces is indented code / paragraph continuation, not a heading
    body = "Claim\n    # not a heading (src: s2)\n"
    assert uncited_blocks(body) == []


def test_hashes_without_space_are_paragraph_text() -> None:
    body = "> #hashtag claim\ncontinued lazily. (src: s2)\n"
    assert uncited_blocks(body) == []


def test_lazy_line_continues_nested_quote_paragraph() -> None:
    body = "> > Nested claim\ncontinued lazily. (src: s2)\n"
    assert uncited_blocks(body) == []


def test_lazy_line_continues_quoted_list_item() -> None:
    body = "> - item\ncontinued lazily. (src: s2)\n"
    assert uncited_blocks(body) == []


@pytest.mark.parametrize(
    "body",
    [
        "> Compare A | B\ncontinued explanation. (src: s2)\n",  # gate round 2 example
        "> > Compare A | B\ncontinued explanation. (src: s2)\n",  # nested quote
        "> - item A | B\ncontinued explanation. (src: s2)\n",  # list item
        # a table that a blank line closed does not keep a later paragraph in table context
        (
            "> | a | b |\n> |---|---|\n> | c (src: s2) | d (src: s2) |\n>\n> Compare A | B\n"
            "continued explanation. (src: s2)\n"
        ),
    ],
)
def test_lazy_line_continues_quoted_paragraph_with_pipe(body: str) -> None:
    assert uncited_blocks(body) == []


@pytest.mark.parametrize(
    "quoted",
    [
        "> a | b\n> ---|---",  # header + delimiter without outer pipes
        "> a | b\n> ---|---\n> c (src: s2) | d",  # data row without outer pipes
        "> Intro. (src: s2)\n> a | b\n> ---|---\n> c (src: s2) | d",  # table after paragraph
    ],
)
def test_lazy_line_after_quoted_table_without_outer_pipes_is_checked(quoted: str) -> None:
    body = f"{quoted}\nUnsupported outside claim.\n> Supported quoted claim. (src: s2)\n"
    assert uncited_blocks(body) == ["Unsupported outside claim."]


async def test_quoted_paragraph_with_pipe_and_lazy_continuation_is_accepted() -> None:
    body = "> Compare A | B\ncontinued explanation. (src: s2)"
    r = await run(ScriptedLLM(f"<<<EDIT op=append id=S1>>>\n{body}\n<<<DONE>>>\n"))
    assert body in r["updated_page"]


def test_deeply_nested_blockquote_does_not_recurse() -> None:
    assert uncited_blocks("> " * 2000 + "Claim. (src: s2)") == []
    assert uncited_blocks("> " * 2000 + "Claim.") == ["Claim."]


def test_nested_quote_results_keep_document_order() -> None:
    body = "First.\n\n> > Second.\n>\n> Third.\n\nFourth.\n"
    assert uncited_blocks(body) == ["First.", "Second.", "Third.", "Fourth."]
