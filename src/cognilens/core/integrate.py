"""Section-level page integration for the ``integrate_page`` tool.

The model does not regenerate the page. It emits section-level edit
instructions in a delimiter format (see ``INTEGRATE_PAGE_TEMPLATE``); this
module splits the existing page into sections, parses and validates the
instructions fail-closed, and applies them. Sections no instruction names
are copied byte for byte.

What the structure guarantees, and what it does not
---------------------------------------------------
Structurally guaranteed (pinned by ``tests/unit/test_integrate.py``):

* a section no edit names is byte-identical in ``updated_page``
  (``test_untouched_sections_are_byte_identical``);
* a ``replace`` without a ``CONFLICT`` naming the same section is refused
  (``test_replace_without_conflict_is_refused``);
* an edit that would leave a code fence open over the text after it is
  refused (``test_edit_leaving_fence_open_is_refused``,
  ``test_end_insert_leaving_fence_open_is_refused``,
  ``test_append_after_section_ending_in_open_fence_is_refused``).

Not guaranteed: whether a ``replace`` kept the claims inside that section
the new source did not overturn, and whether an ``append`` that contradicts
the existing text came with a ``CONFLICT``. Those are meaning, not
structure; they are asked for in the prompt and measured on the real model.
To let the caller check, every ``replace`` returns the section's previous
text as ``before`` in ``edits``.

The citation check (``unsourced_claim``) checks *placement*: every
paragraph, list item and table data row an edit adds must carry at least one
``(src: ...)``; table rows are checked one by one, with or without outer
pipes (``test_table_without_outer_pipes_checks_each_data_row``); inside a
block quote each paragraph is checked on its own
(``test_blockquote_paragraphs_are_checked_separately``). It does not
judge whether the citation supports the claim.

Every failure raises :class:`IntegratePageError`, a ``ToolError`` whose
message is ``integrate_page:<code>: <detail>``; backend failures in
``generate`` and ``count_tokens`` become ``backend_error``
(``test_backend_failure_is_backend_error``,
``test_count_tokens_failure_before_generation_is_backend_error``,
``test_count_tokens_failure_after_generation_is_backend_error``). There is
no success-shaped failure value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from fastmcp.exceptions import ToolError

from cognilens.config import LLMConfig
from cognilens.llm.base import ContextWindowExceededError, LLMClient
from cognilens.prompts.templates import (
    INTEGRATE_PAGE_EMPTY_NOTE,
    INTEGRATE_PAGE_SYSTEM_PROMPT,
    INTEGRATE_PAGE_TEMPLATE,
)

ERROR_CODES = frozenset(
    {
        "invalid_input",
        "input_too_long",
        "incomplete",
        "malformed_output",
        "invalid_edit",
        "unknown_source_key",
        "unsourced_claim",
        "backend_error",
    }
)

# Output budget headroom on top of "existing page + new sources" (design D4).
BUDGET_HEADROOM_TOKENS = 1024
TEMPERATURE = 0.2

_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
_CITATION_RE = re.compile(r"\(src:([^)]*)\)")
_CITATION_ITEM_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_-]*)(#[^\s;()#]+)?$")
_HEADING_RE = re.compile(r"^#{1,6} ")
# An ATX heading as Markdown reads it (up to 3 leading spaces, then 1-6 ``#``
# and a space, tab or end of line). Used by the citation block checks;
# page sectioning keeps the stricter ``_HEADING_RE``.
_ATX_HEADING_RE = re.compile(r"^ {0,3}#{1,6}(?:[ \t]|$)")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_EDIT_RE = re.compile(r"^<<<EDIT op=(append|replace|insert_after) id=(S\d+|END)>>>$")
_CONFLICT_RE = re.compile(r"^<<<CONFLICT section=(S\d+)>>>$")
_DONE_LINE = "<<<DONE>>>"
_CONFLICT_FIELDS = ("claim", "existing", "incoming", "source_ref")
_FIELD_RE = re.compile(r"^([a-z_]+):(.*)$")
_LIST_ITEM_RE = re.compile(r"^\s*([-*+]|\d+[.)])\s+")
_HR_RE = re.compile(r"^ {0,3}([-*_])(\s*\1){2,}\s*$")
_SETEXT_RE = re.compile(r"^ {0,3}(=+|-+)\s*$")
_QUOTE_RE = re.compile(r"^ {0,3}> ?")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")


class IntegratePageError(ToolError):
    """A failed ``integrate_page`` call. Message: ``integrate_page:<code>: <detail>``."""

    def __init__(self, code: str, detail: str) -> None:
        if code not in ERROR_CODES:  # a typo here must not invent a new code
            raise ValueError(f"unknown integrate_page error code {code!r}")
        self.code = code
        self.detail = detail
        super().__init__(f"integrate_page:{code}: {detail}")


@dataclass
class Section:
    id: str
    text: str


@dataclass
class Edit:
    op: str
    target: str
    body: str


@dataclass
class Conflict:
    section: str
    claim: str
    existing: str
    incoming: str
    source_ref: str

    def as_dict(self) -> dict[str, str]:
        return {
            "section": self.section,
            "claim": self.claim,
            "existing": self.existing,
            "incoming": self.incoming,
            "source_ref": self.source_ref,
        }


@dataclass
class ParsedResponse:
    edits: list[Edit] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)


# --------------------------------------------------------------------------
# Page structure
# --------------------------------------------------------------------------


def _closes_fence(line: str, fence: str) -> bool:
    """A bare run of the opening fence character, at least as long, closes it."""
    m = _FENCE_RE.match(line)
    return bool(
        m
        and m.group(1)[0] == fence[0]
        and len(m.group(1)) >= len(fence)
        and line.strip() == m.group(1)
    )


def split_sections(page: str) -> list[Section]:
    """Split ``page`` at heading lines (``^#{1,6} ``) outside code fences.

    Text before the first heading is ``S0`` (omitted when empty); each
    heading starts ``S1..Sn``. Concatenating the ``text`` of the result
    reproduces ``page`` exactly.
    """
    if not page:
        return []
    chunks: list[list[str]] = [[]]
    fence: str | None = None
    for line in page.splitlines(keepends=True):
        bare = line.rstrip("\r\n")
        m = _FENCE_RE.match(bare)
        if fence is None:
            if m:
                fence = m.group(1)
            elif _HEADING_RE.match(bare):
                chunks.append([])
        elif _closes_fence(bare, fence):
            fence = None
        chunks[-1].append(line)
    sections: list[Section] = []
    if chunks[0]:
        sections.append(Section("S0", "".join(chunks[0])))
    for i, chunk in enumerate(chunks[1:], start=1):
        sections.append(Section(f"S{i}", "".join(chunk)))
    return sections


def has_frontmatter(text: str) -> bool:
    """True when the first line (ignoring a BOM and leading blank lines) is ``---``.

    Used for both the input page and the assembled output. A ``---`` used as a
    horizontal rule in that position is refused too: the rule is "no leading
    ``---``", without trying to tell YAML from Markdown.
    """
    for line in text.lstrip("﻿").splitlines():
        if line.strip() == "":
            continue
        return line.rstrip("\r\n") == "---"
    return False


def cited_keys(text: str) -> list[str]:
    """Keys cited by ``(src: ...)`` in ``text``, in order of first appearance.

    Raises ``unknown_source_key`` for a citation item that is not ``key`` or
    ``key#anchor``.
    """
    keys: list[str] = []
    for m in _CITATION_RE.finditer(text):
        items = [it.strip() for it in m.group(1).split(";")]
        if not any(items):
            raise IntegratePageError("unknown_source_key", f"empty citation {m.group(0)!r}")
        for item in items:
            im = _CITATION_ITEM_RE.match(item)
            if not im:
                raise IntegratePageError(
                    "unknown_source_key", f"unparseable citation item {item!r} in {m.group(0)!r}"
                )
            if im.group(1) not in keys:
                keys.append(im.group(1))
    return keys


def _is_table_start(lines: list[str], i: int) -> bool:
    """``lines[i]`` is a table header: it has a ``|`` and the next line is a
    delimiter row that has one too. Outer pipes are optional (GFM)."""
    if i + 1 >= len(lines) or "|" not in lines[i]:
        return False
    nxt = lines[i + 1]
    return "|" in nxt and bool(_TABLE_SEP_RE.match(nxt))


def uncited_blocks(body: str) -> list[str]:
    """Blocks in ``body`` that must carry a citation but do not.

    Checked units: a paragraph (consecutive non-blank lines, so wrapping does
    not matter), a list item (with its continuation lines), a table data row.
    A table is recognised by its header + delimiter row pair, with or without
    outer pipes; every following line is a data row checked on its own, until
    a line that starts another block (blank line, heading, fence, horizontal
    rule, list item or block quote, as in GFM) ends the table; that line is
    then handled as ordinary content (pinned by tests/unit/test_integrate.py::
    test_list_after_table_keeps_list_item_citation). A stray line starting
    with ``|`` is checked on its own too. A block quote is checked by its
    content: each paragraph, list item and table row inside it on its own.
    Not checked: headings (ATX headings with up to 3 leading spaces, so a
    line after one is a block of its own: pinned by tests/unit/
    test_integrate.py::test_line_after_indented_heading_is_checked_on_its_own),
    fenced code, table header and delimiter rows, horizontal rules, blank lines.

    Nested block quotes are walked with an explicit work list, not by
    recursion, so nesting depth is bounded only by the input (pinned by
    tests/unit/test_integrate.py::test_deeply_nested_blockquote_does_not_recurse).
    Results keep document order.
    """
    found: list[tuple[tuple[int, ...], str]] = []
    work: list[tuple[tuple[int, ...], str]] = [((), body)]
    while work:
        key, text = work.pop()
        for n, item in enumerate(_scan_level(text)):
            if isinstance(item, _Quote):
                work.append(((*key, n), item.inner))
            else:
                found.append(((*key, n), item))
    found.sort(key=lambda kb: kb[0])
    return [b for _, b in found if not _CITATION_RE.search(b)]


@dataclass
class _Quote:
    """The content of one block quote, one level of ``>`` removed."""

    inner: str


def _scan_level(body: str) -> list[str | _Quote]:
    """One level of ``uncited_blocks``: the checkable blocks of ``body`` in
    order, with each block quote returned as a :class:`_Quote` (its content
    still to be scanned) instead of being descended into."""
    lines = body.splitlines()
    items: list[str | _Quote] = []
    current: list[str] = []
    fence: str | None = None
    in_table = False

    def flush() -> None:
        if current:
            items.append("\n".join(current))
            current.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        m = _FENCE_RE.match(line)
        if fence is not None:
            if _closes_fence(line, fence):
                fence = None
            i += 1
            continue
        if in_table and _interrupts_table(line):
            in_table = False  # the interrupting line is handled normally below
        if in_table:
            items.append(line)  # data row
        elif m:
            flush()
            fence = m.group(1)
        elif line.strip() == "" or _ATX_HEADING_RE.match(line) or _HR_RE.match(line):
            flush()
        elif _is_table_start(lines, i):
            flush()
            in_table = True
            i += 2  # header and delimiter rows are not checked
            continue
        elif line.lstrip().startswith("|"):
            flush()
            if not _TABLE_SEP_RE.match(line):
                items.append(line)
        elif _QUOTE_RE.match(line):
            flush()
            inner, i = _collect_quote(lines, i)
            items.append(_Quote(inner))
            continue
        elif _LIST_ITEM_RE.match(line):
            flush()
            current.append(line)
        else:
            current.append(line)
        i += 1
    flush()
    return items


def _starts_block(lines: list[str], i: int) -> bool:
    """Whether ``lines[i]`` starts a block, so it cannot be a lazy
    continuation of a block-quote paragraph."""
    line = lines[i]
    return bool(
        line.strip() == ""
        or _FENCE_RE.match(line)
        or _ATX_HEADING_RE.match(line)
        or _HR_RE.match(line)
        or _LIST_ITEM_RE.match(line)
        or _QUOTE_RE.match(line)
        or line.lstrip().startswith("|")
        or _is_table_start(lines, i)
    )


def _continues_paragraph(inner: list[str]) -> bool:
    """Whether a lazy (``>``-less) line after the quote content ``inner`` would
    continue an open paragraph, as GFM requires for a lazy continuation.

    Only a line of plain paragraph or list-item text, outside any fence, keeps
    the paragraph open. A heading, horizontal rule, setext underline, fence
    line, table row (a line inside a table, or a stray line starting with
    ``|``, as :func:`_scan_level` reads them), indented (4+ spaces) line or blank
    line does not, and neither does a fence left open; for a nested quote at
    the end the same test is applied to its content, level by level, without
    recursion. Doubtful cases answer ``False``: the line then ends the quote
    and is checked as a block of its own, so it needs a citation of its own (pinned by
    tests/unit/test_integrate.py::test_lazy_line_after_quoted_heading_is_checked_on_its_own
    and test_lazy_line_after_non_paragraph_quote_content_is_checked_on_its_own).
    A literal ``|`` in paragraph text does not end the paragraph (pinned by
    tests/unit/test_integrate.py::test_lazy_line_continues_quoted_paragraph_with_pipe).
    """
    lines = inner
    while lines:
        if open_fence_at_end("\n".join(lines)) is not None:
            return False
        last = lines[-1]
        m = _QUOTE_RE.match(last)
        if m:
            # Content of the nested quote at the end: the trailing run of
            # ``>`` lines. A lazy line before that run was only accepted with
            # no fence open, so nothing before it can still be open.
            j = len(lines)
            while j > 0 and _QUOTE_RE.match(lines[j - 1]):
                j -= 1
            lines = [ln[q.end():] for ln in lines[j:] if (q := _QUOTE_RE.match(ln))]
            continue
        return not (
            last.strip() == ""
            or _FENCE_RE.match(last)
            or _ATX_HEADING_RE.match(last)
            or _HR_RE.match(last)
            or _SETEXT_RE.match(last)
            or last.lstrip().startswith("|")
            or _in_table_at_end(lines)
            or last.expandtabs(4).startswith("    ")
        )
    return False


def _in_table_at_end(lines: list[str]) -> bool:
    """Whether the last of ``lines`` is a table row (header, delimiter or data
    row) as :func:`_scan_level` reads it.

    Only the trailing run of lines that do not end a table matters: every
    line just before that run ends any table, so the last line is in a table
    exactly when a header + delimiter pair starts inside the run. Needs no
    nested scan, so it adds no recursion.
    """
    s = len(lines)
    while s > 0 and not (_interrupts_table(lines[s - 1]) or _QUOTE_RE.match(lines[s - 1])):
        s -= 1
    return any(_is_table_start(lines, k) for k in range(s, len(lines) - 1))


def _collect_quote(lines: list[str], i: int) -> tuple[str, int]:
    """The content of the block quote starting at ``lines[i]`` (one level of
    ``>`` removed) and the index of the first line after it.

    A line without ``>`` is kept as a lazy continuation only when it does not
    start another block and the quote's content so far ends in an open
    paragraph (:func:`_continues_paragraph`); anything else ends the quote.
    The content is then checked like an edit body, so each paragraph, list
    item and table row inside the quote needs its own citation (pinned by
    tests/unit/test_integrate.py::test_blockquote_paragraphs_are_checked_separately).
    """
    inner: list[str] = []
    while i < len(lines):
        line = lines[i]
        m = _QUOTE_RE.match(line)
        if m:
            inner.append(line[m.end():])
        elif not _starts_block(lines, i) and _continues_paragraph(inner):
            inner.append(line)
        else:
            break
        i += 1
    return "\n".join(inner), i


def _interrupts_table(line: str) -> bool:
    """Whether ``line`` starts a block that ends a GFM table."""
    return bool(
        line.strip() == ""
        or _FENCE_RE.match(line)
        or _ATX_HEADING_RE.match(line)
        or _HR_RE.match(line)
        or _LIST_ITEM_RE.match(line)
        or line.lstrip().startswith(">")
    )


def open_fence_at_end(text: str) -> str | None:
    """The code fence still open at the end of ``text`` (read from outside any
    fence), or ``None`` when ``text`` ends outside a fence."""
    fence: str | None = None
    for line in text.splitlines():
        if fence is None:
            m = _FENCE_RE.match(line)
            if m:
                fence = m.group(1)
        elif _closes_fence(line, fence):
            fence = None
    return fence


# --------------------------------------------------------------------------
# Response grammar
# --------------------------------------------------------------------------


def parse_response(content: str) -> ParsedResponse:
    """Parse the model's response, consuming all of it.

    Grammar::

        response = blank* block* "<<<DONE>>>" blank*
        block    = EDIT-line body-line* | CONFLICT-line field-line{4}

    Delimiter lines are matched first; any other line beginning with ``<<<``
    is refused (there is no escape). A missing terminator is ``incomplete``;
    everything else that does not fit is ``malformed_output``.
    """
    lines = content.replace("\r\n", "\n").split("\n")
    parsed = ParsedResponse()
    block: tuple[str, Any] | None = None  # ("edit", Edit) | ("conflict", (section, lines))
    body: list[str] = []
    done_at: int | None = None

    def close_block() -> None:
        if block is None:
            return
        kind, payload = block
        if kind == "edit":
            payload.body = "\n".join(body).strip("\n")
            parsed.edits.append(payload)
        else:
            parsed.conflicts.append(_parse_conflict(payload, body))

    for n, raw in enumerate(lines):
        line = raw.rstrip()
        if line.startswith("<<<"):
            if line == _DONE_LINE:
                close_block()
                block = None
                done_at = n
                break
            em = _EDIT_RE.match(line)
            cm = _CONFLICT_RE.match(line)
            if not em and not cm:
                raise IntegratePageError(
                    "malformed_output", f"line {n + 1}: unknown delimiter {line[:80]!r}"
                )
            close_block()
            body = []
            if em:
                block = ("edit", Edit(op=em.group(1), target=em.group(2), body=""))
            else:
                assert cm is not None
                block = ("conflict", cm.group(1))
            continue
        if block is None:
            if line.strip():
                raise IntegratePageError(
                    "malformed_output", f"line {n + 1}: text before the first block"
                )
            continue
        body.append(raw.rstrip("\r"))

    if done_at is None:
        raise IntegratePageError("incomplete", "response has no <<<DONE>>> terminator")
    trailing = "\n".join(lines[done_at + 1 :])
    if trailing.strip():
        raise IntegratePageError("malformed_output", "non-blank text after <<<DONE>>>")
    return parsed


def _parse_conflict(section: str, lines: list[str]) -> Conflict:
    values: dict[str, str] = {}
    for line in lines:
        if not line.strip():
            continue
        m = _FIELD_RE.match(line)
        if not m or m.group(1) not in _CONFLICT_FIELDS:
            raise IntegratePageError(
                "malformed_output", f"CONFLICT {section}: unexpected line {line[:80]!r}"
            )
        name = m.group(1)
        if name in values:
            raise IntegratePageError("malformed_output", f"CONFLICT {section}: duplicate {name}")
        value = m.group(2).strip()
        if not value:
            raise IntegratePageError("malformed_output", f"CONFLICT {section}: empty {name}")
        values[name] = value
    missing = [f for f in _CONFLICT_FIELDS if f not in values]
    if missing:
        raise IntegratePageError(
            "malformed_output", f"CONFLICT {section}: missing {', '.join(missing)}"
        )
    return Conflict(section=section, **values)


# --------------------------------------------------------------------------
# Validation and assembly
# --------------------------------------------------------------------------


def _join(prefix: str, addition: str) -> str:
    """``prefix`` unchanged, then ``addition`` as a new block after a blank line."""
    if not prefix:
        return addition + "\n"
    if prefix.endswith("\n\n"):
        sep = ""
    elif prefix.endswith("\n"):
        sep = "\n"
    else:
        sep = "\n\n"
    tail = "\n" if prefix.endswith("\n\n") else ""
    return prefix + sep + addition + "\n" + tail


def _ref_key(ref: str) -> str:
    m = _CITATION_ITEM_RE.match(ref.strip())
    if not m:
        raise IntegratePageError("unknown_source_key", f"unparseable source_ref {ref!r}")
    return m.group(1)


def apply_edits(
    sections: list[Section],
    parsed: ParsedResponse,
    *,
    known_keys: set[str],
    source_keys: set[str],
) -> tuple[str, list[dict[str, Any]], list[str], list[str]]:
    """Validate ``parsed`` against the page and apply it.

    Returns ``(updated_page, edits, used_sources, conflict_sources)``.
    Every edit is applied to the *original* section, and an id takes at most
    one edit, so the order of the instructions does not change the result.
    """
    ids = {s.id for s in sections}
    by_target: dict[str, Edit] = {}
    for e in parsed.edits:
        if e.target == "END" and e.op != "insert_after":
            raise IntegratePageError("invalid_edit", f"op={e.op} cannot target END")
        if e.target != "END" and e.target not in ids:
            raise IntegratePageError("invalid_edit", f"op={e.op} targets unknown section {e.target}")
        if e.target in by_target:
            raise IntegratePageError(
                "invalid_edit",
                f"section {e.target} has more than one edit "
                f"({by_target[e.target].op}, {e.op})",
            )
        if not e.body.strip():
            raise IntegratePageError("invalid_edit", f"op={e.op} id={e.target} has an empty body")
        by_target[e.target] = e

    conflict_sections = set()
    conflict_sources: list[str] = []
    for c in parsed.conflicts:
        if c.section not in ids:
            raise IntegratePageError("invalid_edit", f"CONFLICT names unknown section {c.section}")
        key = _ref_key(c.source_ref)
        if key not in source_keys:
            raise IntegratePageError(
                "unknown_source_key", f"CONFLICT {c.section} source_ref {c.source_ref!r}"
            )
        conflict_sections.add(c.section)
        if key not in conflict_sources:
            conflict_sources.append(key)

    citable = known_keys | source_keys
    used_sources: list[str] = []
    for e in parsed.edits:
        if e.op == "replace" and e.target not in conflict_sections:
            raise IntegratePageError(
                "invalid_edit", f"replace of {e.target} without a CONFLICT for that section"
            )
        for key in cited_keys(e.body):
            if key not in citable:
                raise IntegratePageError(
                    "unknown_source_key", f"op={e.op} id={e.target} cites unknown key {key!r}"
                )
            if key in source_keys and key not in used_sources:
                used_sources.append(key)
        missing = uncited_blocks(e.body)
        if missing:
            raise IntegratePageError(
                "unsourced_claim",
                f"op={e.op} id={e.target}: {len(missing)} block(s) without (src: ...), "
                f"first: {missing[0][:80]!r}",
            )

    # An edit must not move untouched text into or out of a code fence: every
    # section starts outside a fence (split_sections cuts only there), so each
    # edit body has to end outside one, and a section (or the page, for END)
    # that gets text appended after it has to end outside one too.
    for e in parsed.edits:
        if open_fence_at_end(e.body) is not None:
            raise IntegratePageError(
                "invalid_edit", f"op={e.op} id={e.target} leaves a code fence open"
            )
        if e.op != "replace":
            prefix = "".join(s.text for s in sections) if e.target == "END" else next(
                s.text for s in sections if s.id == e.target
            )
            if open_fence_at_end(prefix) is not None:
                raise IntegratePageError(
                    "invalid_edit",
                    f"op={e.op} id={e.target}: target ends inside an open code fence",
                )

    out: list[str] = []
    edits_out: list[dict[str, Any]] = []
    for s in sections:
        edit = by_target.get(s.id)
        if edit is None:
            out.append(s.text)
            continue
        if edit.op == "replace":
            trailing_blank = s.text.endswith("\n\n")
            out.append(edit.body + "\n" + ("\n" if trailing_blank else ""))
            edits_out.append({"op": "replace", "section": s.id, "before": s.text})
        elif edit.op == "append":
            out.append(_join(s.text, edit.body))
            edits_out.append({"op": "append", "section": s.id})
        else:  # insert_after
            out.append(_join(s.text, edit.body))
            edits_out.append({"op": "insert_after", "section": s.id})
    page = "".join(out)
    end = by_target.get("END")
    if end is not None:
        page = _join(page, end.body)
        edits_out.append({"op": "insert_after", "section": "END"})

    if has_frontmatter(page):
        raise IntegratePageError("invalid_edit", "updated page starts with '---' (frontmatter)")
    return page, edits_out, used_sources, conflict_sources


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


def _render_sections(sections: list[Section]) -> str:
    if not sections:
        return "（空。新規作成）"
    return "\n".join(f"===== {s.id} =====\n{s.text.rstrip()}\n" for s in sections)


def _render_sources(sources: list[dict[str, str]]) -> str:
    return "\n".join(f"----- {s['key']} -----\n{s['content'].rstrip()}\n" for s in sources)


def validate_input(
    existing_page: str,
    sources: list[dict[str, Any]],
    topic: str,
    known_keys: list[str],
) -> list[dict[str, str]]:
    """Check the inputs; return ``sources`` normalised to ``[{key, content}]``."""
    if not topic.strip() or "\n" in topic.strip():
        raise IntegratePageError("invalid_input", "topic must be one non-empty line")
    if has_frontmatter(existing_page):
        raise IntegratePageError(
            "invalid_input", "existing_page starts with '---'; pass the body without frontmatter"
        )
    if not sources:
        raise IntegratePageError("invalid_input", "sources is empty")
    norm: list[dict[str, str]] = []
    seen: set[str] = set()
    for i, s in enumerate(sources):
        if not isinstance(s, dict) or set(s) != {"key", "content"}:
            raise IntegratePageError("invalid_input", f"sources[{i}] must be {{key, content}}")
        key, content = s["key"], s["content"]
        if not isinstance(key, str) or not _KEY_RE.match(key):
            raise IntegratePageError("invalid_input", f"sources[{i}].key {key!r} is not a key")
        if not isinstance(content, str) or not content.strip():
            raise IntegratePageError("invalid_input", f"sources[{i}].content is empty")
        if key in seen:
            raise IntegratePageError("invalid_input", f"duplicate source key {key!r}")
        seen.add(key)
        norm.append({"key": key, "content": content})
    for k in known_keys:
        if not isinstance(k, str) or not _KEY_RE.match(k):
            raise IntegratePageError("invalid_input", f"known_keys entry {k!r} is not a key")
    overlap = sorted(seen & set(known_keys))
    if overlap:
        raise IntegratePageError(
            "invalid_input", f"keys in both known_keys and sources: {', '.join(overlap)}"
        )
    try:
        existing_cited = cited_keys(existing_page)
    except IntegratePageError as exc:
        raise IntegratePageError("invalid_input", f"existing_page: {exc.detail}") from exc
    stray = [k for k in existing_cited if k not in known_keys]
    if stray:
        raise IntegratePageError(
            "invalid_input", f"existing_page cites keys not in known_keys: {', '.join(stray)}"
        )
    return norm


async def _count_tokens(llm: LLMClient, text: str) -> int:
    """``llm.count_tokens`` with a failure turned into ``backend_error``."""
    try:
        return await llm.count_tokens(text)
    except Exception as exc:  # never let a raw backend exception escape
        raise IntegratePageError("backend_error", f"count_tokens: {type(exc).__name__}: {exc}") from exc


async def integrate_page(
    llm: LLMClient,
    config: LLMConfig,
    *,
    existing_page: str,
    sources: list[dict[str, Any]],
    schema: str,
    topic: str,
    known_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Integrate ``sources`` into ``existing_page``. See the module docstring."""
    known = list(known_keys or [])
    norm_sources = validate_input(existing_page, sources, topic, known)
    sections = split_sections(existing_page)
    source_keys = [s["key"] for s in norm_sources]

    prompt = INTEGRATE_PAGE_TEMPLATE.format(
        topic=topic.strip(),
        schema=schema.strip() or "（指定なし）",
        sections=_render_sections(sections),
        known_keys=", ".join(known) or "（なし）",
        source_keys=", ".join(source_keys),
        sources=_render_sources(norm_sources),
        empty_page_note=INTEGRATE_PAGE_EMPTY_NOTE if not sections else "",
    )

    # Budget (design D4): existing page + new sources + headroom, never a
    # fraction of the input. The token counts are estimates (cl100k for the
    # OpenAI client); passing this check does not guarantee the backend
    # accepts the request, which is why ContextWindowExceededError and any
    # backend failure below are errors too, never a success.
    tok_existing = await _count_tokens(llm, existing_page)
    tok_sources = sum([await _count_tokens(llm, s["content"]) for s in norm_sources])
    budget = tok_existing + tok_sources + BUDGET_HEADROOM_TOKENS
    tok_prompt = await _count_tokens(llm, prompt) + await _count_tokens(
        llm, INTEGRATE_PAGE_SYSTEM_PROMPT
    )
    limit = config.context_window - config.output_safety_margin
    if tok_prompt + budget > limit:
        raise IntegratePageError(
            "input_too_long",
            f"prompt {tok_prompt} + output budget {budget} tokens exceeds "
            f"context_window {config.context_window} - safety_margin "
            f"{config.output_safety_margin} = {limit} (estimated tokens)",
        )

    # The model is always the configured one, named explicitly: smart model
    # selection is not consulted, so integrate_page never changes tier.
    try:
        response = await llm.generate(
            prompt,
            system_prompt=INTEGRATE_PAGE_SYSTEM_PROMPT,
            max_tokens=budget,
            temperature=TEMPERATURE,
            model=config.model,
        )
    except ContextWindowExceededError as exc:
        raise IntegratePageError("input_too_long", str(exc)) from exc
    except Exception as exc:  # any backend failure is an error, never a success
        raise IntegratePageError("backend_error", f"{type(exc).__name__}: {exc}") from exc

    if response.finish_reason != "stop":
        raise IntegratePageError(
            "incomplete", f"finish_reason={response.finish_reason!r} (only 'stop' is accepted)"
        )
    parsed = parse_response(response.content)
    updated_page, edits, used_sources, conflict_sources = apply_edits(
        sections, parsed, known_keys=set(known), source_keys=set(source_keys)
    )
    output_tokens = await _count_tokens(llm, response.content)
    return {
        "updated_page": updated_page,
        "conflicts": [c.as_dict() for c in parsed.conflicts],
        "used_sources": used_sources,
        "conflict_sources": conflict_sources,
        "edits": edits,
        "finish_reason": response.finish_reason,
        "original_tokens": tok_existing + tok_sources,
        "output_tokens": output_tokens,
        "model": response.model,
    }
