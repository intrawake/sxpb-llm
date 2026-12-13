"""Extract SxPB content from LLM responses.

Merges the two complementary approaches from sxpb-game and subllminal:

1. **Structured block parsing**: Uses :func:`sxpb_llm.parse_code_blocks`
   with ``parse_sxpb=True`` to find parsed SxPB blocks.
2. **Line-growth fallback** (subllminal): Scans for bare ``(answer ...)``
   lines and grows them until a valid SxPB parse is found.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any, cast

import sxpb

from sxpb_llm.block_parse import CodeBlockError, parse_code_blocks


@dataclass(frozen=True)
class SxpbFixup:
    """One removed span; offset counts Python string characters, not bytes."""

    kind: str
    offset: int
    removed: str


@dataclass(frozen=True)
class SxpbParseResult:
    """Parsed value and mechanical fixups; callers serialize the accepted tree."""

    value: Any
    fixups: tuple[SxpbFixup, ...] = ()


def _same_tree(left: Any, right: Any) -> bool:
    # Ordinary equality treats messages as dicts, empty nests as arrays and True as 1.
    if type(left) is not type(right):
        return False
    if isinstance(left, Mapping):
        return left.keys() == right.keys() and all(
            _same_tree(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, Sequence) and not isinstance(left, str):
        return len(left) == len(right) and all(
            _same_tree(a, b) for a, b in zip(left, right)
        )
    return bool(left == right)


def merge_sxpb(base: str, fragment: str) -> str:
    """Apply an in-file edit fragment and return a standalone SxPB snapshot.

    The caller owns authorization and revision selection. Neither input is
    repaired. Only an array can change root kind, by accepting a named
    entry while empty and becoming a manyof.
    """
    try:
        root = sxpb.loads(base, precise=True)
    except sxpb.SxpbParseError:
        raise ValueError("The existing artifact is not valid SxPB.") from None
    if not fragment.strip():
        raise ValueError("Expected an SxPB edit fragment.")
    try:
        result = sxpb.loads(base + "\n" + fragment, precise=True)
    except sxpb.SxpbParseError as error:
        line = getattr(error, "line", 0) - base.count("\n") - 1
        where = f" on fragment line {line}" if line > 0 else ""
        raise sxpb.SxpbParseError(f"Invalid SxPB edit{where}: {error}") from error
    if type(result) is not type(root) and not (
        type(root) is sxpb.List and isinstance(result, sxpb.Many)
    ):
        raise ValueError("SxPB edits cannot change the root kind.")
    text = sxpb.dumps(result)
    if not _same_tree(result, sxpb.loads(text, precise=True)):
        raise ValueError("Edited SxPB cannot round-trip.")
    return text


def parse_lenient_sxpb(source: str, *, precise: bool = False) -> SxpbParseResult:
    """Parse SxPB, allowing one extra final standalone closing paren.

    Try the original input first; raise its parse error if repair fails.
    Return the parsed value and fixup records. Use ``precise=True`` when
    reserializing to preserve collection kinds.
    """
    try:
        return SxpbParseResult(sxpb.loads(source, precise=precise))
    except sxpb.SxpbParseError as original_error:
        trailing = re.search(r"(?m)^[ \t]*(\))[ \t]*(?:\r?\n[ \t]*)*\Z", source)
        if trailing is None:
            raise
        offset = trailing.start(1)
        prefix = source[:offset]
        if not any(
            line.strip() and not line.lstrip().startswith(";")
            for line in prefix.splitlines()
        ):
            raise
        candidate = prefix + source[offset + 1 :]
        try:
            value = sxpb.loads(candidate, precise=precise)
        except sxpb.SxpbParseError:
            raise original_error from None
        return SxpbParseResult(
            value,
            (SxpbFixup("remove_trailing_close_paren", offset, ")"),),
        )


def get_sxpb_from_markdown(text: str) -> dict | None:
    """Extract content from a markdown code block and parse it as SxPB.

    Kept for backward compatibility.  Prefer :func:`parse_code_blocks` with
    ``parse_sxpb=True`` for new code that already needs block metadata.

    Returns:
        The parsed SxPB dict, or ``None`` if no block was found or parsing
        failed/non-dict content was found.
    """
    if not text:
        return None

    blocks = parse_code_blocks(text, parse_sxpb=True)

    # Prefer explicitly tagged SxPB blocks.
    for block in blocks:
        if block.language == "sxpb" and isinstance(block.sxpb, dict):
            return cast(dict, block.sxpb)

    # Compatibility fallback: accept untagged fenced parseable blocks.
    for block in blocks:
        if block.error is not CodeBlockError.NOT_FENCED and isinstance(
            block.sxpb, dict
        ):
            return cast(dict, block.sxpb)

    return None


def parse_sxpb_answer(response: str) -> str | None:
    """Parse an ``(answer "...")`` value from an LLM response.

    Strategy (tries in order, returns first success):

    1. **Structured block** (sxpb-game format):
       Searches for ``sxpb > /dev/stdout`` blocks (handles both
       space-separated and attached ``>/dev/stdout``) and looks for an
       ``(answer ...)`` record inside.  The last parseable matching block wins.

    2. **Line-growth** (subllminal format):
       Finds lines starting with ``(answer`` and grows them until a valid
       SxPB parse yields an ``answer`` key.

    Returns:
        The answer string, or ``None`` if nothing could be parsed.
    """
    if not response:
        return None

    # ── Strategy 1: sxpb > /dev/stdout blocks ─────────────────────────
    blocks = parse_code_blocks(response, parse_sxpb=True)
    for block in reversed(blocks):
        if (
            block.language == "sxpb"
            and block.operation == ">"
            and block.filepath == "/dev/stdout"
            and isinstance(block.sxpb, dict)
            and "answer" in block.sxpb
        ):
            answer = block.sxpb["answer"]
            if answer and str(answer).strip():
                return str(answer).strip()

    # ── Strategy 2: bare (answer ...) line-growth ──────────────────────
    # Do not extract answers from edits, or join text on either side of one.
    sections: list[list[str]] = [[]]
    for block in blocks:
        if block.operation == ">>":
            sections.append([])
        else:
            sections[-1].extend(
                (block.opening or "", block.content, block.closing or "")
            )
    for section in reversed(sections):
        answer = _bare_answer("".join(section).splitlines())
        if answer is not None:
            return answer
    return None


def _bare_answer(lines: list[str]) -> str | None:
    candidate_indices = [
        i
        for i, line in enumerate(lines)
        if line.startswith("(answer ") or line.startswith('(answer"')
    ]

    for start_idx in reversed(candidate_indices):
        for end_idx in range(start_idx, len(lines)):
            if not lines[end_idx].strip().endswith(")"):
                continue

            candidate_text = "\n".join(lines[start_idx : end_idx + 1])
            try:
                parsed: Any = sxpb.loads(candidate_text)
                if isinstance(parsed, dict) and "answer" in parsed:
                    content = parsed["answer"]
                    if content and str(content).strip():
                        return str(content).strip()
                break  # parsed, but not an answer dict — stop growing
            except Exception:
                continue  # keep growing

    return None
