import pytest
import sxpb

from sxpb_llm import merge_sxpb, parse_code_blocks, parse_sxpb_answer


def test_append_needs_context_and_produces_a_standalone_revision():
    source = "```sxpb >>party.sxpb\r\n((+. party +0) ((+- hp) 7) (hat red))\r\n```"
    (block,) = parse_code_blocks(source, parse_sxpb=True)
    assert (block.operation, block.filepath) == (">>", "party.sxpb")
    assert block.sxpb is block.sxpb_error is None
    assert block.opening + block.content + block.closing == source
    base = "(party (()) (() (hp 5) (bag (()) key))) ; no final newline"
    text = merge_sxpb(base, block.content)
    assert "(+." not in text
    assert sxpb.loads(text) == {"party": [{"hp": 7, "bag": ["key"], "hat": "red"}]}


def test_fragment_is_not_a_standalone_answer():
    fragment = "```sxpb >> state.sxpb\n(answer red)\n```"
    assert parse_sxpb_answer(fragment) is None
    assert parse_sxpb_answer("(answer blue\n" + fragment + "\n)") is None
    assert parse_sxpb_answer("(answer blue)\n" + fragment) == "blue"


def test_only_edit_fences_interrupt_a_bare_answer():
    answer = "Example:\n```python\nprint(1)\n```\nDone."
    response = f'(answer "{answer}")\n```sxpb >> state.sxpb\n(answer red)\n```'
    assert parse_sxpb_answer(response) == answer


@pytest.mark.parametrize("base", ["(()) (hit 1)", "(()) (hit 1) 2"])
def test_merge_rejects_loss_of_manyof_kind_or_anonymity(base):
    with pytest.raises(ValueError, match="round-trip"):
        merge_sxpb(base, "((-. +0))")


def test_fragment_line_excludes_continued_base_string():
    with pytest.raises(sxpb.SxpbParseError, match="fragment line 2"):
        merge_sxpb('(x "ab\\\ncd")', "(ok 2)\n((-. missing))")


@pytest.mark.parametrize(
    ("base", "fragment", "expected"),
    [
        (
            '() (bag (()) rope) (posts (""))',
            "((-. bag +0))",
            '() (bag (())) (posts (""))',
        ),
        ('("") (mood happy)', '((+- mood) ("") calm)', '("") (mood calm)'),
        ("(()) 1", "2 ((-. +0)) 3", "(()) 2 3"),
        ("(()) (hit 1) (hit 2)", "((+. +1) 3)", "(()) (hit 1) (hit 5)"),
        ("(()) 1", "((-. +0)) (hit 2)", "(()) (hit 2)"),
    ],
)
def test_merge_materializes_collections(base, fragment, expected):
    assert merge_sxpb(base, fragment) == sxpb.dumps(sxpb.loads(expected, precise=True))


@pytest.mark.parametrize(
    ("base", "fragment"),
    [
        ("(x 1)", "((+. x) 2) ((-. missing))"),
        ("(x 1)", "((+. x) 2)\n)"),
        ("(x 1", ") (y 2)"),
        ("(()) 1", "(hit 2)"),
        ("", "() (x 1)"),
        ("(x 1)", " "),
    ],
)
def test_reject_invalid_merges(base, fragment):
    with pytest.raises(ValueError):
        merge_sxpb(base, fragment)
