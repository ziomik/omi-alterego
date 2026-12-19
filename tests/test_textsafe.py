import pytest

from omi_alterego.summaries import clean_summary
from omi_alterego.textsafe import printable, strip_controls

ESC = "\x1b"


@pytest.mark.parametrize(
    "raw",
    [
        f"{ESC}[2J{ESC}[31mred{ESC}[0m",
        f"{ESC}]0;pwned\x07title",
        "bell\x07 and nul\x00",
        "evil ‮txt.exe",  # right-to-left override
        "zero​width⁠joiner",
        "\x9b31m c1 control",
    ],
)
def test_strip_controls_removes_escape_introducers_and_format_chars(raw):
    out = strip_controls(raw)
    assert ESC not in out and "\x07" not in out and "\x00" not in out and "\x9b" not in out
    assert "‮" not in out and "​" not in out


def test_strip_controls_newline_handling():
    assert strip_controls("a\nb") == "ab"
    assert strip_controls("a\nb", keep_newlines=True) == "a\nb"
    assert strip_controls("a\tb") == "a b"
    assert strip_controls("Renée 日本語 🙂") == "Renée 日本語 🙂"


def test_printable_is_single_line():
    assert printable(f"a\n{ESC}[31mb\r\n  c") == "a [31mb c"


def test_clean_summary_strips_terminal_escapes_from_every_field():
    s = clean_summary({
        "headline": f"{ESC}[2J{ESC}[31mBig day\x07",
        "overview": f"{ESC}]0;pwned\x07Line one\nLine two",
        "highlights": [f"{ESC}[1mbold"],
        "action_items": ["call‮ gnp.exe"],
    })
    assert s["headline"] == "[2J[31mBig day"
    assert s["overview"] == "]0;pwnedLine one\nLine two"
    assert s["highlights"] == ["[1mbold"]
    assert s["action_items"] == ["call gnp.exe"]
    blob = repr(s)
    assert ESC not in blob and "\\x07" not in blob and "\\u202e" not in blob


def test_summary_made_only_of_control_characters_is_unusable():
    assert clean_summary({"headline": "\x07\x1b", "overview": "\x00\u202e"}) is None
