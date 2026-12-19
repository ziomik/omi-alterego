"""Sanitising text that comes from a model or from recordings before storing or printing it.

Spoken content can contain anything a third party chose to say, and a model can echo
it back: terminal escape sequences, bidirectional-override characters, NULs. None of
that belongs in a stored summary or in what a terminal prints.
"""

from __future__ import annotations

import unicodedata


def strip_controls(text: str, *, keep_newlines: bool = False) -> str:
    """Remove control and format characters (Unicode categories Cc and Cf).

    This removes ESC (so ANSI/OSC sequences lose their introducer and are inert),
    BEL, NUL, bidi overrides (U+202E ...), zero-width characters and the like.
    Newlines are kept only if ``keep_newlines`` is set; tabs become spaces.
    """
    out = []
    for ch in str(text):
        if ch == "\n" and keep_newlines:
            out.append(ch)
        elif ch == "\t":
            out.append(" ")
        elif unicodedata.category(ch) in ("Cc", "Cf"):
            continue
        else:
            out.append(ch)
    return "".join(out)


def printable(text: object) -> str:
    """Single-line, escape-free rendering for terminal output."""
    return strip_controls(" ".join(str(text).split()))
