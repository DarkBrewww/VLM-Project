r"""Build a 16:9 slide deck (.pptx) from a Markdown source with python-pptx (SPEC D1, D2): the midterm deck and the
final presentation (B9 theme).

Source format (one slide per chunk; chunks are separated by a line "---" outside code fences):
  # Title                 slide title (a later "# " or any "## " line becomes a bold sub-heading)
  - item / * item / 1. x  bullets; nesting follows the indentation; indented lines continue the item above
  plain lines             a paragraph (consecutive lines are joined)
  ![alt](figures/x.png)   a picture on its own line, scaled to fit with its aspect ratio kept
  | a | b | / ``` code    monospace lines (table separator rows are dropped)
  Notes: ...              everything after this line (and the rest of the line) goes to the speaker notes
Directive lines (B9): a line "Key: value" outside code fences and before "Notes:" (key case-insensitive) sets
  Kind: title|content     the slide kind (default: a slide with only a title and plain lines is the title slide)
  Section: RQ1 · Reliance the small section tag above the title of a content slide
  Footer: short title     the footer text of every slide after the title slide; deck-wide, the first one counts
                          (default: the plain text of the first slide's title)
  Callout: value | label [| model]
                          a big-number card; a slide's callouts share one row at the top of the body; a model key
                          (qwen, internvl, llava) draws the value and the card's top bar in that model's colour.
                          On a slide with pictures, the cards sit at the top of the text column instead (the
                          pictures keep the full body height); on the title slide, they form a row at the bottom
  Flow: step -> step -> step
                          a method diagram: boxes joined by arrows (native shapes), in a row at the top of the body.
                          Several Flow lines (B13) stack their rows (same number of steps each, so the boxes form
                          columns), e.g. "roadblock -> what we did -> outcome" per row. A slide with one Flow row
                          and exactly as many Callouts as steps draws each card under its step, joined to it by a
                          down arrow (a method diagram with one card per research question)
  Columns: head | head | head
                          bold accent headings above the Flow columns (one per step; needs a Flow)
  A malformed directive (unknown kind, callout without a label, unknown model, flow with one step, flow rows with
  different step counts, columns that do not match the flow) is an error.
Inline **bold**, *italic*, `code` and [text](url) (shown as text) are kept; <!-- comments --> are dropped. `code` marks
literals for scripts/check_report_numbers.py (parameters, timings) and is shown in the body font, not monospace. In
body text the model keys qwen, internvl and llava are drawn bold in their figure colours (scripts/make_figures.py
MODEL_COLORS), and a minus sign before a number ("-0.85", not "0.406-0.417" or "CHAIR-500") is drawn as U+2212 so
that a line never breaks between the sign and the number. Speaker notes are written as plain text (inline markup
removed).

Timing: a notes line "Time: m:ss (clock at end m:ss)" (backticks allowed around the times) and a line "Speaker: name".
If any slide has a Time line, the build sums the times, checks each clock against the running total, and records the
total, the time per speaker and every problem (missing Time or Speaker line, clock mismatch) in the meta ("timing").

Theme (one for every deck): white background, one dark title colour, one accent colour (section tag, title rule,
bullets, callout and flow shapes); Calibri. Title slide: centred title, accent rule, the plain lines below (first one
larger), no footer. Content slide: section tag, one-line title (30 pt, shrinks to 24 pt), body from 1.4 in to 0.55 in
above the bottom; callout and flow rows on top of the body; below them text and pictures side by side (text left, 40%
of the width) or, when the text is short and that shows the pictures larger, text above the pictures; several pictures
share their area in a row or a column, whichever shows them larger. Body text 24 -> 18 pt (28 -> 18 pt on a slide
without pictures; shrinks to fit, never below 18 pt); on a slide without pictures the rows and the text are moved down
together so that 40% of the free body height is above them. Footer 12 pt: short title left, "i / n" right. A title
slide with callouts moves its title up and puts the cards in a row at the bottom; a picture on the title slide
(B13) takes the right part of the band below the title, next to the plain lines (left 40%).
Style checks (logged as warnings and recorded in the meta "lint"; the build still succeeds): body text that does not
fit at 18 pt, a title longer than one line at 24 pt, more than MAX_BULLETS (3) bullets on a content slide, and more
than MAX_WORDS_WITH_PICTURE (28; "about 25", B13) words of body text on a slide with a picture.

Images are resolved as in scripts/build_report.py (Markdown folder first, then --root, default the project root);
a missing or remote image is an error (exit 1, nothing written); each image's SPEC D4 status (make_figures.py
manifest.json next to it) is logged and recorded. Outputs: --out .pptx (written atomically) and
<out stem>.meta.json (vlmhall.io.write_meta: command, environment, git state at start; source and image sha256,
per-slide title, kind, section, pictures, notes flag, timing, text size and style facts). --limit K builds the first K
slides. --no-notes (B15) builds the same slides without writing any speaker notes (no notes slide and no notes
master in the package): the submission deck; the timing and style checks still run from the source notes and go to
the meta ("notes_written": false). Exit codes: 0 built; 1 image problem or the deck could not be written; 2 missing
source, no slides or a malformed directive.

    .venv/Scripts/python scripts/build_slides.py --src reports/final/slides.md --out reports/final/slides.pptx
    .venv/Scripts/python scripts/build_slides.py --src reports/final/slides.md \
        --out reports/final/slides_submission.pptx --no-notes
    .venv/Scripts/python scripts/build_slides.py --src reports/midterm/slides.md --out checks/midterm_slides.pptx
"""

from __future__ import annotations

import argparse
import io
import logging
import math
import re
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _p in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_report as br  # noqa: E402
from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN  # noqa: E402
from pptx.oxml.xmlchemy import OxmlElement  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

from vlmhall.io import git_state, sha256_file, utc_now, write_meta  # noqa: E402

log = logging.getLogger("vlmhall.build_slides")

SCRIPT = "scripts/build_slides.py"
EMU_PER_PT = 12700
SLIDE_W, SLIDE_H = Inches(13.333), Inches(7.5)  # 16:9
MARGIN = Inches(0.5)
GAP = Inches(0.25)
SECTION_TOP, SECTION_H = Inches(0.2), Inches(0.34)
TITLE_TOP, TITLE_H = Inches(0.52), Inches(0.7)
RULE_TOP, RULE_W, RULE_H = Inches(1.24), Inches(0.9), Inches(0.05)
BODY_TOP = Inches(1.4)
BODY_BOTTOM = SLIDE_H - Inches(0.55)
FOOTER_TOP, FOOTER_H = SLIDE_H - Inches(0.44), Inches(0.32)
TEXT_COLUMN = 0.4  # share of the body width the text takes next to pictures
FONT, MONO_FONT = "Calibri", "Consolas"
TITLE_SIZE, TITLE_MIN_SIZE, TITLE_SLIDE_SIZE = 30, 24, 44
SUBTITLE_SIZE, TITLE_SLIDE_TEXT_SIZE = 26, 20
SECTION_SIZE, FOOTER_SIZE = 14, 12
MAX_TEXT_SIZE, MIN_TEXT_SIZE = 24, 18
TEXT_ONLY_MAX_SIZE = 28  # body text of a content slide without pictures
CALLOUT_VALUE_MAX, CALLOUT_VALUE_MIN, CALLOUT_LABEL_SIZE = 40, 24, 20
FLOW_SIZE = 20
CENTER_BIAS = 0.4  # a slide without pictures: share of the free body height left above its content
TITLE_COLOR = RGBColor(0x1F, 0x2A, 0x44)
TEXT_COLOR = RGBColor(0x22, 0x22, 0x22)
MUTED_COLOR = RGBColor(0x6B, 0x6B, 0x6B)
ACCENT_COLOR = RGBColor(0xA4, 0x24, 0x3B)
CARD_FILL = RGBColor(0xF3, 0xF4, 0xF7)
FLOW_FILL = RGBColor(0xFB, 0xF0, 0xF2)
# Okabe-Ito model colours of scripts/make_figures.py MODEL_COLORS (tests/test_build_slides.py keeps them equal)
MODEL_COLORS: dict[str, str] = {"qwen": "#0072B2", "internvl": "#E69F00", "llava": "#009E73"}
CHAR_W, LINE_H = 0.5, 1.2  # mean glyph width and line height, as multiples of the font size (fit estimate)
TITLE_CHAR_W = 0.55  # bold titles and callout values
SHORT_TEXT_CHARS, SHORT_TEXT_BLOCKS = 220, 3
MAX_BULLETS = 3
MAX_WORDS_WITH_PICTURE = 28  # "about 25 words" of body text next to a picture (B13, midterm feedback)
CARD_PAD_PT, CARD_BAR = 9.0, Inches(0.07)
CALLOUT_MIN_H, FLOW_MIN_H = Inches(1.1), Inches(1.0)
FLOW_ARROW_W, FLOW_ARROW_H, FLOW_ARROW_GAP = Inches(0.42), Inches(0.36), Inches(0.08)
COLUMN_SIZE, COLUMN_GAP = 18, Inches(0.08)  # Columns headings above the flow columns
LINK_GAP, LINK_ARROW_W = Inches(0.5), Inches(0.36)  # flow step -> its callout card (down arrow in the gap)
# title slide with callouts: title box top and height, rule top, text top (the cards end at BODY_BOTTOM)
TITLE_CARDS_TOP, TITLE_CARDS_H = Inches(0.45), Inches(1.2)
TITLE_CARDS_RULE, TITLE_CARDS_TEXT = Inches(1.8), Inches(2.05)
# title slide with a picture: title box top and height, rule top, top of the text / picture band
TITLE_PIC_TOP, TITLE_PIC_H, TITLE_PIC_RULE, TITLE_PIC_BAND = Inches(0.3), Inches(1.0), Inches(1.4), Inches(1.6)
KINDS = ("title", "content")

Box = tuple[int, int, int, int]  # left, top, width, height in EMU

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_SEPARATOR_RE = re.compile(r"^\s*-{3,}\s*$")
_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_NOTES_RE = re.compile(r"^\s*notes:\s*(.*)$", re.I)
_DIRECTIVE_RE = re.compile(r"^\s{0,3}(kind|section|footer|callout|flow|columns)\s*:\s*(.*?)\s*$", re.I)
_TITLE_RE = re.compile(r"^\s{0,3}#\s+(.*?)\s*#*\s*$")
_SUBHEAD_RE = re.compile(r"^\s{0,3}#{2,6}\s+(.*?)\s*#*\s*$")
_IMAGE_LINE_RE = re.compile(r"^\s*!\[(?P<alt>[^\]]*)\]\(\s*(?P<src><[^>]*>|[^)\s]+)(?:\s+\"[^\"]*\")?\s*\)\s*$")
_BULLET_RE = re.compile(r"^(?P<indent>\s*)[-*+]\s+(?P<text>.*)$")
_NUMBER_RE = re.compile(r"^(?P<indent>\s*)(?P<marker>\d{1,3}[.)])\s+(?P<text>.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
_INLINE_RE = re.compile(r"(\*\*[^*\n]+\*\*|`[^`\n]+`|\*[^*\s][^*\n]*\*|\[[^\]\n]+\]\([^)\n]*\))")
_MODEL_RE = re.compile(r"\b(" + "|".join(MODEL_COLORS) + r")\b")
_NEGATIVE_RE = re.compile(r"(?<![\w.)\]])-(?=\.?\d)")  # a minus sign before a number (not a hyphen in a word or range)
MINUS = "\u2212"  # drawn instead, so that a line never breaks between the sign and its number
_FLOW_SPLIT_RE = re.compile(r"\s*(?:->|→)\s*")
_TIME_RE = re.compile(r"^\s*time:\s*`?(\d{1,3}):([0-5]\d)`?\s*\(\s*clock at end\s*`?(\d{1,3}):([0-5]\d)`?\s*\)",
                      re.I | re.M)
_SPEAKER_RE = re.compile(r"^\s*speaker:\s*(.*?)\s*$", re.I | re.M)


class SlideSourceError(ValueError):
    """A malformed directive in the Markdown source (the message names the line)."""


# ------------------------------------------------------------------------------------------------- parsing

@dataclass
class Block:
    kind: str  # "bullet" | "number" | "text" | "heading" | "mono"
    text: str
    level: int = 0
    indent: int = 0


@dataclass(frozen=True)
class Callout:
    value: str
    label: str
    model: str = ""  # a MODEL_COLORS key: value and top bar in that colour ("" = accent colour)


@dataclass
class SlideSpec:
    index: int  # 1-based
    line: int  # first source line of the slide
    title: str = ""
    blocks: list[Block] = field(default_factory=list)
    images: list[tuple[str, int]] = field(default_factory=list)  # (src as written, source line)
    notes: str = ""
    kind: str = ""  # Kind: directive ("" = automatic)
    section: str = ""
    footer: str = ""  # Footer: directive on this slide
    callouts: list[Callout] = field(default_factory=list)
    flows: list[list[str]] = field(default_factory=list)  # one list of steps per Flow line (row)
    columns: list[str] = field(default_factory=list)  # Columns: headings above the flow columns

    @property
    def flow(self) -> list[str]:
        """The steps of the first Flow row ([] without a Flow line)."""
        return self.flows[0] if self.flows else []

    @property
    def linked(self) -> bool:
        """One Flow row and exactly as many callouts as steps: each card is drawn under its step."""
        return len(self.flows) == 1 and len(self.callouts) == len(self.flows[0])

    @property
    def slide_kind(self) -> str:
        """'title' or 'content': the Kind directive, else 'title' for a slide with only a title and plain lines."""
        if self.kind:
            return self.kind
        plain = not self.images and not self.callouts and not self.flows
        return "title" if plain and all(b.kind == "text" for b in self.blocks) else "content"

    @property
    def is_title_slide(self) -> bool:
        return self.slide_kind == "title"


def split_slides(text: str) -> list[tuple[int, list[str]]]:
    """(first line number, lines) per chunk between "---" separator lines outside code fences."""
    chunks: list[tuple[int, list[str]]] = []
    cur: list[str] = []
    start = 1
    fence: str | None = None
    for i, line in enumerate(text.splitlines(), start=1):
        m = _FENCE_RE.match(line)
        if fence is None and m:
            fence = m.group(1)
        elif fence is not None and m and m.group(1)[0] == fence[0] and not line.strip(" \t`~"):
            fence = None
        elif fence is None and _SEPARATOR_RE.match(line):
            chunks.append((start, cur))
            cur, start = [], i + 1
            continue
        cur.append(line)
    chunks.append((start, cur))
    return [(s, lines) for s, lines in chunks if any(ln.strip() for ln in lines)]


def _strip_comments(text: str) -> str:
    return _COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def _assign_levels(blocks: list[Block]) -> None:
    """Nesting level of list items from their indentation (distinct indents, in order of depth)."""
    indents = sorted({b.indent for b in blocks if b.kind in ("bullet", "number")})
    for b in blocks:
        if b.kind in ("bullet", "number"):
            b.level = min(indents.index(b.indent), 3)


def parse_callout(value: str, where: str) -> Callout:
    """'value | label [| model]' -> Callout; SlideSourceError without a value and a label, or for an unknown model."""
    parts = [p.strip() for p in value.split("|")]
    if len(parts) not in (2, 3) or not parts[0] or not parts[1]:
        raise SlideSourceError(f"{where}: Callout needs 'value | label [| model]', got {value!r}")
    model = parts[2] if len(parts) == 3 else ""
    if model and model not in MODEL_COLORS:
        raise SlideSourceError(f"{where}: Callout model {model!r} is not one of {sorted(MODEL_COLORS)}")
    return Callout(parts[0], parts[1], model)


def parse_flow(value: str, where: str) -> list[str]:
    """'a -> b -> c' (or →) -> ['a', 'b', 'c']; SlideSourceError for fewer than 2 steps or an empty step."""
    steps = [s.strip() for s in _FLOW_SPLIT_RE.split(value.strip())]
    if len(steps) < 2 or not all(steps):
        raise SlideSourceError(f"{where}: Flow needs at least 2 non-empty steps joined by '->', got {value!r}")
    return steps


def parse_columns(value: str, where: str) -> list[str]:
    """'a | b | c' -> ['a', 'b', 'c']; SlideSourceError for fewer than 2 headings or an empty one."""
    heads = [h.strip() for h in value.split("|")]
    if len(heads) < 2 or not all(heads):
        raise SlideSourceError(f"{where}: Columns needs at least 2 non-empty headings joined by '|', got {value!r}")
    return heads


def _apply_directive(slide: SlideSpec, key: str, value: str, where: str) -> None:
    key = key.lower()
    if key == "kind":
        if value.lower() not in KINDS:
            raise SlideSourceError(f"{where}: Kind {value!r} is not one of {list(KINDS)}")
        slide.kind = value.lower()
    elif key == "section":
        slide.section = value
    elif key == "footer":
        slide.footer = value
    elif key == "callout":
        slide.callouts.append(parse_callout(value, where))
    elif key == "columns":
        if slide.columns:
            raise SlideSourceError(f"{where}: a slide has at most one Columns line")
        slide.columns = parse_columns(value, where)
    else:
        steps = parse_flow(value, where)
        if slide.flows and len(steps) != len(slide.flows[0]):
            raise SlideSourceError(f"{where}: every Flow row of a slide needs the same number of steps "
                                   f"({len(slide.flows[0])}), got {len(steps)}")
        slide.flows.append(steps)


def _check_columns(slide: SlideSpec, where: str) -> None:
    """Columns headings need a Flow with one step per heading."""
    if slide.columns and len(slide.columns) != len(slide.flow):
        raise SlideSourceError(f"{where}: Columns has {len(slide.columns)} headings but the Flow rows have "
                               f"{len(slide.flow)} steps")


def parse_slide(index: int, start: int, lines: Sequence[str]) -> SlideSpec:
    slide = SlideSpec(index=index, line=start)
    notes: list[str] | None = None
    fence: str | None = None
    columns_where = ""
    can_continue = False  # the previous line was a paragraph or list item that a plain line may continue
    for off, line in enumerate(lines):
        lineno = start + off
        if notes is not None:
            notes.append(line)
            continue
        m = _FENCE_RE.match(line)
        if fence is not None:
            if m and m.group(1)[0] == fence[0] and not line.strip(" \t`~"):
                fence = None
            else:
                slide.blocks.append(Block("mono", line.rstrip()))
            continue
        if m:
            fence = m.group(1)
            continue
        s = line.strip()
        if not s:
            can_continue = False
            continue
        if (m := _NOTES_RE.match(line)) is not None:
            notes = [m.group(1)] if m.group(1).strip() else []
            continue
        if (m := _DIRECTIVE_RE.match(line)) is not None:
            _apply_directive(slide, m.group(1), m.group(2), f"line {lineno}")
            if m.group(1).lower() == "columns":
                columns_where = f"line {lineno}"
            can_continue = False
            continue
        if (m := _TITLE_RE.match(line)) is not None and not slide.title:
            slide.title = m.group(1)
        elif m is not None or (m := _SUBHEAD_RE.match(line)) is not None:
            slide.blocks.append(Block("heading", m.group(1)))
        elif (m := _IMAGE_LINE_RE.match(line)) is not None:
            src = m.group("src")
            slide.images.append((src[1:-1] if src.startswith("<") and src.endswith(">") else src, lineno))
        elif (m := _BULLET_RE.match(line)) is not None:
            slide.blocks.append(Block("bullet", m.group("text").strip(), indent=len(m.group("indent").expandtabs(4))))
        elif (m := _NUMBER_RE.match(line)) is not None:
            slide.blocks.append(Block("number", f"{m.group('marker')} {m.group('text').strip()}",
                                      indent=len(m.group("indent").expandtabs(4))))
        elif s.startswith("|"):
            if not _TABLE_SEP_RE.match(s):
                slide.blocks.append(Block("mono", s))
        elif can_continue and (slide.blocks[-1].kind == "text" or line[:1].isspace()):
            slide.blocks[-1].text += " " + s
        else:
            slide.blocks.append(Block("text", s))
        can_continue = bool(slide.blocks) and slide.blocks[-1].kind in ("text", "bullet", "number") and not (
            _IMAGE_LINE_RE.match(line) or _TITLE_RE.match(line) or _SUBHEAD_RE.match(line) or s.startswith("|"))
    _assign_levels(slide.blocks)
    _check_columns(slide, columns_where)
    if notes is not None:
        slide.notes = "\n".join(notes).strip()
    return slide


def parse_slides(text: str) -> list[SlideSpec]:
    return [parse_slide(i, start, lines)
            for i, (start, lines) in enumerate(split_slides(_strip_comments(text)), start=1)]


def inline_runs(text: str) -> list[tuple[str, str]]:
    """(text, style) runs of a line; style is "plain", "bold", "italic" or "code"."""
    runs: list[tuple[str, str]] = []
    for part in _INLINE_RE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            runs.append((part[2:-2], "bold"))
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            runs.append((part[1:-1], "code"))
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            runs.append((part[1:-1], "italic"))
        elif part.startswith("[") and "](" in part and part.endswith(")"):
            runs.append((part[1:part.index("](")], "plain"))
        else:
            runs.append((part, "plain"))
    return runs


def plain_text(text: str) -> str:
    return "".join(t for t, _ in inline_runs(text))


def notes_text(notes: str) -> str:
    """Speaker notes as plain text: inline markup removed line by line (backticks around times, ** bold)."""
    return "\n".join(plain_text(line) for line in notes.splitlines())


def model_runs(text: str) -> list[tuple[str, str]]:
    """(text, model) pieces of a plain run: model is the MODEL_COLORS key a piece names ("" for the rest)."""
    out: list[tuple[str, str]] = []
    for i, part in enumerate(_MODEL_RE.split(text)):
        if part:
            out.append((part, part if i % 2 else ""))
    return out


def typeset_minus(text: str) -> str:
    """'-0.85' -> '−0.85' (U+2212) where '-' is a sign (after a space, '(' or '[' or at the start), so that the line
    never breaks between the sign and its number; hyphens in words, identifiers and ranges ('0.406-0.417') stay."""
    return _NEGATIVE_RE.sub(MINUS, text)


def deck_footer(specs: Sequence[SlideSpec]) -> str:
    """The first Footer directive of the deck, else the plain text of the first slide's title."""
    for s in specs:
        if s.footer:
            return s.footer
    return plain_text(specs[0].title) if specs else ""


# ------------------------------------------------------------------------------------------------- timing (pure)

@dataclass(frozen=True)
class Timing:
    seconds: int | None = None  # this slide's speaking time
    clock_end: int | None = None  # the clock at its end, as written
    speaker: str = ""


def parse_timing(notes: str) -> Timing:
    """The first 'Time: m:ss (clock at end m:ss)' and 'Speaker: name' lines of a slide's notes."""
    t = _TIME_RE.search(notes)
    s = _SPEAKER_RE.search(notes)
    seconds = clock = None
    if t is not None:
        seconds = int(t.group(1)) * 60 + int(t.group(2))
        clock = int(t.group(3)) * 60 + int(t.group(4))
    return Timing(seconds, clock, s.group(1) if s is not None else "")


def clock_text(seconds: int) -> str:
    """125 -> '2:05'."""
    return f"{seconds // 60}:{seconds % 60:02d}"


def timing_report(specs: Sequence[SlideSpec]) -> dict[str, Any] | None:
    """Per-slide time, clock and speaker from the notes, the total of all slides, the seconds per speaker (in order of
    first appearance) and the problems: a missing Time or Speaker line, or a clock at end that differs from the
    running total. None if no slide has a Time line (e.g. the midterm deck)."""
    timings = [parse_timing(s.notes) for s in specs]
    if not any(t.seconds is not None for t in timings):
        return None
    clock = 0
    rows: list[dict[str, Any]] = []
    problems: list[str] = []
    speakers: dict[str, int] = {}
    for spec, t in zip(specs, timings, strict=True):
        where = f"slide {spec.index}"
        if t.seconds is None:
            problems.append(f"{where}: no 'Time: m:ss (clock at end m:ss)' line in the notes")
        else:
            clock += t.seconds
            if t.clock_end != clock:
                problems.append(f"{where}: clock at end {clock_text(t.clock_end or 0)} but the running total is "
                                f"{clock_text(clock)}")
        if not t.speaker:
            problems.append(f"{where}: no 'Speaker:' line in the notes")
        elif t.seconds:
            speakers[t.speaker] = speakers.get(t.speaker, 0) + t.seconds
        rows.append({"index": spec.index, "time_s": t.seconds, "clock_end_s": t.clock_end, "speaker": t.speaker})
    return {"total_s": clock, "total": clock_text(clock), "n_timed": sum(1 for t in timings if t.seconds),
            "speakers": {k: {"seconds": v, "time": clock_text(v)} for k, v in speakers.items()},
            "slides": rows, "problems": problems}


# ------------------------------------------------------------------------------------------------- layout (pure)

def fit_image(img_w: int, img_h: int, box: Box) -> Box:
    """Largest rectangle with the image's aspect ratio inside `box`, centred."""
    left, top, w, h = box
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"bad image size {img_w}x{img_h}")
    scale = min(w / img_w, h / img_h)
    fw, fh = int(img_w * scale), int(img_h * scale)
    return left + (w - fw) // 2, top + (h - fh) // 2, fw, fh


def arrange_images(sizes: Sequence[tuple[int, int]], box: Box, gap: int = GAP) -> list[Box]:
    """Fitted rectangles for several images sharing `box` in one row or one column (whichever is larger)."""
    n = len(sizes)
    if n == 0:
        return []
    left, top, w, h = box
    best: list[Box] = []
    best_area = -1
    for horizontal in (True, False):
        cw = (w - gap * (n - 1)) // n if horizontal else w
        ch = h if horizontal else (h - gap * (n - 1)) // n
        rects = [fit_image(iw, ih, (left + i * (cw + gap), top, cw, ch) if horizontal else
                           (left, top + i * (ch + gap), cw, ch)) for i, (iw, ih) in enumerate(sizes)]
        area = sum(r[2] * r[3] for r in rects)
        if area > best_area:
            best, best_area = rects, area
    return best


def block_size(block: Block, base: int) -> int:
    """Font size of a block at body size `base`: headings +2, nested bullets -2 per level and monospace -4, never
    below MIN_TEXT_SIZE (body text >= 18 pt)."""
    if block.kind == "heading":
        return base + 2
    if block.kind == "mono":
        return max(MIN_TEXT_SIZE, base - 4)
    return max(MIN_TEXT_SIZE, base - 2 * block.level)


def block_indent_pt(block: Block) -> float:
    return 22.0 * (block.level + 1) if block.kind in ("bullet", "number") else 0.0


def lines_needed(text: str, size: float, width_pt: float, char_w: float = CHAR_W) -> int:
    """Wrapped line count of `text` at `size` in a box `width_pt` wide (fit estimate)."""
    per_line = max(1, int(width_pt / (char_w * size)))
    return max(1, math.ceil(len(plain_text(text)) / per_line))


def estimate_height_pt(blocks: Sequence[Block], width_pt: float, base: int) -> float:
    """Rough height of the text at base size `base` in a box `width_pt` wide (for the shrink-to-fit choice)."""
    total = 0.0
    for b in blocks:
        size = block_size(b, base)
        cw = CHAR_W * (1.2 if b.kind == "mono" else 1.0)
        n_lines = lines_needed(b.text, size, width_pt - block_indent_pt(b) - 14, cw)
        total += n_lines * size * LINE_H + space_before_pt(b, size)
    return total


def space_before_pt(block: Block, size: int) -> float:
    if block.kind == "mono":
        return 0.0
    return 0.6 * size if block.kind == "heading" or block.level == 0 else 0.25 * size


def choose_text_size(blocks: Sequence[Block], width_pt: float, height_pt: float,
                     max_size: int = MAX_TEXT_SIZE) -> int:
    """Largest base size in max_size..MIN_TEXT_SIZE whose estimated height fits (MIN_TEXT_SIZE if none)."""
    for size in range(max_size, MIN_TEXT_SIZE - 1, -1):
        if estimate_height_pt(blocks, width_pt, size) <= height_pt:
            return size
    return MIN_TEXT_SIZE


def title_size(title: str, width_pt: float) -> int:
    """TITLE_SIZE, shrunk toward TITLE_MIN_SIZE so that the title fits one line (TITLE_MIN_SIZE if it never does)."""
    fit = int(width_pt / (TITLE_CHAR_W * max(1, len(plain_text(title)))))
    return max(TITLE_MIN_SIZE, min(TITLE_SIZE, fit))


def fits_one_line(text: str, size: float, width_pt: float) -> bool:
    return len(plain_text(text)) * TITLE_CHAR_W * size <= width_pt


def callout_value_size(value: str, width_pt: float) -> int:
    """Value font size of a callout card `width_pt` wide: CALLOUT_VALUE_MAX, shrunk to fit one line, never below
    CALLOUT_VALUE_MIN."""
    fit = int((width_pt - 2 * CARD_PAD_PT) / (TITLE_CHAR_W * max(1, len(plain_text(value)))))
    return max(CALLOUT_VALUE_MIN, min(CALLOUT_VALUE_MAX, fit))


def row_widths(n: int, width: int, gap: int) -> int:
    """Width of each of n items sharing `width` with `gap` between them."""
    return (width - gap * (n - 1)) // n


def callout_height(callouts: Sequence[Callout], width: int, card_w: int | None = None) -> int:
    """Height (EMU) of the callout row in a body `width` wide: the tallest card (value line, wrapped label,
    padding and top bar), at least CALLOUT_MIN_H. card_w: the card width when the cards do not share `width` evenly
    (cards under the steps of a flow)."""
    if not callouts:
        return 0
    cw_pt = (row_widths(len(callouts), width, GAP) if card_w is None else card_w) / EMU_PER_PT
    need = 0.0
    for c in callouts:
        value_pt = callout_value_size(c.value, cw_pt) * LINE_H
        label_pt = lines_needed(c.label, CALLOUT_LABEL_SIZE, cw_pt - 2 * CARD_PAD_PT) * CALLOUT_LABEL_SIZE * LINE_H
        need = max(need, value_pt + label_pt + 4 + 2 * CARD_PAD_PT)
    return max(CALLOUT_MIN_H, int(need * EMU_PER_PT) + CARD_BAR)


def flow_box_width(n: int, width: int) -> int:
    return (width - (n - 1) * (FLOW_ARROW_W + 2 * FLOW_ARROW_GAP)) // n


def flow_height(steps: Sequence[str], width: int) -> int:
    """Height (EMU) of the flow row: the tallest box (wrapped step text and padding), at least FLOW_MIN_H."""
    if not steps:
        return 0
    bw_pt = flow_box_width(len(steps), width) / EMU_PER_PT
    need = max(lines_needed(s, FLOW_SIZE, bw_pt - 2 * CARD_PAD_PT) for s in steps) * FLOW_SIZE * LINE_H
    return max(FLOW_MIN_H, int((need + 2 * CARD_PAD_PT) * EMU_PER_PT))


def flow_columns(n: int, left: int, width: int) -> list[tuple[int, int]]:
    """(left, width) in EMU of the n boxes of a flow row `width` wide starting at `left`."""
    bw = flow_box_width(n, width)
    return [(left + i * (bw + FLOW_ARROW_W + 2 * FLOW_ARROW_GAP), bw) for i in range(n)]


def columns_height(columns: Sequence[str], width: int) -> int:
    """Height (EMU) of the Columns headings above flow boxes (one per box, wrapped at COLUMN_SIZE), 0 without."""
    if not columns:
        return 0
    bw_pt = flow_box_width(len(columns), width) / EMU_PER_PT
    need = max(lines_needed(c, COLUMN_SIZE, bw_pt - 8, TITLE_CHAR_W) for c in columns) * COLUMN_SIZE * LINE_H
    return int((need + 8) * EMU_PER_PT)


def flow_block_height(flows: Sequence[Sequence[str]], columns: Sequence[str], width: int) -> int:
    """Height (EMU) of the Columns headings and all flow rows stacked with GAP between rows (0 without a flow)."""
    if not flows:
        return 0
    head = columns_height(columns, width)
    rows = sum(flow_height(steps, width) for steps in flows) + GAP * (len(flows) - 1)
    return rows + (head + COLUMN_GAP if head else 0)


@dataclass(frozen=True)
class Layout:
    text: Box | None
    images: list[Box]
    flow: Box | None = None
    callouts: Box | None = None
    linked: bool = False  # the callouts sit under the flow steps (SlideSpec.linked)


def _area(boxes: Sequence[Box]) -> int:
    return sum(b[2] * b[3] for b in boxes)


def plan_layout(slide: SlideSpec, sizes: Sequence[tuple[int, int]]) -> Layout:
    """Boxes of a content slide: the flow rows (with their Columns headings) and the callout row on top of the body,
    then text and pictures in the rest (text left at TEXT_COLUMN of the width next to the pictures, or above them
    when the text is short and that shows the pictures larger). Linked callouts (SlideSpec.linked) sit under the flow
    steps, LINK_GAP below them. On a slide with pictures, other callouts sit at the top of the text column. Without
    pictures, the rows and the text (at most TEXT_ONLY_MAX_SIZE) are moved down together so that CENTER_BIAS of the
    free height is above them."""
    left, top, w, h = MARGIN, BODY_TOP, SLIDE_W - 2 * MARGIN, BODY_BOTTOM - BODY_TOP
    linked = slide.linked
    in_column = bool(sizes) and bool(slide.callouts) and not linked
    if linked:
        cards_h = callout_height(slide.callouts, w, flow_box_width(len(slide.callouts), w))
    else:
        cards_h = 0 if in_column else callout_height(slide.callouts, w)
    heights = {"flow": flow_block_height(slide.flows, slide.columns, w), "callouts": cards_h}
    gaps = {"flow": LINK_GAP if linked else GAP, "callouts": GAP}
    if not sizes:
        used = sum(v + gaps[k] for k, v in heights.items() if v)
        if slide.blocks:
            w_pt, avail_pt = w / EMU_PER_PT, (h - used) / EMU_PER_PT
            base = choose_text_size(slide.blocks, w_pt, avail_pt, TEXT_ONLY_MAX_SIZE)
            used += int((estimate_height_pt(slide.blocks, w_pt, base) + 8) * EMU_PER_PT)
        elif used:
            used -= GAP  # no text below the last row (the callout row, or a flow without callouts)
        shift = max(0, int((h - used) * CENTER_BIAS))
        top, h = top + shift, h - shift
    rows: dict[str, Box | None] = {"flow": None, "callouts": None}
    for name, height in heights.items():
        if height:
            rows[name] = (left, top, w, height)
            top, h = top + height + gaps[name], h - height - gaps[name]
    body: Box = (left, top, w, h)
    if not sizes:
        return Layout(body if slide.blocks else None, [], rows["flow"], rows["callouts"], linked)
    if in_column:  # the cards on top of the text column; the pictures keep the full height
        text_w = int(w * TEXT_COLUMN)
        ch = callout_height(slide.callouts, text_w)
        text = (left, top + ch + GAP, text_w, h - ch - GAP) if slide.blocks else None
        return Layout(text, arrange_images(sizes, (left + text_w + GAP, top, w - text_w - GAP, h)), rows["flow"],
                      (left, top, text_w, ch))
    if not slide.blocks:
        return Layout(None, arrange_images(sizes, body), rows["flow"], rows["callouts"], linked)
    text_w = int(w * TEXT_COLUMN)
    side = Layout((left, top, text_w, h), arrange_images(sizes, (left + text_w + GAP, top, w - text_w - GAP, h)),
                  rows["flow"], rows["callouts"], linked)
    n_chars = sum(len(plain_text(b.text)) for b in slide.blocks)
    if n_chars <= SHORT_TEXT_CHARS and len(slide.blocks) <= SHORT_TEXT_BLOCKS:
        text_h_pt = estimate_height_pt(slide.blocks, w / EMU_PER_PT, 20) + 12
        text_h = min(int(h * 0.35), int(text_h_pt * EMU_PER_PT))
        stacked = Layout((left, top, w, text_h),
                         arrange_images(sizes, (left, top + text_h + GAP, w, h - text_h - GAP)),
                         rows["flow"], rows["callouts"], linked)
        if _area(stacked.images) >= _area(side.images):
            return stacked
    return side


def body_words(spec: SlideSpec) -> int:
    """Words of body text: text blocks, callout values and labels, flow steps and column headings (not the title,
    tag or footer)."""
    parts = ([b.text for b in spec.blocks] + [f"{c.value} {c.label}" for c in spec.callouts]
             + [s for steps in spec.flows for s in steps] + list(spec.columns))
    return sum(len(plain_text(p).split()) for p in parts)


def n_bullets(spec: SlideSpec) -> int:
    return sum(1 for b in spec.blocks if b.kind in ("bullet", "number"))


def lint_slide(spec: SlideSpec, facts: dict[str, Any]) -> list[str]:
    """Style problems of one rendered slide (see the module docstring)."""
    where = f"slide {spec.index} ({plain_text(spec.title)[:40]!r})"
    out = []
    if not facts["title_one_line"]:
        out.append(f"{where}: title longer than one line at {facts['title_pt']} pt")
    if not facts["text_fits"]:
        out.append(f"{where}: body text does not fit its box at {MIN_TEXT_SIZE} pt")
    if spec.slide_kind == "content":
        if facts["bullets"] > MAX_BULLETS:
            out.append(f"{where}: {facts['bullets']} bullets (at most {MAX_BULLETS})")
        if facts["n_pictures"] and facts["words"] > MAX_WORDS_WITH_PICTURE:
            out.append(f"{where}: {facts['words']} words of body text next to a picture (about 25; lint above "
                       f"{MAX_WORDS_WITH_PICTURE})")
    return out


# ------------------------------------------------------------------------------------------------- rendering

def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def _rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color.lstrip("#").upper())


def _set_bullet(paragraph: Any, block: Block) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    if block.kind == "bullet":
        indent = Pt(block_indent_pt(block))
        pPr.set("marL", str(int(indent)))
        pPr.set("indent", str(-int(Pt(16))))
        clr = OxmlElement("a:buClr")
        srgb = OxmlElement("a:srgbClr")
        srgb.set("val", str(ACCENT_COLOR))
        clr.append(srgb)
        pPr.append(clr)
        bu = OxmlElement("a:buChar")
        bu.set("char", "•" if block.level % 2 == 0 else "–")
        pPr.append(bu)
    else:
        pPr.set("marL", str(int(Pt(block_indent_pt(block)))))
        pPr.set("indent", "0" if block.kind != "number" else str(-int(Pt(16))))
        pPr.append(OxmlElement("a:buNone"))


def _add_runs(paragraph: Any, text: str, size: int, color: RGBColor, bold: bool = False, mono: bool = False,
              models: bool = False) -> None:
    """Runs of `text` (inline markup applied); `code` in the body font; models: model keys bold in their colour."""
    for chunk, style in ([(text, "code")] if mono else inline_runs(text)):
        pieces = model_runs(chunk) if models and style != "code" else [(chunk, "")]
        for piece, model in pieces:
            run = paragraph.add_run()
            run.text = piece if mono or style == "code" else typeset_minus(piece)
            f = run.font
            f.size = Pt(size)
            f.name = MONO_FONT if mono else FONT
            f.bold = bold or style == "bold" or bool(model)
            f.italic = style == "italic"
            f.color.rgb = _rgb(MODEL_COLORS[model]) if model else color


def _text_box(slide: Any, box: Box, anchor: Any = MSO_ANCHOR.TOP) -> Any:
    shape = slide.shapes.add_textbox(Emu(box[0]), Emu(box[1]), Emu(box[2]), Emu(box[3]))
    tf = shape.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Pt(4))
    return tf


def _fill_blocks(tf: Any, blocks: Sequence[Block], base: int, align: Any = None) -> None:
    for i, b in enumerate(blocks):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        size = block_size(b, base)
        p.space_before = Pt(0 if i == 0 else space_before_pt(b, size))
        if align is not None:
            p.alignment = align
        _set_bullet(p, b)
        _add_runs(p, b.text, size, TEXT_COLOR, bold=b.kind == "heading", mono=b.kind == "mono",
                  models=b.kind != "mono")


def _shape(slide: Any, kind: Any, box: Box, fill: RGBColor | None, line: RGBColor | None = None,
           line_pt: float = 1.5) -> Any:
    """A native auto shape without shadow: solid `fill` (or none) and an outline of `line` (or none)."""
    shape = slide.shapes.add_shape(kind, Emu(box[0]), Emu(box[1]), Emu(box[2]), Emu(box[3]))
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_pt)
    shape.shadow.inherit = False
    return shape


def _shape_text(shape: Any, anchor: Any = MSO_ANCHOR.MIDDLE) -> Any:
    tf = shape.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Pt(CARD_PAD_PT))
    return tf


def render_callouts(slide: Any, callouts: Sequence[Callout], box: Box,
                    columns: Sequence[tuple[int, int]] | None = None) -> None:
    """One card per callout in a row: a top bar and the value in the model's (or the accent) colour, the label below;
    text anchored at the top so that the values of the row line up. columns: (left, width) per card (cards under
    flow steps); default: the cards share the box width evenly."""
    left, top, w, h = box
    cw = row_widths(len(callouts), w, GAP)
    places = list(columns) if columns is not None else [(left + i * (cw + GAP), cw) for i in range(len(callouts))]
    for c, (x, cw) in zip(callouts, places, strict=True):
        color = _rgb(MODEL_COLORS[c.model]) if c.model else ACCENT_COLOR
        card = _shape(slide, MSO_SHAPE.RECTANGLE, (x, top, cw, h), CARD_FILL)
        _shape(slide, MSO_SHAPE.RECTANGLE, (x, top, cw, CARD_BAR), color)
        tf = _shape_text(card, MSO_ANCHOR.TOP)  # top-anchored: the values of a row line up
        tf.margin_top = Pt(CARD_PAD_PT) + CARD_BAR
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        _add_runs(p, c.value, callout_value_size(c.value, cw / EMU_PER_PT), color, bold=True)
        q = tf.add_paragraph()
        q.alignment = PP_ALIGN.CENTER
        q.space_before = Pt(4)
        _add_runs(q, c.label, CALLOUT_LABEL_SIZE, TEXT_COLOR, models=True)


def render_flow(slide: Any, flows: Sequence[Sequence[str]], box: Box, columns: Sequence[str] = ()) -> None:
    """The Columns headings (bold, accent, centred over their boxes), then one row per flow: rounded boxes (accent
    outline, light fill) joined by accent right arrows; rows stacked with GAP, boxes aligned in columns."""
    left, top, w, _ = box
    places = flow_columns(len(flows[0]), left, w)
    y = top
    if columns:
        head_h = columns_height(columns, w)
        for (x, bw), head in zip(places, columns, strict=True):
            tf = _text_box(slide, (x, y, bw, head_h), MSO_ANCHOR.BOTTOM)
            tf.paragraphs[0].alignment = PP_ALIGN.CENTER
            _add_runs(tf.paragraphs[0], head, COLUMN_SIZE, ACCENT_COLOR, bold=True)
        y += head_h + COLUMN_GAP
    for steps in flows:
        h = flow_height(steps, w)
        for i, ((x, bw), step) in enumerate(zip(places, steps, strict=True)):
            node = _shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, (x, y, bw, h), FLOW_FILL, ACCENT_COLOR)
            node.adjustments[0] = 0.12
            p = _shape_text(node).paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            _add_runs(p, step, FLOW_SIZE, TITLE_COLOR, models=True)
            if i < len(steps) - 1:
                _shape(slide, MSO_SHAPE.RIGHT_ARROW, (x + bw + FLOW_ARROW_GAP, y + (h - FLOW_ARROW_H) // 2,
                                                      FLOW_ARROW_W, FLOW_ARROW_H), ACCENT_COLOR)
        y += h + GAP


def render_links(slide: Any, places: Sequence[tuple[int, int]], top: int, bottom: int) -> None:
    """A down arrow (accent) from each flow box to the card below it, centred on the box, in the gap top..bottom."""
    pad = Inches(0.06)
    for x, bw in places:
        _shape(slide, MSO_SHAPE.DOWN_ARROW, (x + (bw - LINK_ARROW_W) // 2, top + pad, LINK_ARROW_W,
                                             bottom - top - 2 * pad), ACCENT_COLOR)


def render_footer(slide: Any, index: int, n_slides: int, footer: str) -> None:
    width = SLIDE_W - 2 * MARGIN
    if footer:
        tf = _text_box(slide, (MARGIN, FOOTER_TOP, width - Inches(1.6), FOOTER_H), MSO_ANCHOR.MIDDLE)
        _add_runs(tf.paragraphs[0], plain_text(footer), FOOTER_SIZE, MUTED_COLOR)
    num = _text_box(slide, (SLIDE_W - MARGIN - Inches(1.5), FOOTER_TOP, Inches(1.5), FOOTER_H), MSO_ANCHOR.MIDDLE)
    num.paragraphs[0].alignment = PP_ALIGN.RIGHT
    _add_runs(num.paragraphs[0], f"{index} / {n_slides}", FOOTER_SIZE, MUTED_COLOR)


def title_slide_boxes(spec: SlideSpec) -> dict[str, Box]:
    """Boxes of the title slide: title, accent rule, plain lines, (with callouts) the card row at the bottom and (with
    pictures) the picture area. Callouts move the title and the lines up; a picture takes the right part of the band
    between the rule and the cards (the lines keep the left TEXT_COLUMN of the width)."""
    width = SLIDE_W - 2 * MARGIN
    rule_w, rule_h = Inches(1.6), Inches(0.07)
    if not spec.callouts and not spec.images:
        return {"title": (MARGIN, Inches(1.3), width, Inches(1.55)),
                "rule": ((SLIDE_W - rule_w) // 2, Inches(3.05), rule_w, rule_h),
                "text": (MARGIN, Inches(3.35), width, Inches(3.3))}
    cards_h = callout_height(spec.callouts, width)
    bottom = BODY_BOTTOM - cards_h - GAP if spec.callouts else BODY_BOTTOM
    boxes: dict[str, Box] = {"callouts": (MARGIN, BODY_BOTTOM - cards_h, width, cards_h)} if spec.callouts else {}
    if not spec.images:
        return {"title": (MARGIN, TITLE_CARDS_TOP, width, TITLE_CARDS_H),
                "rule": ((SLIDE_W - rule_w) // 2, TITLE_CARDS_RULE, rule_w, rule_h),
                "text": (MARGIN, TITLE_CARDS_TEXT, width, bottom - TITLE_CARDS_TEXT), **boxes}
    text_w = int(width * TEXT_COLUMN)
    band_h = bottom - TITLE_PIC_BAND
    return {"title": (MARGIN, TITLE_PIC_TOP, width, TITLE_PIC_H),
            "rule": ((SLIDE_W - rule_w) // 2, TITLE_PIC_RULE, rule_w, rule_h),
            "text": (MARGIN, TITLE_PIC_BAND, text_w, band_h),
            "pictures": (MARGIN + text_w + GAP, TITLE_PIC_BAND, width - text_w - GAP, band_h), **boxes}


def render_title_slide(slide: Any, spec: SlideSpec, image_paths: Sequence[Path] = ()) -> dict[str, Any]:
    width = SLIDE_W - 2 * MARGIN
    boxes = title_slide_boxes(spec)
    tf = _text_box(slide, boxes["title"], MSO_ANCHOR.BOTTOM)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _add_runs(p, spec.title, TITLE_SLIDE_SIZE, TITLE_COLOR, bold=True)
    _shape(slide, MSO_SHAPE.RECTANGLE, boxes["rule"], ACCENT_COLOR)
    if "callouts" in boxes:
        render_callouts(slide, spec.callouts, boxes["callouts"])
    pictures: list[Box] = []
    if image_paths and "pictures" in boxes:
        pictures = arrange_images([image_size(q) for q in image_paths], boxes["pictures"])
        for path, (left, top, w, h) in zip(image_paths, pictures, strict=True):
            slide.shapes.add_picture(str(path), Emu(left), Emu(top), Emu(w), Emu(h))
    fits = True
    if spec.blocks:
        text_w, box_h = boxes["text"][2], boxes["text"][3]
        sub = _text_box(slide, boxes["text"], MSO_ANCHOR.MIDDLE if pictures else MSO_ANCHOR.TOP)
        need = 0.0
        for i, b in enumerate(spec.blocks):
            q = sub.paragraphs[0] if i == 0 else sub.add_paragraph()
            q.alignment = PP_ALIGN.CENTER
            size = SUBTITLE_SIZE if i == 0 else TITLE_SLIDE_TEXT_SIZE
            q.space_before = Pt(0 if i == 0 else 14)
            _add_runs(q, b.text, size, TEXT_COLOR if i < 2 else MUTED_COLOR)
            need += lines_needed(b.text, size, text_w / EMU_PER_PT - 14) * size * LINE_H + (0 if i == 0 else 14)
        fits = need <= box_h / EMU_PER_PT
    return {"text_pt": SUBTITLE_SIZE if spec.blocks else None, "text_fits": fits, "title_pt": TITLE_SLIDE_SIZE,
            "title_one_line": fits_one_line(spec.title, TITLE_SLIDE_SIZE, width / EMU_PER_PT),
            "picture_boxes_in": [[round(v / 914400, 3) for v in box] for box in pictures]}


def render_content_slide(slide: Any, spec: SlideSpec, image_paths: Sequence[Path]) -> dict[str, Any]:
    width = SLIDE_W - 2 * MARGIN
    width_pt = width / EMU_PER_PT
    tsize = title_size(spec.title, width_pt)
    if spec.title:  # first text shape of the slide
        tf = _text_box(slide, (MARGIN, TITLE_TOP, width, TITLE_H), MSO_ANCHOR.MIDDLE)
        _add_runs(tf.paragraphs[0], spec.title, tsize, TITLE_COLOR, bold=True)
    if spec.section:
        tag = _text_box(slide, (MARGIN, SECTION_TOP, width, SECTION_H), MSO_ANCHOR.BOTTOM)
        _add_runs(tag.paragraphs[0], plain_text(spec.section), SECTION_SIZE, ACCENT_COLOR, bold=True)
    if spec.title or spec.section:
        _shape(slide, MSO_SHAPE.RECTANGLE, (MARGIN, RULE_TOP, RULE_W, RULE_H), ACCENT_COLOR)
    layout = plan_layout(spec, [image_size(p) for p in image_paths])
    if layout.flow is not None:
        render_flow(slide, spec.flows, layout.flow, spec.columns)
    if layout.callouts is not None:
        if layout.linked and layout.flow is not None:  # each card under its flow step, joined by a down arrow
            places = flow_columns(len(spec.flow), layout.flow[0], layout.flow[2])
            render_callouts(slide, spec.callouts, layout.callouts, places)
            render_links(slide, places, layout.flow[1] + layout.flow[3], layout.callouts[1])
        else:
            render_callouts(slide, spec.callouts, layout.callouts)
    base, fits = None, True
    if layout.text is not None:
        w_pt, h_pt = layout.text[2] / EMU_PER_PT, layout.text[3] / EMU_PER_PT
        base = choose_text_size(spec.blocks, w_pt, h_pt, MAX_TEXT_SIZE if image_paths else TEXT_ONLY_MAX_SIZE)
        fits = estimate_height_pt(spec.blocks, w_pt, base) <= h_pt
        _fill_blocks(_text_box(slide, layout.text), spec.blocks, base)
    for path, (left, top, w, h) in zip(image_paths, layout.images, strict=True):
        slide.shapes.add_picture(str(path), Emu(left), Emu(top), Emu(w), Emu(h))
    return {"text_pt": base, "text_fits": fits, "title_pt": tsize,
            "title_one_line": not spec.title or fits_one_line(spec.title, tsize, width_pt),
            "picture_boxes_in": [[round(v / 914400, 3) for v in box] for box in layout.images],
            "callout_box_in": None if layout.callouts is None else [round(v / 914400, 3) for v in layout.callouts],
            "linked": layout.linked}


def render_slide(prs: Any, spec: SlideSpec, image_paths: Sequence[Path], n_slides: int,
                 footer: str = "", notes: bool = True) -> dict[str, Any]:
    """Add the slide; returns its facts (text size, fit, title size, words, bullets) for the meta and the lint.
    notes=False: no notes slide is created (the slide itself is the same)."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank layout; every shape is placed here
    if spec.is_title_slide:
        facts = render_title_slide(slide, spec, image_paths)
    else:
        facts = render_content_slide(slide, spec, image_paths)
        render_footer(slide, spec.index, n_slides, footer)
    if notes and spec.notes:  # accessing notes_slide creates the notes slide (and the notes master)
        slide.notes_slide.notes_text_frame.text = notes_text(spec.notes)
    facts.update(kind=spec.slide_kind, words=body_words(spec), bullets=n_bullets(spec), n_pictures=len(image_paths))
    return facts


def build_deck(specs: Sequence[SlideSpec], image_paths: Sequence[Sequence[Path]], comment: str = "",
               facts: list[dict[str, Any]] | None = None, footer: str | None = None, notes: bool = True) -> bytes:
    """The .pptx bytes of `specs` (image_paths[i]: resolved pictures of slide i); `facts` collects render_slide's
    facts per slide; footer: the footer text (None: deck_footer(specs)); notes=False: no speaker notes (--no-notes)."""
    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_W, SLIDE_H
    foot = deck_footer(specs) if footer is None else footer
    for spec, paths in zip(specs, image_paths, strict=True):
        f = render_slide(prs, spec, paths, len(specs), foot, notes=notes)
        if facts is not None:
            facts.append(f)
    if specs:
        prs.core_properties.title = plain_text(specs[0].title)
    prs.core_properties.comments = comment
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------- CLI

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", required=True, help="Markdown source (e.g. reports/final/slides.md)")
    p.add_argument("--out", required=True, help="output .pptx (e.g. reports/final/slides.pptx)")
    p.add_argument("--root", default=".", help="second base folder for relative image paths (default: project root)")
    p.add_argument("--limit", type=int, default=None, help="build only the first K slides")
    p.add_argument("--no-notes", action="store_true",
                   help="write no speaker notes (the submission deck); timing and style checks still run")
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error(f"--limit must be >= 1, got {args.limit}")
    return args


def run(args: argparse.Namespace, cmd: list[str]) -> int:
    started = utc_now()
    git = git_state()
    handler = br.stdout_logging()
    try:
        log.info("command: %s", shlex.join(cmd))
        src, out, root = br.resolve(args.src), br.resolve(args.out), br.resolve(args.root)
        if not src.is_file():
            log.error("source %s not found", br.display(src))
            return 2
        try:
            all_specs = parse_slides(src.read_text(encoding="utf-8"))
        except SlideSourceError as e:
            log.error("%s: %s", br.display(src), e)
            return 2
        specs = all_specs[:args.limit] if args.limit is not None else all_specs
        if not specs:
            log.error("no slides in %s", br.display(src))
            return 2
        problems: list[str] = []
        paths: list[list[Path]] = []
        for spec in specs:
            found = []
            for img_src, line in spec.images:
                p = br.resolve_image(img_src, src.parent, root)
                if p is None:
                    why = "remote images are not allowed" if br.is_remote(img_src) else "file not found"
                    problems.append(f"{br.display(src)}:{line}: image {img_src!r}: {why}")
                else:
                    found.append(p)
            paths.append(found)
        for msg in problems:
            log.error(msg)
        if problems:
            log.error("%d image problem(s); nothing written", len(problems))
            return 1
        images = []
        for spec, found in zip(specs, paths, strict=True):
            for (img_src, line), p in zip(spec.images, found, strict=True):
                prov = br.figure_provenance(p)
                if prov["status"] != "ok":
                    log.warning("image %s (line %d): SPEC D4 status %s (manifest %s)", br.display(p), line,
                                prov["status"], prov["manifest"])
                images.append({"slide": spec.index, "src": img_src, "line": line, "path": br.display(p),
                               "sha256": sha256_file(p), "d4": prov})
        footer = br.footer_text(git)
        facts: list[dict[str, Any]] = []
        deck_foot = deck_footer(all_specs)
        data = build_deck(specs, paths, comment=f"built by {SCRIPT} from {br.display(src)}; {footer}", facts=facts,
                          footer=deck_foot, notes=not args.no_notes)
        if args.no_notes:
            log.info("--no-notes: no speaker notes written (timing and style checks still run from the source)")
        lint = [msg for spec, f in zip(specs, facts, strict=True) for msg in lint_slide(spec, f)]
        timing = timing_report(specs)
        for msg in lint + (timing["problems"] if timing else []):
            log.warning(msg)
        if timing:
            log.info("timing: %d timed slide(s), total %s; per speaker %s", timing["n_timed"], timing["total"],
                     {k: v["time"] for k, v in timing["speakers"].items()})
        try:
            br.write_atomic(out, data)
        except OSError as e:  # e.g. the deck is open in PowerPoint on Windows
            log.error("could not write %s: %s", br.display(out), e)
            return 1
        rows = {r["index"]: r for r in (timing["slides"] if timing else [])}
        meta = {
            "script": SCRIPT,
            "device": "cpu (document build; no model)",
            "dtype": None,
            "source": {"path": br.display(src), "sha256": sha256_file(src)},
            "out": {"path": br.display(out), "sha256": sha256_file(out), "n_slides": len(specs)},
            "commit_note": footer,
            "limit": args.limit,
            "notes_written": not args.no_notes,  # has_notes per slide: the source slide has notes
            "image_root": br.display(root),
            "slide_size_in": [SLIDE_W / 914400, SLIDE_H / 914400],
            "footer": plain_text(deck_foot),
            "slides": [{"index": s.index, "line": s.line, "title": s.title, "kind": s.slide_kind,
                        "section": s.section, "n_blocks": len(s.blocks), "n_images": len(s.images),
                        "n_callouts": len(s.callouts), "flow_steps": len(s.flow), "flow_rows": len(s.flows),
                        "n_columns": len(s.columns), "has_notes": bool(s.notes),
                        "title_slide": s.is_title_slide, "time_s": rows.get(s.index, {}).get("time_s"),
                        "clock_end_s": rows.get(s.index, {}).get("clock_end_s"),
                        "speaker": rows.get(s.index, {}).get("speaker"), **f}
                       for s, f in zip(specs, facts, strict=True)],
            "images": images,
            "d4_all_ok": all(im["d4"]["status"] == "ok" for im in images),
            "timing": timing,
            "lint": lint,
        }
        write_meta(br.meta_path(out), meta, env=br.doc_env("python-pptx", "pillow"), argv=cmd, started_at=started,
                   git=git)
        log.info("wrote %s (%d slide(s), %d image(s), %d style warning(s)) and %s", br.display(out), len(specs),
                 len(images), len(lint), br.display(br.meta_path(out)))
        return 0
    finally:
        logging.getLogger("vlmhall").removeHandler(handler)
        handler.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else [SCRIPT, *argv]
    return run(args, cmd)


if __name__ == "__main__":
    sys.exit(main())
