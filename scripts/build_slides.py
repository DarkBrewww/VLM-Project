r"""Build the midterm slide deck (16:9 .pptx) from a Markdown source with python-pptx (SPEC D1).

Source format (one slide per chunk; chunks are separated by a line "---" outside code fences):
  # Title                 slide title (a later "# " or any "## " line becomes a bold sub-heading)
  - item / * item / 1. x  bullets; nesting follows the indentation; indented lines continue the item above
  plain lines             a paragraph (consecutive lines are joined)
  ![alt](figures/x.png)   a picture on its own line, scaled to fit with its aspect ratio kept
  | a | b | / ``` code    monospace lines (table separator rows are dropped)
  Notes: ...              everything after this line (and the rest of the line) goes to the speaker notes
Inline **bold**, *italic*, `code` and [text](url) (shown as text) are kept; <!-- comments --> are dropped.
Layout (plain style, Calibri): title on top; text and pictures side by side (text left), or text above the pictures
when the text is short; several pictures share their area in a row or a column, whichever shows them larger.
A slide with only a title (and plain lines) is a centred title slide. Text size shrinks (24 -> 11 pt) to fit its
box. Slide number "i / n" bottom right.

Images are resolved as in scripts/build_report.py (Markdown folder first, then --root, default the project root);
a missing or remote image is an error (exit 1, nothing written); each image's SPEC D4 status (make_figures.py
manifest.json next to it) is logged and recorded. Outputs: --out .pptx (written atomically) and
<out stem>.meta.json (vlmhall.io.write_meta: command, environment, git state at start; source and image sha256,
per-slide title, pictures and notes flag). --limit K builds the first K slides. Exit codes: 0 built; 1 image
problem or the deck could not be written; 2 missing source or no slides.

    .venv/Scripts/python scripts/build_slides.py --src reports/midterm/slides.md --out reports/midterm/slides.pptx
    .venv/Scripts/python scripts/build_slides.py --src checks/report_sample/slides.md \
        --out checks/report_sample/slides.pptx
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
TITLE_TOP, TITLE_H = Inches(0.3), Inches(0.95)
BODY_TOP = Inches(1.4)
BODY_BOTTOM = SLIDE_H - Inches(0.55)
FONT, MONO_FONT = "Calibri", "Consolas"
TITLE_SIZE, TITLE_MIN_SIZE, TITLE_SLIDE_SIZE = 32, 22, 40
MAX_TEXT_SIZE, MIN_TEXT_SIZE = 24, 11
TITLE_COLOR = RGBColor(0x1F, 0x2A, 0x44)
TEXT_COLOR = RGBColor(0x22, 0x22, 0x22)
MUTED_COLOR = RGBColor(0x80, 0x80, 0x80)
CHAR_W, LINE_H = 0.5, 1.2  # mean glyph width and line height, as multiples of the font size (fit estimate)
SHORT_TEXT_CHARS, SHORT_TEXT_BLOCKS = 220, 3

Box = tuple[int, int, int, int]  # left, top, width, height in EMU

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_SEPARATOR_RE = re.compile(r"^\s*-{3,}\s*$")
_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_NOTES_RE = re.compile(r"^\s*notes:\s*(.*)$", re.I)
_TITLE_RE = re.compile(r"^\s{0,3}#\s+(.*?)\s*#*\s*$")
_SUBHEAD_RE = re.compile(r"^\s{0,3}#{2,6}\s+(.*?)\s*#*\s*$")
_IMAGE_LINE_RE = re.compile(r"^\s*!\[(?P<alt>[^\]]*)\]\(\s*(?P<src><[^>]*>|[^)\s]+)(?:\s+\"[^\"]*\")?\s*\)\s*$")
_BULLET_RE = re.compile(r"^(?P<indent>\s*)[-*+]\s+(?P<text>.*)$")
_NUMBER_RE = re.compile(r"^(?P<indent>\s*)(?P<marker>\d{1,3}[.)])\s+(?P<text>.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
_INLINE_RE = re.compile(r"(\*\*[^*\n]+\*\*|`[^`\n]+`|\*[^*\s][^*\n]*\*|\[[^\]\n]+\]\([^)\n]*\))")


# ------------------------------------------------------------------------------------------------- parsing

@dataclass
class Block:
    kind: str  # "bullet" | "number" | "text" | "heading" | "mono"
    text: str
    level: int = 0
    indent: int = 0


@dataclass
class SlideSpec:
    index: int  # 1-based
    line: int  # first source line of the slide
    title: str = ""
    blocks: list[Block] = field(default_factory=list)
    images: list[tuple[str, int]] = field(default_factory=list)  # (src as written, source line)
    notes: str = ""

    @property
    def is_title_slide(self) -> bool:
        return not self.images and all(b.kind == "text" for b in self.blocks)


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


def parse_slide(index: int, start: int, lines: Sequence[str]) -> SlideSpec:
    slide = SlideSpec(index=index, line=start)
    notes: list[str] | None = None
    fence: str | None = None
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
    if block.kind == "heading":
        return base + 2
    if block.kind == "mono":
        return max(MIN_TEXT_SIZE - 2, base - 6)
    return max(MIN_TEXT_SIZE - 2, base - 2 * block.level)


def block_indent_pt(block: Block) -> float:
    return 22.0 * (block.level + 1) if block.kind in ("bullet", "number") else 0.0


def estimate_height_pt(blocks: Sequence[Block], width_pt: float, base: int) -> float:
    """Rough height of the text at base size `base` in a box `width_pt` wide (for the shrink-to-fit choice)."""
    total = 0.0
    for b in blocks:
        size = block_size(b, base)
        cw = CHAR_W * size * (1.2 if b.kind == "mono" else 1.0)
        per_line = max(1, int((width_pt - block_indent_pt(b) - 14) / cw))
        n_lines = max(1, math.ceil(len(plain_text(b.text)) / per_line))
        total += n_lines * size * LINE_H + space_before_pt(b, size)
    return total


def space_before_pt(block: Block, size: int) -> float:
    if block.kind == "mono":
        return 0.0
    return 0.6 * size if block.kind == "heading" or block.level == 0 else 0.25 * size


def choose_text_size(blocks: Sequence[Block], width_pt: float, height_pt: float) -> int:
    """Largest base size in MAX_TEXT_SIZE..MIN_TEXT_SIZE whose estimated height fits (MIN_TEXT_SIZE if none)."""
    for size in range(MAX_TEXT_SIZE, MIN_TEXT_SIZE - 1, -1):
        if estimate_height_pt(blocks, width_pt, size) <= height_pt:
            return size
    return MIN_TEXT_SIZE


def title_size(title: str, width_pt: float) -> int:
    fit = int(width_pt / (CHAR_W * max(1, len(plain_text(title)))))
    return max(TITLE_MIN_SIZE, min(TITLE_SIZE, fit))


@dataclass(frozen=True)
class Layout:
    text: Box | None
    images: list[Box]


def plan_layout(slide: SlideSpec, sizes: Sequence[tuple[int, int]]) -> Layout:
    """Text and picture boxes of a regular (non-title) slide."""
    body: Box = (MARGIN, BODY_TOP, SLIDE_W - 2 * MARGIN, BODY_BOTTOM - BODY_TOP)
    left, top, w, h = body
    if not sizes:
        return Layout(body if slide.blocks else None, [])
    if not slide.blocks:
        return Layout(None, arrange_images(sizes, body))
    n_chars = sum(len(plain_text(b.text)) for b in slide.blocks)
    if n_chars <= SHORT_TEXT_CHARS and len(slide.blocks) <= SHORT_TEXT_BLOCKS:
        text_h_pt = estimate_height_pt(slide.blocks, w / EMU_PER_PT, 20) + 12
        text_h = min(int(h * 0.35), int(text_h_pt * EMU_PER_PT))
        return Layout((left, top, w, text_h), arrange_images(sizes, (left, top + text_h + GAP, w, h - text_h - GAP)))
    text_w = int(w * 0.4)
    return Layout((left, top, text_w, h), arrange_images(sizes, (left + text_w + GAP, top, w - text_w - GAP, h)))


# ------------------------------------------------------------------------------------------------- rendering

def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def _set_bullet(paragraph: Any, block: Block) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    if block.kind == "bullet":
        indent = Pt(block_indent_pt(block))
        pPr.set("marL", str(int(indent)))
        pPr.set("indent", str(-int(Pt(16))))
        bu = OxmlElement("a:buChar")
        bu.set("char", "•" if block.level % 2 == 0 else "–")
        pPr.append(bu)
    else:
        pPr.set("marL", str(int(Pt(block_indent_pt(block)))))
        pPr.set("indent", "0" if block.kind != "number" else str(-int(Pt(16))))
        pPr.append(OxmlElement("a:buNone"))


def _add_runs(paragraph: Any, text: str, size: int, color: RGBColor, bold: bool = False, mono: bool = False) -> None:
    for chunk, style in ([(text, "code")] if mono else inline_runs(text)):
        run = paragraph.add_run()
        run.text = chunk
        f = run.font
        f.size = Pt(size)
        f.name = MONO_FONT if (mono or style == "code") else FONT
        f.bold = bold or style == "bold"
        f.italic = style == "italic"
        f.color.rgb = color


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
        _add_runs(p, b.text, size, TEXT_COLOR, bold=b.kind == "heading", mono=b.kind == "mono")


def render_slide(prs: Any, spec: SlideSpec, image_paths: Sequence[Path], n_slides: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank layout; every shape is placed here
    width = SLIDE_W - 2 * MARGIN
    if spec.is_title_slide:
        tf = _text_box(slide, (MARGIN, Inches(2.2), width, Inches(1.6)), MSO_ANCHOR.BOTTOM)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        _add_runs(p, spec.title, TITLE_SLIDE_SIZE, TITLE_COLOR, bold=True)
        if spec.blocks:
            sub = _text_box(slide, (MARGIN, Inches(4.0), width, Inches(2.4)))
            _fill_blocks(sub, spec.blocks, 22, PP_ALIGN.CENTER)
    else:
        if spec.title:
            tf = _text_box(slide, (MARGIN, TITLE_TOP, width, TITLE_H), MSO_ANCHOR.MIDDLE)
            _add_runs(tf.paragraphs[0], spec.title, title_size(spec.title, width / EMU_PER_PT), TITLE_COLOR,
                      bold=True)
        sizes = [image_size(p) for p in image_paths]
        layout = plan_layout(spec, sizes)
        if layout.text is not None:
            base = choose_text_size(spec.blocks, layout.text[2] / EMU_PER_PT, layout.text[3] / EMU_PER_PT)
            _fill_blocks(_text_box(slide, layout.text), spec.blocks, base)
        for path, (left, top, w, h) in zip(image_paths, layout.images, strict=True):
            slide.shapes.add_picture(str(path), Emu(left), Emu(top), Emu(w), Emu(h))
    num = _text_box(slide, (SLIDE_W - MARGIN - Inches(1.5), SLIDE_H - Inches(0.5), Inches(1.5), Inches(0.35)))
    num.paragraphs[0].alignment = PP_ALIGN.RIGHT
    _add_runs(num.paragraphs[0], f"{spec.index} / {n_slides}", 12, MUTED_COLOR)
    if spec.notes:
        slide.notes_slide.notes_text_frame.text = spec.notes


def build_deck(specs: Sequence[SlideSpec], image_paths: Sequence[Sequence[Path]], comment: str = "") -> bytes:
    """The .pptx bytes of `specs` (image_paths[i]: resolved pictures of slide i)."""
    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_W, SLIDE_H
    for spec, paths in zip(specs, image_paths, strict=True):
        render_slide(prs, spec, paths, len(specs))
    if specs:
        prs.core_properties.title = plain_text(specs[0].title)
    prs.core_properties.comments = comment
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------- CLI

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", required=True, help="Markdown source (e.g. reports/midterm/slides.md)")
    p.add_argument("--out", required=True, help="output .pptx (e.g. reports/midterm/slides.pptx)")
    p.add_argument("--root", default=".", help="second base folder for relative image paths (default: project root)")
    p.add_argument("--limit", type=int, default=None, help="build only the first K slides")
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
        specs = parse_slides(src.read_text(encoding="utf-8"))
        if args.limit is not None:
            specs = specs[:args.limit]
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
        data = build_deck(specs, paths, comment=f"built by {SCRIPT} from {br.display(src)}; {footer}")
        try:
            br.write_atomic(out, data)
        except OSError as e:  # e.g. the deck is open in PowerPoint on Windows
            log.error("could not write %s: %s", br.display(out), e)
            return 1
        meta = {
            "script": SCRIPT,
            "device": "cpu (document build; no model)",
            "dtype": None,
            "source": {"path": br.display(src), "sha256": sha256_file(src)},
            "out": {"path": br.display(out), "sha256": sha256_file(out), "n_slides": len(specs)},
            "commit_note": footer,
            "limit": args.limit,
            "image_root": br.display(root),
            "slide_size_in": [SLIDE_W / 914400, SLIDE_H / 914400],
            "slides": [{"index": s.index, "line": s.line, "title": s.title, "n_blocks": len(s.blocks),
                        "n_images": len(s.images), "has_notes": bool(s.notes), "title_slide": s.is_title_slide}
                       for s in specs],
            "images": images,
            "d4_all_ok": all(im["d4"]["status"] == "ok" for im in images),
        }
        write_meta(br.meta_path(out), meta, env=br.doc_env("python-pptx", "pillow"), argv=cmd, started_at=started,
                   git=git)
        log.info("wrote %s (%d slide(s), %d image(s)) and %s", br.display(out), len(specs), len(images),
                 br.display(br.meta_path(out)))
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
