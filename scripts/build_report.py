r"""Build a report PDF (midterm, final) from one or more Markdown sources with markdown-pdf (SPEC D1, D2).

Sources: --src takes one or more Markdown files (`--src a.md b.md` or `--src a.md --src b.md`), joined in the given
order with one blank line between (the trailing newlines of every file but the last are replaced by that blank line).
A single --src is rendered exactly as written. --assembled PATH also writes the joined Markdown that was rendered
(after --limit) to PATH, e.g. reports/final/report.md from reports/final/sections/NN_*.md; an image reference that
would not find the same file from PATH's folder is rewritten relative to that folder (the rest stay as written).
--assembled may not name one of the --src files.

Images: the target of every `![alt](path)` (and `<img src="path">`) outside code is resolved against the folder of
the Markdown file it was written in first, then against --root (default: the project root), so `figures/x.png` in
reports/midterm/report.md finds the scripts/make_figures.py output in figures/. A missing or remote (http, data:)
image is an error (exit 1, nothing written). Each image is looked up in the manifest.json next to it (SPEC D4): its
status ("ok": listed by scripts/make_figures.py with the same sha256 and reportable; otherwise no_manifest,
not_in_manifest, sha256_mismatch, not_reportable, ...) is logged as a warning and recorded in the meta.
Every page gets a footer: the git commit the build ran on (with "+ uncommitted changes" when tracked files outside
results/ and docs/pipeline/ differ from HEAD) on the left, "page i of n" on the right.

MuPDF artifact (task B1): when a pymupdf Story flows over several pages, every later page repaints the background of
every earlier block box that has one (th, pre) as an empty box: a bar as tall as the box's vertical padding (4 pt
for th, 8 pt for pre) at the box's old position (th) or the page top (pre), under the text of that page. The bars pile
up page by page. The build removes exactly those fills from the page content (a `re` + `f` in a th / pre background
colour whose height equals that element's vertical padding; real header cells and code blocks are taller, inline code
backgrounds inside headers are font-size tall). Text, layout and every other drawing are untouched; the meta records
the number removed. A really empty ``` block (padding only) loses its background too.

Outputs: --out PDF (written atomically), the --assembled Markdown (atomically, UTF-8, "\n" line ends) and
<out stem>.meta.json next to the PDF (vlmhall.io.write_meta: command, environment, git state at start; "source" =
the Markdown rendered (the --src file; for several files path null and the sha256 of the joined UTF-8 text),
"sources" = every --src path and sha256 in order, "assembled" = path, sha256 and number of repointed images (or null),
image sha256 + D4 status with the line in the file it was written in ("source" names that file when there are several
--src), page count, output sha256, "empty_box_fills_removed"). The command is logged to stdout. --limit K keeps the
first K sections of the joined text (a section starts at a level-1 or level-2 heading).
This script does not check numbers; run scripts/check_report_numbers.py on the source (SPEC I1).

Exit codes: 0 built; 1 missing / remote image or the PDF / assembled Markdown could not be written; 2 missing source
or --assembled names a --src file.

    .venv/Scripts/python scripts/build_report.py --src reports/midterm/report.md --out reports/midterm/report.pdf
    .venv/Scripts/python scripts/build_report.py --src reports/final/sections/*.md \
        --assembled reports/final/report.md --out reports/final/report.pdf
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import io
import json
import logging
import os
import platform
import re
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any
from urllib.parse import unquote

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _p in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pymupdf  # noqa: E402  (installed with markdown-pdf, which renders through it)
from check_report_numbers import mask_code  # noqa: E402
from markdown_pdf import MarkdownPdf, Section  # noqa: E402

from vlmhall.io import git_state, sha256_file, utc_now, write_meta  # noqa: E402

log = logging.getLogger("vlmhall.build_report")

SCRIPT = "scripts/build_report.py"
PAPER = "A4"
BORDERS = (54, 54, -54, -64)  # left, top, right, bottom offsets in pt (0.75 in margins; room for the footer)
FOOTER_FONT_SIZE = 8
FOOTER_COLOR = (0.35, 0.35, 0.35)
FOOTER_BASELINE_FROM_BOTTOM = 32  # pt
TH_BACKGROUND = "#eeeeee"
PRE_BACKGROUND = "#f4f4f4"
CELL_PADDING_PT = (2, 5)  # th and td: vertical, horizontal
PRE_PADDING_PT = 4
CSS = f"""
body {{ font-family: sans-serif; font-size: 10.5pt; line-height: 1.35; color: #1a1a1a; }}
h1 {{ font-size: 19pt; margin-bottom: 6pt; }}
h2 {{ font-size: 14.5pt; margin-top: 14pt; margin-bottom: 4pt; }}
h3 {{ font-size: 12pt; margin-top: 10pt; margin-bottom: 3pt; }}
p, li {{ text-align: left; }}
table {{ border-collapse: collapse; margin-top: 4pt; margin-bottom: 8pt; }}
th, td {{ border: 1px solid #888888; padding: {CELL_PADDING_PT[0]}pt {CELL_PADDING_PT[1]}pt; font-size: 9pt; }}
th {{ background-color: {TH_BACKGROUND}; }}
pre {{ background-color: {PRE_BACKGROUND}; padding: {PRE_PADDING_PT}pt; font-size: 8.5pt; }}
code {{ font-size: 9pt; }}
img {{ max-width: 100%; }}
blockquote {{ color: #444444; margin-left: 12pt; }}
"""

_MD_IMAGE_RE = re.compile(r"!\[[^\]\n]*\]\(\s*(?P<src><[^>\n]*>|[^)\s]+)(?:\s+\"[^\"\n]*\")?\s*\)")
_HTML_IMG_RE = re.compile(r"<img\b[^>]*?\bsrc\s*=\s*([\"'])(?P<src>[^\"'\n]+)\1", re.I)
_REMOTE_RE = re.compile(r"^[a-z][a-z0-9+.-]+:", re.I)  # http:, https:, data:, file: (a drive letter has 1 char)
_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t#]*$")


# ------------------------------------------------------------------------------------------------- pure helpers

@dataclass(frozen=True)
class ImageRef:
    src: str  # as written (without <...>)
    start: int  # span of src in the text
    end: int
    line: int  # 1-based
    markdown: bool  # ![](...) (True) or <img src> (False)


def find_images(text: str) -> list[ImageRef]:
    """Image references outside code, in text order."""
    masked = mask_code(text)
    refs: list[ImageRef] = []
    for rx, is_md in ((_MD_IMAGE_RE, True), (_HTML_IMG_RE, False)):
        for m in rx.finditer(masked):
            a, b = m.span("src")
            if text[a] == "<" and text[b - 1] == ">":
                a, b = a + 1, b - 1
            refs.append(ImageRef(text[a:b], a, b, text.count("\n", 0, a) + 1, is_md))
    return sorted(refs, key=lambda r: r.start)


def is_remote(src: str) -> bool:
    return bool(_REMOTE_RE.match(src))


def resolve_image(src: str, md_dir: Path, root: Path) -> Path | None:
    """Absolute path of an image reference: md_dir/src, else root/src (absolute src as is); None if missing/remote."""
    if is_remote(src):
        return None
    p = Path(unquote(src))
    candidates = [p] if p.is_absolute() else [md_dir / p, root / p]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def join_sources(texts: Sequence[str]) -> tuple[str, list[int]]:
    """`texts` joined in order with one blank line between, and the offset where each one starts in the result.

    The trailing newlines of every text but the last are replaced by the blank line; a single text comes back
    unchanged (a one-file build renders exactly that file)."""
    if not texts:
        raise ValueError("join_sources needs at least one text")
    chunks: list[str] = []
    starts: list[int] = []
    pos = 0
    for i, t in enumerate(texts):
        chunk = t if i == len(texts) - 1 else t.rstrip("\n") + "\n\n"
        starts.append(pos)
        chunks.append(chunk)
        pos += len(chunk)
    return "".join(chunks), starts


def locate(text: str, starts: Sequence[int], offset: int) -> tuple[int, int]:
    """(index of the source holding `offset` of the joined `text`, 1-based line of `offset` within that source)."""
    i = max(0, bisect.bisect_right(starts, offset) - 1)
    return i, text.count("\n", starts[i], offset) + 1


def heading_sections(text: str, max_level: int = 2) -> list[int]:
    """Character offsets where a level-1..max_level heading starts (outside code)."""
    masked = mask_code(text)
    starts: list[int] = []
    pos = 0
    for line in masked.splitlines(keepends=True):
        m = _HEADING_RE.match(line)
        if m and len(m.group(1)) <= max_level:
            starts.append(pos)
        pos += len(line)
    return starts


def limit_sections(text: str, k: int | None, max_level: int = 2) -> str:
    """The first k sections (text before the first heading belongs to the first section)."""
    if k is None:
        return text
    boundaries = heading_sections(text, max_level)[1:]  # the first heading opens section 1 (with any preamble)
    return text if len(boundaries) < k else text[:boundaries[k - 1]]


def first_title(text: str, default: str) -> str:
    masked = mask_code(text)
    for line in masked.splitlines():
        m = _HEADING_RE.match(line)
        if m and len(m.group(1)) == 1:
            return m.group(2).strip()
    return default


def rewrite_images(text: str, refs: Sequence[ImageRef], paths: Sequence[Path], base: Path) -> str:
    """Point every image reference at its file, relative to `base` (the root markdown-pdf resolves images in)."""
    out = text
    for ref, path in sorted(zip(refs, paths, strict=True), key=lambda rp: rp[0].start, reverse=True):
        rel = Path(os.path.relpath(path, base)).as_posix()
        if ref.markdown and re.search(r"\s", rel):
            rel = f"<{rel}>"
        out = out[:ref.start] + rel + out[ref.end:]
    return out


def repoint_images(text: str, refs: Sequence[ImageRef], paths: Sequence[Path], md_dir: Path,
                   root: Path) -> tuple[str, int]:
    """`text` for a Markdown file saved in `md_dir`: every image reference that would not resolve to its file from
    there (md_dir, then root) is rewritten relative to md_dir; the rest are kept as written. Returns (text, n moved)."""
    moved = [(r, p) for r, p in zip(refs, paths, strict=True) if resolve_image(r.src, md_dir, root) != p]
    if not moved:
        return text, 0
    return rewrite_images(text, [r for r, _ in moved], [p for _, p in moved], md_dir), len(moved)


def common_base(paths: Sequence[Path], default: Path) -> Path:
    """Deepest folder holding every path (default when there are none)."""
    if not paths:
        return default
    return Path(os.path.commonpath([str(p.parent) for p in paths]))


def normalize_toc(toc: Sequence[Sequence[Any]]) -> list[list[Any]]:
    """PDF outline rows (level, title, page, ...) with level 1 first and no level jump > 1 (PyMuPDF set_toc rule)."""
    out: list[list[Any]] = []
    prev = 0
    for row in toc:
        level = max(1, min(int(row[0]), prev + 1))
        out.append([level, *row[1:]])
        prev = level
    return out


def footer_text(git: Mapping[str, Any]) -> str:
    commit = git.get("git_commit")
    if not commit:
        return "commit unknown (not a git repository)"
    dirty = " + uncommitted changes" if git.get("git_dirty") else ""
    return f"commit {commit[:12]}{dirty}"


def figure_provenance(path: Path) -> dict[str, Any]:
    """SPEC D4 status of an image: is it a reportable scripts/make_figures.py output (manifest.json next to it)?"""
    manifest = path.parent / "manifest.json"
    rec: dict[str, Any] = {"manifest": None, "figure_id": None, "status": "no_manifest"}
    if not manifest.is_file():
        return rec
    rec["manifest"] = display(manifest)
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rec["status"] = "unreadable_manifest"
        return rec
    if not isinstance(data, dict) or data.get("script") != "scripts/make_figures.py":
        rec["status"] = "manifest_not_from_make_figures"
        return rec
    sha = sha256_file(path)
    for fig in data.get("figures") or []:
        for f in (fig.get("files") or {}).values():
            if isinstance(f, dict) and f.get("name") == path.name:
                rec["figure_id"] = fig.get("id")
                if f.get("sha256") != sha:
                    rec["status"] = "sha256_mismatch"
                elif fig.get("not_reportable"):
                    rec["status"] = "not_reportable"
                else:
                    rec["status"] = "ok"
                return rec
    rec["status"] = "not_in_manifest"
    return rec


def collect_images(text: str, md_paths: Sequence[Path], starts: Sequence[int], root: Path
                   ) -> tuple[list[ImageRef], list[Path], list[tuple[int, int]], list[str]]:
    """(references, resolved paths, (source index, line in that source) per reference, problems) for every image in
    the joined `text` (`starts` from join_sources). Each image resolves against the folder of its own source, then
    `root`; paths holds the resolved ones (all of them when there are no problems); problems name file:line and src."""
    refs = find_images(text)
    paths: list[Path] = []
    where: list[tuple[int, int]] = []
    problems: list[str] = []
    for ref in refs:
        i, line = locate(text, starts, ref.start)
        where.append((i, line))
        p = resolve_image(ref.src, md_paths[i].parent, root)
        if p is None:
            why = "remote images are not allowed" if is_remote(ref.src) else "file not found"
            problems.append(f"{display(md_paths[i])}:{line}: image {ref.src!r}: {why}")
        else:
            paths.append(p)
    return refs, paths, where, problems


def image_records(paths: Sequence[Path], refs: Sequence[ImageRef], where: Sequence[tuple[int, int]],
                  names: Sequence[str]) -> list[dict[str, Any]]:
    """Meta row per image: src, line in the file it was written in, path, sha256, D4 provenance; with several
    sources (`names`) the row also has "source" (that file)."""
    recs = []
    for ref, p, (i, line) in zip(refs, paths, where, strict=True):
        prov = figure_provenance(p)
        if prov["status"] != "ok":
            log.warning("image %s (%s:%d): SPEC D4 status %s (manifest %s)", display(p), names[i], line,
                        prov["status"], prov["manifest"])
        rec: dict[str, Any] = {"src": ref.src, "line": line, "path": display(p), "sha256": sha256_file(p), "d4": prov}
        if len(names) > 1:
            rec["source"] = names[i]
        recs.append(rec)
    return recs


# ------------------------------------------------------------------------------------------------- rendering

def hex_rgb(color: str) -> tuple[float, float, float]:
    """'#rrggbb' -> (r, g, b) in 0..1."""
    h = color.lstrip("#")
    if len(h) != 6:
        raise ValueError(f"expected #rrggbb, got {color!r}")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


# Fill colour of each block background in CSS -> height (pt) of that box when MuPDF repaints it empty on a later page
# (top + bottom padding; see the module docstring).
EMPTY_BOX_FILLS: dict[tuple[float, float, float], float] = {
    hex_rgb(TH_BACKGROUND): 2.0 * CELL_PADDING_PT[0],
    hex_rgb(PRE_BACKGROUND): 2.0 * PRE_PADDING_PT,
}
_NUM = rb"[-+]?(?:\d+\.?\d*|\.\d+)"
_RG_OP_RE = re.compile(rb"(%s)\s+(%s)\s+(%s)\s+rg" % (_NUM, _NUM, _NUM))
_RE_OP_RE = re.compile(rb"(%s)\s+(%s)\s+(%s)\s+(%s)\s+re" % (_NUM, _NUM, _NUM, _NUM))
_CM_OP_RE = re.compile(rb"(%s)\s+(%s)\s+(%s)\s+(%s)\s+(%s)\s+(%s)\s+cm" % ((_NUM,) * 6))
_COLOR_OPS = (b"g", b"k", b"sc", b"scn", b"cs")  # other ways to set the fill colour: colour becomes unknown


def strip_empty_box_fills(content: bytes, fills: Mapping[tuple[float, float, float], float] = EMPTY_BOX_FILLS,
                          color_tol: float = 0.5 / 255, height_tol: float = 1e-3) -> tuple[bytes, int]:
    """Page content stream (MuPDF pdf-device output: one operator per line) without the empty-box background fills,
    and how many were removed. A fill is removed when it is a single `x y w h re` painted by the next line `f` / `f*`,
    the current `rg` fill colour is a key of `fills` (within color_tol) and |h| equals its value (within height_tol),
    under a CTM with unit scale (q / Q restore the colour and the CTM state). Anything else is kept as written."""
    lines = content.split(b"\n")
    out: list[bytes] = []
    color: tuple[float, float, float] | None = None
    unit = True
    stack: list[tuple[tuple[float, float, float] | None, bool]] = []
    removed = 0
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s == b"q":
            stack.append((color, unit))
        elif s == b"Q":
            color, unit = stack.pop() if stack else (None, True)
        elif m := _RG_OP_RE.fullmatch(s):
            color = (float(m[1]), float(m[2]), float(m[3]))
        elif m := _CM_OP_RE.fullmatch(s):
            a, b, c, d = (float(m[k]) for k in range(1, 5))
            unit = unit and b == 0 and c == 0 and abs(abs(a) - 1) < 1e-9 and abs(abs(d) - 1) < 1e-9
        elif s.split(b" ")[-1] in _COLOR_OPS:
            color = None
        elif (m := _RE_OP_RE.fullmatch(s)) and i + 1 < len(lines) and lines[i + 1].strip() in (b"f", b"f*"):
            h = abs(float(m[4]))
            if unit and color is not None and any(
                    all(abs(x - y) <= color_tol for x, y in zip(color, rgb, strict=True)) and abs(h - pad) <= height_tol
                    for rgb, pad in fills.items()):
                removed += 1
                i += 2
                continue
        out.append(lines[i])
        i += 1
    return b"\n".join(out), removed


def remove_empty_box_fills(doc: pymupdf.Document) -> int:
    """Apply strip_empty_box_fills to every content stream of every page of `doc`; total fills removed."""
    total = 0
    for page in doc:
        for xref in page.get_contents():
            data, n = strip_empty_box_fills(doc.xref_stream(xref))
            if n:
                doc.update_stream(xref, data)
                total += n
    return total


def add_footer(doc: pymupdf.Document, left: str) -> None:
    n = doc.page_count
    for i, page in enumerate(doc):
        r = page.rect
        y = r.height - FOOTER_BASELINE_FROM_BOTTOM
        page.insert_text((BORDERS[0], y), left, fontsize=FOOTER_FONT_SIZE, fontname="helv", color=FOOTER_COLOR)
        right = f"page {i + 1} of {n}"
        w = pymupdf.get_text_length(right, fontname="helv", fontsize=FOOTER_FONT_SIZE)
        page.insert_text((r.width + BORDERS[2] - w, y), right, fontsize=FOOTER_FONT_SIZE, fontname="helv",
                         color=FOOTER_COLOR)


def render_pdf(md_text: str, base: Path, title: str, footer: str) -> tuple[bytes, int, int]:
    """PDF bytes, page count and number of empty-box background fills removed (module docstring) for `md_text`,
    images resolved in `base`, footer on every page."""
    pdf = MarkdownPdf(toc_level=3, optimize=False)
    pdf.meta = {**MarkdownPdf.meta, "title": title, "subject": footer, "producer": f"{SCRIPT} (markdown-pdf)"}
    pdf.add_section(Section(md_text, toc=True, root=str(base), paper_size=PAPER, borders=BORDERS), user_css=CSS)
    pdf.toc = normalize_toc(pdf.toc)
    buf = io.BytesIO()
    pdf.save_bytes(buf)
    doc = pymupdf.open(stream=buf.getvalue(), filetype="pdf")
    try:
        n_removed = remove_empty_box_fills(doc)
        add_footer(doc, footer)
        return doc.tobytes(garbage=3, deflate=True), doc.page_count, n_removed
    finally:
        doc.close()


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------- CLI helpers

def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def display(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def meta_path(out: Path) -> Path:
    return out.with_name(out.stem + ".meta.json")


def doc_env(*packages: str) -> dict[str, Any]:
    env: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform()}
    for name in packages:
        try:
            env[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            env[name] = None
    return env


def stdout_logging() -> logging.Handler:
    """Send the vlmhall loggers to stdout for this run; returns the handler (remove it when done)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    logger = logging.getLogger("vlmhall")
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"))
    logger.addHandler(handler)
    return handler


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", required=True, nargs="+", action="extend",
                   help="Markdown source(s), joined in order with a blank line between "
                        "(e.g. reports/midterm/report.md, or reports/final/sections/*.md)")
    p.add_argument("--out", required=True, help="output PDF (e.g. reports/midterm/report.pdf)")
    p.add_argument("--assembled", default=None,
                   help="also write the joined Markdown here (e.g. reports/final/report.md); not one of the --src")
    p.add_argument("--root", default=".", help="second base folder for relative image paths (default: project root)")
    p.add_argument("--limit", type=int, default=None, help="keep only the first K sections (level-1/2 headings)")
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error(f"--limit must be >= 1, got {args.limit}")
    return args


def run(args: argparse.Namespace, cmd: list[str]) -> int:
    started = utc_now()
    git = git_state()
    handler = stdout_logging()
    try:
        log.info("command: %s", shlex.join(cmd))
        srcs, out, root = [resolve(s) for s in args.src], resolve(args.out), resolve(args.root)
        missing = [s for s in srcs if not s.is_file()]
        for s in missing:
            log.error("source %s not found", display(s))
        if missing:
            return 2
        assembled = resolve(args.assembled) if args.assembled else None
        if assembled is not None and any(assembled.resolve() == s.resolve() for s in srcs):
            log.error("--assembled %s is one of the --src files; refusing to overwrite it", display(assembled))
            return 2
        names = [display(s) for s in srcs]
        joined, starts = join_sources([s.read_text(encoding="utf-8") for s in srcs])
        text = limit_sections(joined, args.limit)
        refs, paths, where, problems = collect_images(text, srcs, starts, root)
        for msg in problems:
            log.error(msg)
        if problems:
            log.error("%d image problem(s); nothing written", len(problems))
            return 1
        images = image_records(paths, refs, where, names)
        base = common_base(paths, srcs[0].parent)
        footer = footer_text(git)
        title = first_title(text, srcs[0].stem)
        data, n_pages, n_removed = render_pdf(rewrite_images(text, refs, paths, base), base, title, footer)
        log.info("removed %d empty-box background fill(s) (MuPDF Story repaint artifact)", n_removed)
        try:
            write_atomic(out, data)
        except OSError as e:  # e.g. the PDF is open in a viewer on Windows
            log.error("could not write %s: %s", display(out), e)
            return 1
        assembled_rec = None
        if assembled is not None:
            md, n_moved = repoint_images(text, refs, paths, assembled.parent, root)
            try:
                write_atomic(assembled, md.encode("utf-8"))
            except OSError as e:
                log.error("could not write %s: %s", display(assembled), e)
                return 1
            if n_moved:
                log.info("%d image reference(s) rewritten relative to %s", n_moved, display(assembled.parent))
            assembled_rec = {"path": display(assembled), "sha256": sha256_file(assembled), "images_repointed": n_moved}
        if len(srcs) == 1:
            source = {"path": names[0], "sha256": sha256_file(srcs[0])}
        else:
            source = {"path": None, "sha256": hashlib.sha256(joined.encode("utf-8")).hexdigest()}
        meta = {
            "script": SCRIPT,
            "device": "cpu (document build; no model)",
            "dtype": None,
            "source": source,
            "sources": [{"path": n, "sha256": sha256_file(s)} for n, s in zip(names, srcs, strict=True)],
            "assembled": assembled_rec,
            "out": {"path": display(out), "sha256": sha256_file(out), "pages": n_pages},
            "title": title,
            "footer": footer,
            "limit": args.limit,
            "image_root": display(root),
            "images": images,
            "d4_all_ok": all(im["d4"]["status"] == "ok" for im in images),
            "paper": PAPER,
            "borders_pt": list(BORDERS),
            "empty_box_fills_removed": n_removed,
        }
        write_meta(meta_path(out), meta, env=doc_env("markdown-pdf", "pymupdf"), argv=cmd, started_at=started, git=git)
        log.info("wrote %s (%d page(s), %d image(s), %d source(s)) and %s", display(out), n_pages, len(images),
                 len(srcs), display(meta_path(out)))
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
