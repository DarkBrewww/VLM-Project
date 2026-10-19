r"""Build the midterm report PDF from its Markdown source with markdown-pdf (SPEC D1).

Images: the target of every `![alt](path)` (and `<img src="path">`) outside code is resolved against the Markdown
file's folder first, then against --root (default: the project root), so `figures/x.png` in
reports/midterm/report.md finds the scripts/make_figures.py output in figures/. A missing or remote (http, data:)
image is an error (exit 1, nothing written). Each image is looked up in the manifest.json next to it (SPEC D4): its
status ("ok": listed by scripts/make_figures.py with the same sha256 and reportable; otherwise no_manifest,
not_in_manifest, sha256_mismatch, not_reportable, ...) is logged as a warning and recorded in the meta.
Every page gets a footer: the git commit the build ran on (with "+ uncommitted changes" when tracked files outside
results/ and docs/pipeline/ differ from HEAD) on the left, "page i of n" on the right.

Outputs: --out PDF (written atomically) and <out stem>.meta.json next to it (vlmhall.io.write_meta: command,
environment, git state at start; source and image sha256 + D4 status, page count, output sha256). The command is
logged to stdout. --limit K keeps the first K sections (a section starts at a level-1 or level-2 heading).
This script does not check numbers; run scripts/check_report_numbers.py on the source (SPEC I1).

Exit codes: 0 built; 1 missing / remote image or the PDF could not be written; 2 missing source.

    .venv/Scripts/python scripts/build_report.py --src reports/midterm/report.md --out reports/midterm/report.pdf
    .venv/Scripts/python scripts/build_report.py --src checks/report_sample/report.md \
        --out checks/report_sample/report.pdf
"""

from __future__ import annotations

import argparse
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
CSS = """
body { font-family: sans-serif; font-size: 10.5pt; line-height: 1.35; color: #1a1a1a; }
h1 { font-size: 19pt; margin-bottom: 6pt; }
h2 { font-size: 14.5pt; margin-top: 14pt; margin-bottom: 4pt; }
h3 { font-size: 12pt; margin-top: 10pt; margin-bottom: 3pt; }
p, li { text-align: left; }
table { border-collapse: collapse; margin-top: 4pt; margin-bottom: 8pt; }
th, td { border: 1px solid #888888; padding: 2pt 5pt; font-size: 9pt; }
th { background-color: #eeeeee; }
pre { background-color: #f4f4f4; padding: 4pt; font-size: 8.5pt; }
code { font-size: 9pt; }
img { max-width: 100%; }
blockquote { color: #444444; margin-left: 12pt; }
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


def collect_images(text: str, md_path: Path, root: Path) -> tuple[list[ImageRef], list[Path], list[str]]:
    """(references, resolved paths, problems) for every image in `text`; problems name file:line and src."""
    refs = find_images(text)
    paths: list[Path] = []
    problems: list[str] = []
    for ref in refs:
        p = resolve_image(ref.src, md_path.parent, root)
        if p is None:
            why = "remote images are not allowed" if is_remote(ref.src) else "file not found"
            problems.append(f"{display(md_path)}:{ref.line}: image {ref.src!r}: {why}")
        else:
            paths.append(p)
    return refs, paths, problems


def image_records(paths: Sequence[Path], refs: Sequence[ImageRef]) -> list[dict[str, Any]]:
    recs = []
    for ref, p in zip(refs, paths, strict=True):
        prov = figure_provenance(p)
        if prov["status"] != "ok":
            log.warning("image %s (line %d): SPEC D4 status %s (manifest %s)", display(p), ref.line, prov["status"],
                        prov["manifest"])
        recs.append({"src": ref.src, "line": ref.line, "path": display(p), "sha256": sha256_file(p), "d4": prov})
    return recs


# ------------------------------------------------------------------------------------------------- rendering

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


def render_pdf(md_text: str, base: Path, title: str, footer: str) -> tuple[bytes, int]:
    """PDF bytes and page count of `md_text`, images resolved in `base`, footer on every page."""
    pdf = MarkdownPdf(toc_level=3, optimize=False)
    pdf.meta = {**MarkdownPdf.meta, "title": title, "subject": footer, "producer": f"{SCRIPT} (markdown-pdf)"}
    pdf.add_section(Section(md_text, toc=True, root=str(base), paper_size=PAPER, borders=BORDERS), user_css=CSS)
    pdf.toc = normalize_toc(pdf.toc)
    buf = io.BytesIO()
    pdf.save_bytes(buf)
    doc = pymupdf.open(stream=buf.getvalue(), filetype="pdf")
    try:
        add_footer(doc, footer)
        return doc.tobytes(garbage=3, deflate=True), doc.page_count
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
    p.add_argument("--src", required=True, help="Markdown source (e.g. reports/midterm/report.md)")
    p.add_argument("--out", required=True, help="output PDF (e.g. reports/midterm/report.pdf)")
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
        src, out, root = resolve(args.src), resolve(args.out), resolve(args.root)
        if not src.is_file():
            log.error("source %s not found", display(src))
            return 2
        full = src.read_text(encoding="utf-8")
        text = limit_sections(full, args.limit)
        refs, paths, problems = collect_images(text, src, root)
        for msg in problems:
            log.error(msg)
        if problems:
            log.error("%d image problem(s); nothing written", len(problems))
            return 1
        images = image_records(paths, refs)
        base = common_base(paths, src.parent)
        footer = footer_text(git)
        title = first_title(text, src.stem)
        data, n_pages = render_pdf(rewrite_images(text, refs, paths, base), base, title, footer)
        try:
            write_atomic(out, data)
        except OSError as e:  # e.g. the PDF is open in a viewer on Windows
            log.error("could not write %s: %s", display(out), e)
            return 1
        meta = {
            "script": SCRIPT,
            "device": "cpu (document build; no model)",
            "dtype": None,
            "source": {"path": display(src), "sha256": sha256_file(src)},
            "out": {"path": display(out), "sha256": sha256_file(out), "pages": n_pages},
            "title": title,
            "footer": footer,
            "limit": args.limit,
            "image_root": display(root),
            "images": images,
            "d4_all_ok": all(im["d4"]["status"] == "ok" for im in images),
            "paper": PAPER,
            "borders_pt": list(BORDERS),
        }
        write_meta(meta_path(out), meta, env=doc_env("markdown-pdf", "pymupdf"), argv=cmd, started_at=started, git=git)
        log.info("wrote %s (%d page(s), %d image(s)) and %s", display(out), n_pages, len(images),
                 display(meta_path(out)))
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
