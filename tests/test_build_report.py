"""scripts/build_report.py (PDF) and scripts/build_slides.py (16:9 .pptx) on tiny Markdown fixtures with generated
PNGs in a tmp dir (no GPU, no network)."""

from __future__ import annotations

import importlib.util
import io
import json
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pymupdf
import pytest
from markdown_pdf import MarkdownPdf, Section
from PIL import Image
from pptx import Presentation
from pptx.util import Emu

from vlmhall.io import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


br = _load("build_report")
bs = _load("build_slides")

REPORT_MD = """# Fixture report

Intro paragraph with `inline code`.

## 1. First section

A table:

| model | value |
|---|---|
| a | 1 |

![wide figure](figures/wide.png)

```
![not an image](figures/missing_in_code.png)
```

## 2. Second section

<img src="figures/tall.png" width="120">

### 2.1 Sub-sub section

- bullet
"""

SLIDES_MD = """# Deck title

Subtitle line

Notes: title notes

---

# Bullets + picture

- first
  - nested **bold** `code`
- second
continued? no: a new paragraph

![w](figures/wide.png)

Notes:
line one
line two

---

<!-- a comment with --- inside
---
-->
# Pictures only

![w](figures/wide.png)
![t](figures/tall.png)

---

# Code and table

```
--- not a separator
```

| a | b |
|---|---|
| 1 | 2 |
"""


def _png(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    """tmp_path/figures/{wide,tall}.png + reports/midterm/{report,slides}.md (figures/ relative to the root)."""
    _png(tmp_path / "figures" / "wide.png", (400, 200), (200, 30, 30))
    _png(tmp_path / "figures" / "tall.png", (100, 300), (30, 30, 200))
    src = tmp_path / "reports" / "midterm"
    src.mkdir(parents=True)
    (src / "report.md").write_text(REPORT_MD, encoding="utf-8")
    (src / "slides.md").write_text(SLIDES_MD, encoding="utf-8")
    return tmp_path


# ------------------------------------------------------------------------------------------------- report helpers

def test_find_and_resolve_images_skip_code(project: Path) -> None:
    refs = br.find_images(REPORT_MD)
    assert [(r.src, r.markdown) for r in refs] == [("figures/wide.png", True), ("figures/tall.png", False)]
    md_dir = project / "reports" / "midterm"
    assert br.resolve_image("figures/wide.png", md_dir, project) == (project / "figures" / "wide.png").resolve()
    assert br.resolve_image("figures/nope.png", md_dir, project) is None
    assert br.resolve_image("https://x.org/a.png", md_dir, project) is None
    assert br.is_remote("data:image/png;base64,xx") and not br.is_remote("C:/x/a.png")
    # the Markdown folder wins over the root
    local = _png(md_dir / "figures" / "wide.png", (10, 10), (0, 0, 0))
    assert br.resolve_image("figures/wide.png", md_dir, project) == local.resolve()


def test_rewrite_images_points_at_base() -> None:
    text = "a ![x](figures/w.png) b <img src='figures/t.png'>"
    refs = br.find_images(text)
    base = Path("/proj/figures")
    paths = [Path("/proj/figures/w.png"), Path("/proj/figures/sub dir/t.png")]
    out = br.rewrite_images(text, refs, paths, base)
    assert out == "a ![x](w.png) b <img src='sub dir/t.png'>"
    assert br.common_base(paths, Path("/d")) == base and br.common_base([], Path("/d")) == Path("/d")


def test_limit_sections_and_title() -> None:
    assert br.limit_sections(REPORT_MD, None) == REPORT_MD
    one = br.limit_sections(REPORT_MD, 1)
    assert one.startswith("# Fixture report") and "## 1." not in one
    two = br.limit_sections(REPORT_MD, 2)
    assert "## 1. First section" in two and "## 2." not in two
    assert br.limit_sections(REPORT_MD, 9) == REPORT_MD
    assert br.limit_sections("intro\n## A\nx\n## B\ny\n", 1) == "intro\n## A\nx\n"
    assert br.first_title(REPORT_MD, "d") == "Fixture report" and br.first_title("## only h2", "d") == "d"


def test_normalize_toc_and_footer() -> None:
    toc = [(2, "a", 1, 10.0), (4, "b", 1, 20.0), (1, "c", 2, 5.0), (3, "d", 2, 9.0)]
    assert [r[0] for r in br.normalize_toc(toc)] == [1, 2, 1, 2]
    assert br.normalize_toc(toc)[1] == [2, "b", 1, 20.0]
    assert br.footer_text({"git_commit": "0123456789abcdef", "git_dirty": False}) == "commit 0123456789ab"
    assert br.footer_text({"git_commit": "0123456789abcdef", "git_dirty": True}).endswith("+ uncommitted changes")
    assert "unknown" in br.footer_text({"git_commit": None, "git_dirty": None})


def test_figure_provenance_statuses(project: Path) -> None:
    wide, tall = project / "figures" / "wide.png", project / "figures" / "tall.png"
    assert br.figure_provenance(wide)["status"] == "no_manifest"
    figures = [{"id": "fig_wide", "files": {"png": {"name": "wide.png", "sha256": sha256_file(wide)}},
                "not_reportable": False},
               {"id": "fig_tall", "files": {"png": {"name": "tall.png", "sha256": "0" * 64}}, "not_reportable": False}]
    manifest = project / "figures" / "manifest.json"
    manifest.write_text(json.dumps({"script": "scripts/make_figures.py", "figures": figures}), encoding="utf-8")
    ok = br.figure_provenance(wide)
    assert (ok["figure_id"], ok["status"]) == ("fig_wide", "ok") and ok["manifest"].endswith("manifest.json")
    assert br.figure_provenance(tall)["status"] == "sha256_mismatch"
    other = _png(project / "figures" / "other.png", (5, 5), (1, 1, 1))
    assert br.figure_provenance(other)["status"] == "not_in_manifest"
    figures[0]["not_reportable"] = True
    manifest.write_text(json.dumps({"script": "scripts/make_figures.py", "figures": figures}), encoding="utf-8")
    assert br.figure_provenance(wide)["status"] == "not_reportable"
    manifest.write_text(json.dumps({"script": "elsewhere.py", "figures": figures}), encoding="utf-8")
    assert br.figure_provenance(wide)["status"] == "manifest_not_from_make_figures"


# ------------------------------------------------------------------------------------------------- report CLI

def test_build_report_pdf(project: Path) -> None:
    src = project / "reports" / "midterm" / "report.md"
    out = project / "out" / "report.pdf"
    rc = br.main(["--src", str(src), "--out", str(out), "--root", str(project)])
    assert rc == 0 and out.is_file()
    doc = pymupdf.open(out)
    try:
        n = doc.page_count
        assert n >= 1
        for i, page in enumerate(doc, start=1):
            text = page.get_text()
            assert f"page {i} of {n}" in text and "commit " in text
        assert "Fixture report" in doc[0].get_text() and "First section" in doc[0].get_text()
        assert sum(len(p.get_images()) for p in doc) == 2
        assert [row[:2] for row in doc.get_toc()][:3] == [[1, "Fixture report"], [2, "1. First section"],
                                                          [2, "2. Second section"]]
        assert doc.metadata["title"] == "Fixture report"
    finally:
        doc.close()
    meta = json.loads((project / "out" / "report.meta.json").read_text(encoding="utf-8"))
    assert meta["out"]["pages"] == n and meta["out"]["sha256"] == sha256_file(out)
    assert meta["source"]["sha256"] == sha256_file(src)
    assert [im["src"] for im in meta["images"]] == ["figures/wide.png", "figures/tall.png"]
    assert all(im["d4"]["status"] == "no_manifest" for im in meta["images"]) and meta["d4_all_ok"] is False
    assert meta["command"].startswith("scripts/build_report.py --src") and "git_commit" in meta
    assert meta["footer"].startswith("commit ")


def test_build_report_limit(project: Path) -> None:
    src = project / "reports" / "midterm" / "report.md"
    out = project / "out" / "limited.pdf"
    assert br.main(["--src", str(src), "--out", str(out), "--root", str(project), "--limit", "1"]) == 0
    doc = pymupdf.open(out)
    try:
        assert "First section" not in "".join(p.get_text() for p in doc)
    finally:
        doc.close()


def test_build_report_missing_image_fails(project: Path) -> None:
    src = project / "reports" / "midterm" / "bad.md"
    src.write_text("# Bad\n\n![x](figures/missing.png)\n![y](https://example.org/y.png)\n", encoding="utf-8")
    out = project / "out" / "bad.pdf"
    assert br.main(["--src", str(src), "--out", str(out), "--root", str(project)]) == 1
    assert not out.exists()
    assert br.main(["--src", str(project / "nope.md"), "--out", str(out)]) == 2


# ------------------------------------------------------------------------------------------------- B1: grey bars

STREAM = b"""1 0 0 -1 -0 842 cm
q
54 54 487 724 re
W n
.93333336 .93333336 .93333336 rg
65.5 99.380008 36.504999 4 re
f
103.005 99.380008 40.915 4 re
f
65.5 120 36.5 16.150002 re
f
70.5 102.95501 26.504998 9 re
f
.95686275 .95686275 .95686275 rg
65.5 50 400 8 re
f
65.5 60 400 4 re
f
.53333339 .53333339 .53333339 rg
64.5 98.380008 38.504999 4 re
f
Q
65.5 99.38 36.5 4 re
f
q
.93333336 .93333336 .93333336 rg
2 0 0 2 0 0 cm
65.5 99.38 36.5 4 re
f
Q
.93333336 .93333336 .93333336 rg
10 10 20 4 re
W n
"""


def test_empty_box_fills_follow_the_css() -> None:
    assert "th { background-color: #eeeeee; }" in br.CSS and "padding: 2pt 5pt;" in br.CSS
    assert "pre { background-color: #f4f4f4; padding: 4pt;" in br.CSS
    assert br.EMPTY_BOX_FILLS == {br.hex_rgb("#eeeeee"): 4.0, br.hex_rgb("#f4f4f4"): 8.0}
    assert br.hex_rgb("#ff0080") == (1.0, 0.0, 128 / 255)
    with pytest.raises(ValueError):
        br.hex_rgb("#fff")


def test_strip_empty_box_fills_removes_only_padding_tall_background_rects() -> None:
    out, n = br.strip_empty_box_fills(STREAM)
    # removed: the two 4 pt th-colour rects and the 8 pt pre-colour rect, each with its `f`
    assert n == 3
    expected = (STREAM.replace(b"65.5 99.380008 36.504999 4 re\nf\n", b"", 1)
                .replace(b"103.005 99.380008 40.915 4 re\nf\n", b"", 1)
                .replace(b"65.5 50 400 8 re\nf\n", b"", 1))
    assert out == expected
    # kept: real header cell (16.15) and inline code (9) backgrounds, a 4 pt pre-colour rect, a 4 pt border-colour
    # rect, a 4 pt rect after Q restored an unknown colour, one under a scaling cm, and a 4 pt clip rect (W n)
    for kept in (b"65.5 120 36.5 16.150002 re", b"70.5 102.95501 26.504998 9 re", b"65.5 60 400 4 re",
                 b"64.5 98.380008 38.504999 4 re", b"65.5 99.38 36.5 4 re", b"10 10 20 4 re"):
        assert kept in out
    assert out.count(b"65.5 99.38 36.5 4 re") == 2
    assert br.strip_empty_box_fills(out) == (out, 0)  # idempotent
    assert br.strip_empty_box_fills(b"") == (b"", 0)


def _paragraph(i: int) -> str:
    return f"Paragraph {i}. " + "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod. " * 9


MULTIPAGE_MD = ("# Multi-page fixture\n\n| model | `value` |\n|---|---|\n| a | 1 |\n\n```\ncode block\n```\n\n"
                + "\n\n".join(_paragraph(i) for i in range(30)) + "\n\n| second | table |\n|---|---|\n| b | 2 |\n\n"
                + "\n\n".join(_paragraph(i) for i in range(30, 45)) + "\n")
_FOOTER_LINE = re.compile(r"^(commit .*|page \d+ of \d+)$")


def _bar_color(d: dict[str, Any]) -> tuple[float, float, float] | None:
    """The th / pre background colour of drawing `d` if it is a fill in that colour no taller than that element's
    vertical padding (an empty box), else None."""
    f = d.get("fill")
    for rgb, pad in br.EMPTY_BOX_FILLS.items():
        if f and all(abs(a - b) < 0.01 for a, b in zip(f, rgb, strict=True)) and d["rect"].height <= pad + 1e-3:
            return rgb
    return None


def _background_bars(doc: pymupdf.Document) -> list[tuple[int, tuple[float, float, float], float]]:
    """(page index, fill colour, height) of every empty-box background bar in `doc`."""
    return [(i, rgb, round(d["rect"].height, 2)) for i, page in enumerate(doc) for d in page.get_drawings()
            if (rgb := _bar_color(d)) is not None]


def _drawings(page: pymupdf.Page, drop_bars: bool = False) -> list[tuple[Any, ...]]:
    return [(tuple(round(c, 2) for c in d["rect"]), d.get("fill"), d["type"]) for d in page.get_drawings()
            if not (drop_bars and _bar_color(d) is not None)]


def _body_text(page: pymupdf.Page) -> str:
    return "\n".join(line for line in page.get_text().splitlines() if not _FOOTER_LINE.match(line))


def test_build_report_removes_empty_box_background_bars(tmp_path: Path) -> None:
    """MuPDF repaints the th / pre backgrounds of earlier pages as padding-tall bars on every later page (B1);
    the build removes exactly those and nothing else."""
    src = tmp_path / "multi.md"
    src.write_text(MULTIPAGE_MD, encoding="utf-8")
    pdf = MarkdownPdf(toc_level=3, optimize=False)
    pdf.add_section(Section(MULTIPAGE_MD, toc=True, root=str(tmp_path), paper_size=br.PAPER, borders=br.BORDERS),
                    user_css=br.CSS)
    buf = io.BytesIO()
    pdf.save_bytes(buf)
    out = tmp_path / "multi.pdf"
    assert br.main(["--src", str(src), "--out", str(out), "--root", str(tmp_path)]) == 0
    raw, built = pymupdf.open(stream=buf.getvalue(), filetype="pdf"), pymupdf.open(out)
    try:
        assert raw.page_count == built.page_count >= 3
        raw_bars = _background_bars(raw)
        # the fixture reproduces the artifact (th 4 pt and pre 8 pt bars, on later pages only)
        assert {(rgb, h) for _, rgb, h in raw_bars} == {(br.hex_rgb("#eeeeee"), 4.0), (br.hex_rgb("#f4f4f4"), 8.0)}
        assert min(i for i, _, _ in raw_bars) >= 1
        assert _background_bars(built) == []
        meta = json.loads((tmp_path / "multi.meta.json").read_text(encoding="utf-8"))
        assert meta["empty_box_fills_removed"] == len(raw_bars)
        for rp, bp in zip(raw, built, strict=True):
            assert _body_text(rp) == _body_text(bp)
            assert _drawings(bp) == _drawings(rp, drop_bars=True)  # every other drawing, in order
        # the real header and code backgrounds stay
        assert any(d[1] and abs(d[1][0] - br.hex_rgb("#eeeeee")[0]) < 0.01 and d[0][3] - d[0][1] > 10
                   for d in _drawings(built[0]))
        assert any(d[1] and abs(d[1][0] - br.hex_rgb("#f4f4f4")[0]) < 0.01 for d in _drawings(built[0]))
    finally:
        raw.close()
        built.close()


# ------------------------------------------------------------------------------------------------- multi-file report

SECTION_1 = "# Final fixture\n\nIntro text.\n\n## 1. Results\n\n![wide figure](figures/wide.png)\n\n\n"
SECTION_2 = "## 2. Local image\n\nBody text.\n\n<img src=\"local/tall.png\" width=\"120\">\n"
SECTION_3 = "## 3. No trailing newline\n\nlast line"


@pytest.fixture()
def sections(project: Path) -> list[Path]:
    """reports/final/sections/{01,02,03}_*.md; 02 uses an image next to it (sections/local/tall.png)."""
    d = project / "reports" / "final" / "sections"
    d.mkdir(parents=True)
    _png(d / "local" / "tall.png", (100, 300), (30, 200, 30))
    out = []
    for name, text in (("01_intro.md", SECTION_1), ("02_local.md", SECTION_2), ("03_end.md", SECTION_3)):
        (d / name).write_text(text, encoding="utf-8")
        out.append(d / name)
    return out


def test_join_sources_and_locate() -> None:
    for single in (REPORT_MD, "no newline", "two trailing\n\n\n", ""):
        assert br.join_sources([single]) == (single, [0])
    joined, starts = br.join_sources([SECTION_1, SECTION_2, SECTION_3])
    assert joined == SECTION_1.rstrip("\n") + "\n\n" + SECTION_2.rstrip("\n") + "\n\n" + SECTION_3
    assert "\n\n\n" not in joined  # exactly one blank line between files
    for t, s in zip([SECTION_1, SECTION_2, SECTION_3], starts, strict=True):
        assert joined[s:].startswith(t.rstrip("\n"))
    assert br.join_sources(["a", "b\n"]) == ("a\n\nb\n", [0, 3])
    off = joined.index("local/tall.png")
    assert br.locate(joined, starts, off) == (1, 5)  # line 5 of the second file
    assert br.locate(joined, starts, 0) == (0, 1) and br.locate(joined, starts, starts[2]) == (2, 1)
    assert br.locate(joined, starts, joined.index("last line")) == (2, 3)
    with pytest.raises(ValueError):
        br.join_sources([])


def test_collect_images_uses_each_source_folder(project: Path, sections: list[Path]) -> None:
    joined, starts = br.join_sources([s.read_text(encoding="utf-8") for s in sections])
    refs, paths, where, problems = br.collect_images(joined, sections, starts, project)
    assert problems == [] and [r.src for r in refs] == ["figures/wide.png", "local/tall.png"]
    local = sections[1].parent / "local" / "tall.png"
    assert paths == [(project / "figures" / "wide.png").resolve(), local.resolve()]
    assert where == [(0, 7), (1, 5)]
    # the same reference from another folder does not resolve; the problem names that file and its own line
    other = project / "reports" / "final" / "elsewhere.md"
    _, _, _, problems = br.collect_images(joined, [sections[0], other, sections[2]], starts, project)
    assert len(problems) == 1 and problems[0].endswith("elsewhere.md:5: image 'local/tall.png': file not found")
    # repointing for a file saved in reports/final/: only the section-relative image moves
    md, n = br.repoint_images(joined, refs, paths, project / "reports" / "final", project)
    assert n == 1 and md == joined.replace('src="local/tall.png"', 'src="sections/local/tall.png"')
    assert br.repoint_images(joined, refs, paths, sections[0].parent, project) == (joined, 0)


def test_build_report_multi_src_and_assembled(project: Path, sections: list[Path]) -> None:
    out = project / "out" / "final.pdf"
    assembled = project / "reports" / "final" / "report.md"
    argv = ["--src", *map(str, sections[:2]), "--src", str(sections[2]), "--out", str(out), "--root", str(project),
            "--assembled", str(assembled)]
    assert br.main(argv) == 0 and out.is_file() and assembled.is_file()
    doc = pymupdf.open(out)
    try:
        text = "".join(p.get_text() for p in doc)
        assert all(s in text for s in ("Intro text.", "Body text.", "last line"))
        assert sum(len(p.get_images()) for p in doc) == 2
        assert [row[:2] for row in doc.get_toc()] == [[1, "Final fixture"], [2, "1. Results"], [2, "2. Local image"],
                                                      [2, "3. No trailing newline"]]
        n_pages = doc.page_count
    finally:
        doc.close()
    joined, _ = br.join_sources([s.read_text(encoding="utf-8") for s in sections])
    md = assembled.read_bytes().decode("utf-8")
    assert md == joined.replace('src="local/tall.png"', 'src="sections/local/tall.png"') and "\r" not in md
    meta = json.loads((project / "out" / "final.meta.json").read_text(encoding="utf-8"))
    assert [s["path"] for s in meta["sources"]] == [s.as_posix() for s in sections]
    assert [s["sha256"] for s in meta["sources"]] == [sha256_file(s) for s in sections]
    assert meta["source"]["path"] is None and len(meta["source"]["sha256"]) == 64
    assert meta["assembled"] == {"path": assembled.as_posix(), "sha256": sha256_file(assembled),
                                 "images_repointed": 1}
    assert [(im["src"], im["source"], im["line"]) for im in meta["images"]] == [
        ("figures/wide.png", sections[0].as_posix(), 7), ("local/tall.png", sections[1].as_posix(), 5)]
    assert meta["title"] == "Final fixture" and meta["out"]["pages"] == n_pages
    # the assembled file builds on its own to the same document
    out2 = project / "out" / "from_assembled.pdf"
    assert br.main(["--src", str(assembled), "--out", str(out2), "--root", str(project)]) == 0
    meta2 = json.loads((project / "out" / "from_assembled.meta.json").read_text(encoding="utf-8"))
    assert meta2["out"]["pages"] == n_pages and [im["path"] for im in meta2["images"]] == [
        im["path"] for im in meta["images"]]
    assert meta2["assembled"] is None and meta2["sources"] == [meta2["source"]]


def test_build_report_single_src_assembled_is_a_copy(project: Path) -> None:
    src = project / "reports" / "midterm" / "report.md"
    copy = project / "out" / "assembled.md"
    out = project / "out" / "report.pdf"
    assert br.main(["--src", str(src), "--out", str(out), "--root", str(project), "--assembled", str(copy)]) == 0
    assert copy.read_bytes().decode("utf-8") == src.read_text(encoding="utf-8")  # same text, "\n" line ends
    meta = json.loads((project / "out" / "report.meta.json").read_text(encoding="utf-8"))
    assert meta["sources"] == [meta["source"]] and meta["source"]["sha256"] == sha256_file(src)
    assert meta["assembled"]["images_repointed"] == 0 and meta["source"]["path"] == src.as_posix()
    assert all("source" not in im for im in meta["images"])  # single-src image rows keep their midterm shape


def test_build_report_multi_src_errors(project: Path, sections: list[Path], capsys: pytest.CaptureFixture[str]
                                       ) -> None:
    out = project / "out" / "bad.pdf"
    assembled = project / "out" / "bad.md"
    base = ["--out", str(out), "--root", str(project), "--assembled", str(assembled)]
    assert br.main(["--src", str(sections[0]), str(project / "nope.md"), *base]) == 2
    assert br.main(["--src", *map(str, sections), "--out", str(out), "--assembled", str(sections[1])]) == 2
    assert sections[1].read_text(encoding="utf-8") == SECTION_2
    bad = sections[0].parent / "04_bad.md"
    bad.write_text("## 4. Bad\n\ntext\n\n![x](figures/missing.png)\n", encoding="utf-8")
    capsys.readouterr()
    assert br.main(["--src", *map(str, sections), str(bad), *base]) == 1
    assert not out.exists() and not assembled.exists()
    assert "04_bad.md:5: image 'figures/missing.png': file not found" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------- slides parsing

def test_parse_slides() -> None:
    slides = bs.parse_slides(SLIDES_MD)
    assert [s.title for s in slides] == ["Deck title", "Bullets + picture", "Pictures only", "Code and table"]
    title, bullets, pics, code = slides
    assert title.is_title_slide and title.notes == "title notes" and [b.text for b in title.blocks] == ["Subtitle line"]
    assert [(b.kind, b.level) for b in bullets.blocks] == [("bullet", 0), ("bullet", 1), ("bullet", 0), ("text", 0)]
    assert bullets.blocks[1].text == "nested **bold** `code`"
    assert bullets.images == [("figures/wide.png", 16)]
    assert bullets.notes == "line one\nline two" and not bullets.is_title_slide
    assert [src for src, _ in pics.images] == ["figures/wide.png", "figures/tall.png"] and not pics.blocks
    assert [(b.kind, b.text) for b in code.blocks] == [("mono", "--- not a separator"), ("mono", "| a | b |"),
                                                       ("mono", "| 1 | 2 |")]


def test_inline_runs() -> None:
    assert bs.inline_runs("a **b** *c* `d` [e](http://x)") == [
        ("a ", "plain"), ("b", "bold"), (" ", "plain"), ("c", "italic"), (" ", "plain"), ("d", "code"),
        (" ", "plain"), ("e", "plain")]
    assert bs.plain_text("pope_full_9000 **x**") == "pope_full_9000 x"


# ------------------------------------------------------------------------------------------------- slides layout

def test_fit_image_keeps_aspect_and_stays_inside() -> None:
    box = (100, 200, 1000, 400)
    left, top, w, h = bs.fit_image(400, 200, box)
    assert (w, h) == (800, 400) and left == 200 and top == 200
    left, top, w, h = bs.fit_image(100, 300, box)
    assert h == 400 and abs(w / h - 1 / 3) < 1e-2 and left >= 100 and left + w <= 1100
    with pytest.raises(ValueError):
        bs.fit_image(0, 10, box)


def test_arrange_images_picks_the_larger_arrangement() -> None:
    box = (0, 0, 2000, 500)
    row = bs.arrange_images([(400, 200), (400, 200)], box, gap=0)
    assert len(row) == 2 and row[0][1] == row[1][1] and row[1][0] > row[0][0]  # side by side in a wide box
    col = bs.arrange_images([(400, 200), (400, 200)], (0, 0, 500, 2000), gap=0)
    assert col[1][1] > col[0][1]  # stacked in a tall box
    for left, top, w, h in row + col:
        assert left >= 0 and top >= 0 and w > 0 and h > 0
    assert bs.arrange_images([], box) == []


def test_choose_text_size_shrinks_with_more_text() -> None:
    few = [bs.Block("bullet", "short point")]
    many = [bs.Block("bullet", "a much longer point that wraps over several lines " * 3) for _ in range(8)]
    big, small = bs.choose_text_size(few, 800, 400), bs.choose_text_size(many, 800, 400)
    assert big == bs.MAX_TEXT_SIZE and bs.MIN_TEXT_SIZE <= small < big
    assert bs.estimate_height_pt(many, 800, small) <= 400 or small == bs.MIN_TEXT_SIZE


# ------------------------------------------------------------------------------------------------- slides CLI

def test_build_slides_pptx(project: Path) -> None:
    src = project / "reports" / "midterm" / "slides.md"
    out = project / "out" / "slides.pptx"
    assert bs.main(["--src", str(src), "--out", str(out), "--root", str(project)]) == 0
    prs = Presentation(str(out))
    assert abs(prs.slide_width / prs.slide_height - 16 / 9) < 1e-3
    slides = list(prs.slides)
    assert len(slides) == 4
    texts = [[sh.text_frame.text for sh in s.shapes if sh.has_text_frame] for s in slides]
    assert texts[0][0] == "Deck title" and texts[1][0] == "Bullets + picture" and "4 / 4" in texts[3]
    assert slides[0].notes_slide.notes_text_frame.text == "title notes"
    assert slides[1].notes_slide.notes_text_frame.text == "line one\nline two"
    pics = [[sh for sh in s.shapes if sh.shape_type == 13] for s in slides]
    assert [len(p) for p in pics] == [0, 1, 2, 0]
    ratios = {"wide": 2.0, "tall": 1 / 3}
    for pic, name in zip(pics[1] + pics[2], ["wide", "wide", "tall"], strict=True):
        assert abs(pic.width / pic.height - ratios[name]) < 0.02
        assert pic.left >= 0 and pic.top >= 0
        assert pic.left + pic.width <= prs.slide_width and pic.top + pic.height <= prs.slide_height
    assert any(r.font.name == "Consolas" for sh in slides[3].shapes if sh.has_text_frame
               for p in sh.text_frame.paragraphs for r in p.runs)
    meta = json.loads((project / "out" / "slides.meta.json").read_text(encoding="utf-8"))
    assert meta["out"]["n_slides"] == 4 and meta["out"]["sha256"] == sha256_file(out)
    assert [s["title"] for s in meta["slides"]][1] == "Bullets + picture" and meta["slides"][0]["title_slide"]
    assert [im["slide"] for im in meta["images"]] == [2, 3, 3]
    assert meta["command"].startswith("scripts/build_slides.py --src") and "git_commit" in meta
    assert abs(Emu(round(meta["slide_size_in"][0] * 914400)) - prs.slide_width) <= 1


def test_build_slides_limit_and_errors(project: Path) -> None:
    src = project / "reports" / "midterm" / "slides.md"
    out = project / "out" / "one.pptx"
    assert bs.main(["--src", str(src), "--out", str(out), "--root", str(project), "--limit", "1"]) == 0
    assert len(Presentation(str(out)).slides) == 1
    bad = project / "reports" / "midterm" / "bad.md"
    bad.write_text("# A\n\n![x](figures/missing.png)\n", encoding="utf-8")
    bad_out = project / "out" / "bad.pptx"
    assert bs.main(["--src", str(bad), "--out", str(bad_out), "--root", str(project)]) == 1
    assert not bad_out.exists()
    empty = project / "reports" / "midterm" / "empty.md"
    empty.write_text("\n---\n\n", encoding="utf-8")
    assert bs.main(["--src", str(empty), "--out", str(bad_out)]) == 2
