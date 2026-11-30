"""scripts/build_latex_report.py on a tiny LaTeX project in a tmp dir: zip layout, parsing, D4 status, checks, with no
TeX engine and with a fake engine runner (no TeX, git, GPU or network needed)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import pymupdf
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


blr = _load("build_latex_report")

SECTIONS = list(blr.TEMPLATE_SECTIONS)

MAIN_TEX = r"""\documentclass[12pt]{article}
\usepackage{graphicx}
\graphicspath{{figures/}{../repo_figures/}}
% \includegraphics{commented_out}
\begin{document}
\title{T}
\maketitle
\begin{abstract}
Abstract text.
\end{abstract}
\section{Introduction}
Intro \cite{Smith_2013}.
\section{Related Works}
% \section{Hidden heading}
\section{Method}
\begin{figure}[ht]
\centering\includegraphics[width=0.4\linewidth]{local}
\includegraphics[width=0.5\linewidth]{rq_fig}
\end{figure}
\section{Implementation Details}
\section{Results}
\includegraphics{rq_fig.png}
\section{Conclusion}
\section{Challenges Experienced}
\section{Broader Impact
  and Limitations}
\bibliography{bibliography/refs}{}
\bibliographystyle{plain}
\end{document}
"""


def _png(path: Path, color: tuple[int, int, int] = (200, 30, 30)) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), color).save(path)


def _project(tmp_path: Path, main_tex: str = MAIN_TEX) -> tuple[Path, Path]:
    """(source folder, repo figures folder with a make_figures manifest listing rq_fig.png)."""
    src = tmp_path / "latex"
    figs = tmp_path / "repo_figures"
    (src / "bibliography").mkdir(parents=True)
    (src / "main.tex").write_text(main_tex, encoding="utf-8", newline="\n")
    (src / "bibliography" / "refs.bib").write_text("@ARTICLE{Smith_2013, title={T}, year={2013}}\n",
                                                   encoding="utf-8")
    _png(src / "figures" / "local.jpg")
    _png(figs / "rq_fig.png", (10, 120, 200))
    sha = hashlib.sha256((figs / "rq_fig.png").read_bytes()).hexdigest()
    manifest = {"script": "scripts/make_figures.py",
                "figures": [{"id": "rq_fig", "files": {"png": {"name": "rq_fig.png", "sha256": sha}}}]}
    (figs / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return src, figs


def _args(tmp_path: Path, src: Path, figs: Path, *extra: str) -> list[str]:
    return ["--src", str(src), "--figures", str(figs), "--out", str(tmp_path / "out" / "report.pdf"),
            "--zip", str(tmp_path / "out" / "report_overleaf.zip"), *extra]


def _meta(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "out" / "report.meta.json").read_text(encoding="utf-8"))


class FakeTeX:
    """Runner standing in for pdflatex / bibtex: records each call and the files in its folder; pdflatex writes a
    main.pdf with `pages` pages and `log` as main.log (or fails with return code 1 when `fail`)."""

    def __init__(self, pages: int = 7, log: str = "", fail: bool = False) -> None:
        self.pages, self.log, self.fail = pages, log, fail
        self.calls: list[tuple[list[str], list[str]]] = []

    def __call__(self, cmd: Sequence[str], cwd: Path, timeout: float) -> tuple[int, str]:
        if "--version" in cmd:
            return 0, "pdfTeX 3.141592653-2.6-1.40.26 (fake)\nmore\n"
        files = sorted(p.relative_to(cwd).as_posix() for p in cwd.rglob("*") if p.is_file())
        self.calls.append((list(cmd), files))
        if cmd[0] != "pdflatex":
            return 0, "bibtex ok"
        if self.fail:
            return 1, "! LaTeX Error: File `x.sty' not found."
        doc = pymupdf.open()
        for _ in range(self.pages):
            doc.new_page()
        doc.save(cwd / "main.pdf")
        doc.close()
        (cwd / "main.log").write_text(self.log, encoding="utf-8")
        return 0, ""


PDFLATEX = blr.Engine("pdflatex", "pdflatex", "bibtex")

# ------------------------------------------------------------------------------------------------- parsing


def test_find_sections_skips_comments_and_collapses_space() -> None:
    assert blr.find_sections(MAIN_TEX) == SECTIONS
    tex = "\\section*{A}\n\\sectionmark{x}\n\\section[short]{Long\n title}\n%\\section{C}\n\\subsection{D}\n"
    assert blr.find_sections(tex) == ["A", "Long title"]


def test_find_graphics_paths_and_bibliographies() -> None:
    assert [(r.target, r.line) for r in blr.find_includegraphics(MAIN_TEX)] == [
        ("local", 17), ("rq_fig", 18), ("rq_fig.png", 22)]
    assert blr.find_graphicspath(MAIN_TEX) == ["figures/", "../repo_figures/"]
    assert [(r.target, r.line) for r in blr.find_bibliographies(MAIN_TEX)] == [("bibliography/refs", 27)]
    assert [r.target for r in blr.find_inputs("\\input{a}\n% \\include{b}\n\\subfile{c}\n")] == [
        "\\input{a}", "\\subfile{c}"]


def test_resolve_graphic_extension_order_and_d4_roots(tmp_path: Path) -> None:
    src, figs = tmp_path / "src", tmp_path / "figs"
    _png(src / "x.png")
    _png(src / "figures" / "x.pdf")  # graphicx tries .pdf (in every folder) before .png
    path, name, why = blr.resolve_graphic("x", src, ["figures/"], figs)
    assert path == src / "figures" / "x.pdf" and name == "x.pdf" and why is None
    _png(figs / "only_repo.png")
    path, name, _ = blr.resolve_graphic("only_repo", src, ["figures/"], figs)
    assert path == figs / "only_repo.png" and name == "only_repo.png"
    _png(tmp_path / "elsewhere" / "y.png")
    path, _, why = blr.resolve_graphic("y", src, ["../elsewhere/"], figs)
    assert path is None and "outside" in str(why)
    assert blr.resolve_graphic("missing", src, [], figs)[2].startswith("file not found")


def test_graphic_arcname() -> None:
    assert blr.graphic_arcname("figures/a.png", []) == ("figures/a.png", None)
    assert blr.graphic_arcname("a.png", ["./figures"]) == ("figures/a.png", None)
    assert blr.graphic_arcname("a.png", ["../../../figures/"])[0] is None  # no figures/ entry
    assert blr.graphic_arcname("../a.png", ["figures/"])[0] is None


def test_limit_sections_keeps_bibliography_tail() -> None:
    limited = blr.limit_sections(MAIN_TEX, 2)
    assert blr.find_sections(limited) == ["Introduction", "Related Works"]
    assert "\\bibliography{bibliography/refs}" in limited and limited.rstrip().endswith("\\end{document}")
    assert blr.limit_sections(MAIN_TEX, None) == MAIN_TEX and blr.limit_sections(MAIN_TEX, 8) == MAIN_TEX


def test_parse_latex_log_counts_and_unwraps() -> None:
    wrapped = "LaTeX Warning: Reference `fig:rq1_reliance_pope_full_9000_x' on page 3 undefined on input line 42."
    assert wrapped[:blr.TEX_LOG_WIDTH].endswith("undefine")  # TeX wraps the log line inside the word
    log = "\n".join([
        wrapped[:blr.TEX_LOG_WIDTH], wrapped[blr.TEX_LOG_WIDTH:],
        "LaTeX Warning: Citation `Smith_2013' on page 1 undefined on input line 7.",
        "Package natbib Warning: Citation `Li_2023' on page 2 undefined on input line 9.",
        "Overfull \\hbox (12.3456pt too wide) in paragraph at lines 10--12",
        "Overfull \\hbox (0.5pt too wide) in paragraph at lines 20--21",
        "Overfull \\vbox (3.0pt too high) has occurred while \\output is active",
        "LaTeX Warning: There were undefined references.",
    ])
    w = blr.parse_latex_log(log)
    assert (w["undefined_references"], w["undefined_citations"], w["overfull_boxes"], w["total"]) == (1, 2, 2, 5)
    assert w["undefined_reference_keys"] == ["fig:rq1_reliance_pope_full_9000_x"]
    assert w["undefined_citation_keys"] == ["Li_2023", "Smith_2013"]
    assert w["max_overfull_pt"] == pytest.approx(12.3456)


def test_find_engine_order(tmp_path: Path) -> None:
    local = tmp_path / "tectonic.exe"
    on_path = {"tectonic": "/bin/tectonic", "pdflatex": "/bin/pdflatex", "bibtex": "/bin/bibtex"}
    assert blr.find_engine(on_path.get, local) == blr.Engine("tectonic", "/bin/tectonic")
    no_tectonic = {k: v for k, v in on_path.items() if k != "tectonic"}
    assert blr.find_engine(no_tectonic.get, local) == blr.Engine("pdflatex", "/bin/pdflatex", "/bin/bibtex")
    local.write_bytes(b"")
    assert blr.find_engine(no_tectonic.get, local) == blr.Engine("tectonic", str(local))
    assert blr.find_engine({"pdflatex": "/bin/pdflatex"}.get, tmp_path / "none.exe") is None  # bibtex missing
    assert blr.compile_steps(PDFLATEX)[1] == ["bibtex", "main"] and len(blr.compile_steps(PDFLATEX)) == 4


def test_checks() -> None:
    assert blr.section_check(SECTIONS, SECTIONS)["pass"] is True
    assert blr.section_check(SECTIONS[::-1], SECTIONS)["pass"] is False
    assert blr.section_check(SECTIONS, [])["pass"] is None
    assert blr.page_checks(9, 6, 8)["max_pages"]["pass"] is False
    assert blr.page_checks(5, 6, 8)["min_pages"]["pass"] is False
    assert blr.page_checks(None, 6, 8)["max_pages"]["pass"] is None

# ------------------------------------------------------------------------------------------------- CLI


def test_cli_without_engine_writes_overleaf_zip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src, figs = _project(tmp_path)
    rc = blr.main(_args(tmp_path, src, figs), engine_finder=lambda: None)
    out = capsys.readouterr().out
    assert rc == 0 and "no TeX engine found" in out
    zpath = tmp_path / "out" / "report_overleaf.zip"
    with zipfile.ZipFile(zpath) as zf:
        assert zf.namelist() == ["main.tex", "bibliography/refs.bib", "figures/local.jpg", "figures/rq_fig.png"]
        assert zf.read("main.tex") == (src / "main.tex").read_bytes()
        assert zf.read("figures/rq_fig.png") == (figs / "rq_fig.png").read_bytes()
    assert not (tmp_path / "out" / "report.pdf").exists()
    meta = _meta(tmp_path)
    assert meta["pdf_built"] is False and meta["engine"] is None and meta["page_count"] is None
    assert meta["sections_found"] == SECTIONS and meta["checks"]["sections"]["pass"] is True
    assert meta["checks"]["max_pages"]["pass"] is None and meta["checks_failed"] == []
    status = {f["zip_path"]: (f["d4_status"], f["lines"]) for f in meta["figures"]}
    assert status == {"figures/local.jpg": ("no_manifest", [17]), "figures/rq_fig.png": ("ok", [18, 22])}
    assert meta["figures_d4_all_ok"] is False
    assert meta["zip"]["sha256"] == hashlib.sha256(zpath.read_bytes()).hexdigest()
    first = zpath.read_bytes()
    assert blr.main(_args(tmp_path, src, figs), engine_finder=lambda: None) == 0
    assert zpath.read_bytes() == first  # fixed timestamps: same sources, same zip


def test_cli_compiles_zip_content_with_fake_engine(tmp_path: Path) -> None:
    src, figs = _project(tmp_path)
    log = "Overfull \\hbox (4.5pt too wide) in paragraph at lines 1--2\n"
    tex = FakeTeX(pages=7, log=log)
    rc = blr.main(_args(tmp_path, src, figs), engine_finder=lambda: PDFLATEX, runner=tex)
    assert rc == 0
    assert [c[0][0] for c in tex.calls] == ["pdflatex", "bibtex", "pdflatex", "pdflatex"]
    assert tex.calls[0][1] == ["bibliography/refs.bib", "figures/local.jpg", "figures/rq_fig.png", "main.tex"]
    assert not any(p.startswith("latex/") for p in tex.calls[0][1])  # the temp copy of the zip, not --src
    with pymupdf.open(tmp_path / "out" / "report.pdf") as doc:
        assert doc.page_count == 7
    meta = _meta(tmp_path)
    assert meta["pdf_built"] is True and meta["page_count"] == 7 and meta["checks_failed"] == []
    assert meta["engine"]["version"].startswith("pdfTeX") and len(meta["compile_steps"]) == 4
    assert meta["latex_warnings"]["overfull_boxes"] == 1


@pytest.mark.parametrize(("pages", "expect", "failed"), [(9, ["--max-pages", "8"], ["max_pages"]),
                                                          (5, [], ["min_pages"]),
                                                          (7, ["--expect-sections", "Intro"], ["sections"])])
def test_cli_failed_check_with_pdf_exits_1(tmp_path: Path, pages: int, expect: list[str], failed: list[str]) -> None:
    src, figs = _project(tmp_path)
    rc = blr.main(_args(tmp_path, src, figs, *expect), engine_finder=lambda: PDFLATEX, runner=FakeTeX(pages=pages))
    assert rc == 1 and _meta(tmp_path)["checks_failed"] == failed


def test_cli_failed_sections_without_pdf_exits_0(tmp_path: Path) -> None:
    src, figs = _project(tmp_path)
    assert blr.main(_args(tmp_path, src, figs, "--expect-sections", "Intro"), engine_finder=lambda: None) == 0
    assert _meta(tmp_path)["checks"]["sections"]["pass"] is False


def test_cli_compile_failure(tmp_path: Path) -> None:
    src, figs = _project(tmp_path)
    tex = FakeTeX(fail=True)
    assert blr.main(_args(tmp_path, src, figs), engine_finder=lambda: PDFLATEX, runner=tex) == 1
    assert len(tex.calls) == 1  # stops at the first failing pdflatex
    meta = _meta(tmp_path)
    assert meta["pdf_built"] is False and meta["compile_steps"][0]["returncode"] == 1
    assert (tmp_path / "out" / "report_overleaf.zip").is_file() and not (tmp_path / "out" / "report.pdf").exists()


@pytest.mark.parametrize(("old", "new", "why"), [
    ("{rq_fig}", "{nope}", "file not found"),
    ("\\section{Results}", "\\section{Results}\\input{extra}", "not supported"),
    ("bibliography/refs}", "bibliography/missing}", "not found"),
])
def test_cli_problems_write_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str], old: str, new: str,
                                    why: str) -> None:
    src, figs = _project(tmp_path, MAIN_TEX.replace(old, new))
    assert blr.main(_args(tmp_path, src, figs), engine_finder=lambda: None) == 1
    assert why in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def test_cli_limit_and_missing_main(tmp_path: Path) -> None:
    src, figs = _project(tmp_path)
    assert blr.main(_args(tmp_path, src, figs, "--limit", "2"), engine_finder=lambda: None) == 0
    meta = _meta(tmp_path)
    assert meta["sections_found"] == ["Introduction", "Related Works"] and meta["limit"] == 2
    assert meta["main_tex"]["limited"] is True and meta["zip"]["files"] == ["main.tex", "bibliography/refs.bib"]
    assert blr.main(_args(tmp_path, tmp_path / "empty", figs), engine_finder=lambda: None) == 2
