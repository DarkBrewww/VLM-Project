r"""Build the course-template LaTeX report into a PDF and an Overleaf-ready zip (SPEC D2, D4; task B12).

Source: --src is a folder with main.tex (the course template: 12pt article, \graphicspath{{figures/}},
\bibliography{bibliography/...} with \bibliographystyle{plain}) and its bibliography/*.bib.

Zip (--zip; written atomically, fixed timestamps, so the same sources give the same bytes): an Overleaf project that
compiles as uploaded: main.tex, the .bib files that \bibliography names (bibliography/...) and every
\includegraphics target in figures/. Each target is resolved the way graphicx does (extension order .pdf, .png, .jpg,
...; the folder of main.tex, then each \graphicspath entry) and finally in --figures (default figures/, the
scripts/make_figures.py output). A file found anywhere but the source folder or --figures is an error (SPEC D4: no
figure from anywhere else), as is a missing figure or .bib, a target with ".." or an absolute path, a main.tex without
a figures/ \graphicspath entry for a target outside figures/, and \input / \include / \subfile (the zip holds
main.tex, bibliography/ and figures/ only). On any of these nothing is written (exit 1). A main.tex may set
\graphicspath{{figures/}{../../../figures/}} so it also compiles in place in reports/final/latex/.

PDF (--out): compiled from a temporary copy of the zip content, so the zip and the PDF come from the same files.
Engine: tectonic (PATH, then tools/tectonic/tectonic.exe), else pdflatex + bibtex on PATH (pdflatex, bibtex,
pdflatex, pdflatex; a failing bibtex is recorded, the build goes on). Without an engine the zip is written, the PDF is
skipped (an existing --out is left as it is) and the script exits 0 with pdf_built false in the meta.

Checks (recorded in the meta as pass / fail; null when not checkable): the \section headings of main.tex in order
equal --expect-sections (default: the template's 8 headings), page count <= --max-pages (8) and >= --min-pages (6).
Exit 1 when a check fails and a PDF was built, or when the compile failed.

Meta (<out stem>.meta.json next to --out; vlmhall.io.write_meta: command, environment, git commit and dirty flag at
start): source paths and sha256, zip path / sha256 / files, pdf_built, engine name / path / version and the compile
steps, page count (pymupdf), figures (target, line, source file, zip path, sha256, SPEC D4 status: "ok" when listed in
the figures/manifest.json of scripts/make_figures.py with the same sha256 and reportable), section headings found,
checks, LaTeX warnings from the final log (undefined references, undefined citations, overfull boxes over 1 pt).
--limit K keeps the first K \section blocks of main.tex (and the bibliography / \end{document} tail), in the zip and
the PDF alike: a quick check, not a submission.
This script does not check numbers; run scripts/check_report_numbers.py on main.tex (SPEC I1, D3).

Exit codes: 0 built (or zip only, no engine); 1 figure / bibliography problem, compile failure, or a failed check
with a PDF built; 2 --src has no main.tex.

    .venv/Scripts/python scripts/build_latex_report.py --src reports/final/latex \
        --out reports/final/final_report.pdf --zip reports/final/final_report_overleaf.zip
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for _p in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pymupdf  # noqa: E402
from build_report import display, doc_env, figure_provenance, meta_path, resolve, write_atomic  # noqa: E402
from check_report_numbers import mask_tex_comments  # noqa: E402

from vlmhall.io import git_state, sha256_file, utc_now, write_meta  # noqa: E402

SCRIPT = "scripts/build_latex_report.py"
TEMPLATE_SECTIONS: tuple[str, ...] = (
    "Introduction", "Related Works", "Method", "Implementation Details", "Results", "Conclusion",
    "Challenges Experienced", "Broader Impact and Limitations")
TECTONIC_LOCAL = PROJECT_ROOT / "tools" / "tectonic" / "tectonic.exe"
# graphicx's default extension order under pdflatex (\DeclareGraphicsExtensions)
GRAPHICS_EXTS: tuple[str, ...] = (".pdf", ".png", ".jpg", ".mps", ".jpeg", ".jbig2", ".jb2",
                                  ".PDF", ".PNG", ".JPG", ".JPEG", ".JBIG2", ".JB2")
ZIP_DATE = (1980, 1, 1, 0, 0, 0)
OVERFULL_MIN_PT = 1.0
TEX_LOG_WIDTH = 79  # max_print_line: TeX wraps log lines at this width
DEFAULT_TIMEOUT_S = 600.0

# Runner: (command, working folder, timeout in s) -> (return code, stdout + stderr). Injected in tests.
Runner = Callable[[Sequence[str], Path, float], tuple[int, str]]

# ------------------------------------------------------------------------------------------------- parsing main.tex

_INCLUDEGRAPHICS_RE = re.compile(r"\\includegraphics(?![A-Za-z])\*?\s*(?:\[[^\]]*\]\s*){0,2}\{([^{}]*)\}")
_GRAPHICSPATH_RE = re.compile(r"\\graphicspath(?![A-Za-z])\s*\{((?:\s*\{[^{}]*\})*)\s*\}")
_BIBLIOGRAPHY_RE = re.compile(r"\\bibliography(?![A-Za-z])\s*\{([^{}]*)\}")
_INPUT_RE = re.compile(r"\\(input|include|subfile)(?![A-Za-z])\s*\{([^{}]*)\}")
_SECTION_RE = re.compile(r"\\section(?![A-Za-z])\*?\s*(?:\[[^\]]*\])?\s*(?=\{)")
_TAIL_RE = re.compile(r"\\(?:bibliography|bibliographystyle|printbibliography)(?![A-Za-z])|\\end\s*\{document\}")


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _brace_group(t: str, i: int) -> int | None:
    """Index after the balanced {...} starting at t[i] == "{" (escaped braces skipped), None if unclosed."""
    depth = 0
    j = i
    while j < len(t):
        c = t[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return None


@dataclass(frozen=True)
class TexRef:
    target: str  # as written (stripped)
    line: int  # 1-based line in main.tex


def find_includegraphics(tex: str) -> list[TexRef]:
    """Every \\includegraphics target outside comments and verbatim, in order."""
    t = mask_tex_comments(tex)
    return [TexRef(m.group(1).strip(), _line_of(t, m.start())) for m in _INCLUDEGRAPHICS_RE.finditer(t)]


def find_graphicspath(tex: str) -> list[str]:
    """The folders of the first \\graphicspath{{a/}{b/}} outside comments (empty if none)."""
    m = _GRAPHICSPATH_RE.search(mask_tex_comments(tex))
    return [g.strip() for g in re.findall(r"\{([^{}]*)\}", m.group(1))] if m else []


def find_bibliographies(tex: str) -> list[TexRef]:
    """Every database named by \\bibliography{a,b} outside comments (without the .bib suffix, as written)."""
    t = mask_tex_comments(tex)
    return [TexRef(name.strip(), _line_of(t, m.start())) for m in _BIBLIOGRAPHY_RE.finditer(t)
            for name in m.group(1).split(",") if name.strip()]


def find_inputs(tex: str) -> list[TexRef]:
    """Every \\input / \\include / \\subfile outside comments (unsupported: the zip holds main.tex only)."""
    t = mask_tex_comments(tex)
    return [TexRef(f"\\{m.group(1)}{{{m.group(2).strip()}}}", _line_of(t, m.start())) for m in _INPUT_RE.finditer(t)]


def _section_matches(t: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for m in _SECTION_RE.finditer(t):
        end = _brace_group(t, m.end())
        if end is not None:
            out.append((m.start(), " ".join(t[m.end() + 1:end - 1].split())))
    return out


def find_sections(tex: str) -> list[str]:
    """The \\section (and \\section*) headings outside comments, in order, whitespace collapsed."""
    return [title for _, title in _section_matches(mask_tex_comments(tex))]


def limit_sections(tex: str, k: int | None) -> str:
    """`tex` with only the first k \\section blocks: the text from section k + 1 up to the bibliography /
    \\end{document} after the last section is dropped. Unchanged when k is None or there are at most k sections."""
    if k is None:
        return tex
    t = mask_tex_comments(tex)
    starts = [s for s, _ in _section_matches(t)]
    if k >= len(starts):
        return tex
    tail = _TAIL_RE.search(t, starts[-1])
    return tex[:starts[max(k, 0)]] + (tex[tail.start():] if tail else "")


def _norm_dir(d: str) -> str:
    p = PurePosixPath(d.replace("\\", "/")).as_posix()
    return "" if p == "." else p.rstrip("/") + "/"


def _is_inside(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def graphic_candidates(target: str) -> list[str]:
    """File names graphicx tries for `target`: as written when it has a known extension, else with each one."""
    suffix = PurePosixPath(target).suffix
    if suffix and suffix.lower() in {e.lower() for e in GRAPHICS_EXTS}:
        return [target]
    return [target + ext for ext in GRAPHICS_EXTS]


def resolve_graphic(target: str, src_dir: Path, graphicspath: Sequence[str], figures_dir: Path
                    ) -> tuple[Path | None, str | None, str | None]:
    """(file, name it was found as, problem) for an \\includegraphics target.

    Search as graphicx does (each extension in order; for each, the folder of main.tex, then each \\graphicspath
    folder), then in `figures_dir`. The first file found must be inside `src_dir` or `figures_dir` (SPEC D4)."""
    dirs = [src_dir, *(src_dir / g for g in graphicspath), figures_dir]
    for name in graphic_candidates(target):
        for d in dirs:
            p = d / name
            if p.is_file():
                if _is_inside(p, src_dir) or _is_inside(p, figures_dir):
                    return p, name, None
                return None, None, (f"found at {display(p)}, outside the source folder and {display(figures_dir)} "
                                    "(SPEC D4: figures come only from scripts/make_figures.py)")
    return None, None, "file not found in the source folder, its \\graphicspath or " + display(figures_dir)


def graphic_arcname(name: str, graphicspath: Sequence[str]) -> tuple[str | None, str | None]:
    """(zip path under figures/, problem) for a figure found as `name` (target + extension).

    A name under figures/ keeps its path; any other name goes to figures/<name>, which the zip's main.tex finds only
    through a figures/ \\graphicspath entry."""
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or ":" in name:
        return None, "absolute or '..' target: cannot be placed in the zip; use a name under figures/"
    rel = p.as_posix()
    if rel.startswith("figures/"):
        return rel, None
    if "figures/" not in {_norm_dir(g) for g in graphicspath}:
        return None, "main.tex has no \\graphicspath{{figures/}} entry, so figures/" + rel + " would not be found"
    return "figures/" + rel, None


@dataclass
class Project:
    files: list[tuple[str, Path]] = field(default_factory=list)  # (zip path, source file) besides main.tex
    figures: list[dict[str, Any]] = field(default_factory=list)
    bibliographies: list[dict[str, Any]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def plan_project(tex: str, src_dir: Path, figures_dir: Path) -> Project:
    """The zip content besides main.tex (bibliography and figure files) and every problem found (see the docstring)."""
    proj = Project()
    for ref in find_inputs(tex):
        proj.problems.append(f"main.tex:{ref.line}: {ref.target}: not supported (the zip holds main.tex, "
                             "bibliography/ and figures/ only); put the text in main.tex")
    taken: dict[str, Path] = {}
    for ref in find_bibliographies(tex):
        name = ref.target if ref.target.endswith(".bib") else ref.target + ".bib"
        p = src_dir / name
        arc = PurePosixPath(name.replace("\\", "/"))
        if arc.is_absolute() or ".." in arc.parts or ":" in name:
            proj.problems.append(f"main.tex:{ref.line}: bibliography {ref.target!r}: must be inside the source folder")
        elif not p.is_file():
            proj.problems.append(f"main.tex:{ref.line}: bibliography {ref.target!r}: {display(p)} not found")
        elif arc.as_posix() not in taken:
            taken[arc.as_posix()] = p
            proj.files.append((arc.as_posix(), p))
            proj.bibliographies.append({"name": ref.target, "line": ref.line, "path": display(p),
                                        "zip_path": arc.as_posix(), "sha256": sha256_file(p)})
    graphicspath = find_graphicspath(tex)
    by_arc: dict[str, dict[str, Any]] = {}
    for ref in find_includegraphics(tex):
        path, name, why = resolve_graphic(ref.target, src_dir, graphicspath, figures_dir)
        if path is None or name is None:
            proj.problems.append(f"main.tex:{ref.line}: \\includegraphics{{{ref.target}}}: {why}")
            continue
        arc, why = graphic_arcname(name, graphicspath)
        if arc is None:
            proj.problems.append(f"main.tex:{ref.line}: \\includegraphics{{{ref.target}}}: {why}")
            continue
        if arc in by_arc:
            if Path(by_arc[arc]["path_abs"]).resolve() != path.resolve():
                proj.problems.append(f"main.tex:{ref.line}: \\includegraphics{{{ref.target}}}: {arc} already holds "
                                     f"{by_arc[arc]['path']}, not {display(path)}")
            else:
                by_arc[arc]["lines"].append(ref.line)
            continue
        if arc in taken:
            proj.problems.append(f"main.tex:{ref.line}: \\includegraphics{{{ref.target}}}: {arc} clashes with a "
                                 "bibliography file")
            continue
        prov = figure_provenance(path)
        by_arc[arc] = {"target": ref.target, "lines": [ref.line], "path": display(path), "path_abs": str(path),
                       "zip_path": arc, "sha256": sha256_file(path), "bytes": path.stat().st_size,
                       "d4_status": prov["status"], "d4_manifest": prov["manifest"], "figure_id": prov["figure_id"]}
        taken[arc] = path
        proj.files.append((arc, path))
    proj.figures = [{k: v for k, v in rec.items() if k != "path_abs"} for rec in by_arc.values()]
    return proj


def build_zip_bytes(entries: Sequence[tuple[str, bytes]]) -> bytes:
    """A deflated zip of (path, bytes) entries, in order, with a fixed timestamp (same input, same bytes)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------- engine and log

@dataclass(frozen=True)
class Engine:
    name: str  # "tectonic" | "pdflatex"
    exe: str
    bibtex: str | None = None


def find_engine(which: Callable[[str], str | None] = shutil.which, tectonic_local: Path = TECTONIC_LOCAL
                ) -> Engine | None:
    """tectonic on PATH, else tools/tectonic/tectonic.exe, else pdflatex + bibtex on PATH, else None."""
    if exe := which("tectonic"):
        return Engine("tectonic", exe)
    if tectonic_local.is_file():
        return Engine("tectonic", str(tectonic_local))
    pdflatex, bibtex = which("pdflatex"), which("bibtex")
    if pdflatex and bibtex:
        return Engine("pdflatex", pdflatex, bibtex)
    return None


def compile_steps(engine: Engine) -> list[list[str]]:
    """Commands run in the folder holding main.tex; each leaves main.pdf / main.log there."""
    if engine.name == "tectonic":  # runs bibtex and the reruns itself
        return [[engine.exe, "--keep-logs", "main.tex"]]
    pdflatex = [engine.exe, "-interaction=nonstopmode", "-halt-on-error", "-file-line-error", "main.tex"]
    return [pdflatex, [str(engine.bibtex), "main"], pdflatex, pdflatex]


def subprocess_runner(cmd: Sequence[str], cwd: Path, timeout: float) -> tuple[int, str]:
    try:
        p = subprocess.run(list(cmd), cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return -1, f"timeout after {timeout:g} s"
    except OSError as e:
        return -2, f"{type(e).__name__}: {e}"
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def engine_version(engine: Engine, runner: Runner) -> str | None:
    rc, out = runner([engine.exe, "--version"], PROJECT_ROOT, 60.0)
    first = out.strip().splitlines()[0] if out.strip() else ""
    return first if rc == 0 and first else None


@dataclass
class CompileResult:
    ok: bool
    pdf: Path | None
    log: str
    steps: list[dict[str, Any]]
    output_tail: str


def compile_project(engine: Engine, workdir: Path, runner: Runner, timeout: float) -> CompileResult:
    """Run the engine's steps in `workdir`; stop at the first failing LaTeX step (a failing bibtex is recorded)."""
    planned = compile_steps(engine)
    steps: list[dict[str, Any]] = []
    outputs: list[str] = []
    failed = False
    for cmd in planned:
        t0 = time.perf_counter()
        rc, out = runner(cmd, workdir, timeout)
        steps.append({"cmd": shlex.join(cmd), "returncode": rc, "seconds": time.perf_counter() - t0})
        outputs.append(out)
        if rc != 0 and not (engine.bibtex is not None and cmd[0] == engine.bibtex):
            failed = True
            break
    pdf = workdir / "main.pdf"
    log_path = workdir / "main.log"
    log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else "\n".join(outputs)
    ok = not failed and len(steps) == len(planned) and pdf.is_file()
    tail = "\n".join("\n".join(outputs).strip().splitlines()[-15:])
    return CompileResult(ok, pdf if pdf.is_file() else None, log, steps, tail)


_REF_RE = re.compile(r"LaTeX Warning: Reference [`'‘]([^']*)' on page \S+ undefined")
_CITE_RE = re.compile(r"(?:LaTeX|Package natbib) Warning: Citation [`'‘]([^']*)' on page \S+ undefined")
_OVERFULL_RE = re.compile(r"Overfull \\[hv]box \((\d+(?:\.\d+)?)pt too (?:wide|high)\)")


def unwrap_log(text: str, width: int = TEX_LOG_WIDTH) -> str:
    """Join TeX log lines that were wrapped at `width` characters."""
    out: list[str] = []
    buf = ""
    for line in text.splitlines():
        buf += line
        if len(line) != width:
            out.append(buf)
            buf = ""
    if buf:
        out.append(buf)
    return "\n".join(out)


def parse_latex_log(text: str, overfull_min_pt: float = OVERFULL_MIN_PT) -> dict[str, Any]:
    """Undefined references / citations and overfull boxes over `overfull_min_pt` in a LaTeX log."""
    t = unwrap_log(text)
    refs = _REF_RE.findall(t)
    cites = _CITE_RE.findall(t)
    over = [float(x) for x in _OVERFULL_RE.findall(t)]
    big = [x for x in over if x > overfull_min_pt]
    return {"undefined_references": len(refs), "undefined_citations": len(cites), "overfull_boxes": len(big),
            "overfull_min_pt": overfull_min_pt, "total": len(refs) + len(cites) + len(big),
            "undefined_reference_keys": sorted(set(refs)), "undefined_citation_keys": sorted(set(cites)),
            "max_overfull_pt": max(over) if over else None}


# ------------------------------------------------------------------------------------------------- checks

def section_check(found: Sequence[str], expected: Sequence[str] | None) -> dict[str, Any]:
    """Pass when the headings found equal the expected ones, in order (None: not checked)."""
    exp = list(expected) if expected else None
    return {"expected": exp, "found": list(found), "pass": None if exp is None else list(found) == exp}


def page_checks(n_pages: int | None, min_pages: int, max_pages: int) -> dict[str, dict[str, Any]]:
    """max_pages / min_pages pass or fail (None without a PDF)."""
    return {"max_pages": {"limit": max_pages, "pages": n_pages,
                          "pass": None if n_pages is None else n_pages <= max_pages},
            "min_pages": {"limit": min_pages, "pages": n_pages,
                          "pass": None if n_pages is None else n_pages >= min_pages}}


# ------------------------------------------------------------------------------------------------- CLI

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", default="reports/final/latex", help="folder with main.tex and bibliography/")
    p.add_argument("--out", default="reports/final/final_report.pdf", help="PDF to write (meta next to it)")
    p.add_argument("--zip", default="reports/final/final_report_overleaf.zip", help="Overleaf project zip to write")
    p.add_argument("--figures", default="figures", help="scripts/make_figures.py output folder (default figures)")
    p.add_argument("--expect-sections", nargs="*", default=list(TEMPLATE_SECTIONS),
                   help="expected \\section headings in order (default: the course template's 8; none: no check)")
    p.add_argument("--max-pages", type=int, default=8)
    p.add_argument("--min-pages", type=int, default=6)
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds per engine step")
    p.add_argument("--limit", type=int, default=None, help="keep only the first K \\section blocks (quick check)")
    return p.parse_args(argv)


def run(args: argparse.Namespace, cmd: list[str], *, engine_finder: Callable[[], Engine | None] = find_engine,
        runner: Runner = subprocess_runner) -> int:
    started = utc_now()
    git = git_state()
    print(f"command: {shlex.join(cmd)}")
    src, out, zip_out, figures_dir = resolve(args.src), resolve(args.out), resolve(args.zip), resolve(args.figures)
    main_tex = src / "main.tex"
    if not main_tex.is_file():
        print(f"ERROR: {display(main_tex)} not found")
        return 2
    raw = main_tex.read_bytes()
    text = raw.decode("utf-8")
    tex = limit_sections(text, args.limit)
    main_bytes = raw if tex == text else tex.encode("utf-8")
    proj = plan_project(tex, src, figures_dir)
    if proj.problems:
        for prob in proj.problems:
            print(f"ERROR {display(src)}/{prob}")
        print(f"{len(proj.problems)} problem(s); nothing written")
        return 1

    entries = [("main.tex", main_bytes)] + [(arc, p.read_bytes()) for arc, p in proj.files]
    zip_bytes = build_zip_bytes(entries)
    write_atomic(zip_out, zip_bytes)
    print(f"wrote {display(zip_out)} ({len(entries)} files: {', '.join(name for name, _ in entries)})")
    for fig in proj.figures:
        if fig["d4_status"] != "ok":
            print(f"WARNING figure {fig['path']} (main.tex:{fig['lines'][0]}): SPEC D4 status {fig['d4_status']}")
    sections = find_sections(tex)
    sec_check = section_check(sections, args.expect_sections)
    print(f"sections found ({len(sections)}): {sections}; expected match: {sec_check['pass']}")

    engine = engine_finder()
    version: str | None = None
    pdf_built = False
    n_pages: int | None = None
    result: CompileResult | None = None
    warnings: dict[str, Any] | None = None
    if engine is None:
        stale = " (the existing PDF there was left unchanged)" if out.exists() else ""
        print(f"no TeX engine found (tectonic on PATH or {display(TECTONIC_LOCAL)}, or pdflatex + bibtex on PATH): "
              f"wrote the zip, skipped the PDF {display(out)}{stale}")
    else:
        version = engine_version(engine, runner)
        print(f"engine: {engine.name} {engine.exe} ({version})")
        with tempfile.TemporaryDirectory(prefix="latex_build_", ignore_cleanup_errors=True) as tmp:
            work = Path(tmp)
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                zf.extractall(work)
            result = compile_project(engine, work, runner, args.timeout)
            warnings = parse_latex_log(result.log)
            if result.ok and result.pdf is not None:
                pdf_bytes = result.pdf.read_bytes()
                with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
                    n_pages = doc.page_count
                write_atomic(out, pdf_bytes)
                pdf_built = True
                print(f"wrote {display(out)} ({n_pages} pages); LaTeX warnings: {warnings['undefined_references']} "
                      f"undefined reference(s), {warnings['undefined_citations']} undefined citation(s), "
                      f"{warnings['overfull_boxes']} overfull box(es) over {OVERFULL_MIN_PT:g} pt")
            else:
                print(f"ERROR: compile failed; steps {[(s['cmd'], s['returncode']) for s in result.steps]}\n"
                      f"{result.output_tail}")

    checks: dict[str, Any] = {"sections": sec_check, **page_checks(n_pages, args.min_pages, args.max_pages)}
    failed = [name for name, c in checks.items() if c["pass"] is False]
    meta = {
        "script": SCRIPT,
        "device": "cpu (document build; no model)",
        "dtype": None,
        "limit": args.limit,
        "src": display(src),
        "main_tex": {"path": display(main_tex), "sha256": hashlib.sha256(raw).hexdigest(),
                     "sha256_zipped": hashlib.sha256(main_bytes).hexdigest(), "limited": main_bytes is not raw},
        "zip": {"path": display(zip_out), "sha256": sha256_file(zip_out), "bytes": zip_out.stat().st_size,
                "files": [name for name, _ in entries]},
        "pdf_built": pdf_built,
        "pdf": ({"path": display(out), "sha256": sha256_file(out), "bytes": out.stat().st_size}
                if pdf_built else None),
        "engine": None if engine is None else {"name": engine.name, "path": engine.exe, "bibtex": engine.bibtex,
                                                "version": version},
        "compile_steps": None if result is None else result.steps,
        "page_count": n_pages,
        "figures": proj.figures,
        "figures_d4_all_ok": all(f["d4_status"] == "ok" for f in proj.figures),
        "bibliographies": proj.bibliographies,
        "sections_found": sections,
        "checks": checks,
        "checks_failed": failed,
        "latex_warnings": warnings,
    }
    mpath = meta_path(out)
    write_meta(mpath, meta, env=doc_env("pymupdf"), argv=cmd, started_at=started, git=git)
    print(f"wrote {display(mpath)}; pdf_built {pdf_built}; checks failed: {failed or 'none'}")
    if result is not None and not result.ok:
        return 1
    return 1 if pdf_built and failed else 0


def main(argv: Sequence[str] | None = None, **kwargs: Any) -> int:
    args = parse_args(argv)
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else [SCRIPT, *argv]
    return run(args, cmd, **kwargs)


if __name__ == "__main__":
    sys.exit(main())
