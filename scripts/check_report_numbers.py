r"""Check that every number in report / slide sources (Markdown or LaTeX) is registered in docs/pipeline/RESULTS.md
(SPEC I1, D3).

Extraction (pure functions, tested in tests/test_check_report_numbers.py): every numeric token of a source is checked,
except
  - anything inside `inline code` or fenced code blocks, HTML comments and HTML tags, link / image targets and URLs;
  - placeholders [PENDING: ...] (allowed; listed with file:line) and footnote markers [^1];
  - section numbers (numbered headings "## 3.2 Title", "Section 3", "§3.2"), figure / table / equation / appendix
    numbers ("Figure 2", "Fig. 2a", "Tables 1 and 2"), ordered-list markers ("1. ");
  - years (integers 1900-2099), ISO dates (2026-10-18) and day numbers after a month name ("Oct 27");
  - identifiers: digits joined to letters or "_" (R1.3, H9, RQ1, fp16, pope_full_9000, Qwen2.5, 2B / 7B / 3B, 4o,
    1st), after a hyphen that follows a word with letters (LLaVA-1.5, P1-10), and version strings (5.17.0).
  A number followed by a unit (s, ms, px, GiB, GB, MiB, MB, KB, x, pp, pt, pts, h, min) or "%" is still checked.

LaTeX sources (*.tex; mask_tex): only prose and math are checked. Masked: comments (% not escaped by a backslash),
the preamble before \begin{document} and anything after \end{document}, command names (\textbf, \\, \,), the
arguments of \label, \ref (and \eqref, \pageref, \autoref, \cref, ...), \cite* (\citep, \citet, \nocite, ...,
with their [...] options), \url, \href (first argument), \includegraphics (and its [...] options), \input,
\include, \bibliography, \bibliographystyle and \graphicspath, the name and [...] options of \begin{env} and the
column spec of tabular / tabular* / tabularx / array / longtable, length arguments (\vspace, \hspace, \setlength,
\rule, \\[2pt], \vskip 2pt, width=... / height=... / scale=... key values, a factor of \linewidth, \textwidth, ...),
and \texttt{...}, \verb|...| and verbatim / lstlisting / minted environments (the LaTeX counterpart of Markdown code:
constants, not results), as well as \const{...}, a report macro (\newcommand{\const}[1]{#1}) that prints a
non-result constant (0.5, 95\%, 448x448) in the normal font and is masked exactly like \texttt. "\%" reads as a
percent sign (also after "~", "\," or a space), "~" as a space and "\_" as "_". Numbers inside math ($...$, \[...\])
are checked like prose. The Markdown-only rules (code spans, HTML, link targets, footnotes, heading numbers, list
markers) do not apply to .tex; the others (placeholders, URLs, dates, years, section / figure / table references,
identifiers) do.

Registry: the numeric tokens (same extraction) of the claim and value columns of every Markdown table in RESULTS.md
(the columns left of "file"; the file, command and date columns are not registered values).

Match (on magnitudes, so "a drop of 0.30" matches a registered diff -0.3001):
  - as written: the token equals a registered number (0.80 == 0.8; 1,500 == 1500);
  - rounded (tokens with decimals, or integers followed by "%"): the token is a registered value rounded half-up or
    half-even to the token's decimals, on the same scale (3.7447 -> 3.74) or, for |value| <= 1, as a percentage
    (0.8599 -> 0.86, 86.0, 86.0%, 86%). Integers without "%" must match as written (counts, n).
Unmatched tokens are printed as file:line:col with their line; exit 1 if any, else 0 (2: a source or the registry is
missing, or the registry has no table rows). --out writes a JSON report (vlmhall.io.write_meta: command, env, git).

    .venv/Scripts/python scripts/check_report_numbers.py --src reports/midterm/report.md reports/midterm/slides.md
    .venv/Scripts/python scripts/check_report_numbers.py --src checks/report_sample/report.md \
        --results docs/pipeline/RESULTS.md --out checks/report_sample/numbers.json
    .venv/Scripts/python scripts/check_report_numbers.py --src reports/final/latex/main.tex
"""

from __future__ import annotations

import argparse
import platform
import re
import shlex
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Context, Decimal, InvalidOperation
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SCRIPT = "scripts/check_report_numbers.py"
DEFAULT_RESULTS = "docs/pipeline/RESULTS.md"
UNITS = frozenset({"s", "ms", "px", "GiB", "GB", "MiB", "MB", "KB", "x", "pp", "pt", "pts", "h", "min"})
YEAR_RANGE = (1900, 2099)
_CTX = Context(prec=80)

# ------------------------------------------------------------------------------------------------- masking

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_INLINE_CODE_RE = re.compile(r"(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.S)
_PARAGRAPH_SPLIT_RE = re.compile(r"(\n[ \t]*\r?\n)")
_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_PLACEHOLDER_RE = re.compile(r"\[PENDING\b[^\]]*\]", re.I)
_FOOTNOTE_RE = re.compile(r"\[\^[^\]\s]+\]")
_LINK_TARGET_RE = re.compile(r"\]\(([^)]*)\)")
_URL_RE = re.compile(r"<?https?://[^\s)>\]]+>?")
_TAG_RE = re.compile(r"</?[A-Za-z][^>\n]*>")
_ISO_DATE_RE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?(?!\d)")
_MONTHS = (r"(?:January|February|March|April|May|June|July|August|September|October|November|December"
           r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)")
_MONTH_DAY_RE = re.compile(r"\b" + _MONTHS + r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?!\d)(?:\s*[-–]\s*(\d{1,2})(?!\d))?")
_DAY_MONTH_RE = re.compile(r"(?<![\w.])(\d{1,2})(?:st|nd|rd|th)?\s+" + _MONTHS + r"\b")
_SECTION_REF_RE = re.compile(
    r"(?i)(?:\b(?:sections?|secs?\.|appendix|appendices)\s*|§+\s*)"
    r"(\d+(?:\.\d+)*[a-z]?(?:\s*(?:,|and|&|–|-|to)\s*§?\s*\d+(?:\.\d+)*[a-z]?)*)")
_FIGURE_REF_RE = re.compile(
    r"(?i)\b(?:figures?|figs?\.?|tables?|tabs?\.|equations?|eqs?\.?)\s*"
    r"(\d+[a-z]?(?:\s*(?:,|and|&|–|-|to)\s*\d+[a-z]?(?!\.?\d))*)")
_HEADING_NUM_RE = re.compile(r"^([ \t]{0,3}#{1,6}[ \t]+)(\d+(?:\.\d+)*\.?)(?=\s)", re.M)
_LIST_MARKER_RE = re.compile(r"^([ \t]*(?:>[ \t]*)?)(\d{1,3}[.)])(?=[ \t])", re.M)

_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)*(?:[eE][-+]?\d+)?|\.\d+")


def _blank(s: str) -> str:
    """`s` with every character except newlines replaced by a space (keeps offsets and line numbers)."""
    return re.sub(r"[^\n]", " ", s)


def _mask_spans(text: str, spans: Iterable[tuple[int, int]]) -> str:
    chars = list(text)
    for a, b in spans:
        for i in range(a, b):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


def _mask_regex(text: str, pattern: re.Pattern[str], groups: Sequence[int] = (0,)) -> str:
    spans = [m.span(g) for m in pattern.finditer(text) for g in groups if m.group(g) is not None]
    return _mask_spans(text, spans)


def mask_code(text: str) -> str:
    """`text` with fenced code blocks (``` / ~~~) and inline code spans blanked; offsets and lines unchanged."""
    out: list[str] = []
    fence: str | None = None
    prose: list[str] = []

    def flush() -> None:  # code spans do not cross a blank line (CommonMark paragraphs)
        if prose:
            out.extend(_mask_regex(part, _INLINE_CODE_RE) for part in _PARAGRAPH_SPLIT_RE.split("".join(prose)))
            prose.clear()

    for line in text.splitlines(keepends=True):
        m = _FENCE_RE.match(line)
        if fence is None:
            if m:
                flush()
                fence = m.group(1)
                out.append(_blank(line))
            else:
                prose.append(line)
        else:
            out.append(_blank(line))
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) and not line.strip(" \t\r\n`~"):
                fence = None
    flush()
    return "".join(out)


@dataclass(frozen=True)
class Placeholder:
    line: int
    text: str


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def find_placeholders(text: str, *, tex: bool = False) -> list[Placeholder]:
    """[PENDING: ...] placeholders outside code (LaTeX: outside comments, verbatim and the preamble), 1-based line."""
    masked = mask_tex(text) if tex else mask_code(text)
    return [Placeholder(_line_of(text, m.start()), " ".join(m.group(0).split()))
            for m in _PLACEHOLDER_RE.finditer(masked)]


# ------------------------------------------------------------------------------------------------- LaTeX masking

TEX_SUFFIXES = frozenset({".tex"})
_TEX_WORD_RE = re.compile(r"\\([A-Za-z@]+)(\*?)")
_TEX_VERBATIM_ENVS = frozenset({"verbatim", "verbatim*", "Verbatim", "lstlisting", "minted"})
_TEX_URL_CMDS = frozenset({"url", "nolinkurl"})
# Arguments blanked after a command (star variants included): "o" an optional [...] argument when present,
# "m" a mandatory argument ({...}, a control word or one character).
_TEX_ARG_SPECS: dict[str, str] = {
    "label": "m", "input": "m", "include": "m", "bibliography": "m", "bibliographystyle": "m",
    "graphicspath": "m", "includegraphics": "oom", "texttt": "m", "const": "m",
    # length arguments
    "vspace": "m", "hspace": "m", "setlength": "mm", "addtolength": "mm", "rule": "omm", "linespread": "m",
    "resizebox": "mm", "scalebox": "mo", "raisebox": "moo", "parbox": "ooom", "makebox": "oo", "framebox": "oo",
    "fontsize": "mm", "\\": "o",
}
_TEX_REF_RE = re.compile(r"(?:[cC]?page|auto|name|eq|[vV]|[cC]|labelc|sub)?ref")
_TEX_CITE_RE = re.compile(r"(?:no|paren|text|auto|foot|super|full|smart)?[cC]ite[a-z]*")
# Arguments after \begin{env} (column specs of tables); any other environment: up to three [...] options.
_TEX_ENV_ARGS: dict[str, str] = {"tabular": "om", "tabular*": "mom", "tabularx": "mom", "tabulary": "mom",
                                 "array": "om", "longtable": "om"}
_TEX_DIM = r"[-+]?\s*(?:\d+\.?\d*|\.\d+)\s*(?:pt|em|ex|mm|cm|in|bp|pc|sp|dd|cc|mu|fil+)"
_TEX_SKIP_RE = re.compile(r"\\(?:vskip|hskip|kern|mkern|mskip)\s*(" + _TEX_DIM
                          + r"(?:\s*(?:plus|minus)\s*" + _TEX_DIM + r")*)")
_TEX_LENGTH_FACTOR_RE = re.compile(
    r"(?<![\w.])([-+]?(?:\d+\.?\d*|\.\d+))\s*(?=\\(?:linewidth|textwidth|columnwidth|textheight|hsize|vsize"
    r"|baselineskip|paperwidth|paperheight|unitlength|parindent|parskip)(?![A-Za-z]))")
_TEX_KEYVAL_RE = re.compile(r"(?<=[\[{,])\s*(?:width|height|totalheight|depth|scale|angle|trim|viewport)\s*="
                            r"\s*([^,\]}\n]*)")
_TEX_PAR_RE = re.compile(r"\n[ \t]*\r?\n")


@dataclass(frozen=True)
class _TexCmd:
    name: str  # control word with its star ("section*"), or the character of a control symbol ("%", "\\")
    start: int
    end: int  # end of the name (and star)


def _tex_lex(text: str) -> tuple[list[tuple[int, int, str]], list[_TexCmd]]:
    """(blank spans with their kind, commands outside them) of a LaTeX text, in one left-to-right pass.

    Kinds: "comment" (% to the end of the line, unless the % is escaped), "verb" (\\verb|...|), "verbatim"
    (verbatim-like environments, \\begin to \\end), "url" (\\url{...} and \\href's first argument with the command
    name: read verbatim, so a % inside is not a comment).
    """
    n = len(text)
    blank: list[tuple[int, int, str]] = []
    cmds: list[_TexCmd] = []
    i = 0
    while i < n:
        c = text[i]
        if c == "%":
            j = text.find("\n", i)
            j = n if j < 0 else j
            blank.append((i, j, "comment"))
            i = j
            continue
        if c != "\\":
            i += 1
            continue
        m = _TEX_WORD_RE.match(text, i)
        if m is None:  # control symbol: \% \_ \\ \, \$ \[ ...
            cmds.append(_TexCmd(text[i + 1:i + 2], i, min(i + 2, n)))
            i += 2
            continue
        name = m.group(1)
        if name == "verb":
            d = m.end()
            if d < n and text[d] not in " \t\r\n":
                close = text.find(text[d], d + 1)
                eol = text.find("\n", d + 1)
                if close >= 0 and (eol < 0 or close < eol):
                    blank.append((i, close + 1, "verb"))
                    i = close + 1
                    continue
        elif name in _TEX_URL_CMDS or name == "href":
            j = m.end()
            while j < n and text[j] in " \t":
                j += 1
            if j < n and text[j] == "{":
                depth, k = 0, j
                while k < n:
                    depth += {"{": 1, "}": -1}.get(text[k], 0)
                    if depth == 0:
                        break
                    k += 1
                if k < n:
                    blank.append((i, k + 1, "url"))
                    i = k + 1
                    continue
        elif name == "begin":
            env = re.compile(r"\s*\{([^{}\n]*)\}").match(text, m.end())
            if env and env.group(1).strip() in _TEX_VERBATIM_ENVS:
                end_tag = "\\end{" + env.group(1).strip() + "}"
                stop = text.find(end_tag, env.end())
                stop = n if stop < 0 else stop + len(end_tag)
                blank.append((i, stop, "verbatim"))
                i = stop
                continue
        cmds.append(_TexCmd(name + m.group(2), i, m.end()))
        i = m.end()
    return blank, cmds


def mask_tex_comments(text: str) -> str:
    """`text` with LaTeX comments, \\verb|...| and verbatim environments blanked; offsets and lines unchanged."""
    blank, _ = _tex_lex(text)
    return _mask_spans(text, [(a, b) for a, b, kind in blank if kind != "url"])


def _skip_space(t: str, i: int, newline: bool) -> int:
    """Index of the first non-space at or after i (spaces, tabs; plus one newline if `newline`, never a blank line)."""
    n = len(t)
    while i < n and t[i] in " \t\r":
        i += 1
    if newline and i < n and t[i] == "\n" and not _TEX_PAR_RE.match(t, i):
        i += 1
        while i < n and t[i] in " \t\r":
            i += 1
    return i


def _brace_end(t: str, i: int) -> int | None:
    """Index after the balanced {...} group starting at t[i] == "{" (escaped braces skipped), None if unclosed."""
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


def _bracket_end(t: str, i: int) -> int | None:
    """Index after the [...] option starting at t[i] == "[" (ends at the first "]" outside braces, as LaTeX reads
    it), None if unclosed before a blank line."""
    depth = 0
    j = i + 1
    while j < len(t):
        c = t[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth = max(0, depth - 1)
        elif c == "]" and depth == 0:
            return j + 1
        elif c == "\n" and _TEX_PAR_RE.match(t, j):
            return None
        j += 1
    return None


def _tex_arg_spans(t: str, pos: int, spec: str) -> tuple[list[tuple[int, int]], int]:
    """Spans of the arguments read from `pos` by `spec` ("o" optional [...] if present, "m" mandatory) and the end."""
    spans: list[tuple[int, int]] = []
    for kind in spec:
        if kind == "o":
            j = _skip_space(t, pos, newline=False)
            if j < len(t) and t[j] == "[":
                e = _bracket_end(t, j)
                if e is None:
                    break
                spans.append((j, e))
                pos = e
            continue
        j = _skip_space(t, pos, newline=True)
        if j >= len(t) or t[j] in "}]\n":
            break
        if t[j] == "{":
            e = _brace_end(t, j)
            if e is None:
                break
        elif t[j] == "\\":
            m = _TEX_WORD_RE.match(t, j)
            e = m.end() if m else min(j + 2, len(t))
        else:
            e = j + 1
        spans.append((j, e))
        pos = e
    return spans, pos


def mask_tex(text: str) -> str:
    """Blank everything of a LaTeX text that is not prose or math (see the module docstring); offsets unchanged."""
    blank, cmds = _tex_lex(text)
    t = _mask_spans(text, [(a, b) for a, b, _ in blank])  # comment-free text for argument parsing
    spans: list[tuple[int, int]] = [(a, b) for a, b, _ in blank]
    keep_sym: list[_TexCmd] = []  # \% and \_: rewritten below instead of blanked
    doc_start: int | None = None
    doc_end: int | None = None
    for cmd in cmds:
        if cmd.name in ("%", "_"):
            keep_sym.append(cmd)
            continue
        spans.append((cmd.start, cmd.end))
        base = cmd.name if cmd.name == "\\" else cmd.name.rstrip("*")
        if base in ("begin", "end"):
            arg, pos = _tex_arg_spans(t, cmd.end, "m")
            spans.extend(arg)
            if not arg:
                continue
            env = t[arg[0][0] + 1:arg[0][1] - 1].strip() if t[arg[0][0]] == "{" else ""
            if base == "end":
                if env == "document" and doc_end is None:
                    doc_end = cmd.start
                continue
            if env == "document" and doc_start is None:
                doc_start = pos
            spec = _TEX_ENV_ARGS.get(env, "ooo")
            spans.extend(_tex_arg_spans(t, pos, spec)[0])
            continue
        spec = _TEX_ARG_SPECS.get(base)
        if spec is None and _TEX_REF_RE.fullmatch(base):
            spec = "m"
        if spec is None and _TEX_CITE_RE.fullmatch(base):
            spec = "oom"
        if spec:
            spans.extend(_tex_arg_spans(t, cmd.end, spec)[0])
    spans.extend(m.span(1) for m in _TEX_SKIP_RE.finditer(t))
    spans.extend(m.span(1) for m in _TEX_LENGTH_FACTOR_RE.finditer(t))
    spans.extend(m.span(1) for m in _TEX_KEYVAL_RE.finditer(t))
    if doc_start is not None:
        spans.append((0, doc_start))
    if doc_end is not None:
        spans.append((doc_end, len(text)))
    chars = list(_mask_spans(text, spans))
    for k, c in enumerate(chars):
        if c == "~":
            chars[k] = " "
    for cmd in keep_sym:
        i = cmd.start
        if chars[i] != "\\":  # inside a masked span
            continue
        if cmd.name == "_":  # "pope\_full\_9000" reads like the identifier pope_full_9000
            chars[i] = "_"
            continue
        chars[i] = chars[i + 1] = "%"
        j = i  # "0.86\,\%", "0.86~\%", "0.86 \%": the percent sign follows the number
        while j > 0 and i - j < 4 and chars[j - 1] == " " and text[j - 1] in " ~\\,;:!":
            j -= 1
        if j < i and j > 0 and chars[j - 1].isdigit():
            chars[j] = "%"
    return "".join(chars)


def mask_non_numbers(text: str, *, tex: bool = False) -> str:
    """Blank every span whose digits are not reported numbers (see the module docstring); offsets unchanged.

    `tex`: a LaTeX source (mask_tex instead of the Markdown-only rules)."""
    if tex:
        t = mask_tex(text)
        t = _mask_regex(t, _PLACEHOLDER_RE)
        t = _mask_regex(t, _URL_RE)
        t = _mask_regex(t, _ISO_DATE_RE)
        t = _mask_regex(t, _MONTH_DAY_RE, (1, 2))
        t = _mask_regex(t, _DAY_MONTH_RE, (1,))
        t = _mask_regex(t, _SECTION_REF_RE, (1,))
        return _mask_regex(t, _FIGURE_REF_RE, (1,))
    t = mask_code(text)
    t = _mask_regex(t, _COMMENT_RE)
    t = _mask_regex(t, _PLACEHOLDER_RE)
    t = _mask_regex(t, _FOOTNOTE_RE)
    t = _mask_regex(t, _LINK_TARGET_RE, (1,))
    t = _mask_regex(t, _URL_RE)
    t = _mask_regex(t, _TAG_RE)
    t = _mask_regex(t, _ISO_DATE_RE)
    t = _mask_regex(t, _MONTH_DAY_RE, (1, 2))
    t = _mask_regex(t, _DAY_MONTH_RE, (1,))
    t = _mask_regex(t, _SECTION_REF_RE, (1,))
    t = _mask_regex(t, _FIGURE_REF_RE, (1,))
    t = _mask_regex(t, _HEADING_NUM_RE, (2,))
    t = _mask_regex(t, _LIST_MARKER_RE, (2,))
    return t


# ------------------------------------------------------------------------------------------------- tokens

@dataclass(frozen=True)
class NumToken:
    text: str  # as written, with a leading minus sign if any (no unit, no %)
    value: Decimal  # signed value; matching uses its magnitude
    decimals: int  # digits after the decimal point (precision shown)
    integer: bool  # written without a decimal point or exponent
    percent: bool  # followed by "%"
    unit: str | None
    line: int  # 1-based
    col: int  # 1-based


def _is_word(c: str) -> bool:
    return c.isalnum() or c == "_"


def _word_before(text: str, end: int) -> str:
    """The run of word characters and dots ending at text[end - 1]."""
    i = end
    while i > 0 and (_is_word(text[i - 1]) or text[i - 1] == "."):
        i -= 1
    return text[i:end]


def _classify(text: str, s: int, e: int) -> tuple[bool, str | None, bool]:
    """(keep, unit, percent) for the number text[s:e] from its neighbours (identifier rules of the docstring)."""
    prev = text[s - 1] if s > 0 else ""
    if prev and (_is_word(prev) or prev == "^"):
        return False, None, False
    if prev == "." and s >= 2 and _is_word(text[s - 2]):
        return False, None, False
    if prev in ("-", "–") and s >= 2 and any(c.isalpha() for c in _word_before(text, s - 1)):
        return False, None, False
    unit = None
    nxt = text[e] if e < len(text) else ""
    if nxt == "_":
        return False, None, False
    if nxt.isalpha():
        j = e
        while j < len(text) and text[j].isalpha():
            j += 1
        if text[e:j] not in UNITS or (j < len(text) and (text[j].isdigit() or text[j] == "_")):
            return False, None, False
        unit = text[e:j]
        nxt = text[j] if j < len(text) else ""
        e = j
    percent = nxt == "%" or (nxt == " " and text[e + 1:e + 2] == "%")
    return True, unit, percent


def _decimals(mantissa: str, value: Decimal, has_exp: bool) -> int:
    if has_exp:
        exp = value.as_tuple().exponent
        return max(0, -exp) if isinstance(exp, int) else 0
    return len(mantissa.split(".", 1)[1]) if "." in mantissa else 0


def extract_numbers(text: str, masked: str | None = None, *, tex: bool = False) -> list[NumToken]:
    """Every checked numeric token of a Markdown (or, with `tex`, LaTeX) text, in order (see the module docstring for
    what is skipped)."""
    t = mask_non_numbers(text, tex=tex) if masked is None else masked
    tokens: list[NumToken] = []
    for m in _NUMBER_RE.finditer(t):
        raw = m.group(0)
        s, e = m.span()
        mantissa, has_exp = re.split(r"[eE]", raw)[0], bool(re.search(r"[eE]", raw))
        if mantissa.count(".") > 1:  # version string (5.17.0) or a dotted section number
            continue
        keep, unit, percent = _classify(t, s, e)
        if not keep:
            continue
        try:
            value = Decimal(raw.replace(",", ""))
        except InvalidOperation:
            continue
        integer = "." not in mantissa and not has_exp
        if (integer and "," not in raw and not percent and unit in (None, "s")
                and YEAR_RANGE[0] <= int(value) <= YEAR_RANGE[1]):
            continue  # a year
        sign = ""
        if s >= 1 and t[s - 1] in "-−" and (s < 2 or t[s - 2].isspace() or t[s - 2] in "([{,;:=/≈~<>±|*"):
            sign, value = "-", -value
        line = _line_of(t, s)
        col = s - (t.rfind("\n", 0, s) + 1) + 1
        tokens.append(NumToken(text=sign + raw, value=value, decimals=_decimals(mantissa, abs(value), has_exp),
                               integer=integer, percent=percent, unit=unit, line=line, col=col))
    return tokens


# ------------------------------------------------------------------------------------------------- registry

@dataclass(frozen=True)
class RegNumber:
    text: str
    value: Decimal
    line: int  # 1-based line in RESULTS.md


def split_table_row(line: str) -> list[str]:
    """Cells of a Markdown table row; "|" inside `code` or escaped as \\| does not split."""
    s = line.strip()
    cells: list[str] = []
    buf: list[str] = []
    in_code = False
    i = 0
    while i < len(s):
        c = s[i]
        if c == "\\" and s[i + 1:i + 2] == "|":
            buf.append("|")
            i += 2
            continue
        if c == "`":
            in_code = not in_code
        if c == "|" and not in_code:
            cells.append("".join(buf))
            buf = []
        else:
            buf.append(c)
        i += 1
    cells.append("".join(buf))
    if s.startswith("|"):
        cells = cells[1:]
    if s.endswith("|") and len(cells) > 0 and cells[-1].strip() == "":
        cells = cells[:-1]
    return [c.strip() for c in cells]


_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


def registry_cells(text: str) -> list[tuple[int, str]]:
    """(line, text) of the registered part (claim + value columns) of every table row of RESULTS.md.

    Columns from "file" rightwards (file, command, date) are not registered values. Value cells may contain "|"
    (e.g. "|gap|<=3"), so a row is split from the right: its last len(header) - index("file") cells are dropped.
    """
    lines = text.splitlines()
    out: list[tuple[int, str]] = []
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|") and i + 1 < len(lines) and _SEP_RE.match(lines[i + 1]):
            header = [c.lower() for c in split_table_row(lines[i])]
            n_tail = len(header) - header.index("file") if "file" in header else 0
            i += 2
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                cells = split_table_row(lines[i])
                kept = cells[:-n_tail] if n_tail and len(cells) > n_tail else cells
                out.append((i + 1, " | ".join(kept)))
                i += 1
        else:
            i += 1
    return out


def registry_numbers(text: str) -> list[RegNumber]:
    return [RegNumber(tok.text, tok.value, line) for line, cell in registry_cells(text)
            for tok in extract_numbers(cell)]


def _quantize(v: Decimal, places: int, rounding: str) -> Decimal:
    return v.quantize(Decimal(1).scaleb(-places), rounding=rounding, context=_CTX)


@dataclass(frozen=True)
class Match:
    kind: str  # "as_written" | "rounded" | "rounded_percent"
    reg: RegNumber


class Registry:
    """Registered numbers with lookups as written and rounded to a given number of decimals."""

    def __init__(self, numbers: Sequence[RegNumber]) -> None:
        self.numbers = list(numbers)
        self._exact: dict[Decimal, RegNumber] = {}
        for n in self.numbers:
            self._exact.setdefault(abs(n.value), n)
        self._rounded: dict[tuple[int, bool], dict[Decimal, RegNumber]] = {}

    def _index(self, places: int, percent: bool) -> dict[Decimal, RegNumber]:
        key = (places, percent)
        if key not in self._rounded:
            idx: dict[Decimal, RegNumber] = {}
            for n in self.numbers:
                v = abs(n.value)
                if percent:
                    if v > 1:
                        continue
                    v = v * 100
                for mode in (ROUND_HALF_UP, ROUND_HALF_EVEN):
                    try:
                        idx.setdefault(_quantize(v, places, mode), n)
                    except InvalidOperation:
                        continue
            self._rounded[key] = idx
        return self._rounded[key]

    def match(self, tok: NumToken) -> Match | None:
        target = abs(tok.value)
        if target in self._exact:
            return Match("as_written", self._exact[target])
        if tok.integer and not tok.percent:
            return None
        try:
            target = _quantize(target, tok.decimals, ROUND_HALF_EVEN)  # exact: the token has tok.decimals places
        except InvalidOperation:
            return None
        if target in (idx := self._index(tok.decimals, False)):
            return Match("rounded", idx[target])
        if target in (idx := self._index(tok.decimals, True)):
            return Match("rounded_percent", idx[target])
        return None


def load_registry(path: Path) -> Registry:
    return Registry(registry_numbers(path.read_text(encoding="utf-8")))


# ------------------------------------------------------------------------------------------------- check

@dataclass
class Finding:
    file: str
    line: int
    col: int
    token: str
    context: str
    match: str | None = None
    registry_line: int | None = None
    registry_text: str | None = None


@dataclass
class FileReport:
    file: str
    findings: list[Finding] = field(default_factory=list)
    placeholders: list[Placeholder] = field(default_factory=list)

    @property
    def unmatched(self) -> list[Finding]:
        return [f for f in self.findings if f.match is None]


def is_tex(path: str | Path) -> bool:
    """A LaTeX source (checked with mask_tex), by its suffix."""
    return Path(path).suffix.lower() in TEX_SUFFIXES


def check_text(text: str, registry: Registry, name: str, *, tex: bool = False) -> FileReport:
    rep = FileReport(file=name, placeholders=find_placeholders(text, tex=tex))
    lines = text.splitlines()
    for tok in extract_numbers(text, tex=tex):
        context = lines[tok.line - 1].strip() if tok.line - 1 < len(lines) else ""
        f = Finding(name, tok.line, tok.col, tok.text + (tok.unit or "") + ("%" if tok.percent else ""),
                    context[:160])
        m = registry.match(tok)
        if m is not None:
            f.match, f.registry_line, f.registry_text = m.kind, m.reg.line, m.reg.text
        rep.findings.append(f)
    return rep


def _display(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", nargs="+", required=True,
                   help="Markdown or LaTeX (.tex) sources to check (report.md, slides.md, main.tex)")
    p.add_argument("--results", default=DEFAULT_RESULTS, help=f"results registry (default {DEFAULT_RESULTS})")
    p.add_argument("--out", default=None, help="optional JSON report (every token, its match, placeholders)")
    p.add_argument("--verbose", action="store_true", help="also print every matched token and its RESULTS.md line")
    return p.parse_args(argv)


def _env() -> dict[str, Any]:
    return {"python": platform.python_version(), "platform": platform.platform()}


def run(args: argparse.Namespace, cmd: list[str]) -> int:
    print(f"command: {shlex.join(cmd)}")
    results = _resolve(args.results)
    srcs = [_resolve(s) for s in args.src]
    missing = [_display(p) for p in [results, *srcs] if not p.is_file()]
    if missing:
        print(f"ERROR: missing file(s): {', '.join(missing)}")
        return 2
    registry = load_registry(results)
    if not registry.numbers:
        print(f"ERROR: no registered numbers (no table rows) in {_display(results)}")
        return 2
    reports = [check_text(p.read_text(encoding="utf-8"), registry, _display(p), tex=is_tex(p)) for p in srcs]
    n_tok = sum(len(r.findings) for r in reports)
    unmatched = [f for r in reports for f in r.unmatched]
    kinds = [f.match for r in reports for f in r.findings if f.match]
    placeholders = [(r.file, ph) for r in reports for ph in r.placeholders]
    if args.verbose:
        for r in reports:
            for f in r.findings:
                if f.match:
                    print(f"ok {f.file}:{f.line}:{f.col}: {f.token} -> {f.match} {f.registry_text} "
                          f"({_display(results)}:{f.registry_line})")
    for f in unmatched:
        print(f"UNMATCHED {f.file}:{f.line}:{f.col}: {f.token}  | {f.context}")
    for name, ph in placeholders:
        print(f"PENDING {name}:{ph.line}: {ph.text}")
    print(f"{len(srcs)} file(s), {n_tok} numeric token(s): {kinds.count('as_written')} as written, "
          f"{kinds.count('rounded')} rounded, {kinds.count('rounded_percent')} rounded as %, {len(unmatched)} "
          f"unmatched; {len(placeholders)} placeholder(s); registry {_display(results)} "
          f"({len(registry.numbers)} registered numbers)")
    if args.out:
        from vlmhall.io import sha256_file, write_meta  # lazy: vlmhall.io imports torch

        out = _resolve(args.out)
        meta = {
            "script": SCRIPT,
            "device": "cpu (text check; no model)",
            "dtype": None,
            "results": {"path": _display(results), "sha256": sha256_file(results),
                        "n_registered": len(registry.numbers)},
            "sources": [{"path": _display(p), "sha256": sha256_file(p)} for p in srcs],
            "n_tokens": n_tok,
            "n_unmatched": len(unmatched),
            "passed": not unmatched,
            "unmatched": [asdict(f) for f in unmatched],
            "placeholders": [{"file": name, "line": ph.line, "text": ph.text} for name, ph in placeholders],
            "tokens": [asdict(f) for r in reports for f in r.findings],
        }
        write_meta(out, meta, env=_env(), argv=cmd)
        print(f"wrote {_display(out)}")
    return 1 if unmatched else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cmd = [sys.argv[0], *sys.argv[1:]] if argv is None else [SCRIPT, *argv]
    return run(args, cmd)


if __name__ == "__main__":
    sys.exit(main())
