r"""Check that every number in report / slide Markdown sources is registered in docs/pipeline/RESULTS.md (SPEC I1, D3).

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


def find_placeholders(text: str) -> list[Placeholder]:
    """[PENDING: ...] placeholders outside code, with their 1-based line."""
    masked = mask_code(text)
    return [Placeholder(_line_of(text, m.start()), " ".join(m.group(0).split()))
            for m in _PLACEHOLDER_RE.finditer(masked)]


def mask_non_numbers(text: str) -> str:
    """Blank every span whose digits are not reported numbers (see the module docstring); offsets unchanged."""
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


def extract_numbers(text: str, masked: str | None = None) -> list[NumToken]:
    """Every checked numeric token of a Markdown text, in order (see the module docstring for what is skipped)."""
    t = mask_non_numbers(text) if masked is None else masked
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


def check_text(text: str, registry: Registry, name: str) -> FileReport:
    rep = FileReport(file=name, placeholders=find_placeholders(text))
    lines = text.splitlines()
    for tok in extract_numbers(text):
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
    p.add_argument("--src", nargs="+", required=True, help="Markdown sources to check (report.md, slides.md)")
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
    reports = [check_text(p.read_text(encoding="utf-8"), registry, _display(p)) for p in srcs]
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
