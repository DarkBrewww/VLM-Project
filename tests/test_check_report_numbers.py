"""scripts/check_report_numbers.py on tiny synthetic Markdown sources and a synthetic RESULTS.md (no GPU or network)."""

from __future__ import annotations

import importlib.util
import json
import sys
from decimal import Decimal
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


crn = _load("check_report_numbers")

RESULTS_MD = "\n".join([
    "# RESULTS registry (SPEC D3)",
    "Prose outside the table is not registered: 0.4242.",
    "",
    "| claim | value | file | command | date |",
    "|---|---|---|---|---|",
    "| qwen POPE pooled accuracy, 448 canvas | accuracy 0.8598517077914185 [0.84, 0.873]; n 9000; FP 190 "
    "| results/qwen/rq1/a_77.csv | `python run.py --limit 31 \\| tee 55.log` | 2026-10-18 |",
    "| H9 gap | ours 82.78999241849885 vs published 85.9; gap -3.11000758150114 pts; |gap|<=3: False "
    "| results/b.csv | `cmd 66` | 2026-10-19 |",
    "| primary contrast diff | diff -0.3001116021606178 [-0.384, -0.2125]; p_exact 0.14599609375 "
    "| results/c.csv | `cmd` | 2026-10-18 |",
    "",
])


def _tokens(text: str) -> list[str]:
    return [t.text for t in crn.extract_numbers(text)]


@pytest.fixture()
def registry() -> object:
    return crn.Registry(crn.registry_numbers(RESULTS_MD))


# ------------------------------------------------------------------------------------------------- masking

def test_mask_code_blanks_code_and_keeps_offsets() -> None:
    text = "a `0.5` b\n```\n0.25\n```\nc 0.75 ``x ` 9``\n\nlater `0.1\n\n0.2` 0.3"
    masked = crn.mask_code(text)
    assert len(masked) == len(text) and masked.count("\n") == text.count("\n")
    assert "0.5" not in masked and "0.25" not in masked and "9" not in masked
    assert "0.75" in masked
    # an unclosed backtick does not swallow the next paragraph: code spans do not cross blank lines
    assert "0.2" in masked and "0.3" in masked


@pytest.mark.parametrize("text", [
    "## 3.2 Results",
    "### 4. Discussion",
    "See Section 4 and §3.2, sections 2 and 3.",
    "Figure 2a, Fig. 3, fig 4, Figures 2 and 3, Table 1, Tables 1-2, Eq. 5.",
    "Requirements R1.3, H9, D1/D3/D4, I1, S2, RQ1 and RQ2.",
    "Qwen2.5-VL-3B, InternVL3-2B and LLaVA-1.5-7B; the 2B/7B/3B models; GPT-4o-mini; fp16 and bf16.",
    "Inline `0.123` code.",
    "```\n0.5 and 0.7\n```",
    "Due Oct 27, 2026 (2026-10-18; 27 Oct).",
    "Manifest pope_full_9000 and n_FP.",
    "1. first item",
    "transformers 5.17.0 and torch 2.14.1",
    "[PENDING: llava 0.5 accuracy]",
    "[a link](results/a1/2.csv) ![fig](figures/x_12.png) https://x.org/v1/2 <img src=\"f/3.png\" width=\"400\">",
    "<!-- 0.3 hidden -->",
    "Tasks P1-10 and P2-6a; the 1st and 2nd; commit 674dc35.",
    "A footnote[^1].",
])
def test_extract_ignores_non_results(text: str) -> None:
    assert _tokens(text) == []


def test_extract_finds_numbers_with_sign_unit_percent_and_position() -> None:
    toks = crn.extract_numbers("acc 0.87 (86.0%, 87 %)\n"
                               "diff −0.30 [-0.38, -0.21]; range 0.2-0.4; 0.119s; n=3,537; 1e-3")
    assert [t.text for t in toks] == ["0.87", "86.0", "87", "-0.30", "-0.38", "-0.21", "0.2", "0.4", "0.119", "3,537",
                                      "1e-3"]
    by = {t.text: t for t in toks}
    assert by["0.87"].line == 1 and by["0.87"].col == 5 and by["0.87"].decimals == 2 and not by["0.87"].integer
    assert by["86.0"].percent and by["87"].percent and by["87"].integer
    assert by["-0.30"].value == Decimal("-0.30") and by["-0.30"].line == 2
    assert by["0.4"].value > 0  # a range, not a negative number
    assert by["0.119"].unit == "s"
    assert by["3,537"].value == 3537 and by["3,537"].integer
    assert by["1e-3"].decimals == 3


def test_years_are_ignored_but_counts_are_not() -> None:
    assert _tokens("In 2025 we ran 2150 items and 1500 questions.") == ["2150", "1500"]


def test_find_placeholders_lists_them_outside_code() -> None:
    text = "a [PENDING: llava RQ1]\n`[PENDING: in code]`\nb [pending: x\n  y]"
    phs = crn.find_placeholders(text)
    assert [(p.line, p.text) for p in phs] == [(1, "[PENDING: llava RQ1]"), (3, "[pending: x y]")]


# ------------------------------------------------------------------------------------------------- registry

def test_registry_uses_claim_and_value_columns_only() -> None:
    nums = crn.registry_numbers(RESULTS_MD)
    values = {str(n.value) for n in nums}
    assert {"448", "0.8598517077914185", "9000", "190", "85.9", "-3.11000758150114", "3", "0.14599609375"} <= values
    # file, command (with an escaped pipe) and date columns, and prose outside tables are not registered
    assert not values & {"77", "31", "55", "66", "0.4242", "2026"}
    assert {n.line for n in nums} == {6, 7, 8}


def test_split_table_row_keeps_pipes_in_code_and_escapes() -> None:
    assert crn.split_table_row("| a | `x | y` | b \\| c |") == ["a", "`x | y`", "b | c"]


# ------------------------------------------------------------------------------------------------- matching

@pytest.mark.parametrize("text,kind", [
    ("0.8598517077914185", "as_written"),
    ("0.86", "rounded"),
    ("0.860", "rounded"),
    ("86.0", "rounded_percent"),
    ("86.0%", "rounded_percent"),
    ("84%", "rounded_percent"),
    ("82.8", "rounded"),
    ("83%", "rounded"),
    ("-0.30", "rounded"),
    ("0.30", "rounded"),  # magnitudes: "a drop of 0.30"
    ("-30.0", "rounded_percent"),
    ("190", "as_written"),
    ("9,000", "as_written"),
    ("0.840", "as_written"),
    ("3.11", "rounded"),
])
def test_registry_accepts_registered_and_correctly_rounded(registry: object, text: str, kind: str) -> None:
    (tok,) = crn.extract_numbers(text)
    m = registry.match(tok)
    assert m is not None and m.kind == kind


@pytest.mark.parametrize("text", ["0.88", "0.859", "86.1", "86", "191", "0.123", "336", "12 GB", "0.4242", "77"])
def test_registry_rejects_unregistered_or_misrounded(registry: object, text: str) -> None:
    (tok,) = crn.extract_numbers(text)
    assert registry.match(tok) is None


# ------------------------------------------------------------------------------------------------- CLI

def _write(tmp_path: Path, report: str) -> tuple[Path, Path]:
    res = tmp_path / "RESULTS.md"
    res.write_text(RESULTS_MD, encoding="utf-8")
    src = tmp_path / "report.md"
    src.write_text(report, encoding="utf-8")
    return src, res


def test_cli_catches_unregistered_number(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src, res = _write(tmp_path, "# R1.3 results\n\nAccuracy 0.86 (Figure 2).\nFP flip 0.57 [PENDING: llava]\n")
    rc = crn.main(["--src", str(src), "--results", str(res)])
    out = capsys.readouterr().out
    assert rc == 1
    assert f"UNMATCHED {src.as_posix()}:4:9: 0.57" in out
    assert out.count("UNMATCHED") == 1  # 0.86 is a rounding of 0.8598..., "Figure 2" and R1.3 are not numbers
    assert f"PENDING {src.as_posix()}:4: [PENDING: llava]" in out
    assert "1 unmatched" in out and "1 placeholder(s)" in out


def test_cli_passes_and_writes_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src, res = _write(tmp_path, "Accuracy 0.86 (86.0%), n 9000, FP 190, gap 3.11 points; see `0.999`.\n")
    out_json = tmp_path / "numbers.json"
    rc = crn.main(["--src", str(src), "--results", str(res), "--out", str(out_json), "--verbose"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "0 unmatched" in out and "ok " in out
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["passed"] is True and data["n_tokens"] == 5 and data["n_unmatched"] == 0
    assert data["command"].startswith("scripts/check_report_numbers.py") and "git_commit" in data
    assert {t["match"] for t in data["tokens"]} == {"rounded", "rounded_percent", "as_written"}


def test_cli_missing_file_exits_2(tmp_path: Path) -> None:
    src, res = _write(tmp_path, "x")
    assert crn.main(["--src", str(tmp_path / "nope.md"), "--results", str(res)]) == 2


# ------------------------------------------------------------------------------------------------- LaTeX (.tex)

TEX_SAMPLE = r"""\documentclass[12pt]{article}
\usepackage{graphicx} % preamble 0.123
\addtolength{\textwidth}{1in}
\begin{document}
\section{Results}
\label{sec:3} Accuracy 0.86 (Table~\ref{tab:7}, Figure~\ref{fig:2}, Section~3) \cite[p.~5]{Smith_2013}.
FP flip 0.57 \vspace{-2.5pt} \hspace*{4pt} \texttt{--limit 31} \verb|0.777| % comment 0.999
\begin{table}[h] \begin{tabular}{p{2.5cm}|c} 0.86 & $p<0.0045$ \\[2pt] \end{tabular}\end{table}
\includegraphics[width=0.4\linewidth]{fig9} \begin{minipage}[t]{0.48\textwidth} x \end{minipage}
\url{http://x.org/a%201} \href{http://y.org/12}{n 9000} pope\_full\_9000 \setlength{\tabcolsep}{4pt}
\bibliography{bibliography/sample}{} \bibliographystyle{plain} \eqref{eq:5} \citep[see][p.~9]{a1}
\end{document}
0.555 after the end
"""


def _tex_tokens(text: str) -> list[str]:
    return [t.text for t in crn.extract_numbers(text, tex=True)]


def test_mask_tex_keeps_offsets_and_lines() -> None:
    masked = crn.mask_tex(TEX_SAMPLE)
    assert len(masked) == len(TEX_SAMPLE)
    assert [i for i, c in enumerate(masked) if c == "\n"] == [i for i, c in enumerate(TEX_SAMPLE) if c == "\n"]


def test_tex_checks_prose_and_math_only() -> None:
    # preamble, comments, labels, refs, cites (+ options), lengths, \texttt, \verb, \url, \href target, tabular spec,
    # figure options, \linewidth factors, \bibliography and everything after \end{document} are masked
    assert _tex_tokens(TEX_SAMPLE) == ["0.86", "0.57", "0.86", "0.0045", "9000"]


def test_tex_percent_and_escapes() -> None:
    toks = crn.extract_numbers(r"\begin{document}" "\n" r"a 86\% b 0.86\,\% c 50~\% d 7 \% e 1500\_split" "\n",
                               tex=True)
    assert [(t.text, t.percent) for t in toks] == [("86", True), ("0.86", True), ("50", True), ("7", True)]
    # without \begin{document} the whole text is body; ~ is a space, so "Table~2" is a table reference
    assert _tex_tokens("Table~2 and Fig.~3 show 0.42 on Oct~27, 2026") == ["0.42"]


def test_tex_comment_needs_unescaped_percent() -> None:
    assert _tex_tokens(r"0.25\% here % 0.75 hidden" "\n" r"\\% 0.5 hidden after a line break" "\n") == ["0.25"]
    assert crn.mask_tex_comments("a % b\n" r"\verb|%| c 0.1" "\n") == "a    \n" + " " * 8 + " c 0.1\n"


def test_tex_verbatim_env_and_texttt_nested_braces() -> None:
    text = r"\begin{verbatim}" "\n0.11 % not a comment\n" r"\end{verbatim}" "\n" r"\texttt{f{0.22}} 0.33" "\n"
    assert _tex_tokens(text) == ["0.33"]


def test_tex_const_macro_masked_like_texttt() -> None:
    # \const{...} prints a non-result constant in the normal font; the checker masks it exactly like \texttt{...}
    text = (r"\begin{document}" "\n" r"p(yes) = \const{0.5}, \const{95\%} CIs on \const{448$\times$448}, "
            r"$p=\const{0.25}$ \const{f{0.22}} 0.33 \texttt{0.44} 0.66" "\n")
    assert _tex_tokens(text) == ["0.33", "0.66"]
    assert _tex_tokens(text.replace(r"\const", r"\texttt")) == _tex_tokens(text)
    assert len(crn.mask_tex(text)) == len(text)
    # a longer control word that starts with "const" is not the macro: its argument stays prose
    assert _tex_tokens(r"\constant{0.77} 0.88") == ["0.77", "0.88"]


def test_tex_placeholders_outside_comments() -> None:
    text = r"\begin{document}" "\nx [PENDING: llava] % [PENDING: hidden]\n"
    assert [p.text for p in crn.find_placeholders(text, tex=True)] == ["[PENDING: llava]"]


def test_markdown_unchanged_by_tex_rules() -> None:
    assert _tokens(r"a `0.5` b \label{x} 0.75 % 0.25" "\n") == ["0.75", "0.25"]  # Markdown: \label and % are prose


def test_cli_tex_flags_unregistered_number(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    res = tmp_path / "RESULTS.md"
    res.write_text(RESULTS_MD, encoding="utf-8")
    src = tmp_path / "main.tex"
    src.write_text(TEX_SAMPLE, encoding="utf-8")
    rc = crn.main(["--src", str(src), "--results", str(res)])
    out = capsys.readouterr().out
    assert rc == 1
    assert out.count("UNMATCHED") == 2  # 0.57 and 0.0045; 0.86 rounds 0.8598..., 9000 is registered
    assert f"UNMATCHED {src.as_posix()}:7:9: 0.57" in out and "0.0045" in out
