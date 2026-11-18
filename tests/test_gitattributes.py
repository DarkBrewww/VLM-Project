"""Line endings of sha-pinned text files (.gitattributes; SPEC I3, D5; Phase 4 R19/R21 snapshot incident).

A tracked text file whose sha256 the code pins (a 64-hex literal in vlmhall/ or scripts/) must be `-text` in
.gitattributes. Otherwise a checkout with core.autocrlf=true writes CRLF endings and the sha256 check refuses the
file (external/chair_synonyms.txt in the R19 LIMIT check). Pieces:
- a small reader of the root .gitattributes (git's attribute matching for files; pure, tiny fixtures);
- the pinned-file scan: tracked files whose sha256, as stored or with CRLF -> LF, equals a pinned literal; binary
  files (a NUL byte in the first 8000 bytes, git's check) are skipped because git never converts them;
- the same answer from `git check-attr` on this repo (read-only git; skipped outside a git checkout).
"""

import hashlib
import os
import re
import shutil
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path

import pytest

CODE_DIRS: tuple[str, ...] = ("vlmhall", "scripts")
HEX64 = re.compile(r"(?<![0-9A-Fa-f])[0-9a-f]{64}(?![0-9A-Fa-f])")
BINARY_SNIFF_BYTES = 8000  # git's binary check: a NUL byte in the first 8000 bytes
MACROS: dict[str, dict[str, bool]] = {"binary": {"diff": False, "merge": False, "text": False}}  # git built-in
# The incident file: the scan must find it (guards against a scan that silently finds nothing).
KNOWN_PINNED: tuple[str, ...] = ("external/chair_synonyms.txt",)

AttrValue = bool | str | None  # True set, False unset, None unspecified, str a value
Rules = list[tuple[str, dict[str, AttrValue]]]


# --------------------------------------------------------------------------- pinned-file scan (pure)
def pinned_hashes(texts: Iterable[str]) -> set[str]:
    """Every standalone lowercase 64-hex literal (a sha256 hexdigest) in `texts`."""
    return {h for t in texts for h in HEX64.findall(t)}


def code_texts(root: Path, dirs: Sequence[str] = CODE_DIRS) -> list[str]:
    """The text of every .py file under `dirs` of `root` (caches skipped)."""
    paths = sorted(p for d in dirs for p in (root / d).rglob("*.py") if "__pycache__" not in p.parts)
    return [p.read_text(encoding="utf-8") for p in paths]


def is_binary(data: bytes) -> bool:
    return b"\0" in data[:BINARY_SNIFF_BYTES]


def content_hashes(data: bytes) -> set[str]:
    """sha256 of the bytes as stored and with CRLF -> LF (finds a pinned file in a checkout that converted it)."""
    return {hashlib.sha256(data).hexdigest(), hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()}


def pinned_text_files(root: Path, files: Iterable[str], hashes: set[str]) -> list[str]:
    """The text files among `files` (paths relative to `root`, forward slashes) whose sha256 is in `hashes`."""
    out: list[str] = []
    for rel in files:
        path = root / rel
        if not path.is_file():
            continue
        data = path.read_bytes()
        if not is_binary(data) and content_hashes(data) & hashes:
            out.append(rel)
    return sorted(out)


# --------------------------------------------------------------------------- .gitattributes reader (pure)
def parse_gitattributes(text: str) -> Rules:
    """(pattern, {attribute: state}) per line, in file order. Raises ValueError on what this reader does not
    handle (quoted patterns, [attr] macro definitions, negative patterns), so it never misreads silently."""
    rules: Rules = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith('"') or line.startswith("[attr]") or line.startswith("!"):
            raise ValueError(f".gitattributes line {number} is not supported by this reader: {raw!r}")
        pattern, *tokens = line.split()
        attrs: dict[str, AttrValue] = {}
        for tok in tokens:
            if tok in MACROS:
                attrs[tok] = True
                attrs.update(MACROS[tok])
            elif tok.startswith("-"):
                attrs[tok[1:]] = False
            elif tok.startswith("!"):
                attrs[tok[1:]] = None
            elif "=" in tok:
                key, value = tok.split("=", 1)
                attrs[key] = value
            else:
                attrs[tok] = True
        rules.append((pattern, attrs))
    return rules


def _bracket(body: str) -> str:
    neg = body[:1] in ("!", "^")
    if neg:
        body = body[1:]
    if "[:" in body:
        raise ValueError(f"character classes are not supported by this reader: [{body}]")
    chars = "".join(c if c == "-" else re.escape(c) for c in body)
    return f"[^/{chars}]" if neg else f"[{chars}]"


def _translate(pattern: str) -> str:
    """wildmatch with WM_PATHNAME as a regex: * and ? never cross '/', '**/' = zero or more directories, a
    trailing '/**' = everything inside; other runs of '*' act as '*'."""
    out: list[str] = []
    i, n = 0, len(pattern)
    while i < n:
        c = pattern[i]
        if c == "*":
            j = i
            while j < n and pattern[j] == "*":
                j += 1
            if j - i >= 2 and (i == 0 or pattern[i - 1] == "/") and (j == n or pattern[j] == "/"):
                if j == n:
                    out.append(".*")
                else:
                    out.append("(?:.*/)?")
                    j += 1  # the '/' after '**' belongs to the group
            else:
                out.append("[^/]*")
            i = j
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            if j < n and pattern[j] in "!^":
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:  # no closing bracket: a literal '['
                out.append(re.escape(c))
                i += 1
            else:
                out.append(_bracket(pattern[i + 1:j]))
                i = j + 1
        elif c == "\\" and i + 1 < n:
            out.append(re.escape(pattern[i + 1]))
            i += 2
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out)


def pattern_matches(pattern: str, path: str) -> bool:
    """Whether a root .gitattributes `pattern` matches the file `path` (relative, forward slashes). A pattern
    without '/' matches the basename at any depth; one with '/' is anchored at the root; a pattern ending in '/'
    names a directory and never matches a file (gitattributes patterns do not recurse into directories)."""
    if pattern.endswith("/"):
        return False
    anchored = "/" in pattern
    pat = pattern[1:] if pattern.startswith("/") else pattern
    target = path if anchored else path.rsplit("/", 1)[-1]
    return re.fullmatch(_translate(pat), target) is not None


def attribute_state(rules: Rules, path: str, attr: str = "text") -> AttrValue:
    """State of `attr` for `path`: the last matching line that names it wins; None when no line does."""
    state: AttrValue = None
    for pattern, attrs in rules:
        if attr in attrs and pattern_matches(pattern, path):
            state = attrs[attr]
    return state


def uncovered_pinned_files(root: Path, files: Iterable[str], hashes: set[str], attributes: str) -> list[str]:
    """Pinned text files whose `text` attribute is not unset under the .gitattributes text `attributes`."""
    rules = parse_gitattributes(attributes)
    return [f for f in pinned_text_files(root, files, hashes) if attribute_state(rules, f) is not False]


# --------------------------------------------------------------------------- read-only git helpers
def _git(root: Path, args: Sequence[str], stdin: bytes | None = None) -> bytes | None:
    """stdout of a read-only git command in `root`, or None without git or outside a git checkout."""
    if shutil.which("git") is None:
        return None
    env = {**os.environ, "GIT_ATTR_NOSYSTEM": "1"}  # only the repo's .gitattributes, not the system file
    proc = subprocess.run(["git", "-c", f"core.attributesFile={(root / '.no-global-attributes').as_posix()}",
                           *args], cwd=root, input=stdin, capture_output=True, env=env, check=False, timeout=60)
    return proc.stdout if proc.returncode == 0 else None


def git_tracked_files(root: Path) -> list[str] | None:
    out = _git(root, ["ls-files", "-z"])
    return None if out is None else [p for p in out.decode("utf-8").split("\0") if p]


def git_text_states(root: Path, paths: Sequence[str]) -> dict[str, AttrValue]:
    """`git check-attr text` for `paths`: set -> True, unset -> False, unspecified -> None, else the value."""
    out = _git(root, ["check-attr", "-z", "--stdin", "text"], stdin="".join(f"{p}\0" for p in paths).encode())
    assert out is not None, "git check-attr failed"
    parts = out.decode("utf-8").split("\0")
    states: dict[str, AttrValue] = {}
    for k in range(0, len(parts) - 2, 3):
        path, info = parts[k], parts[k + 2]
        states[path] = {"set": True, "unset": False, "unspecified": None}.get(info, info)
    return states


@pytest.fixture(scope="module")
def tracked(project_root: Path) -> list[str]:
    files = git_tracked_files(project_root)
    if files is None:
        pytest.skip("not a git checkout (or git is not installed): .gitattributes has no effect here")
    return files


# --------------------------------------------------------------------------- tests: pure logic
def test_pinned_hashes_takes_standalone_sha256_hexdigests() -> None:
    sha = hashlib.sha256(b"x").hexdigest()
    text = (f'A = "{sha}"\nB = "{"0" * 40}"\nC = "{"a" * 65}"\nD = "{sha.upper()}"\n'
            f'E = "{sha[:30]}"\n"{sha[30:]}"\n')
    assert pinned_hashes([text]) == {sha}


def test_content_hashes_include_the_lf_form_of_a_crlf_file() -> None:
    lf, crlf = b"person, man\nbike\n", b"person, man\r\nbike\r\n"
    assert hashlib.sha256(lf).hexdigest() in content_hashes(crlf)
    assert content_hashes(lf) == {hashlib.sha256(lf).hexdigest()}


def test_parse_gitattributes_states() -> None:
    text = "# comment\n\n*.csv -text\n*.sh text eol=lf\n*.png binary\n*.md !text\n"
    assert parse_gitattributes(text) == [
        ("*.csv", {"text": False}),
        ("*.sh", {"text": True, "eol": "lf"}),
        ("*.png", {"binary": True, "diff": False, "merge": False, "text": False}),
        ("*.md", {"text": None}),
    ]


@pytest.mark.parametrize("line", ['"a b.txt" -text', "[attr]noeol -text", "!*.txt text"])
def test_parse_gitattributes_refuses_unsupported_lines(line: str) -> None:
    with pytest.raises(ValueError, match="not supported"):
        parse_gitattributes(line + "\n")


@pytest.mark.parametrize(("pattern", "path", "expected"), [
    ("*.csv", "a/b/c.csv", True),
    ("*.csv", "a/b/c.csvx", False),
    ("top.txt", "a/top.txt", True),
    ("/top.txt", "top.txt", True),
    ("/top.txt", "a/top.txt", False),
    ("external/chair_synonyms.txt", "external/chair_synonyms.txt", True),
    ("external/chair_synonyms.txt", "x/external/chair_synonyms.txt", False),
    ("external/chair_synonyms.txt", "external/chair_synonyms.txt.bak", False),
    ("manifests/**", "manifests/x.csv", True),
    ("manifests/**", "manifests/a/b.json", True),
    ("manifests/**", "sub/manifests/x.csv", False),
    ("**/x.txt", "x.txt", True),
    ("**/x.txt", "a/b/x.txt", True),
    ("a/**/b.txt", "a/b.txt", True),
    ("a/**/b.txt", "a/x/y/b.txt", True),
    ("a/**/b.txt", "c/a/b.txt", False),
    ("a/*.txt", "a/b/c.txt", False),
    ("results/", "results/x.csv", False),
    ("file?.txt", "file1.txt", True),
    ("file?.txt", "file10.txt", False),
    ("*.[ch]", "src/a.c", True),
    ("*.[!ch]", "src/a.c", False),
    ("*.[!ch]", "src/a.o", True),
])
def test_pattern_matches(pattern: str, path: str, expected: bool) -> None:
    assert pattern_matches(pattern, path) is expected


def test_attribute_state_last_matching_line_wins() -> None:
    rules = parse_gitattributes("*.txt -text\nkeep.txt text\n*.md -text\n*.md !text\n*.bin binary\n*.sh eol=lf\n")
    assert attribute_state(rules, "a/other.txt") is False
    assert attribute_state(rules, "a/keep.txt") is True
    assert attribute_state(rules, "a.md") is None
    assert attribute_state(rules, "a.bin") is False
    assert attribute_state(rules, "run.sh") is None  # the line does not name text
    assert attribute_state(rules, "a.py") is None


# --------------------------------------------------------------------------- tests: the guard on a fixture tree
COVERED_BEFORE_P5_7 = "*.csv -text\n*.json -text\nmanifests/** -text\nresults/** -text\n*.sh text eol=lf\n"


def _fixture_tree(root: Path) -> tuple[list[str], set[str]]:
    """A tiny repo tree: a pinned .txt (checked out with CRLF), a pinned csv (covered by *.csv), a pinned binary
    file, an unpinned .txt, and code that pins the LF form of the three pinned files."""
    synonyms_lf = b"person, girl, boy, man\nbicycle, bike\n"
    files = {"external/chair_synonyms.txt": synonyms_lf.replace(b"\n", b"\r\n"),
             "external/published.csv": b"model,acc\nq,1\n",
             "external/blob.bin": b"\0\1\2pinned",
             "notes/free.txt": b"not pinned\n"}
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    pins = [hashlib.sha256(d).hexdigest() for d in (synonyms_lf, files["external/published.csv"],
                                                    files["external/blob.bin"])]
    code = root / "vlmhall" / "pins.py"
    code.parent.mkdir(parents=True)
    code.write_text("".join(f'PIN_{k} = "{h}"\n' for k, h in enumerate(pins)), encoding="utf-8")
    return sorted(files), pinned_hashes(code_texts(root))


def test_fixture_finds_the_pinned_text_files(tmp_path: Path) -> None:
    files, hashes = _fixture_tree(tmp_path)
    assert pinned_text_files(tmp_path, files, hashes) == ["external/chair_synonyms.txt", "external/published.csv"]


def test_fixture_without_the_entry_fails(tmp_path: Path) -> None:
    files, hashes = _fixture_tree(tmp_path)
    assert uncovered_pinned_files(tmp_path, files, hashes, COVERED_BEFORE_P5_7) == ["external/chair_synonyms.txt"]
    # a later line that turns text back on undoes the entry
    undone = COVERED_BEFORE_P5_7 + "external/chair_synonyms.txt -text\n*.txt text\n"
    assert uncovered_pinned_files(tmp_path, files, hashes, undone) == ["external/chair_synonyms.txt"]


def test_fixture_with_the_entry_passes(tmp_path: Path) -> None:
    files, hashes = _fixture_tree(tmp_path)
    fixed = COVERED_BEFORE_P5_7 + "external/chair_synonyms.txt -text\n"
    assert uncovered_pinned_files(tmp_path, files, hashes, fixed) == []


# --------------------------------------------------------------------------- tests: this repo
def test_repo_sha_pinned_text_files_are_minus_text(project_root: Path, tracked: list[str]) -> None:
    hashes = pinned_hashes(code_texts(project_root))
    pinned = pinned_text_files(project_root, tracked, hashes)
    missing_known = sorted(set(KNOWN_PINNED) - set(pinned))
    assert not missing_known, f"the scan no longer finds {missing_known}; check the scan before trusting it"
    attributes = (project_root / ".gitattributes").read_text(encoding="utf-8")
    uncovered = uncovered_pinned_files(project_root, tracked, hashes, attributes)
    assert uncovered == [], f"sha-pinned text files without a -text entry in .gitattributes: {uncovered}"
    git_states = git_text_states(project_root, pinned)
    assert {p: git_states.get(p) for p in pinned} == dict.fromkeys(pinned, False), (
        "git check-attr does not show text: unset for every sha-pinned text file")


def test_reader_agrees_with_git_check_attr(project_root: Path, tracked: list[str]) -> None:
    rules = parse_gitattributes((project_root / ".gitattributes").read_text(encoding="utf-8"))
    git_states = git_text_states(project_root, tracked)
    disagree = {p: (attribute_state(rules, p), git_states.get(p)) for p in tracked
                if attribute_state(rules, p) != git_states.get(p)}
    assert disagree == {}, f"reader vs git check-attr (reader, git): {dict(list(disagree.items())[:10])}"
