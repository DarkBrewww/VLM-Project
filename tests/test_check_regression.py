"""scripts/check_regression.py on a slice of the real smoke CSV plus a synthetic run (PLAN Phase 0 acceptance, H10).

The reference fixture is the first N_SLICE_Q questions of smoke_test/results/smoke_qwen25vl3b.csv, copied into
tmp_path. The synthetic run copies those rows (with_image renamed to original, a `benchmark` column added, p_yes
moved by <= 3e-4) next to a fake rows.meta.json built from the script's META_FIELDS, so aligning those key paths
with scripts/run_pope.py keeps these tests valid. No model, no GPU, no network.
"""

from __future__ import annotations

import copy
import csv
import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest

from vlmhall.io import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "check_regression.py"
SMOKE_CSV = PROJECT_ROOT / "smoke_test" / "results" / "smoke_qwen25vl3b.csv"
N_Q = 5  # --limit in these tests
N_SLICE_Q = 6  # questions copied into the reference fixture (one more than the limit)
FAST_IMAGE_S, FAST_TEXT_S = 0.2, 0.05


def load_cli() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_regression", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cli() -> ModuleType:
    return load_cli()


def smoke_slice(n_questions: int) -> tuple[list[str], list[dict[str, str]]]:
    """Header and rows of the first `n_questions` (split, question_id) of the smoke CSV, in file order."""
    rows: list[dict[str, str]] = []
    seen: list[tuple[str, str]] = []
    with SMOKE_CSV.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            q = (r["split"], r["question_id"])
            if q not in seen:
                if len(seen) == n_questions:
                    break
                seen.append(q)
            rows.append(r)
        return list(reader.fieldnames or []), rows


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def set_path(d: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    for key in path[:-1]:
        d = d.setdefault(key, {})
    d[path[-1]] = value


def fake_meta(cli: ModuleType, image_s: float = FAST_IMAGE_S, text_s: float = FAST_TEXT_S) -> dict[str, Any]:
    values = {"gpu_name": "Fake GPU 12GB", "vram_total_gib": 11.94, "vram_free_gib": 10.5, "device": "cuda",
              "image_forward_mean_s": image_s, "text_forward_mean_s": text_s}
    assert set(values) == set(cli.META_FIELDS)
    meta: dict[str, Any] = {"model": "qwen", "dtype": "float16"}
    for name, path in cli.META_FIELDS.items():
        set_path(meta, tuple(path), values[name])
    return meta


def nudge(p: float, i: int) -> float:
    """Move p by 1e-4..3e-4 away from 0.5 (kept in [0, 1]); the answer side never changes."""
    d = 1e-4 * (1 + i % 3)
    return min(1.0, p + d) if p > 0.5 else max(0.0, p - d)


class Case:
    """Reference slice + synthetic run + meta in tmp_path; edit .rows / .meta, then call .check()."""

    def __init__(self, root: Path, cli: ModuleType) -> None:
        self.cli = cli
        self.fields, self.ref_rows = smoke_slice(N_SLICE_Q)
        self.ref_path = root / "ref" / "smoke_slice.csv"
        write_csv(self.ref_path, self.fields, self.ref_rows)
        self.run_path = root / "run" / "rows.csv"
        self.meta_path = root / "run" / "rows.meta.json"
        self.out = root / "run" / "regression.json"
        self.rows: list[dict[str, Any]] = []
        for i, r in enumerate(self.ref_rows):
            row = {"benchmark": "pope", **r}
            row["condition"] = "original" if r["condition"] == "with_image" else r["condition"]
            row["p_yes"] = repr(nudge(float(r["p_yes"]), i))
            self.rows.append(row)
        self.meta: dict[str, Any] | None = fake_meta(cli)

    def row(self, question_index: int, condition: str) -> dict[str, Any]:
        qid = self.ref_rows[2 * question_index]["question_id"]
        return next(r for r in self.rows if r["question_id"] == qid and r["condition"] == condition)

    def check(self, *extra: str) -> tuple[int, dict[str, Any]]:
        write_csv(self.run_path, ["benchmark", *self.fields], self.rows)
        if self.meta is not None:
            self.meta_path.write_text(json.dumps(self.meta), encoding="utf-8")
        elif self.meta_path.exists():
            self.meta_path.unlink()
        code = self.cli.main(["--run", str(self.run_path), "--reference", str(self.ref_path), "--limit", str(N_Q),
                              "--out", str(self.out), *extra])
        return code, json.loads(self.out.read_text(encoding="utf-8"))


@pytest.fixture
def case(tmp_path: Path, cli: ModuleType) -> Case:
    return Case(tmp_path, cli)


def expected_diffs(case: Case, condition: str) -> list[float]:
    qids = [r["question_id"] for r in case.ref_rows[: 2 * N_Q : 2]]
    out = []
    for qi, qid in enumerate(qids):
        ref = next(r for r in case.ref_rows if r["question_id"] == qid
                   and case.cli.canonical_condition(r["condition"]) == condition)
        out.append(abs(float(case.row(qi, condition)["p_yes"]) - float(ref["p_yes"])))
    return out


# --------------------------------------------------------------------------- fixture sanity

def test_fixture_slice_is_the_smoke_csv_start(case: Case) -> None:
    assert len(case.ref_rows) == 2 * N_SLICE_Q
    assert [r["condition"] for r in case.ref_rows[:2]] == ["with_image", "no_image"]
    assert {"question_id", "image_id", "split", "condition", "p_yes", "pred_answer"} <= set(case.fields)


# --------------------------------------------------------------------------- pass

def test_pass_writes_full_report(case: Case, capsys: pytest.CaptureFixture) -> None:
    # rows the check must ignore: question N_SLICE_Q (beyond --limit) far off, and the same question_id in
    # another split with the opposite answer (keys are (split, question_id, condition), SPEC §0).
    for cond in ("original", "no_image"):
        r = case.row(N_SLICE_Q - 1, cond)
        r["p_yes"], r["pred_answer"] = repr(1.0 - float(r["p_yes"])), "yes" if r["pred_answer"] == "no" else "no"
    other_split = {**case.row(0, "original"), "split": "random", "p_yes": "0.99", "pred_answer": "yes"}
    case.rows.append(other_split)

    code, rep = case.check()
    assert code == 0, rep["failures"]
    assert rep["pass"] is True and rep["failures"] == [] and all(rep["checks"].values())
    assert rep["n_reference_questions"] == N_Q and rep["n_pairs"] == 2 * N_Q
    assert list(rep["conditions"]) == ["original", "no_image"]
    for cond, s in rep["conditions"].items():
        diffs = expected_diffs(case, cond)
        assert s["n_pairs"] == s["n_expected"] == N_Q and s["n_missing"] == 0 and s["pass"] is True
        assert s["max_abs_p_yes_diff"] == pytest.approx(max(diffs), rel=1e-9, abs=1e-15)
        assert s["mean_abs_p_yes_diff"] == pytest.approx(sum(diffs) / N_Q, rel=1e-9, abs=1e-15)
        assert s["n_answer_agree"] == N_Q and s["answer_agreement"] == 1.0
    assert rep["overall"]["max_abs_p_yes_diff"] <= 3e-4 + 1e-12
    assert rep["missing_pairs"] == [] and rep["failing_pairs"] == []

    rm = rep["run_meta"]
    assert rm["gpu_name"] == "Fake GPU 12GB" and rm["vram_total_gib"] == 11.94 and rm["vram_free_gib"] == 10.5
    assert rm["image_forward_mean_s"] == FAST_IMAGE_S and rm["text_forward_mean_s"] == FAST_TEXT_S
    assert rm["missing_keys"] == []
    assert rep["h10"] == {"image_forward_mean_s": FAST_IMAGE_S, "max_s": 0.5, "pass": True}
    assert rep["params"]["tol"] == 1e-3 and rep["params"]["limit"] == N_Q

    # provenance: command, input hashes, checker environment
    assert rep["command"].startswith("scripts/check_regression.py --run ") and "--limit 5" in rep["command"]
    assert rep["inputs"]["run"]["sha256"] == sha256_file(case.run_path)
    assert rep["inputs"]["reference"]["sha256"] == sha256_file(case.ref_path)
    assert rep["inputs"]["run_meta"]["sha256"] == sha256_file(case.meta_path)
    assert "env" in rep and "written_at_utc" in rep
    assert "PASS" in capsys.readouterr().out


def test_defaults_use_the_real_smoke_csv(case: Case, cli: ModuleType) -> None:
    args = cli.parse_args(["--run", "x/rows.csv"])
    assert (args.reference, args.limit, args.tol, args.max_s, args.out) == (
        "smoke_test/results/smoke_qwen25vl3b.csv", 20, 1e-3, 0.5, None)
    write_csv(case.run_path, ["benchmark", *case.fields], case.rows)
    case.meta_path.write_text(json.dumps(case.meta), encoding="utf-8")
    assert cli.main(["--run", str(case.run_path), "--limit", str(N_Q)]) == 0  # --out defaults next to --run
    rep = json.loads((case.run_path.parent / "regression.json").read_text(encoding="utf-8"))
    assert rep["inputs"]["reference"] == {"path": "smoke_test/results/smoke_qwen25vl3b.csv",
                                          "sha256": sha256_file(SMOKE_CSV)}
    assert rep["n_pairs"] == 2 * N_Q and rep["pass"] is True


# --------------------------------------------------------------------------- failures

def test_p_yes_beyond_tolerance_fails(case: Case) -> None:
    qi = next(i for i in range(N_Q) if abs(float(case.row(i, "original")["p_yes"]) - 0.5) > 0.01)
    r = case.row(qi, "original")
    p = float(r["p_yes"])
    r["p_yes"] = repr(p + 2e-3 if p < 0.5 else p - 2e-3)  # 2e-3 toward 0.5: same answer, diff > 1e-3
    code, rep = case.check()
    assert code == 1 and rep["pass"] is False
    assert rep["checks"]["p_yes_within_tol"] is False and rep["checks"]["answers_agree"] is True
    assert rep["conditions"]["original"]["pass"] is False and rep["conditions"]["no_image"]["pass"] is True
    assert rep["conditions"]["original"]["max_abs_p_yes_diff"] > 1e-3
    assert rep["conditions"]["original"]["n_within_tol"] == N_Q - 1
    [bad] = rep["failing_pairs"]
    assert (bad["question_id"], bad["condition"]) == (r["question_id"], "original")
    assert bad["reasons"] == ["p_yes diff > tol"]
    # a looser --tol accepts the same run
    assert case.check("--tol", "3e-3")[0] == 0


def test_answer_mismatch_fails(case: Case) -> None:
    r = case.row(1, "no_image")
    r["pred_answer"] = "no" if r["pred_answer"] == "yes" else "yes"  # p_yes untouched
    code, rep = case.check()
    assert code == 1 and rep["pass"] is False
    assert rep["checks"]["answers_agree"] is False and rep["checks"]["p_yes_within_tol"] is True
    assert rep["overall"]["n_answer_agree"] == 2 * N_Q - 1
    assert rep["conditions"]["no_image"]["answer_agreement"] == pytest.approx((N_Q - 1) / N_Q)
    assert [p["reasons"] for p in rep["failing_pairs"]] == [["answer mismatch"]]


def test_missing_pair_fails(case: Case) -> None:
    gone = case.row(2, "no_image")
    case.rows.remove(gone)
    code, rep = case.check()
    assert code == 1 and rep["pass"] is False and rep["checks"]["pairs_complete"] is False
    assert rep["n_pairs"] == 2 * N_Q - 1 and rep["overall"]["n_missing"] == 1
    assert rep["conditions"]["no_image"]["n_pairs"] == N_Q - 1 and rep["conditions"]["original"]["pass"] is True
    assert rep["missing_pairs"] == [{"split": gone["split"], "question_id": gone["question_id"],
                                     "condition": "no_image"}]


def test_slow_image_forward_fails_h10(case: Case) -> None:
    assert case.meta is not None
    set_path(case.meta, tuple(case.cli.META_FIELDS["image_forward_mean_s"]), 0.8)
    code, rep = case.check()
    assert code == 1 and rep["pass"] is False
    assert rep["checks"]["regression_pass"] is True and rep["checks"]["h10_pass"] is False
    assert rep["h10"] == {"image_forward_mean_s": 0.8, "max_s": 0.5, "pass": False}
    assert any(f.startswith("H10") for f in rep["failures"])
    assert case.check("--max-s", "1.0")[0] == 0


def test_non_finite_p_yes_fails(case: Case) -> None:
    case.row(0, "no_image")["p_yes"] = "nan"
    code, rep = case.check()
    assert code == 1 and rep["checks"]["p_yes_finite"] is False and rep["checks"]["p_yes_within_tol"] is False
    [bad] = rep["failing_pairs"]
    assert bad["p_yes_run"] is None and bad["reasons"] == ["non-finite p_yes"]


def test_missing_meta_or_meta_key_fails(case: Case) -> None:
    good = copy.deepcopy(case.meta)
    case.meta = None
    code, rep = case.check()
    assert code == 1 and rep["checks"]["meta_complete"] is False and rep["checks"]["h10_pass"] is False
    assert any("meta.json not found" in f for f in rep["failures"]) and rep["inputs"]["run_meta"]["sha256"] is None

    case.meta = good
    path = tuple(case.cli.META_FIELDS["text_forward_mean_s"])
    node = case.meta
    for key in path[:-1]:
        node = node[key]
    del node[path[-1]]
    code, rep = case.check()
    assert code == 1 and rep["run_meta"]["missing_keys"] == [".".join(path)]
    assert rep["checks"]["h10_pass"] is True and rep["checks"]["regression_pass"] is True


def test_missing_run_file_and_short_reference_fail(case: Case, cli: ModuleType) -> None:
    case.meta_path.parent.mkdir(parents=True, exist_ok=True)
    code = cli.main(["--run", str(case.run_path), "--reference", str(case.ref_path), "--out", str(case.out)])
    rep = json.loads(case.out.read_text(encoding="utf-8"))
    assert code == 1 and any("run file not found" in f for f in rep["failures"]) and rep["n_pairs"] == 0
    code, rep = case.check("--limit", str(N_SLICE_Q + 1))  # the slice has only N_SLICE_Q questions
    assert code == 1 and rep["checks"]["reference_has_limit_questions"] is False


# --------------------------------------------------------------------------- with_image -> original

def test_with_image_maps_to_original(case: Case, cli: ModuleType) -> None:
    assert cli.canonical_condition("with_image") == "original"
    assert cli.canonical_condition(" no_image ") == "no_image"
    # a run that kept the smoke name joins too; the report uses the SPEC R1.1 name
    for r in case.rows:
        if r["condition"] == "original":
            r["condition"] = "with_image"
    code, rep = case.check()
    assert code == 0 and list(rep["conditions"]) == ["original", "no_image"]
    assert rep["params"]["condition_aliases"] == {"with_image": "original"}
    # an unmapped name does not join: every image pair is missing
    for r in case.rows:
        if r["condition"] == "with_image":
            r["condition"] = "image"
    code, rep = case.check()
    assert code == 1 and rep["conditions"]["original"]["n_pairs"] == 0


# --------------------------------------------------------------------------- pure helpers

def _frame(rows: list[tuple[str, str, str, float, str]], benchmark: list[str] | None = None) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["split", "question_id", "condition", "p_yes", "pred_answer"]).astype(str)
    if benchmark is not None:
        df.insert(0, "benchmark", benchmark)
    return df


def test_first_questions_keeps_order_and_keys_by_split(cli: ModuleType) -> None:
    ref = _frame([("adversarial", "7", "with_image", 0.1, "no"), ("adversarial", "7", "no_image", 0.6, "yes"),
                  ("random", "7", "with_image", 0.9, "yes"), ("adversarial", "3", "with_image", 0.2, "no"),
                  ("random", "7", "no_image", 0.7, "yes"), ("adversarial", "1", "with_image", 0.3, "no")])
    rows, n = cli.first_questions(ref, 2)
    assert n == 4  # (adversarial,7), (random,7), (adversarial,3), (adversarial,1)
    assert list(zip(rows["split"], rows["question_id"], rows["condition"], strict=True)) == [
        ("adversarial", "7", "original"), ("adversarial", "7", "no_image"), ("random", "7", "original"),
        ("random", "7", "no_image")]
    assert rows["p_yes"].dtype.kind == "f"


def test_prepare_run_filters_benchmark_and_rejects_duplicate_keys(cli: ModuleType) -> None:
    run = _frame([("adversarial", "7", "original", 0.1, "No "), ("adversarial", "7", "original", 0.9, "yes")],
                 benchmark=["pope", "amber"])
    out = cli.prepare_run(run)
    assert len(out) == 1 and out.loc[0, "p_yes"] == pytest.approx(0.1) and out.loc[0, "pred_answer"] == "no"
    with pytest.raises(ValueError, match="duplicate"):
        cli.prepare_run(run.assign(benchmark="pope"))
    with pytest.raises(ValueError, match="no column"):
        cli.prepare_run(run.drop(columns=["pred_answer"]))


def test_compare_on_tiny_frames(cli: ModuleType) -> None:
    ref, _ = cli.first_questions(_frame([("a", "1", "with_image", 0.25, "no"), ("a", "1", "no_image", 0.75, "yes")]), 1)
    run = cli.prepare_run(_frame([("a", "1", "original", 0.2505, "no"), ("a", "1", "no_image", 0.7, "yes")]))
    res = cli.compare(ref, run, tol=1e-3)
    assert res["conditions"]["original"]["pass"] is True
    assert res["conditions"]["no_image"]["pass"] is False
    assert res["conditions"]["no_image"]["max_abs_p_yes_diff"] == pytest.approx(0.05)
    assert res["overall"]["n_pairs"] == 2 and res["overall"]["mean_abs_p_yes_diff"] == pytest.approx(0.02525)


def test_read_meta_fields_and_h10(cli: ModuleType) -> None:
    fields = {"gpu": ("env", "gpu_name"), "img": ("timing", "image", "mean_s")}
    values, missing = cli.read_meta_fields({"env": {"gpu_name": None}, "timing": {}}, fields)
    assert values == {"gpu": None, "img": None} and missing == ["timing.image.mean_s"]  # present null is not missing
    assert cli.h10_pass(0.5, 0.5) and cli.h10_pass("0.3", 0.5)
    assert not cli.h10_pass(0.51, 0.5) and not cli.h10_pass(None, 0.5) and not cli.h10_pass(math.nan, 0.5)
    assert cli.meta_path_for(Path("results/qwen/x/rows.csv")) == Path("results/qwen/x/rows.meta.json")
