"""scripts/build_slides.py B9 theme: directives (Kind, Section, Footer, Callout, Flow, Columns), timing from the notes,
layout of callout / flow rows (stacked flow rows, cards linked under flow steps, cards in the text column next to
pictures, cards on the title slide) and text-only slides, style checks, minus and model-colour typesetting, the
--no-notes build (B15) and the final deck reports/final/slides.md (B13: 6 slides, 5-7 minute recorded video). Tiny
generated images; no network or GPU."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.util import Pt

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "reports" / "final" / "slides.md"
EMU_PER_IN = 914400


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


bs = _load("build_slides")

DECK_MD = """Kind: title
Footer: Short title · `CSE 590`

# Deck title

Subtitle line

Authors

Notes:
Time: `0:20` (clock at end `0:20`)
Speaker: Ann (proposed)
title notes

---

Section: RQ1 · Reliance
# A claim with numbers

Callout: 0.168 | of the gap remains in qwen | qwen
Callout: -1.42 | VCD minus greedy

- qwen moves -0.85 points, llava -1.42 (range 0.406-0.417, CHAIR-500)
- second **bold** bullet with `0.5`

Notes:
Time: `1:10` (clock at end `1:30`)
Speaker: Bo (proposed)
Plain **notes** with `0:30` and *italic*.

---

Section: Method
# Flow slide

Flow: Image + question -> Model -> Yes/no logits

- one bullet

![w](figures/wide.png)

Notes:
Time: 0:30 (clock at end 2:00)
Speaker: Bo (proposed)
"""


def _png(path: Path, size: tuple[int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (90, 120, 200)).save(path)
    return path


@pytest.fixture()
def deck(tmp_path: Path) -> Path:
    _png(tmp_path / "figures" / "wide.png", (800, 400))
    src = tmp_path / "deck" / "slides.md"
    src.parent.mkdir()
    src.write_text(DECK_MD, encoding="utf-8")
    return src


# ------------------------------------------------------------------------------------------------- parsing

def test_directives_set_kind_section_footer_callouts_and_flow() -> None:
    title, claim, flow = bs.parse_slides(DECK_MD)
    assert title.kind == "title" and title.is_title_slide and title.footer == "Short title · `CSE 590`"
    assert [b.text for b in title.blocks] == ["Subtitle line", "Authors"]  # directives are not body text
    assert claim.slide_kind == "content" and claim.section == "RQ1 · Reliance" and not claim.is_title_slide
    assert claim.callouts == [bs.Callout("0.168", "of the gap remains in qwen", "qwen"),
                              bs.Callout("-1.42", "VCD minus greedy", "")]
    assert [b.kind for b in claim.blocks] == ["bullet", "bullet"]
    assert flow.flow == ["Image + question", "Model", "Yes/no logits"] and flow.images == [("figures/wide.png", 40)]
    assert bs.deck_footer([title, claim]) == "Short title · `CSE 590`"
    assert bs.deck_footer([claim]) == "A claim with numbers"  # default: the first slide's title
    assert bs.parse_flow("a → b->c", "x") == ["a", "b", "c"]


def test_automatic_kind_needs_no_directive() -> None:
    plain, bullets, cards = bs.parse_slides("# T\n\nline\n\n---\n\n# B\n\n- x\n\n---\n\n# C\n\nCallout: 1 | one\n")
    assert plain.slide_kind == "title" and bullets.slide_kind == "content" and cards.slide_kind == "content"
    forced = bs.parse_slides("Kind: content\n# T\n\nline\n")[0]
    assert forced.slide_kind == "content" and not forced.is_title_slide


@pytest.mark.parametrize(("line", "message"), [
    ("Kind: backup", "Kind 'backup' is not one of"),
    ("Callout: 0.5", "Callout needs 'value | label"),
    ("Callout: | label", "Callout needs 'value | label"),
    ("Callout: 0.5 | label | gpt", "Callout model 'gpt' is not one of"),
    ("Flow: only one step", "Flow needs at least 2"),
    ("Flow: a -> -> b", "Flow needs at least 2"),
    ("Columns: only", "Columns needs at least 2"),
    ("Columns: a | | b", "Columns needs at least 2"),
    ("Columns: a | b", "Columns has 2 headings but the Flow rows have 0 steps"),  # no Flow
])
def test_malformed_directives_raise_with_the_line(line: str, message: str) -> None:
    with pytest.raises(bs.SlideSourceError, match=message) as e:
        bs.parse_slides(f"# T\n\n{line}\n")
    assert "line 3" in str(e.value)


def test_flow_lines_stack_rows_with_column_headings() -> None:
    (s,) = bs.parse_slides("# T\nColumns: Problem | Fix | Result\nFlow: a -> b -> c\nFlow: **d:** x -> e -> f\n")
    assert s.flows == [["a", "b", "c"], ["**d:** x", "e", "f"]] and s.flow == ["a", "b", "c"]
    assert s.columns == ["Problem", "Fix", "Result"] and s.slide_kind == "content" and not s.linked
    assert bs.body_words(s) == 10  # six steps (seven words) and three headings


@pytest.mark.parametrize(("src", "message", "line"), [
    ("# T\nFlow: a -> b\nFlow: c -> d -> e\n", r"same number of steps \(2\), got 3", "line 3"),
    ("# T\nFlow: a -> b\nColumns: x | y | z\n", "Columns has 3 headings but the Flow rows have 2", "line 3"),
    ("# T\nFlow: a -> b\nColumns: x | y\nColumns: x | y\n", "at most one Columns", "line 4"),
])
def test_flow_rows_and_columns_must_line_up(src: str, message: str, line: str) -> None:
    with pytest.raises(bs.SlideSourceError, match=message) as e:
        bs.parse_slides(src)
    assert line in str(e.value)


def test_linked_needs_one_flow_row_and_one_card_per_step() -> None:
    cards = "".join(f"Callout: RQ{i} | q{i}\n" for i in (1, 2, 3))
    (linked,) = bs.parse_slides(f"# T\nFlow: a -> b -> c\n{cards}")
    assert linked.linked
    (fewer,) = bs.parse_slides("# T\nFlow: a -> b -> c\nCallout: 1 | one\n")
    (rows,) = bs.parse_slides(f"# T\nFlow: a -> b -> c\nFlow: d -> e -> f\n{cards}")
    assert not fewer.linked and not rows.linked


def test_directives_inside_code_fences_and_notes_stay_text() -> None:
    (s,) = bs.parse_slides("# T\n\n```\nSection: in code\n```\n\nNotes:\nSection: in notes\n")
    assert s.section == "" and [b.text for b in s.blocks] == ["Section: in code"] and s.notes == "Section: in notes"


# ------------------------------------------------------------------------------------------------- typesetting

@pytest.mark.parametrize(("text", "want"), [
    ("qwen -0.85, llava -1.42", "qwen −0.85, llava −1.42"),
    ("[-0.079, -0.035]", "[−0.079, −0.035]"),
    ("(-.5)", "(−.5)"),
    ("-2.80 to -3.89", "−2.80 to −3.89"),
    ("0.406-0.417", "0.406-0.417"),  # a range keeps its hyphen
    ("CHAIR-500, LLaVA-1.5-7B, yes-no, a - b, p(gt)-0.5", "CHAIR-500, LLaVA-1.5-7B, yes-no, a - b, p(gt)-0.5"),
])
def test_typeset_minus_only_replaces_signs(text: str, want: str) -> None:
    assert bs.typeset_minus(text) == want


def test_model_runs_and_notes_text() -> None:
    assert bs.model_runs("qwen and llava, not qwenX or Qwen2.5") == [
        ("qwen", "qwen"), (" and ", ""), ("llava", "llava"), (", not qwenX or Qwen2.5", "")]
    assert bs.notes_text("Time: `0:20` (clock at end `0:20`)\n**Bold** and *it*") == (
        "Time: 0:20 (clock at end 0:20)\nBold and it")


def test_model_colours_match_the_figures() -> None:
    assert bs.MODEL_COLORS == _load("make_figures").MODEL_COLORS


# ------------------------------------------------------------------------------------------------- timing

def test_parse_timing_with_and_without_backticks() -> None:
    t = bs.parse_timing("Time: `1:05` (clock at end `12:30`)\nSpeaker: Vignesh (proposed)\nmore")
    assert t == bs.Timing(65, 750, "Vignesh (proposed)")
    assert bs.parse_timing("time: 0:40 (clock at end 0:40)") == bs.Timing(40, 40, "")
    assert bs.parse_timing("no lines here") == bs.Timing()
    assert bs.clock_text(570) == "9:30" and bs.clock_text(5) == "0:05"


def test_timing_report_totals_speakers_and_problems() -> None:
    specs = bs.parse_slides(DECK_MD)
    rep = bs.timing_report(specs)
    assert rep is not None and rep["total_s"] == 120 and rep["total"] == "2:00" and rep["n_timed"] == 3
    assert rep["speakers"] == {"Ann (proposed)": {"seconds": 20, "time": "0:20"},
                               "Bo (proposed)": {"seconds": 100, "time": "1:40"}}
    assert rep["problems"] == []
    bad = bs.parse_slides("# A\nNotes:\nTime: `0:10` (clock at end `0:15`)\n\n---\n\n# B\nNotes:\nSpeaker: X\n")
    problems = bs.timing_report(bad)["problems"]
    assert problems == ["slide 1: clock at end 0:15 but the running total is 0:10",
                        "slide 1: no 'Speaker:' line in the notes",
                        "slide 2: no 'Time: m:ss (clock at end m:ss)' line in the notes"]
    assert bs.timing_report(bs.parse_slides("# A\n\n- x\n")) is None  # e.g. the midterm deck


# ------------------------------------------------------------------------------------------------- layout

def test_body_text_is_never_below_18_pt() -> None:
    assert bs.MIN_TEXT_SIZE == 18 and bs.FOOTER_SIZE >= 11
    for kind, level in (("bullet", 3), ("mono", 0), ("text", 0)):
        assert bs.block_size(bs.Block(kind, "x", level=level), bs.MIN_TEXT_SIZE) >= 18
    many = [bs.Block("bullet", "word " * 60)] * 10
    assert bs.choose_text_size(many, 300, 100) == 18
    assert bs.choose_text_size([bs.Block("bullet", "x")], 800, 400, max_size=28) == 28


def test_callout_and_flow_sizes() -> None:
    assert bs.callout_value_size("RQ1", 300) == bs.CALLOUT_VALUE_MAX
    assert bs.callout_value_size("a very long callout value text", 200) == bs.CALLOUT_VALUE_MIN
    width = bs.SLIDE_W - 2 * bs.MARGIN
    short = bs.callout_height([bs.Callout("1", "x")], width)
    long = bs.callout_height([bs.Callout("1", "word " * 40)] * 3, width)
    assert bs.CALLOUT_MIN_H <= short < long and bs.callout_height([], width) == 0
    assert bs.callout_height([bs.Callout("1", "x", "qwen")], width) == short  # the colour does not change the size
    assert bs.flow_height(["a", "b"], width) == bs.FLOW_MIN_H and bs.flow_height([], width) == 0
    assert bs.flow_height(["word " * 30, "b"], width) > bs.FLOW_MIN_H


def _inside(inner: tuple[int, ...], outer: tuple[int, ...]) -> bool:
    return (inner[0] >= outer[0] and inner[1] >= outer[1] and inner[0] + inner[2] <= outer[0] + outer[2]
            and inner[1] + inner[3] <= outer[1] + outer[3])


def _body() -> tuple[int, int, int, int]:
    return (bs.MARGIN, bs.BODY_TOP, bs.SLIDE_W - 2 * bs.MARGIN, bs.BODY_BOTTOM - bs.BODY_TOP)


def test_plan_layout_puts_rows_on_top_of_text_and_pictures() -> None:
    body = _body()
    s = bs.SlideSpec(1, 1, "t", [bs.Block("bullet", "x" * 300)] * 3, [("a.png", 1)], flows=[["a", "b", "c"]])
    lay = bs.plan_layout(s, [(700, 550)])
    assert lay.flow is not None and lay.callouts is None and lay.text is not None and not lay.linked
    assert lay.flow[1] == bs.BODY_TOP
    below = lay.flow[1] + lay.flow[3] + bs.GAP
    assert lay.text[1] == below and lay.images[0][1] >= below and lay.text[2] == int(body[2] * bs.TEXT_COLUMN)
    for box in (lay.flow, lay.text, *lay.images):
        assert _inside(box, body)
    no_pic = bs.SlideSpec(1, 1, "t", [bs.Block("bullet", "x")], callouts=[bs.Callout("1", "one")], flows=[["a", "b"]])
    rows = bs.plan_layout(no_pic, [])  # without pictures the cards are a full-width row under the flow
    assert rows.callouts[1] == rows.flow[1] + rows.flow[3] + bs.GAP and rows.callouts[2] == body[2]


def test_plan_layout_puts_callouts_in_the_text_column_next_to_pictures() -> None:
    body = _body()
    s = bs.SlideSpec(1, 1, "t", [bs.Block("bullet", "x" * 100)] * 3, [("a.png", 1)],
                     callouts=[bs.Callout("0.948", "detector AUROC", "qwen"), bs.Callout("0.849", "confidence")])
    lay = bs.plan_layout(s, [(710, 550)])
    col_w = int(body[2] * bs.TEXT_COLUMN)
    assert lay.callouts == (bs.MARGIN, bs.BODY_TOP, col_w, bs.callout_height(s.callouts, col_w))
    assert lay.text[1] == lay.callouts[1] + lay.callouts[3] + bs.GAP and lay.text[2] == col_w
    assert lay.text[1] + lay.text[3] == bs.BODY_BOTTOM
    pic = lay.images[0]
    assert pic[0] >= bs.MARGIN + col_w + bs.GAP and round(pic[3] / EMU_PER_IN, 2) == 5.54  # full body height
    for box in (lay.callouts, lay.text, pic):
        assert _inside(box, body)


def test_plan_layout_links_cards_under_the_flow_steps() -> None:
    body = _body()
    steps = ["Image + question", "One forward pass", "Yes/no logits at the first answer position", "Answer"]
    s = bs.SlideSpec(1, 1, "t", [bs.Block("bullet", "short")], flows=[steps],
                     callouts=[bs.Callout(f"RQ{i}", "word " * 6) for i in range(1, 5)])
    lay = bs.plan_layout(s, [])
    assert lay.linked and lay.callouts[1] == lay.flow[1] + lay.flow[3] + bs.LINK_GAP
    bw = bs.flow_box_width(4, body[2])
    assert lay.callouts[3] == bs.callout_height(s.callouts, body[2], bw)
    assert lay.text[1] == lay.callouts[1] + lay.callouts[3] + bs.GAP
    places = bs.flow_columns(4, bs.MARGIN, body[2])
    assert places[0] == (bs.MARGIN, bw) and places[-1][0] + bw <= bs.MARGIN + body[2]
    assert all(b[0] - (a[0] + a[1]) == bs.FLOW_ARROW_W + 2 * bs.FLOW_ARROW_GAP
               for a, b in zip(places, places[1:], strict=False))
    for box in (lay.flow, lay.callouts, lay.text):
        assert _inside(box, body)


def test_flow_block_height_stacks_rows_and_headings() -> None:
    w = bs.SLIDE_W - 2 * bs.MARGIN
    row = ["a", "b", "c"]
    one = bs.flow_block_height([row], [], w)
    assert one == bs.flow_height(row, w) == bs.FLOW_MIN_H and bs.flow_block_height([], ["x", "y", "z"], w) == 0
    assert bs.flow_block_height([row] * 4, [], w) == 4 * one + 3 * bs.GAP
    head = bs.columns_height(["Problem", "Fix", "Result"], w)
    assert head > 0 and bs.columns_height([], w) == 0
    want = 4 * one + 3 * bs.GAP + head + bs.COLUMN_GAP
    assert bs.flow_block_height([row] * 4, ["Problem", "Fix", "Result"], w) == want


def test_title_slide_boxes_make_room_for_callouts() -> None:
    plain = bs.title_slide_boxes(bs.SlideSpec(1, 1, "T", [bs.Block("text", "s")], kind="title"))
    assert set(plain) == {"title", "rule", "text"}  # unchanged without callouts
    spec = bs.SlideSpec(1, 1, "T", [bs.Block("text", "s")], kind="title",
                        callouts=[bs.Callout(f"RQ{i}", "a short question?") for i in range(1, 5)])
    boxes = bs.title_slide_boxes(spec)
    cards, text, title = boxes["callouts"], boxes["text"], boxes["title"]
    assert cards[1] + cards[3] == bs.BODY_BOTTOM and text[1] + text[3] == cards[1] - bs.GAP
    assert title[1] < plain["title"][1] and boxes["rule"][1] < text[1] < cards[1]
    pic = bs.SlideSpec(1, 1, "T", [bs.Block("text", "s")], [("q.png", 1)], kind="title", callouts=spec.callouts)
    boxes = bs.title_slide_boxes(pic)  # a picture: text in the left column, the picture right, cards below both
    text, area, cards = boxes["text"], boxes["pictures"], boxes["callouts"]
    width = bs.SLIDE_W - 2 * bs.MARGIN
    assert text[2] == int(width * bs.TEXT_COLUMN) and area[0] == text[0] + text[2] + bs.GAP
    assert area[0] + area[2] == bs.MARGIN + width and text[1] == area[1] == bs.TITLE_PIC_BAND
    assert text[1] + text[3] == area[1] + area[3] == cards[1] - bs.GAP and boxes["rule"][1] < text[1]
    alone = bs.title_slide_boxes(bs.SlideSpec(1, 1, "T", [], [("q.png", 1)], kind="title"))
    assert "callouts" not in alone and alone["pictures"][1] + alone["pictures"][3] == bs.BODY_BOTTOM


def test_plan_layout_centres_a_slide_without_pictures() -> None:
    s = bs.SlideSpec(1, 1, "t", [bs.Block("bullet", "short")], callouts=[bs.Callout("1", "one")])
    lay = bs.plan_layout(s, [])
    free_top = lay.callouts[1] - bs.BODY_TOP
    assert free_top > 0 and lay.images == []
    text_h = bs.estimate_height_pt(s.blocks, lay.text[2] / bs.EMU_PER_PT, bs.TEXT_ONLY_MAX_SIZE) * bs.EMU_PER_PT
    free_bottom = bs.BODY_BOTTOM - (lay.text[1] + text_h)
    assert free_top < free_bottom  # CENTER_BIAS < 0.5: a little above the centre
    assert lay.text[1] + lay.text[3] == bs.BODY_BOTTOM


def test_plan_layout_stacks_short_text_only_when_the_picture_gets_larger() -> None:
    short = bs.SlideSpec(1, 1, "t", [bs.Block("bullet", "short")], [("a.png", 1)])
    wide = bs.plan_layout(short, [(3000, 600)])  # very wide picture: larger below the text
    assert wide.text[2] == bs.SLIDE_W - 2 * bs.MARGIN and wide.images[0][1] > wide.text[1]
    tall = bs.plan_layout(short, [(710, 550)])  # slide-figure aspect: larger beside the text
    assert tall.text[2] == int((bs.SLIDE_W - 2 * bs.MARGIN) * bs.TEXT_COLUMN)
    assert round(tall.images[0][3] / EMU_PER_IN, 2) == 5.54


# ------------------------------------------------------------------------------------------------- lint

def _facts(**kw: Any) -> dict[str, Any]:
    base = {"title_one_line": True, "title_pt": 30, "text_fits": True, "bullets": 2, "words": 10, "n_pictures": 1}
    return {**base, **kw}


def test_lint_slide_flags_style_problems() -> None:
    s = bs.SlideSpec(4, 1, "A title", kind="content")
    assert bs.lint_slide(s, _facts()) == []
    msgs = bs.lint_slide(s, _facts(title_one_line=False, text_fits=False, bullets=4, words=46))
    assert len(msgs) == 4 and all(m.startswith("slide 4 ('A title')") for m in msgs)
    assert bs.lint_slide(s, _facts(words=60, n_pictures=0)) == []  # the word limit needs a picture
    title = bs.SlideSpec(1, 1, "T", kind="title")
    assert bs.lint_slide(title, _facts(bullets=9, words=99)) == []


# ------------------------------------------------------------------------------------------------- build

def _texts(slide: Any) -> list[str]:
    return [sh.text_frame.text for sh in slide.shapes if sh.has_text_frame]


def _runs(slide: Any) -> list[Any]:
    return [r for sh in slide.shapes if sh.has_text_frame for p in sh.text_frame.paragraphs for r in p.runs]


def test_build_renders_the_theme(deck: Path, tmp_path: Path) -> None:
    out = tmp_path / "out" / "deck.pptx"
    assert bs.main(["--src", str(deck), "--out", str(out), "--root", str(tmp_path)]) == 0
    prs = Presentation(str(out))
    title, claim, flow = prs.slides
    assert _texts(title)[0] == "Deck title" and not any("/ 3" in t for t in _texts(title))  # no footer on the title
    texts = _texts(claim)
    assert texts[0] == "A claim with numbers" and "RQ1 · Reliance" in texts  # title first, then the section tag
    assert "Short title · CSE 590" in texts and "2 / 3" in texts  # footer: short title (markup removed), i / n
    cards = [t for t in texts if t.startswith(("0.168", "−1.42"))]
    assert cards == ["0.168\nof the gap remains in qwen", "−1.42\nVCD minus greedy"]
    body = next(t for t in texts if t.startswith("qwen moves"))
    assert "−0.85" in body and "0.406-0.417" in body and "CHAIR-500" in body
    runs = _runs(claim)
    qwen = [r for r in runs if r.text == "qwen"]
    assert qwen and all(r.font.bold and str(r.font.color.rgb) == "0072B2" for r in qwen)
    value = next(r for r in runs if r.text == "0.168")
    assert str(value.font.color.rgb) == "0072B2" and value.font.bold  # the callout's model colour
    assert next(r for r in runs if r.text == "−1.42").font.color.rgb == bs.ACCENT_COLOR
    assert next(r for r in runs if r.text == "0.5").font.name == bs.FONT  # `code` in the body font
    body_runs = [r for sh in claim.shapes if sh.has_text_frame and sh.text_frame.text.startswith("qwen moves")
                 for p in sh.text_frame.paragraphs for r in p.runs]
    assert min(r.font.size for r in body_runs) >= Pt(18)
    footer_runs = [r for r in runs if r.text in ("2 / 3", "Short title · CSE 590")]
    assert len(footer_runs) == 2 and all(r.font.size >= Pt(11) for r in footer_runs)
    assert claim.notes_slide.notes_text_frame.text.endswith("Plain notes with 0:30 and italic.")
    shapes = [sh for sh in flow.shapes if sh.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE]
    arrows = [sh for sh in shapes if sh.auto_shape_type == MSO_SHAPE.RIGHT_ARROW]
    boxes = [sh.text_frame.text for sh in shapes if sh.auto_shape_type == MSO_SHAPE.ROUNDED_RECTANGLE]
    assert len(arrows) == 2 and boxes == ["Image + question", "Model", "Yes/no logits"]
    (pic,) = [sh for sh in flow.shapes if sh.shape_type == MSO_SHAPE_TYPE.PICTURE]
    assert pic.top > max(sh.top + sh.height for sh in shapes)  # the picture sits below the flow row
    meta = json.loads((out.parent / "deck.meta.json").read_text(encoding="utf-8"))
    assert meta["footer"] == "Short title · CSE 590" and meta["lint"] == []
    assert meta["timing"]["total"] == "2:00" and meta["timing"]["problems"] == []
    s2 = meta["slides"][1]
    assert (s2["kind"], s2["section"], s2["n_callouts"], s2["time_s"], s2["speaker"]) == (
        "content", "RQ1 · Reliance", 2, 70, "Bo (proposed)")
    assert s2["text_pt"] >= 18 and s2["text_fits"] and s2["title_one_line"] and s2["bullets"] == 2
    assert meta["slides"][2]["flow_steps"] == 3 and meta["slides"][2]["n_pictures"] == 1


def test_build_logs_lint_and_rejects_malformed_directives(tmp_path: Path) -> None:
    src = tmp_path / "s.md"
    src.write_text("# T\n\n- a\n- b\n- c\n- d\n", encoding="utf-8")
    out = tmp_path / "s.pptx"
    assert bs.main(["--src", str(src), "--out", str(out)]) == 0
    meta = json.loads((tmp_path / "s.meta.json").read_text(encoding="utf-8"))
    assert meta["lint"] == ["slide 1 ('T'): 4 bullets (at most 3)"] and meta["timing"] is None
    src.write_text("# T\n\nKind: weird\n", encoding="utf-8")
    bad = tmp_path / "bad.pptx"
    assert bs.main(["--src", str(src), "--out", str(bad)]) == 2 and not bad.exists()


def test_build_renders_flow_rows_linked_cards_and_title_cards(tmp_path: Path) -> None:
    _png(tmp_path / "figures" / "tall.png", (710, 550))
    _png(tmp_path / "figures" / "wide.png", (2130, 1080))
    src = tmp_path / "s.md"
    src.write_text(
        "Kind: title\n# Deck\n\nSubtitle\n\n![](figures/wide.png)\n\nCallout: RQ1 | first question\n"
        "Callout: RQ2 | second question\n\n---\n\n"
        "# Method\n\nFlow: Image -> Pass -> Logits\nCallout: RQ1 | a\nCallout: RQ2 | b\nCallout: RQ3 | c\n\n"
        "- note\n\n---\n\n"
        "# Roadblocks\n\nColumns: Problem | Fix | Result\nFlow: **p1:** x -> f1 -> r1\nFlow: p2 -> f2 -> r2\n\n---\n\n"
        "# Results\n\nCallout: 0.948 | AUROC | qwen\n\n![](figures/tall.png)\n\n- one\n",
        encoding="utf-8")
    out = tmp_path / "s.pptx"
    assert bs.main(["--src", str(src), "--out", str(out), "--root", str(tmp_path)]) == 0
    title, method, roads, results = Presentation(str(out)).slides
    autos = [sh for sh in title.shapes if sh.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE]
    cards = [sh for sh in autos if sh.has_text_frame and sh.text_frame.text.startswith("RQ")]
    assert [c.text_frame.text for c in cards] == ["RQ1\nfirst question", "RQ2\nsecond question"]
    assert all(c.top + c.height == bs.BODY_BOTTOM for c in cards)  # the card row at the bottom of the title slide
    (tpic,) = [sh for sh in title.shapes if sh.shape_type == MSO_SHAPE_TYPE.PICTURE]
    (sub,) = [sh for sh in title.shapes if sh.has_text_frame and sh.text_frame.text == "Subtitle"]
    assert sub.left + sub.width < tpic.left and tpic.top + tpic.height <= min(c.top for c in cards)
    shapes = [sh for sh in method.shapes if sh.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE]
    boxes = [sh for sh in shapes if sh.auto_shape_type == MSO_SHAPE.ROUNDED_RECTANGLE]
    downs = [sh for sh in shapes if sh.auto_shape_type == MSO_SHAPE.DOWN_ARROW]
    linked = [sh for sh in shapes if sh.has_text_frame and sh.text_frame.text.startswith("RQ")]
    assert len(boxes) == 3 and len(downs) == 3 and len(linked) == 3
    for box, down, card in zip(boxes, downs, linked, strict=True):  # card and arrow under their step
        assert card.left == box.left and card.width == box.width and card.top > box.top + box.height
        assert abs((down.left + down.width / 2) - (box.left + box.width / 2)) <= 1
        assert box.top + box.height <= down.top and down.top + down.height <= card.top
    shapes = [sh for sh in roads.shapes if sh.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE]
    boxes = [sh for sh in shapes if sh.auto_shape_type == MSO_SHAPE.ROUNDED_RECTANGLE]
    assert [b.text_frame.text for b in boxes] == ["p1: x", "f1", "r1", "p2", "f2", "r2"]
    assert len([sh for sh in shapes if sh.auto_shape_type == MSO_SHAPE.RIGHT_ARROW]) == 4
    assert [b.left for b in boxes[:3]] == [b.left for b in boxes[3:]] and boxes[3].top > boxes[0].top
    heads = [sh for sh in roads.shapes if sh.has_text_frame and sh.text_frame.text in ("Problem", "Fix", "Result")]
    assert len(heads) == 3 and all(h.top + h.height <= boxes[0].top for h in heads)
    assert all(r.font.size >= Pt(18) and r.font.bold for h in heads for p in h.text_frame.paragraphs for r in p.runs)
    (pic,) = [sh for sh in results.shapes if sh.shape_type == MSO_SHAPE_TYPE.PICTURE]
    (card,) = [sh for sh in results.shapes if sh.has_text_frame and sh.text_frame.text.startswith("0.948")]
    assert card.left + card.width < pic.left and round(pic.height / EMU_PER_IN, 2) == 5.54  # card in the column
    meta = json.loads((tmp_path / "s.meta.json").read_text(encoding="utf-8"))
    assert meta["lint"] == [] and [s["flow_rows"] for s in meta["slides"]] == [0, 1, 2, 0]
    assert len(meta["slides"][0]["picture_boxes_in"]) == 1 and meta["slides"][0]["n_images"] == 1
    assert [s["n_columns"] for s in meta["slides"]] == [0, 0, 3, 0]
    assert meta["slides"][1]["linked"] and not meta["slides"][3]["linked"]
    assert meta["slides"][3]["callout_box_in"][2] < meta["slides"][3]["picture_boxes_in"][0][0]


def _shape_facts(slide: Any) -> list[tuple[Any, ...]]:
    return [(sh.shape_type, sh.left, sh.top, sh.width, sh.height, sh.text_frame.text if sh.has_text_frame else None)
            for sh in slide.shapes]


def test_no_notes_builds_the_same_slides_without_notes(deck: Path, tmp_path: Path) -> None:
    with_notes, without = tmp_path / "out" / "notes.pptx", tmp_path / "out" / "plain.pptx"
    base = ["--src", str(deck), "--root", str(tmp_path)]
    assert bs.main([*base, "--out", str(with_notes)]) == 0
    assert bs.main([*base, "--out", str(without), "--no-notes"]) == 0
    a, b = Presentation(str(with_notes)), Presentation(str(without))
    assert len(a.slides) == len(b.slides) == 3 and all(s.has_notes_slide for s in a.slides)
    assert not any(s.has_notes_slide for s in b.slides)
    parts = [str(p.partname) for p in b.part.package.iter_parts()]
    assert not [p for p in parts if "notesSlide" in p or "notesMaster" in p]
    assert any("notesMaster" in str(p.partname) for p in a.part.package.iter_parts())  # the default build has them
    for sa, sb in zip(a.slides, b.slides, strict=True):  # same shapes, same places, same text
        assert _shape_facts(sa) == _shape_facts(sb) and _shape_facts(sb)
    meta_a = json.loads((with_notes.parent / "notes.meta.json").read_text(encoding="utf-8"))
    meta_b = json.loads((without.parent / "plain.meta.json").read_text(encoding="utf-8"))
    assert meta_a["notes_written"] and not meta_b["notes_written"]
    assert meta_b["timing"] == meta_a["timing"] and meta_b["timing"]["total"] == "2:00"  # still checked from slides.md
    assert meta_b["lint"] == meta_a["lint"] and meta_b["slides"] == meta_a["slides"]


# ------------------------------------------------------------------------------------------------- the final deck

# B13 (course format, 2026-11-30): 6 slides for a 5-7 minute recorded video, in this order
SPEAKERS = ["Manush", "Manush", "Adwait", "Adwait", "Vignesh", "Vignesh"]
SECTIONS = ["", "Method", "Midterm roadblocks", "Final results I", "Final results II", "Conclusion and future scope"]


@pytest.fixture(scope="module")
def final() -> list[Any]:
    return bs.parse_slides(DECK.read_text(encoding="utf-8"))


def test_final_deck_timing_fits_the_5_to_7_minute_video(final: list[Any]) -> None:
    rep = bs.timing_report(final)
    assert rep is not None and rep["problems"] == []
    assert len(final) == 6 and rep["n_timed"] == 6  # every slide is timed; no Q&A or backup slides
    assert 300 <= rep["total_s"] <= 420 and rep["total"] == "6:00"  # planned 6:00 inside 5:00-7:00
    for s in final:  # every slide's notes start with the Time and Speaker lines, then the spoken text and Details
        first, second = s.notes.splitlines()[:2]
        assert first.startswith("Time: ") and second.startswith("Speaker: ") and "(proposed)" not in second
        assert "\nDetails:\n" in s.notes and not s.notes.splitlines()[2].startswith("Details:")
    assert [bs.parse_timing(s.notes).speaker for s in final] == SPEAKERS
    assert bs.parse_timing(final[1].notes).seconds <= 45  # method slide: 30-45 s


def test_final_deck_structure_and_style(final: list[Any]) -> None:
    title = final[0]
    assert title.is_title_slide and "`CSE 590`" in DECK.read_text(encoding="utf-8")
    assert [c.value for c in title.callouts] == ["RQ1", "RQ2", "RQ3", "RQ4"]  # the four questions, short form
    assert [src for src, _ in title.images] == ["figures/slide_qualitative.png"]  # the qualitative example
    assert all(s.slide_kind == "content" for s in final[1:])
    assert [s.section.split(" · ")[0] for s in final[1:]] == SECTIONS[1:]
    method = final[1]  # one diagram: the pipeline with one card per research question under its step
    assert method.linked and len(method.flow) == 4
    assert [c.value for c in method.callouts] == ["RQ1", "RQ2", "RQ3", "RQ4"]
    roadblocks = final[2]  # 3-4 roadblocks, each with what we did and its outcome
    assert 3 <= len(roadblocks.flows) <= 4 and len(roadblocks.columns) == 3 and not roadblocks.images
    results1, results2 = final[3], final[4]
    assert results1.images == [("figures/slide_rq1.png", results1.images[0][1])]
    rq2 = " ".join(b.text for b in results1.blocks)
    assert "descriptive" in rq2 and "causal" in rq2 and "matched" in rq2 and "lowest-margin" in rq2  # R2.5, caveat
    assert results2.images[0][0] == "figures/slide_rq4.png" and len(results2.callouts) == 1  # figure + a callout
    assert bs.MAX_WORDS_WITH_PICTURE <= 28  # about 25 words of slide text next to a figure (midterm feedback)
    for s in (results1, results2):
        assert bs.n_bullets(s) <= 2, s.title
    closing = " ".join(b.text for b in final[-1].blocks)
    assert "reports/final/report.pdf" in closing and "code" in closing.lower()
    assert any(b.kind == "heading" and "Future" in b.text for b in final[-1].blocks)
    for s in final[1:]:
        assert bs.n_bullets(s) <= 3, s.title
        assert len(s.images) <= 1, s.title
        if s.images:
            assert bs.body_words(s) <= bs.MAX_WORDS_WITH_PICTURE, s.title
            (src, _), = s.images
            assert src.startswith("figures/slide_"), s.title  # slide-sized figures only


def test_final_deck_renders_without_style_warnings(final: list[Any]) -> None:
    br = _load("build_report")
    paths = [[ROOT / src for src, _ in s.images] for s in final]
    for group in paths:
        for p in group:
            assert br.figure_provenance(p)["status"] == "ok", p  # make_figures output, listed in its manifest
    facts: list[dict[str, Any]] = []
    bs.build_deck(final, paths, facts=facts)
    assert [m for s, f in zip(final, facts, strict=True) for m in bs.lint_slide(s, f)] == []
    for s, f in zip(final, facts, strict=True):
        assert f["text_fits"] and f["title_one_line"], s.title
        if s.slide_kind == "content":
            assert (f["text_pt"] is None or f["text_pt"] >= 18) and f["title_pt"] >= bs.TITLE_MIN_SIZE
        boxes = f.get("picture_boxes_in", [])
        if s.slide_kind == "content":
            for box in boxes:  # every slide figure fills the picture box (scale >= 1)
                assert box[2] >= 6.2 and box[3] >= 5.0
        else:  # the qualitative example (make_figures SLIDE_QUAL_SIZE_IN 7.1 x 3.6 in) at a scale >= 1
            (box,) = boxes
            assert box[2] >= 7.1 and box[3] >= 3.6
