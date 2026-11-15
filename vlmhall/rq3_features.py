"""R3 final one-pass features (SPEC R3.1, R2.1; H4, H5, I6): per-layer image-attention mass and the logit lens at the
first answer position, from one eager forward per question (no generation). scripts/run_rq3_features.py drives it.

One forward per question, with two sets of hooks on the LLM decoder (``vlmhall.attention.decoder_layers``):

- attention (R2.1): ``vlmhall.attention.capture_attention``: each layer's ``self_attn`` softmax weights under eager
  attention, answer query row (the last prompt position), mean over heads in float32, summed over the image-token
  keys. Each layer is reduced to two scalars inside its own hook, so no layer's full attention map is kept, let alone
  all layers' at once.
- hidden states (``capture_hidden``): a forward hook on every decoder layer applies the model's own final norm to
  that layer's whole output [1, seq, hidden] (the call the model makes on its last layer's output) and keeps the
  answer position only (one [hidden] vector per layer, in the model dtype, on the norm's device); final_norm=False
  keeps the raw output instead.

Logit lens (``lens_yes_no``): the normed answer-position state of layer l goes through the model's lm_head as a
[1, 1, hidden] input (as with logits_to_keep=1), in the model dtype: lm_head(norm(h_l)), the model's own map from its
last hidden state to logits. The yes / no logits are the logsumexp over the single-token yes / no variants
(``vlmhall.scoring.yes_no_logits``, float32 on the CPU) and the lens gap is yes_logit - no_logit. For the last layer
this repeats the model's own computation with the same shapes, so its lens gap equals the final yes-no gap of the same
forward (``lens_final_check``, tolerance LENS_TOLERANCE).

Rows (``row_columns``): one per question, keyed (benchmark, split, question_id) (KEY_COLS; condition is always
"original", the RQ1 letterbox canvas), with the answer-pass scores (yes_logit, no_logit, p_yes, pred_answer, ...) and
per-layer columns attn_img_L<l> and lens_gap_L<l>, l = 0 .. n_layers - 1 (0-based LLM decoder layer, no padding).

Dtypes (I6, CONTEXT): never bfloat16 where attention is read; float16 on CUDA (or MPS), float32 on CPU
(``features_dtype``); weights are never quantized.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import torch
from torch import nn

from vlmhall import attention as att
from vlmhall.scoring import yes_no_logits

ATTN_PREFIX = "attn_img_L"
LENS_PREFIX = "lens_gap_L"
CONDITION = "original"  # the RQ1 condition shown: the model's letterbox canvas
KEY_COLS: tuple[str, ...] = ("benchmark", "split", "question_id")
REF_TOLERANCE = 2e-2  # |p_yes(eager, this run) - p_yes(reference rows, sdpa)| expected below this (P4-2 acc. 3)
LENS_TOLERANCE = 1e-3  # |last-layer lens gap - final yes-no gap| (same forward; P4-2 acceptance 2)
ATTN_SUM_TOLERANCE = 1e-2  # image + text attention mass = 1 under eager, up to fp16 rounding of the weights
BASE_COLUMNS: tuple[str, ...] = (
    "benchmark", "split", "question_id", "condition", "image_id", "item_key", "question", "gt_answer", "pred_answer",
    "yes_logit", "no_logit", "p_yes", "correct", "yes_no_mass", "top_token", "greedy_text", "ref_p_yes",
    "ref_abs_diff_p_yes", "attn_mass_sum_err", "n_layers", "n_visual_tokens", "n_input_tokens", "attn_implementation",
    "model", "dtype", "runtime_s", "lens_s",
)

# Dtype rule (CONTEXT: "fp16 on CUDA, fp32 on CPU; eager attention wherever attention is read, never bf16 there").
FORBIDDEN_DTYPES: tuple[str, ...] = ("bfloat16",)
ALLOWED_DTYPES: dict[str, tuple[str, ...]] = {"cuda": ("float16", "float32"), "mps": ("float16", "float32"),
                                              "cpu": ("float32",)}
AUTO_DTYPE: dict[str, str] = {"cuda": "float16", "mps": "float16", "cpu": "float32"}
BF16_RULE = ("the RQ3 feature pass reads attention under eager, so it never runs in bfloat16; use float16 on CUDA or "
             "float32 on CPU")

Key = tuple[str, str, str]


# --------------------------------------------------------------------------- row format

def layer_columns(prefix: str, n_layers: int) -> list[str]:
    """[<prefix>0, <prefix>1, ..., <prefix><n_layers - 1>] (0-based decoder layers)."""
    if isinstance(n_layers, bool) or int(n_layers) != n_layers or n_layers < 1:
        raise ValueError(f"n_layers must be a positive integer, got {n_layers!r}")
    return [f"{prefix}{i}" for i in range(int(n_layers))]


def row_columns(n_layers: int) -> tuple[str, ...]:
    """BASE_COLUMNS, then attn_img_L0.., then lens_gap_L0.. (one file per (model, manifest): one layer count)."""
    return (*BASE_COLUMNS, *layer_columns(ATTN_PREFIX, n_layers), *layer_columns(LENS_PREFIX, n_layers))


def n_layers_from_columns(columns: Sequence[str]) -> int:
    """The layer count of a rows table: attn_img_L0..L<n-1> and lens_gap_L0..L<n-1>, both complete; else ValueError."""
    counts = {}
    for prefix in (ATTN_PREFIX, LENS_PREFIX):
        idx = sorted(int(c[len(prefix):]) for c in columns
                     if c.startswith(prefix) and c[len(prefix):].isascii() and c[len(prefix):].isdigit())
        if not idx or idx != list(range(len(idx))):
            raise ValueError(f"columns {prefix}<l> must run 0..n_layers-1 without gaps; got layers {idx[:5]}...")
        counts[prefix] = len(idx)
    if counts[ATTN_PREFIX] != counts[LENS_PREFIX]:
        raise ValueError(f"{counts[ATTN_PREFIX]} {ATTN_PREFIX} columns but {counts[LENS_PREFIX]} {LENS_PREFIX} columns")
    return counts[ATTN_PREFIX]


def _finite_cell(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def row_check(n_layers: int) -> Callable[[Mapping[str, Any]], bool]:
    """A ResumableCSV row_ok: p_yes and every per-layer value parse as finite floats (else the row is dropped)."""
    cols = ["p_yes", *layer_columns(ATTN_PREFIX, n_layers), *layer_columns(LENS_PREFIX, n_layers)]

    def ok(row: Mapping[str, Any]) -> bool:
        return all(_finite_cell(row.get(c)) for c in cols)

    return ok


def features_dtype(name: str, device: str, flag: str = "--dtype") -> str:
    """The dtype of a feature run on `device`: auto = float16 on cuda / mps, float32 on cpu. ValueError for bfloat16
    anywhere and for any dtype outside ALLOWED_DTYPES[device] (e.g. float16 on cpu)."""
    kind = str(device).split(":", 1)[0]
    if kind not in ALLOWED_DTYPES:
        raise ValueError(f"unknown device {device!r}; choose one of {list(ALLOWED_DTYPES)}")
    dt = AUTO_DTYPE[kind] if name == "auto" else str(name)
    if dt in FORBIDDEN_DTYPES:
        raise ValueError(f"{flag} {dt}: {BF16_RULE}")
    if dt not in ALLOWED_DTYPES[kind]:
        raise ValueError(f"{flag} {dt} on {kind}: the feature pass runs in {' or '.join(ALLOWED_DTYPES[kind])} on "
                         f"{kind} ({BF16_RULE})")
    return dt


# --------------------------------------------------------------------------- hidden-state capture

def _model_of(target: Any) -> nn.Module:
    if isinstance(target, nn.Module):
        return target
    model = getattr(target, "model", None)
    if not isinstance(model, nn.Module):
        raise RuntimeError(f"{getattr(target, 'name', type(target).__name__)}: no model (was it unloaded?)")
    return model


@dataclass
class HiddenCapture:
    """Per-layer hidden state at one query position of one forward (filled by capture_hidden's hooks): the layer's
    output through the final norm (``norm`` set) or the raw layer output (``norm`` None)."""

    query_index: int
    n_layers: int
    norm: nn.Module | None = None
    _states: list[torch.Tensor | None] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self._states = [None] * self.n_layers

    @property
    def complete(self) -> bool:
        return all(s is not None for s in self._states)

    @property
    def states(self) -> list[torch.Tensor]:
        """One [hidden] tensor per decoder layer (layer order; model dtype; on the norm's / the layer's device)."""
        missing = [i for i, s in enumerate(self._states) if s is None]
        if missing:
            raise RuntimeError(f"no hidden state captured for layers {missing}; run one forward inside the context")
        return list(self._states)  # type: ignore[arg-type]

    def _hook(self, layer: int) -> Callable[..., None]:
        def hook(module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
            h = output[0] if isinstance(output, (tuple, list)) else output
            if not isinstance(h, torch.Tensor) or h.ndim != 3 or h.shape[0] != 1:
                raise RuntimeError(f"layer {layer}: expected a [1, seq, hidden] output, got "
                                   f"{type(h).__name__} {tuple(getattr(h, 'shape', ()))}")
            if self._states[layer] is not None:
                raise RuntimeError(f"layer {layer} captured twice: one forward per capture (call clear() first)")
            q_len = int(h.shape[1])
            if not -q_len <= self.query_index < q_len:
                raise IndexError(f"query_index {self.query_index} out of range for {q_len} positions")
            if self.norm is not None:
                # the whole [1, seq, hidden] output, as the model norms its last layer's output (same call, same shapes)
                h = self.norm(h.to(_device_of(self.norm)))
            self._states[layer] = h[0, self.query_index].detach().clone()
        return hook


@contextlib.contextmanager
def capture_hidden(target: Any, query_index: int = -1, n_layers: int | None = None,
                   final_norm: bool = True) -> Iterator[HiddenCapture]:
    """Keep every LLM decoder layer's hidden state at position `query_index` (default the last, the answer position)
    for one forward run inside the block: the layer output through the model's final norm (the logit-lens input;
    final_norm=True) or the raw layer output (final_norm=False). `target` is a ModelBundle or a model; the hooks are
    removed on exit."""
    layers = att.decoder_layers(target, n_layers)
    norm = lens_modules(target)[0] if final_norm else None
    cap = HiddenCapture(query_index=int(query_index), n_layers=len(layers), norm=norm)
    handles = []
    try:
        for i, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(cap._hook(i)))
        yield cap
    finally:
        for h in handles:
            h.remove()


# --------------------------------------------------------------------------- logit lens

def lens_modules(target: Any) -> tuple[nn.Module, nn.Module]:
    """(final norm, lm_head) the model maps its last hidden state through: the LLM decoder's ``norm`` and the model's
    output embeddings (``lm_head``)."""
    model = _model_of(target)
    norm = getattr(att.llm_decoder(target), "norm", None)
    if not isinstance(norm, nn.Module):
        raise RuntimeError(f"{type(model).__name__}: the LLM decoder has no final norm module (.norm)")
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if head is None:
        head = getattr(model, "lm_head", None)
    if not isinstance(head, nn.Module) or not isinstance(getattr(head, "weight", None), torch.Tensor):
        raise RuntimeError(f"{type(model).__name__}: no lm_head / output embeddings with a weight")
    return norm, head


def _device_of(module: nn.Module) -> torch.device:
    for p in module.parameters():
        return p.device
    return torch.device("cpu")


@torch.inference_mode()
def lens_yes_no(target: Any, normed_states: Sequence[torch.Tensor], yes_ids: Sequence[int],
                no_ids: Sequence[int]) -> list[tuple[float, float]]:
    """(yes_logit, no_logit) of every layer's normed answer-position state through lm_head (the logit lens).

    `normed_states` come from capture_hidden(final_norm=True). Each goes through lm_head as a [1, 1, hidden] input in
    the model dtype (as the model's logits_to_keep=1 call); the yes / no entries are copied to the CPU in float32 and
    scored with vlmhall.scoring.yes_no_logits (logsumexp over the variants), as the final logits are.
    """
    head = lens_modules(target)[1]
    head_dev = head.weight.device
    yes, no = [int(i) for i in yes_ids], [int(i) for i in no_ids]
    ids = torch.as_tensor(yes + no, dtype=torch.long, device=head_dev)
    sub_yes, sub_no = list(range(len(yes))), list(range(len(yes), len(yes) + len(no)))
    out = []
    for h in normed_states:
        logits = head(h.reshape(1, 1, -1).to(head_dev))  # [1, 1, vocab]
        sel = logits[0, -1].index_select(0, ids).float().cpu()
        out.append(yes_no_logits(sel, sub_yes, sub_no))
    return out


def lens_gaps(pairs: Sequence[tuple[float, float]]) -> list[float]:
    """yes_logit - no_logit per layer."""
    return [float(y) - float(n) for y, n in pairs]


# --------------------------------------------------------------------------- checks for the meta

def _num(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    return df[list(cols)].apply(pd.to_numeric, errors="coerce")


def attention_range(rows: pd.DataFrame, n_layers: int) -> dict[str, Any]:
    """min / max of every attn_img_L<l> value and how many lie outside [0, 1] (P4-2 acceptance 1); no clipping."""
    if rows.empty:
        return {"n_values": 0, "min": None, "max": None, "n_outside_0_1": 0, "within_0_1": None}
    v = _num(rows, layer_columns(ATTN_PREFIX, n_layers)).to_numpy(float).ravel()
    outside = int(((v < 0) | (v > 1) | ~pd.notna(v)).sum())
    return {"n_values": int(v.size), "min": float(v.min()), "max": float(v.max()), "n_outside_0_1": outside,
            "within_0_1": outside == 0}


def lens_final_check(rows: pd.DataFrame, n_layers: int, tolerance: float = LENS_TOLERANCE) -> dict[str, Any]:
    """max |lens_gap_L<last> - (yes_logit - no_logit)| over the rows (P4-2 acceptance 2: same forward)."""
    if rows.empty:
        return {"n": 0, "max_abs_diff": None, "n_over_tolerance": 0, "tolerance": tolerance,
                "within_tolerance": None}
    n = _num(rows, ["yes_logit", "no_logit", f"{LENS_PREFIX}{n_layers - 1}"]).to_numpy(float)
    diff = abs(n[:, 2] - (n[:, 0] - n[:, 1]))
    over = int((~(diff <= tolerance)).sum())
    return {"n": int(len(diff)), "max_abs_diff": float(diff.max()), "n_over_tolerance": over, "tolerance": tolerance,
            "within_tolerance": over == 0}


def attention_sum_check(rows: pd.DataFrame, tolerance: float = ATTN_SUM_TOLERANCE) -> dict[str, Any]:
    """max of the rows' attn_mass_sum_err (max over layers of |image + text mass - 1|; eager sanity check)."""
    if rows.empty:
        return {"n": 0, "max_abs_err": None, "tolerance": tolerance, "within_tolerance": None}
    e = pd.to_numeric(rows["attn_mass_sum_err"], errors="coerce").to_numpy(float)
    return {"n": int(len(e)), "max_abs_err": float(e.max()), "tolerance": tolerance,
            "within_tolerance": bool((e <= tolerance).all())}


def reference_p_yes(df: pd.DataFrame, model_id: str, column: str, value: str) -> dict[Key, dict[str, Any]]:
    """(benchmark, split, question_id) -> {"p_yes", "dtype"} of `model_id`'s rows with df[column] == value (e.g. the RQ1
    original condition, or the greedy rows of a benchmark run); the last row wins for a repeated key."""
    if df.empty:
        return {}
    need = ["benchmark", "split", "question_id", column, "model", "p_yes", "dtype"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"reference rows have no column(s) {missing}")
    sel = df[(df[column].astype(str) == value) & (df["model"].astype(str) == model_id)]
    return {(str(b), str(s), str(q)): {"p_yes": float(p), "dtype": str(d)} for b, s, q, p, d in
            zip(sel["benchmark"], sel["split"], sel["question_id"], sel["p_yes"], sel["dtype"], strict=True)}


def reference_comparison(rows: pd.DataFrame, ref: Mapping[Key, Mapping[str, Any]],
                         tolerance: float = REF_TOLERANCE) -> dict[str, Any]:
    """|p_yes(this run, eager) - p_yes(reference, sdpa)| over the rows that have a reference row (acceptance 3)."""
    diffs: list[float] = []
    ref_dtypes: set[str] = set()
    row_dtypes: set[str] = set()
    if not rows.empty:
        for b, s, q, p, d in zip(rows["benchmark"], rows["split"], rows["question_id"], rows["p_yes"], rows["dtype"],
                                 strict=True):
            r = ref.get((str(b), str(s), str(q)))
            if r is None:
                continue
            diffs.append(abs(float(p) - float(r["p_yes"])))
            ref_dtypes.add(str(r["dtype"]))
            row_dtypes.add(str(d))
    n = len(diffs)
    over = sum(d > tolerance for d in diffs)
    return {"n_rows": int(len(rows)), "n_matched": n, "tolerance": tolerance,
            "max_abs_diff": max(diffs) if n else None, "mean_abs_diff": sum(diffs) / n if n else None,
            "n_over_tolerance": over, "within_tolerance": (over == 0) if n else None,
            "row_dtypes": sorted(row_dtypes), "reference_dtypes": sorted(ref_dtypes)}


def timing_summary(rows: pd.DataFrame) -> dict[str, Any]:
    """n / mean / max of runtime_s (the eager forward) and lens_s (the lens heads) over the rows."""
    out: dict[str, Any] = {}
    for col in ("runtime_s", "lens_s"):
        ts = pd.to_numeric(rows[col], errors="coerce") if not rows.empty else pd.Series(dtype=float)
        out[col] = {"n": int(len(ts)), "mean_s": float(ts.mean()) if len(ts) else None,
                    "max_s": float(ts.max()) if len(ts) else None}
    return out
