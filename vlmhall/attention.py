"""R2 attention tools (SPEC R2.1, R2.2, I6): per-layer attention mass from the answer position to the image
tokens, and knockout of the image-token keys at one LLM decoder layer, for qwen, internvl and llava.

Mechanism (transformers 5.17; checked in models/{llama,qwen2,qwen2_5_vl}/modeling_*.py and masking_utils.py):

- Layers. The LLM decoder is ``model.get_decoder()``: Qwen2_5_VLTextModel (qwen), the Qwen2Model of
  InternVL3 (internvl), the LlamaModel of LLaVA-1.5 (llava), or the inner Qwen2Model / LlamaModel of a bare
  *ForCausalLM text backbone. Its ``.layers`` are the decoder layers; each layer's ``self_attn``
  (Qwen2_5_VLAttention / Qwen2Attention / LlamaAttention) is the hook point. The vision tower is never touched.
  With a bundle, the layer count must equal ``bundle.n_layers``.
- Implementation switch. Those attention modules pick their kernel at call time from
  ``self.config._attn_implementation`` (ALL_ATTENTION_FUNCTIONS.get_interface), and the decoder's
  ``create_causal_mask`` builds the mask for the same config. ``eager_attention`` writes "eager" to
  ``_attn_implementation_internal`` (the attribute ``PreTrainedModel.set_attn_implementation`` writes) on the
  decoder's config object(s) only, so the vision tower keeps sdpa, and restores the previous value on exit. The
  loader's implementation (sdpa) is therefore unchanged outside R2 passes; the contexts record both values
  (``attn_implementation``, ``previous_attn_implementation``) for the run's meta.json.
- Under eager, each decoder layer receives a 4-D additive float mask [B, 1, Q, K] (0 = attend,
  finfo(dtype).min = masked; masking_utils.eager_mask never returns None for a causal decoder), and the attention
  module returns the softmax weights [B, H, Q, K] (softmax in float32, cast to the model dtype) as the second
  element of its output; the decoder layer discards them.
- capture (R2.1): a forward hook on every layer's ``self_attn`` reads those weights, takes the answer query row
  (the last position by default), averages over heads in float32 and sums over the image-token key positions
  (image mass) and, separately, over all other key positions (text mass). Under eager the two add to 1 (one
  softmax row, up to the model dtype's rounding). sdpa returns no weights, so capture raises if they are missing.
  Each layer's value stays on that layer's device until it is read; ``image_mass`` / ``text_mass`` move every value
  to CPU float32 before stacking (``layer_values``), so a model spread over GPUs (device_map="auto") works too.
- knockout (R2.2): a forward pre-hook (``with_kwargs=True``) on layer l's ``self_attn`` replaces its
  ``attention_mask`` kwarg by mask + A, where A is -inf at [query rows at or after the answer position, image-token
  key columns] and 0 elsewhere. So at layer l only, all heads, the answer query (and any later positions) cannot
  attend to the image keys; queries before the answer, the other layers and all weights are unchanged. A None mask
  (sdpa's is_causal fast path) or a boolean mask is first turned into the equivalent additive causal mask, so the
  hook also works under sdpa (``attn_implementation=None``); R2 passes use eager. With zero image tokens, or no
  query row at or after the answer position, the hook leaves the kwargs untouched (a bit-identical forward). A
  row whose only visible keys are image keys raises instead of producing NaNs.
- Positions. Query row r of a forward with Q queries and K keys is position K - Q + r (no cache: K = Q, so the
  row index); key column c is position c. R2 runs cache-free forwards (``use_cache=False``); a DynamicCache gives
  the same offsets.
- Both are context managers: hooks are removed and the implementation restored in a ``finally`` block, so nothing
  leaks into later forwards. Nothing here modifies or quantizes weights (I6); the forward itself (with
  torch.inference_mode) is the caller's, e.g. ``bundle.next_token_logits(inputs)`` inside the context.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

R2_ATTN_IMPLEMENTATION = "eager"  # SPEC R2.1: attention weights come from eager attention
ATTN_IMPLEMENTATIONS: tuple[str, ...] = ("eager", "sdpa")


# --------------------------------------------------------------------------- locating the LLM decoder

def _model_and_n_layers(target: Any) -> tuple[nn.Module, int | None]:
    """(model, expected LLM layer count) from an nn.Module or a ModelBundle-like object (``.model``,
    ``.n_layers``)."""
    if isinstance(target, nn.Module):
        return target, None
    model = getattr(target, "model", None)
    if model is None:
        raise RuntimeError(f"{getattr(target, 'name', type(target).__name__)}: no model (was it unloaded?)")
    if not isinstance(model, nn.Module):
        raise TypeError(f"expected an nn.Module or a bundle with .model, got {type(target).__name__}")
    n = getattr(target, "n_layers", None)
    return model, (int(n) if n is not None else None)


def llm_decoder(target: Any) -> nn.Module:
    """The language-model decoder (the module that owns ``.layers``): ``model.get_decoder()``."""
    model, _ = _model_and_n_layers(target)
    dec = model.get_decoder() if hasattr(model, "get_decoder") else model
    if not isinstance(getattr(dec, "layers", None), nn.ModuleList):
        raise RuntimeError(f"{type(model).__name__}: get_decoder() gave {type(dec).__name__}, which has no "
                           "nn.ModuleList .layers")
    return dec


def decoder_layers(target: Any, n_layers: int | None = None) -> list[nn.Module]:
    """The LLM decoder layers, each with a ``self_attn`` module.

    n_layers None takes the bundle's ``n_layers`` (if `target` is a bundle); a count mismatch raises.
    """
    _, bundle_n = _model_and_n_layers(target)
    expected = n_layers if n_layers is not None else bundle_n
    layers = list(llm_decoder(target).layers)
    if expected is not None and len(layers) != int(expected):
        raise RuntimeError(f"the LLM decoder has {len(layers)} layers, expected n_layers = {expected}")
    for i, layer in enumerate(layers):
        if not isinstance(getattr(layer, "self_attn", None), nn.Module):
            raise RuntimeError(f"decoder layer {i} ({type(layer).__name__}) has no self_attn module")
    return layers


def _llm_configs(target: Any, layers: Sequence[nn.Module]) -> list[Any]:
    """Distinct config objects the LLM's mask builder and attention modules read (usually one)."""
    configs: list[Any] = []
    for cfg in [getattr(llm_decoder(target), "config", None)] + [getattr(lay.self_attn, "config", None)
                                                                  for lay in layers]:
        if cfg is None:
            raise RuntimeError("an LLM attention module or the decoder has no config")
        if not any(cfg is c for c in configs):
            configs.append(cfg)
    return configs


def _join_impls(values: Sequence[Any]) -> str:
    return ",".join(sorted({str(v) for v in values}))


def llm_attn_implementation(target: Any, n_layers: int | None = None) -> str:
    """The attention implementation the LLM decoder layers use now ("sdpa" as loaded, "eager" inside an R2
    context); several distinct values are joined with commas."""
    return _join_impls([c._attn_implementation for c in _llm_configs(target, decoder_layers(target, n_layers))])


@contextlib.contextmanager
def eager_attention(target: Any, implementation: str = R2_ATTN_IMPLEMENTATION,
                    n_layers: int | None = None) -> Iterator[dict[str, str]]:
    """Switch the LLM decoder (not the vision tower) to `implementation` inside the block; restore on exit.

    Yields {"attn_implementation": implementation, "previous_attn_implementation": what it was}.
    """
    if implementation not in ATTN_IMPLEMENTATIONS:
        raise ValueError(f"unknown attention implementation {implementation!r}; "
                         f"choose from {list(ATTN_IMPLEMENTATIONS)}")
    configs = _llm_configs(target, decoder_layers(target, n_layers))
    previous = [c._attn_implementation_internal for c in configs]
    record = {"attn_implementation": implementation, "previous_attn_implementation": _join_impls(previous)}
    try:
        for c in configs:
            c._attn_implementation_internal = implementation
        yield record
    finally:
        for c, prev in zip(configs, previous, strict=True):
            c._attn_implementation_internal = prev


# --------------------------------------------------------------------------- pure index / mask math

def check_positions(image_positions: Sequence[int], length: int | None = None) -> list[int]:
    """Sorted unique non-negative int positions; ValueError for negatives or positions >= length."""
    if any(int(p) != p for p in image_positions):
        raise ValueError(f"positions must be integers, got {list(image_positions)}")
    out = sorted({int(p) for p in image_positions})
    if out and out[0] < 0:
        raise ValueError(f"positions must be non-negative, got {out[0]}")
    if out and length is not None and out[-1] >= length:
        raise ValueError(f"position {out[-1]} is out of range for {length} keys")
    return out


def image_key_mask(kv_len: int, image_positions: Sequence[int],
                   device: torch.device | str | None = None) -> torch.Tensor:
    """Boolean [kv_len] vector, True at the image-token key positions."""
    mask = torch.zeros(int(kv_len), dtype=torch.bool, device=device)
    pos = check_positions(image_positions, kv_len)
    if pos:
        mask[torch.as_tensor(pos, dtype=torch.long, device=device)] = True
    return mask


def answer_attention_mass(attn_weights: torch.Tensor, image_positions: Sequence[int],
                          query_index: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    """(image mass, text mass) of one query row of a layer's attention weights.

    attn_weights: [1, H, Q, K] (or [H, Q, K]) softmax weights. The row `query_index` is averaged over heads in
    float32, then summed over the image key positions (image mass) and over every other key (text mass).
    Returns two 0-d float32 tensors on the weights' device.
    """
    w = attn_weights
    if w.ndim == 4:
        if w.shape[0] != 1:
            raise ValueError(f"expected a batch of 1, got attention weights of shape {tuple(w.shape)}")
        w = w[0]
    if w.ndim != 3:
        raise ValueError(f"expected [1, H, Q, K] or [H, Q, K] weights, got shape {tuple(attn_weights.shape)}")
    q_len, kv_len = int(w.shape[1]), int(w.shape[2])
    if not -q_len <= query_index < q_len:
        raise IndexError(f"query_index {query_index} out of range for {q_len} queries")
    row = w[:, query_index, :].float().mean(dim=0)  # [K], mean over heads
    is_image = image_key_mask(kv_len, image_positions, device=row.device)
    return row[is_image].sum(), row[~is_image].sum()


def knockout_rows(q_len: int, kv_len: int, answer_position: int | None = None) -> range:
    """Query rows at or after the answer position; row r is position kv_len - q_len + r.

    answer_position None: the last row only (the answer = the last prompt token).
    """
    if q_len <= 0 or kv_len < q_len:
        raise ValueError(f"need 0 < q_len <= kv_len, got q_len {q_len}, kv_len {kv_len}")
    if answer_position is None:
        return range(q_len - 1, q_len)
    if answer_position < 0:
        raise ValueError(f"answer_position must be non-negative, got {answer_position}")
    first = max(int(answer_position) - (kv_len - q_len), 0)
    return range(min(first, q_len), q_len)


def additive_mask(base: torch.Tensor | None, q_len: int, kv_len: int, dtype: torch.dtype,
                  device: torch.device | str) -> torch.Tensor:
    """A 4-D additive float mask equivalent to `base` (0 = attend, finfo(dtype).min = masked).

    None -> the causal mask (row r sees keys <= kv_len - q_len + r), as sdpa's is_causal path; bool (True =
    attend) -> 0 / finfo.min; a float mask is returned as is. 2-D / 3-D inputs get the missing leading dims.
    """
    if base is None:
        rows = torch.arange(q_len, device=device)[:, None] + (kv_len - q_len)
        allowed = torch.arange(kv_len, device=device)[None, :] <= rows
    elif base.dtype == torch.bool:
        allowed = base
    elif base.is_floating_point():
        out = base
        while out.ndim < 4:
            out = out.unsqueeze(0)
        return out
    else:
        raise TypeError(f"unsupported attention mask dtype {base.dtype}")
    while allowed.ndim < 4:
        allowed = allowed.unsqueeze(0)
    zero = torch.zeros((), dtype=dtype, device=allowed.device)
    return torch.where(allowed, zero, torch.finfo(dtype).min)


def knockout_mask(base: torch.Tensor | None, image_positions: Sequence[int], q_len: int, kv_len: int,
                  dtype: torch.dtype, device: torch.device | str,
                  answer_position: int | None = None) -> torch.Tensor | None:
    """The layer's mask with -inf added at [rows at or after the answer position, image key columns].

    Returns None (leave the mask as it is) when there is nothing to mask: no image positions, or no query row at
    or after the answer position. Raises if a knocked-out row would have no visible key left.
    """
    pos = check_positions(image_positions, kv_len)
    rows = knockout_rows(q_len, kv_len, answer_position)
    if not pos or len(rows) == 0:
        return None
    if base is not None and tuple(base.shape[-2:]) != (q_len, kv_len):
        raise ValueError(f"mask of shape {tuple(base.shape)} does not end in (q_len, kv_len) = ({q_len}, {kv_len})")
    mask = additive_mask(base, q_len, kv_len, dtype, device)
    knock = torch.zeros((1, 1, q_len, kv_len), dtype=mask.dtype, device=mask.device)
    cols = torch.as_tensor(pos, dtype=torch.long, device=mask.device)
    knock[:, :, rows.start:rows.stop, cols] = float("-inf")
    out = mask + knock
    visible = out[..., rows.start:rows.stop, :] > torch.finfo(out.dtype).min / 2
    if not bool(visible.any(dim=-1).all()):
        raise ValueError("knockout leaves a query row with no visible key (it would only attend to image keys)")
    return out


# --------------------------------------------------------------------------- capture (R2.1)

def layer_values(values: Sequence[torch.Tensor]) -> list[float]:
    """Per-layer 0-d tensors as Python floats, in layer order.

    Each value is moved to CPU float32 before stacking: with device_map="auto" the decoder layers (and so their
    captured values) sit on different GPUs, and torch.stack needs one device. The move is an exact copy (the values
    are float32 already), so on a single device the result is bit-identical to stacking in place.
    """
    return torch.stack([v.to(device="cpu", dtype=torch.float32) for v in values]).tolist()


@dataclass
class AttentionCapture:
    """Per-layer answer-row attention mass of one forward (filled by the hooks of capture_attention)."""

    image_positions: list[int]
    query_index: int
    n_layers: int
    attn_implementation: str
    previous_attn_implementation: str
    _image: list[torch.Tensor | None] = field(default_factory=list, init=False, repr=False)
    _text: list[torch.Tensor | None] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        """Forget the captured forward (to capture another one in the same context)."""
        self._image = [None] * self.n_layers
        self._text = [None] * self.n_layers

    @property
    def complete(self) -> bool:
        return all(v is not None for v in self._image)

    def _require(self) -> None:
        missing = [i for i, v in enumerate(self._image) if v is None]
        if missing:
            raise RuntimeError(f"no attention captured for layers {missing}; run one forward inside the context")

    @property
    def image_mass(self) -> list[float]:
        """Attention mass on the image keys, per layer (mean over heads)."""
        self._require()
        return layer_values(self._image)  # type: ignore[arg-type]

    @property
    def text_mass(self) -> list[float]:
        """Attention mass on every non-image key, per layer (mean over heads); image + text = 1 under eager."""
        self._require()
        return layer_values(self._text)  # type: ignore[arg-type]

    def _hook(self, layer: int) -> Callable[..., None]:
        def hook(module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
            weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
            if weights is None:
                raise RuntimeError(f"layer {layer}: the attention module returned no weights (implementation "
                                   f"{getattr(module.config, '_attn_implementation', None)!r}); capture needs eager")
            if self._image[layer] is not None:
                raise RuntimeError(f"layer {layer} captured twice: one forward per capture (call clear() first)")
            self._image[layer], self._text[layer] = answer_attention_mass(weights, self.image_positions,
                                                                          self.query_index)
        return hook


@contextlib.contextmanager
def capture_attention(target: Any, image_positions: Sequence[int], query_index: int = -1,
                      n_layers: int | None = None) -> Iterator[AttentionCapture]:
    """Capture the per-layer attention mass of the answer query (row `query_index`, default the last) on the
    image keys, mean over heads, under eager attention (R2.1). Run exactly one forward inside the block, then read
    ``image_mass`` / ``text_mass``. `target` is a ModelBundle or a model."""
    layers = decoder_layers(target, n_layers)
    with eager_attention(target, R2_ATTN_IMPLEMENTATION, n_layers=len(layers)) as rec:
        cap = AttentionCapture(image_positions=check_positions(image_positions), query_index=int(query_index),
                               n_layers=len(layers), attn_implementation=rec["attn_implementation"],
                               previous_attn_implementation=rec["previous_attn_implementation"])
        handles = []
        try:
            for i, layer in enumerate(layers):
                handles.append(layer.self_attn.register_forward_hook(cap._hook(i)))
            yield cap
        finally:
            for h in handles:
                h.remove()


# --------------------------------------------------------------------------- knockout (R2.2)

@dataclass
class Knockout:
    """State of one knockout context: the layer, the image keys, and how many forwards it was applied to."""

    layer: int
    image_positions: list[int]
    answer_position: int | None
    attn_implementation: str
    previous_attn_implementation: str
    n_calls: int = 0  # forwards through the hooked layer
    n_masked: int = 0  # of those, forwards whose mask was changed (0 with no image keys)

    def _hook(self) -> Callable[..., tuple[tuple[Any, ...], dict[str, Any]] | None]:
        def hook(module: nn.Module, args: tuple[Any, ...],
                 kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
            if "attention_mask" not in kwargs:
                raise RuntimeError(f"layer {self.layer}: self_attn was called without an attention_mask keyword; "
                                   "the knockout hook cannot apply")
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            if not isinstance(hidden, torch.Tensor):
                raise RuntimeError(f"layer {self.layer}: no hidden_states tensor in the self_attn call")
            base = kwargs["attention_mask"]
            if base is not None and not isinstance(base, torch.Tensor):
                raise TypeError(f"layer {self.layer}: unsupported attention mask type {type(base).__name__}")
            self.n_calls += 1
            if base is None:
                cache = kwargs.get("past_key_values")
                past = int(cache.get_seq_length(getattr(module, "layer_idx", 0) or 0)) if cache is not None else 0
                q_len = int(hidden.shape[1])
                kv_len = q_len + past
            else:
                q_len, kv_len = int(base.shape[-2]), int(base.shape[-1])
            dtype = base.dtype if base is not None and base.is_floating_point() else hidden.dtype
            new = knockout_mask(base, self.image_positions, q_len, kv_len, dtype, hidden.device,
                                self.answer_position)
            if new is None:
                return None
            self.n_masked += 1
            return args, {**kwargs, "attention_mask": new}
        return hook


@contextlib.contextmanager
def knockout(target: Any, layer: int, image_positions: Sequence[int], answer_position: int | None = None,
             attn_implementation: str | None = R2_ATTN_IMPLEMENTATION,
             n_layers: int | None = None) -> Iterator[Knockout]:
    """Inside the block, LLM decoder layer `layer` (0-based) masks the image-token keys for the answer query and
    any later positions (all heads, additive -inf); every other layer is unchanged (R2.2).

    answer_position: the answer query's position (None: the last position of each forward).
    attn_implementation: "eager" (R2 default) switches the LLM decoder for the block; None keeps the current one
    (the hook also handles sdpa's masks). `target` is a ModelBundle or a model.
    """
    layers = decoder_layers(target, n_layers)
    if not 0 <= int(layer) < len(layers):
        raise IndexError(f"layer {layer} out of range for {len(layers)} decoder layers")
    if answer_position is not None and int(answer_position) < 0:
        raise ValueError(f"answer_position must be non-negative, got {answer_position}")
    switch = (eager_attention(target, attn_implementation, n_layers=len(layers)) if attn_implementation is not None
              else contextlib.nullcontext(None))
    with switch as rec:
        current = llm_attn_implementation(target, len(layers))
        ko = Knockout(layer=int(layer), image_positions=check_positions(image_positions),
                      answer_position=None if answer_position is None else int(answer_position),
                      attn_implementation=current,
                      previous_attn_implementation=rec["previous_attn_implementation"] if rec else current)
        handle = layers[ko.layer].self_attn.register_forward_pre_hook(ko._hook(), with_kwargs=True)
        try:
            yield ko
        finally:
            handle.remove()
