"""KV bridge for Inkling-2-Mini's looped layers: per looped layer ``l`` and later pass ``p``, a low-rank residual map
from a token's pass-1 keys and values at ``l`` to its pass-``p`` keys and values at ``l``:

    x = [K1 ; V1]                       (the token's stored pass-1 key and value, all KV heads, 2 * kv_heads * head_dim)
    [dK ; dV] = B_lp (A_lp x)           (rank r, B_lp zero at initialization)
    K_p = K1 + dK,  V_p = V1 + dV

The input is what the KV cache already holds (keys after the L2 clip, values after the unweighted RMS norm, the exact
tensors ``cache.update`` stores; Mini has no rotary embedding, its positions enter as a relative bias on the logits),
so the decode-time write needs nothing the cache lacks. The map acts per token, matching the token-local cross-loop
message of Mini's loop. A zero B makes the output the pass-1 key and value bit for bit, i.e. exactly the KV_COPY_ALL
write (``loopthink_arms.copy_pass1_to_deep``).

Two uses:

* Decode (the loopthink ``KV_BRIDGE_ALL`` arm): :func:`write_last_slot` overwrites the last cache slot of every
  pass-2..P copy of a looped layer with the bridge output, where ``copy_pass1_to_deep(..., "last")`` writes pass 1.
* Training (``KVBridgeHooks``): a teacher-forced forward in which chosen positions' pass-2..P keys and values come from
  the bridge for every LATER query, while each chosen token's own query still reads its own computed key and value,
  as in a decode where the slot is overwritten after that token's forward. The exact diagonal is what
  :func:`kv_bridge_attention` adds over the eager attention; with no substitution it calls the stock attention
  function with the same arguments, so a teacher forward stays the release bit for bit.

Torch and transformers only, so the loopthink harness imports it without the trainer stack."""

from __future__ import annotations

import copy
import json
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

BRIDGE_FORMAT = "inkling2-kv-bridge/v1"
ATTN_NAME = "inkling2_kv_bridge"
WEIGHTS_FILE = "kv_bridge.safetensors"
CONFIG_FILE = "kv_bridge_config.json"


def key(layer: int, p: int) -> str:
    return f"l{layer}_p{p}"


def deep_offset(num_layers: int, loop_start: int, loop_end: int, p: int) -> int:
    """The cache offset of pass ``p`` (2..P) of the looped layers, as ``Inkling2LoopTextModel.forward`` computes it."""
    return num_layers + (p - 2) * (loop_end - loop_start) - loop_start


class KVBridge(nn.Module):
    """``down[l_p]`` (2D -> r, the default ``nn.Linear`` init) and ``up[l_p]`` (r -> 2D, zero) for each looped layer
    ``l`` and pass ``p`` in ``passes`` (2..P); D = kv_heads * head_dim of that layer. Parameters stay fp32; inputs are
    cast to fp32 and the delta back to the input dtype before it is added."""

    def __init__(self, layers: dict[int, tuple[int, int]], passes: list[int], rank: int = 64):
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        if not passes or min(passes) < 2:
            raise ValueError(f"passes must be later passes (>= 2), got {passes}")
        self.layer_dims = {int(k): (int(v[0]), int(v[1])) for k, v in layers.items()}
        self.passes = sorted(int(p) for p in passes)
        self.rank = int(rank)
        self.down = nn.ModuleDict()
        self.up = nn.ModuleDict()
        for layer, (heads, dim) in sorted(self.layer_dims.items()):
            width = 2 * heads * dim
            for p in self.passes:
                self.down[key(layer, p)] = nn.Linear(width, rank, bias=False)
                up = nn.Linear(rank, width, bias=False)
                nn.init.zeros_(up.weight)
                self.up[key(layer, p)] = up
        self.float()

    @classmethod
    def for_text_config(cls, text, rank: int = 64) -> KVBridge:
        """Every looped layer of an ``Inkling2LoopTextConfig`` (sliding layers take the swa head shape) and every pass
        after the first."""
        layers = {}
        for layer in range(text.loop_layer_index_start, text.loop_layer_index_end):
            sliding = text.layer_types[layer] == "hybrid_sliding"
            heads = text.swa_num_key_value_heads if sliding else text.num_key_value_heads
            dim = text.swa_head_dim if sliding else text.head_dim
            layers[layer] = (heads, dim)
        return cls(layers, list(range(2, text.loop_num_passes + 1)), rank)

    def config_dict(self) -> dict:
        return {
            "format": BRIDGE_FORMAT,
            "rank": self.rank,
            "passes": self.passes,
            "layers": {str(k): list(v) for k, v in sorted(self.layer_dims.items())},
            "input": "pass-1 cached key and value of the same layer and token (post L2 clip / RMS norm)",
            "output": "pass-p key and value = pass-1 + up(down([K1; V1]))",
        }

    def delta(self, layer: int, p: int, k1: torch.Tensor, v1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``k1``/``v1``: ``[..., heads, S, dim]`` (the cache layout). Returns ``(dK, dV)`` in the same layout and
        dtype."""
        heads, dim = self.layer_dims[layer]
        if k1.shape[-3:-2] != (heads,) or k1.shape[-1] != dim or v1.shape != k1.shape:
            raise ValueError(f"bridge layer {layer}: key {tuple(k1.shape)} / value {tuple(v1.shape)} vs {heads}x{dim}")
        k_flat = k1.transpose(-3, -2).flatten(-2)  # [..., S, heads*dim]
        v_flat = v1.transpose(-3, -2).flatten(-2)
        x = torch.cat([k_flat, v_flat], dim=-1).float()
        name = key(layer, p)
        out = self.up[name](self.down[name](x))
        dk, dv = out.split(heads * dim, dim=-1)
        shape = (*k_flat.shape[:-1], heads, dim)
        return (
            dk.reshape(shape).transpose(-3, -2).to(k1.dtype),
            dv.reshape(shape).transpose(-3, -2).to(v1.dtype),
        )

    def forward(self, layer: int, p: int, k1: torch.Tensor, v1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dk, dv = self.delta(layer, p, k1, v1)
        return k1 + dk, v1 + dv

    # -- files --------------------------------------------------------------------------------------------------------
    def save(self, directory: str | Path, extra: dict | None = None) -> Path:
        from safetensors.torch import save_file  # noqa: PLC0415

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        state = {name: tensor.detach().float().cpu().contiguous() for name, tensor in self.state_dict().items()}
        save_file(state, str(directory / WEIGHTS_FILE), metadata={"format": BRIDGE_FORMAT})
        (directory / CONFIG_FILE).write_text(json.dumps({**self.config_dict(), **(extra or {})}, indent=1) + "\n")
        return directory

    @classmethod
    def load(cls, directory: str | Path, map_location="cpu") -> KVBridge:
        from safetensors.torch import load_file  # noqa: PLC0415

        directory = Path(directory)
        config = json.loads((directory / CONFIG_FILE).read_text())
        if config.get("format") != BRIDGE_FORMAT:
            raise ValueError(f"{directory}: bridge format {config.get('format')!r}, expected {BRIDGE_FORMAT}")
        bridge = cls({int(k): tuple(v) for k, v in config["layers"].items()}, config["passes"], config["rank"])
        state = load_file(str(directory / WEIGHTS_FILE), device=str(map_location))
        missing, unexpected = bridge.load_state_dict(state, strict=True), None
        del missing, unexpected
        return bridge

    def check_text_config(self, text) -> None:
        """Raise unless this bridge covers exactly ``text``'s looped layers (head shapes included) and later passes."""
        want = KVBridge.for_text_config(text, self.rank)
        if want.layer_dims != self.layer_dims or want.passes != self.passes:
            raise ValueError(
                f"bridge covers layers {sorted(self.layer_dims)} passes {self.passes}; the model loops "
                f"{sorted(want.layer_dims)} at passes {want.passes} (or head shapes differ)"
            )


# -- decode: the KV_BRIDGE_ALL write ----------------------------------------------------------------------------------
@torch.no_grad()
def write_last_slot(bridge: KVBridge, layers, loop_start: int, loop_end: int, num_layers: int) -> int:
    """For every looped layer ``i`` and pass ``p`` of the bridge: cache layer ``i + offset(p)``'s LAST key/value slot
    <- ``bridge(i, p, K1_last, V1_last)`` with ``K1``/``V1`` cache layer ``i``'s last slot (full and sliding layers
    alike: both append the token the last forward ingested at the end). Only ``.keys`` / ``.values`` of the pass-2..P
    copies change; short-conv states and every other layer stay. Returns the number of destination layers written."""
    written = 0
    for i in range(loop_start, loop_end):
        src = layers[i]
        k1, v1 = src.keys[:, :, -1:, :], src.values[:, :, -1:, :]
        for p in bridge.passes:
            dst = layers[i + deep_offset(num_layers, loop_start, loop_end, p)]
            if tuple(dst.keys.shape) != tuple(src.keys.shape):
                raise RuntimeError(
                    f"cache layer {i} pass {p}: {tuple(dst.keys.shape)} vs pass 1 {tuple(src.keys.shape)}"
                )
            k_new, v_new = bridge(
                i, p, k1.to(next(bridge.parameters()).device), v1.to(next(bridge.parameters()).device)
            )
            dst.keys[:, :, -1:, :] = k_new.to(dst.keys.device, dst.keys.dtype)
            dst.values[:, :, -1:, :] = v_new.to(dst.values.device, dst.values.dtype)
            written += 1
    return written


# -- training: substitution hooks and the exact-diagonal attention ----------------------------------------------------
def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def _stock_eager():
    import transformers.models.inkling2_loop.modeling_inkling2_loop as modeling  # noqa: PLC0415

    return modeling.eager_attention_forward


def kv_bridge_attention(
    module,
    query,
    key_states,
    value_states,
    attention_mask,
    scaling,
    dropout=0.0,
    position_bias=None,
    sinks=None,
    **kwargs,
):
    """The attention interface of the hooked looped layers. Without a substitution stash on ``module`` (every pass-1
    call, every teacher call): the stock eager function with the same arguments. With one: the eager computation with
    ``key_states``/``value_states`` already holding the bridge rows at the substituted positions, plus the exact
    diagonal: a substituted position's own query scores and reads its own computed key and value (the stash's
    ``k_true``/``v_true``), as in a decode where that slot is overwritten only after the token's forward."""
    stash = module.__dict__.pop("_kvb_stash", None)
    if stash is None:
        return _stock_eager()(
            module,
            query,
            key_states,
            value_states,
            attention_mask,
            scaling=scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
            **kwargs,
        )
    if dropout:
        raise RuntimeError("kv bridge attention: attention dropout must be 0")
    sub, k_true, v_true = stash["sub"], stash["k_true"], stash["v_true"]
    n_rep = module.num_key_value_groups
    keys, values = _repeat_kv(key_states, n_rep), _repeat_kv(value_states, n_rep)
    q_len, kv_len = query.shape[-2], keys.shape[-2]
    if q_len != kv_len or sub.shape[-1] != q_len:
        raise RuntimeError(
            f"kv bridge attention trains on uncached forwards: q {q_len}, kv {kv_len}, mask {tuple(sub.shape)}"
        )
    weights = torch.matmul(query, keys.transpose(2, 3)) * scaling
    own = (query * _repeat_kv(k_true, n_rep)).sum(-1) * scaling  # [B, H, S]: each query against its own true key
    eye = torch.eye(q_len, dtype=torch.bool, device=query.device)
    diag = eye[None, None] & sub[:, None, :, None]  # [B, 1, S, S]: (i, i) of a substituted i
    weights = torch.where(diag, own[..., :, None].to(weights.dtype), weights)
    if position_bias is not None:
        weights = weights + position_bias
    if attention_mask is not None:
        weights = weights + attention_mask
    if sinks is not None:
        combined = torch.cat([weights, sinks], dim=-1).float()
        probs = torch.softmax(combined, dim=-1)[..., :-1].to(query.dtype)
    else:
        probs = torch.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
    # a substituted diagonal reads its true value: drop the bridge value from the product, add p_own * v_true in fp32
    out = torch.matmul(torch.where(diag, torch.zeros_like(probs), probs), values)
    p_own = torch.where(sub[:, None, :], torch.diagonal(probs, dim1=-2, dim2=-1), torch.zeros_like(probs[..., 0]))
    out = (out.float() + p_own.float()[..., None] * _repeat_kv(v_true, n_rep).float()).to(query.dtype)
    return out.transpose(1, 2).contiguous(), probs


def register_attention() -> None:
    from transformers import AttentionInterface  # noqa: PLC0415

    AttentionInterface.register(ATTN_NAME, kv_bridge_attention)


class KVBridgeHooks:
    """Forward hooks on every looped layer's ``self_attn.k_proj`` / ``v_proj`` (their outputs are the stored key and
    value, ``[B, heads, S, dim]``), told apart by pass through the ``cache_offset`` keyword each call carries, plus the
    per-module attention routing to :func:`kv_bridge_attention` (each looped ``self_attn`` gets a config copy naming
    it; the backbone's own config, and so its masks, stay as loaded). Modes, set with :meth:`scope`:

    * ``None``: nothing recorded, nothing changed (the routed attention calls the stock eager function).
    * ``"capture"``: record pass-1 K/V (``k1``, ``v1``) and every later pass's computed K/V (``target``), detached; no
      output changes (the teacher).
    * ``"student"``: record pass-1 K/V, and at passes 2..P replace the rows ``sub`` marks ([B, S] bool) with the
      bridge's map of that forward's own pass-1 K/V, leaving the diagonal exact.

    Requires the model to run eager attention (the loopthink harness and the bridge recipe both do)."""

    def __init__(self, text_model: nn.Module, bridge: KVBridge):
        config = text_model.config
        if getattr(config, "_attn_implementation", None) not in (None, "eager"):
            raise ValueError(
                f"KV bridge training needs eager attention; the model runs {config._attn_implementation!r} "
                "(set attn_implementation: eager)"
            )
        bridge.check_text_config(config)
        self.bridge = bridge
        self.L = config.num_hidden_layers
        self.ls, self.le = config.loop_layer_index_start, config.loop_layer_index_end
        self.passes = config.loop_num_passes
        self.offset_to_pass = {0: 1} | {deep_offset(self.L, self.ls, self.le, p): p for p in range(2, self.passes + 1)}
        self.mode: str | None = None
        self.sub: torch.Tensor | None = None
        self.k1: dict[int, torch.Tensor] = {}
        self.v1: dict[int, torch.Tensor] = {}
        self.target: dict[tuple[int, int, str], torch.Tensor] = {}
        self._pending_v: dict[tuple[int, int], torch.Tensor] = {}
        self.calls = {"k": 0, "v": 0, "substituted": 0}
        self._handles = []
        self._configs = {}
        register_attention()
        layers = text_model.layers
        for layer in range(self.ls, self.le):
            attn = layers[layer].self_attn
            self._configs[layer] = attn.config
            routed = copy.copy(attn.config)
            routed._attn_implementation_internal = ATTN_NAME
            attn.config = routed
            self._handles.append(attn.k_proj.register_forward_hook(self._hook(layer, "k", attn), with_kwargs=True))
            self._handles.append(attn.v_proj.register_forward_hook(self._hook(layer, "v", attn), with_kwargs=True))
        self._layers = layers

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []
        for layer, config in self._configs.items():
            self._layers[layer].self_attn.config = config
        self._configs = {}

    def clear(self) -> None:
        self.k1, self.v1, self.target, self._pending_v = {}, {}, {}, {}

    @contextmanager
    def scope(self, mode: str | None, sub: torch.Tensor | None = None):
        if mode not in (None, "capture", "student"):
            raise ValueError(mode)
        if mode == "student" and (sub is None or sub.dtype != torch.bool or sub.dim() != 2):
            raise ValueError("student mode needs a [B, S] bool substitution mask")
        prev = (self.mode, self.sub)
        self.mode, self.sub = mode, sub
        try:
            yield self
        finally:
            self.mode, self.sub = prev
            for layer in range(self.ls, self.le):  # a raised forward must not leave a stash for the next call
                self._layers[layer].self_attn.__dict__.pop("_kvb_stash", None)

    def _hook(self, layer: int, which: str, attn: nn.Module):
        def hook(module, args, kwargs, output):
            if self.mode is None:
                return None
            p = self.offset_to_pass.get(int(kwargs.get("cache_offset", 0) or 0))
            if p is None:
                raise RuntimeError(
                    f"kv bridge hook: layer {layer} got an unknown cache_offset {kwargs.get('cache_offset')}"
                )
            self.calls[which] += 1
            if p == 1:
                (self.k1 if which == "k" else self.v1)[layer] = output.detach()
                return None
            if self.mode == "capture":
                self.target[(layer, p, which)] = output.detach()
                return None
            # student, pass p >= 2
            sub = self.sub.to(output.device)
            if sub.shape != (output.shape[0], output.shape[-2]):
                raise RuntimeError(f"kv bridge: mask {tuple(sub.shape)} vs states {tuple(output.shape)}")
            if which == "k":
                k_hat, v_hat = self.bridge(layer, p, self.k1[layer], self.v1[layer])
                self._pending_v[(layer, p)] = v_hat
                attn.__dict__["_kvb_stash"] = {"sub": sub, "k_true": output, "v_true": None}
                self.calls["substituted"] += 1
                return torch.where(sub[:, None, :, None], k_hat.to(output.dtype), output)
            v_hat = self._pending_v.pop((layer, p))
            stash = attn.__dict__.get("_kvb_stash")
            if stash is None:
                raise RuntimeError(f"kv bridge: layer {layer} pass {p} value hook ran without its key hook")
            stash["v_true"] = output
            return torch.where(sub[:, None, :, None], v_hat.to(output.dtype), output)

        return hook


def sample_substitution_mask(
    attention_mask: torch.Tensor, rate: float, generator: torch.Generator, min_position: int = 1
) -> torch.Tensor:
    """[B, S] bool: each real position at index >= ``min_position`` drawn with probability ``rate``; at least one per
    row with a real position past ``min_position`` (so every row supervises something)."""
    real = attention_mask.bool().cpu()
    draw = torch.rand(real.shape, generator=generator) < rate
    eligible = real.clone()
    eligible[:, :min_position] = False
    sub = draw & eligible
    for row in range(sub.shape[0]):
        if not sub[row].any() and eligible[row].any():
            idx = eligible[row].nonzero().flatten()
            sub[row, idx[torch.randint(len(idx), (1,), generator=generator)]] = True
    return sub.to(attention_mask.device)


def gate_after_first(sub: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """[B, S] bool over LOGIT positions t: True where t > the row's first substituted position and t is real. With the
    exact diagonal, logits at t depend on substitutions at positions < t only."""
    seq = sub.shape[-1]
    positions = torch.arange(seq, device=sub.device)[None, :]
    first = torch.where(sub.any(-1), sub.float().argmax(-1), torch.full_like(sub[:, 0], seq, dtype=torch.long))
    return (positions > first[:, None]) & attention_mask.bool()
