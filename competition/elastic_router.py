"""Elastic-Loop adaptive depth router (research/elastic_loop/NEON-adaptive-router-plan.md Section 2).

A request goes to one of three depths: 1 (the 1-pass adapter), 2 (the 2-pass adapter) or 3 (pristine stock Mini).
Two learned routers share one model and one policy:

* ``PreludeRouter`` (kind ``prelude``): the pristine 6-layer prelude's hidden states on the rendered prompt,
  ``z_pre = [L2Norm(h[-1]), L2Norm(mean_t h[t])]`` (2 x hidden_size), standardized and projected by PCA to ``k``
  components, plus 4 request scalars (``log(prompt_tokens)``, ``has_tools``, ``code_line_count``,
  ``latex_cmd_count``). The probe runs ``embed_tokens`` and ``layers[0 .. loop_start - 1]`` only (``use_cache=False``),
  stopped by :class:`StopAfterPrelude`: no looped core layer, coda layer, final norm or LM head runs. Both adapters
  touch the prelude (their text_tower manifest holds every layer's attention projections, layers 0-5 included), so
  the probe must run on the pristine weights: the eval switches the bank to ``pristine`` first.
* ``PromptOnlyRouter`` (kind ``prompt``): 12 surface features of the request (:data:`PROMPT_FEATURES`), no GPU.

Neither reads an item's ``domain``, ``source``, ``id``, ``level`` or any gold / post-generation field: features come
from :class:`RouterRequest` (rendered prompt ids, prompt text, the API ``tools`` schema) only. A request with
``tools`` goes to depth 3 structurally (P1 / P2 never trained on tool-call tokens); the learned model never sees it.

Model, per depth d: an L2-regularized logistic regression ``p_d(x) = P(correct at d | x)`` (optional temperature on
its logit) and a ridge regression of ``log(seconds)`` giving ``s_d(x) = exp(mu_d(x) + sigma_d^2 / 2)``. Policy:
``argmax_d p_d(x) - lambda * s_d(x)`` (ties go to the deeper depth). :func:`fit_router` picks ``(k, C)`` by mean
out-of-fold log loss over 5 stratified folds, ``alpha`` by out-of-fold log-time MSE, temperatures on the OOF logits,
and freezes the largest ``lambda`` whose OOF policy keeps accuracy within 1.5 pp of depth 3 and gives every depth
>= 15 % of items (>= 10 % of non-tool items at depth 3); then refits on every non-tool item. Those OOF numbers reused
their labels for the choices, so they are reported as post-selection diagnostics only. The router's estimate is
nested: the whole selection (k, C, alpha, temperatures, lambda) reruns inside each outer fold's training part (its own
5 inner folds) and routes the held-out outer fold, so its policy accuracy and its shuffled-control p-value come from
labels no choice saw. A router is eligible (returned, selectable) only when the full selection is feasible AND the
nested policy beats its depth-count-preserving shuffled control at ``p_acc <`` :data:`SHUFFLE_P_ACC`;
:func:`compare_routers` never selects an ineligible router (no eligible router: no router). The artifact is a
byte-deterministic ``.npz`` (:func:`save_artifact`) whose sha256 binds an eval run (``inkling2_elastic_eval.py
--router prelude``).

numpy only, except :class:`StopAfterPrelude` / :func:`prelude_hidden` (torch, imported lazily).
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import re
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROUTER_VERSION = "router-v1"
DEPTHS = (1, 2, 3)
TOOL_DEPTH = 3
KINDS = ("prelude", "prompt")

# --- pre-registered fitting constants (NEON-adaptive-router-plan.md Section 2.2) --------------------------------------
N_FOLDS = 5
K_GRID = (16, 32, 64)
C_GRID = (0.03, 0.1, 0.3, 1.0, 3.0)
ALPHA_GRID = (1.0, 10.0, 100.0)
ECE_TEMPERATURE_THRESHOLD = 0.05
ACC_TOLERANCE_PP = 1.5
MIN_DEPTH_SHARE = 0.15
MIN_NONTOOL_DEPTH3_SHARE = 0.10
LAMBDA_GRID = tuple(float(x) for x in np.concatenate([[0.0], np.geomspace(1e-5, 1.0, 241)]))
TEMPERATURE_GRID = tuple(float(x) for x in np.geomspace(0.25, 4.0, 161))
FOLD_SEED = "elastic-loop-router-v1"
PERMUTATIONS = 10_000
PERMUTATION_SEED = 2026
SHUFFLE_P_ACC = 0.05  # the plan's selection rule: a router must beat its shuffled control (p_acc < 0.05)
SELECTION_SPEEDUP = 1.02  # ... and prelude ships over prompt-only only when >= 2 % faster at matched accuracy (or not
# less accurate at matched latency)
# the locked evaluation budget (NEON-eval-budget.md Section 1): every Stage-4+ split (cal_mixed_360, dev_mixed_160,
# test_mixed_680, varloop_280) and every router's calibration labels at effort high, max_new_tokens 3072, greedy
EVAL_BUDGET = {"effort": "high", "max_new_tokens": 3072}

# the live routed timing protocol of a learned router (``inkling2_elastic_eval.py``; bound in the run fingerprint as
# ``routed_timing`` and checked by router_gates.py). v2: each routed span starts from the previous ROUTED request's
# state; a routed record and its static record are one generation (``generation_sha256``), written together
ROUTED_TIMING_PROTOCOL = "routed-span-v2"
# router features (``inkling2_elastic_eval.py --mode router_features``): v3 records the weights and code they came from
FEATURE_VERSION = "router-features-v3"
# what every feature shard of one fit must share (load_features) and what fit_router binds to the calibration run
FEATURE_IDENTITY_KEYS = (
    "data_sha256", "effort", "experts", "prelude_layer", "pooling", "feature_version", "router_version", "model",
    "snapshot_revision", "tokenizer", "probe_weights", "adapters",
)  # fmt: skip


def prompt_ids_digest(prompt_ids: Sequence[int]) -> str:
    """sha256 of rendered prompt token ids (little-endian int64): pairs feature rows with eval records by content."""
    return hashlib.sha256(np.asarray(list(prompt_ids), dtype="<i8").tobytes()).hexdigest()


# =====================================================================================================================
# request features (domain-blind)


@dataclass(frozen=True)
class RouterRequest:
    """What a router may read of a request: the rendered prompt token ids, the prompt text and the API ``tools``."""

    prompt_ids: tuple[int, ...]
    text: str
    tools: tuple = ()

    @classmethod
    def from_item(cls, item: dict, prompt_ids: Sequence[int]) -> RouterRequest:
        """The request view of an eval row: its ``prompt`` and ``tools`` only (never domain / source / id / gold)."""
        return cls(tuple(int(t) for t in prompt_ids), str(item["prompt"]), tuple(item.get("tools") or ()))

    @property
    def has_tools(self) -> bool:
        return bool(self.tools)


_FENCE = re.compile(r"```[^\n`]*\n(.*?)(?:```|\Z)", re.S)
_CODE_LINE = re.compile(
    r"^\s*(?:def |class |return\b|for |while |if |elif |else:|try:|except\b|with |import |from \S+ import |assert |"
    r"del |print\(|[A-Za-z_][\w.\[\]'\"]*\s*(?:[-+*/%|&^]|//|\*\*)?=(?!=)|[A-Za-z_][\w.]*\(.*\)\s*$)"
)
_LATEX_CMD = re.compile(r"\\[A-Za-z]+")
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")
_OPTION_LINE = re.compile(r"(?m)^\s*\(?([A-J])[).:]\s")
# IFEval-style verifiable-constraint cues (lower-cased substring counts)
CONSTRAINT_CUES = (
    "at least",
    "at most",
    "exactly",
    "no more than",
    "less than",
    "fewer than",
    "do not",
    "don't",
    "must",
    "should not",
    "without using",
    "in all lowercase",
    "in all capital",
    "uppercase",
    "lowercase",
    "wrap your",
    "wrapped in",
    "double quotation",
    "json format",
    "bullet point",
    "markdown",
    "highlight",
    "section",
    "paragraph",
    "words",
    "sentences",
    "placeholder",
    "postscript",
    "p.s.",
    "end your response",
    "title",
    "comma",
    "repeat the request",
    "two different responses",
)
_AST_OP_NODES = (ast.Call, ast.BinOp, ast.AugAssign, ast.Subscript, ast.Compare, ast.BoolOp, ast.UnaryOp, ast.Delete)
_AST_SKIP_STMTS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.Pass)


def code_blocks(text: str) -> list[str]:
    """The bodies of the text's fenced code blocks (an unclosed last fence runs to the end)."""
    return _FENCE.findall(text)


def code_line_count(text: str) -> int:
    """Non-empty lines inside fenced code blocks plus code-looking lines outside them."""
    blocks = code_blocks(text)
    inside = sum(1 for b in blocks for line in b.splitlines() if line.strip())
    outside = _FENCE.sub("", text)
    return inside + sum(1 for line in outside.splitlines() if _CODE_LINE.match(line))


def ast_op_count(text: str) -> int:
    """Operations in the text's Python: per fenced block that parses, its statements (no def / class / import / pass)
    plus its call, arithmetic, subscript, comparison, boolean, unary, augmented-assignment and del nodes."""
    total = 0
    for block in code_blocks(text):
        try:
            tree = ast.parse(block)
        except (SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.stmt) and not isinstance(node, _AST_SKIP_STMTS):
                total += 1
            if isinstance(node, _AST_OP_NODES):
                total += 1
    return total


def latex_cmd_count(text: str) -> int:
    return len(_LATEX_CMD.findall(text))


def constraint_cue_count(text: str) -> int:
    low = text.lower()
    return sum(low.count(c) for c in CONSTRAINT_CUES)


def has_options_a_j(text: str) -> bool:
    """Three or more distinct option lines ``A.`` / ``(B)`` / ``C:`` ... ``J``."""
    return len(set(_OPTION_LINE.findall(text))) >= 3


PROMPT_FEATURES = (
    "log_prompt_tokens",
    "has_tools",
    "has_def_f",
    "code_lines",
    "ast_op_count",
    "latex_cmd_count",
    "digit_count",
    "sentence_count",
    "question_marks",
    "has_options_A_J",
    "constraint_cue_count",
    "chars_per_tok",
)
PRELUDE_SCALARS = ("log_prompt_tokens", "has_tools", "code_line_count", "latex_cmd_count")


def prompt_features(req: RouterRequest) -> np.ndarray:
    """The 12 :data:`PROMPT_FEATURES` of a request (float64)."""
    text, n = req.text, max(1, len(req.prompt_ids))
    return np.array(
        [
            math.log(n),
            float(req.has_tools),
            float("def f(" in text),
            float(code_line_count(text)),
            float(ast_op_count(text)),
            float(latex_cmd_count(text)),
            float(sum(c.isdigit() for c in text)),
            float(len(_SENTENCE_END.findall(text))),
            float(text.count("?")),
            float(has_options_a_j(text)),
            float(constraint_cue_count(text)),
            len(text) / n,
        ],
        dtype=np.float64,
    )


def prelude_scalars(req: RouterRequest) -> np.ndarray:
    """The 4 :data:`PRELUDE_SCALARS` of a request (float64)."""
    return np.array(
        [
            math.log(max(1, len(req.prompt_ids))),
            float(req.has_tools),
            float(code_line_count(req.text)),
            float(latex_cmd_count(req.text)),
        ],
        dtype=np.float64,
    )


def pool_prelude(h: np.ndarray) -> np.ndarray:
    """``[L2Norm(h[-1]), L2Norm(mean_t h[t])]`` of one prompt's prelude states ``h`` ([T, H]) as float32 [2H]."""
    h = np.asarray(h, dtype=np.float64)
    if h.ndim != 2 or h.shape[0] < 1:
        raise ValueError(f"prelude states must be [T, H], got {h.shape}")

    def l2(v):
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    return np.concatenate([l2(h[-1]), l2(h.mean(axis=0))]).astype(np.float32)


# =====================================================================================================================
# the prelude probe (torch)


class _PreludeDone(Exception):
    """Control flow: carries the last prelude layer's output out of the text model's forward."""

    def __init__(self, hidden):
        super().__init__("prelude done")
        self.hidden = hidden


class CoreLayerRan(RuntimeError):
    """A looped core / coda layer started during a prelude probe."""


class StopAfterPrelude:
    """Within the block, a forward of the text model ``lm`` stops right after its last prelude layer
    (``layers[loop_layer_index_start - 1]``): a forward hook raises with that layer's output, and a pre-hook on every
    later layer refuses to run (:class:`CoreLayerRan`), so the core, coda, final norm and head never run. Both hooks
    are removed on exit. ``run(**forward_kwargs)`` returns the prelude output ``[B, T, H]``."""

    def __init__(self, lm):
        self.lm = lm
        self.start = int(lm.config.loop_layer_index_start)
        if not 1 <= self.start <= len(lm.layers):
            raise ValueError(f"loop_layer_index_start {self.start} outside 1..{len(lm.layers)}")
        self._handles: list = []

    def __enter__(self) -> StopAfterPrelude:
        def stop(module, args, output):
            raise _PreludeDone(output[0] if isinstance(output, tuple) else output)

        def refuse(module, args, kwargs=None):
            raise CoreLayerRan("a layer after the prelude started during a prelude probe")

        self._handles.append(self.lm.layers[self.start - 1].register_forward_hook(stop))
        self._handles += [layer.register_forward_pre_hook(refuse) for layer in self.lm.layers[self.start :]]
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def run(self, **forward_kwargs):
        try:
            self.lm(**forward_kwargs)
        except _PreludeDone as done:
            return done.hidden
        raise RuntimeError("the text model returned without running its last prelude layer")


def prelude_hidden(lm, prompt_ids: Sequence[int]) -> np.ndarray:
    """The pristine prelude's output on one prompt, [T, H] float32 (cacheless, inference mode). The caller makes the
    live weights pristine first."""
    import torch  # noqa: PLC0415 - the numpy fitting path never needs torch

    device = lm.embed_tokens.weight.device
    with torch.inference_mode(), StopAfterPrelude(lm) as stop:
        h = stop.run(input_ids=torch.tensor([list(prompt_ids)], device=device), use_cache=False)
    return h[0].float().cpu().numpy()


def text_model(model):
    """The ``Inkling2LoopTextModel`` of a conditional-generation model (``model.model.language_model``)."""
    inner = model.model
    return inner.language_model if hasattr(inner, "language_model") else inner


# =====================================================================================================================
# numpy model pieces


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> Standardizer:
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std = np.where(std > 1e-8, std, 1.0)  # a constant column standardizes to 0
        return cls(mean, std)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


@dataclass
class Pca:
    """Column-standardized PCA of ``z`` to ``k`` whitened scores (components sign-fixed: largest |loading| > 0)."""

    std: Standardizer
    components: np.ndarray  # [k, D]
    score_std: np.ndarray  # [k]

    @classmethod
    def fit(cls, z: np.ndarray, k: int) -> Pca:
        st = Standardizer.fit(z)
        zs = st(z)
        k = min(k, zs.shape[0] - 1, zs.shape[1])
        _, s, vt = np.linalg.svd(zs, full_matrices=False)
        comps = vt[:k]
        signs = np.sign(comps[np.arange(k), np.abs(comps).argmax(axis=1)])
        comps = comps * np.where(signs == 0, 1.0, signs)[:, None]
        score_std = s[:k] / math.sqrt(zs.shape[0])
        return cls(st, comps, np.where(score_std > 1e-8, score_std, 1.0))

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return (self.std(z) @ self.components.T) / self.score_std


def fit_logistic(x: np.ndarray, y: np.ndarray, c: float, iters: int = 100, tol: float = 1e-9) -> np.ndarray:
    """L2 logistic regression by Newton's method: minimizes ``C * sum(log loss) + |w|^2 / 2`` (the intercept carries a
    1e-4 ridge only, so a one-class fold stays finite). Returns ``[b, w...]``."""
    n, p = x.shape
    a = np.hstack([np.ones((n, 1)), x])
    reg = np.diag(np.r_[1e-4, np.ones(p)])
    w = np.zeros(p + 1)
    for _ in range(iters):
        mu = _sigmoid(a @ w)
        g = c * a.T @ (mu - y) + reg @ w
        h = c * (a.T * (mu * (1 - mu))) @ a + reg
        step = np.linalg.solve(h, g)
        w -= step
        if np.max(np.abs(step)) < tol:
            break
    return w


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Ridge with an unpenalized intercept: ``([b, w...], residual variance)``."""
    xm, ym = x.mean(axis=0), y.mean()
    xc = x - xm
    w = np.linalg.solve(xc.T @ xc + alpha * np.eye(x.shape[1]), xc.T @ (y - ym))
    b = ym - xm @ w
    resid = y - (b + x @ w)
    return np.r_[b, w], float(np.mean(resid**2))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over ``bins`` equal-width probability bins."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(p[m].mean() - y[m].mean())
    return float(total / len(p))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """The temperature on :data:`TEMPERATURE_GRID` minimizing the log loss of ``sigmoid(logit / T)``."""
    losses = [log_loss(_sigmoid(logits / t), y) for t in TEMPERATURE_GRID]
    return TEMPERATURE_GRID[int(np.argmin(losses))]


def choose_depths(p: np.ndarray, s: np.ndarray, lam: float, has_tools: np.ndarray | None = None) -> np.ndarray:
    """``argmax_d p[:, d] - lam * s[:, d]`` over :data:`DEPTHS` (columns in that order); ties go to the deeper depth;
    rows with ``has_tools`` go to :data:`TOOL_DEPTH`."""
    u = p - lam * s
    rev = u[:, ::-1]  # deepest first: argmax returns the first maximum
    d = np.array(DEPTHS)[::-1][np.argmax(rev, axis=1)]
    if has_tools is not None:
        d = np.where(has_tools, TOOL_DEPTH, d)
    return d


# =====================================================================================================================
# the fitted router


@dataclass
class Transform:
    """Raw features -> model inputs: (prelude) PCA scores of ``z`` + standardized scalars, or (prompt) standardized
    prompt features."""

    kind: str
    scalars: Standardizer
    pca: Pca | None = None

    @classmethod
    def fit(cls, kind: str, scal: np.ndarray, z: np.ndarray | None, k: int | None) -> Transform:
        pca = Pca.fit(z, k) if kind == "prelude" else None
        return cls(kind, Standardizer.fit(scal), pca)

    def __call__(self, scal: np.ndarray, z: np.ndarray | None) -> np.ndarray:
        parts = [self.pca(z)] if self.pca is not None else []
        return np.hstack([*parts, self.scalars(scal)])


@dataclass
class DepthModel:
    transform: Transform
    logit_w: np.ndarray  # [3, p + 1]
    ridge_w: np.ndarray  # [3, p + 1]
    sigma2: np.ndarray  # [3]
    temperature: np.ndarray = field(default_factory=lambda: np.ones(3))

    @classmethod
    def fit(cls, kind, scal, z, y, logt, *, k, c, alpha) -> DepthModel:
        tr = Transform.fit(kind, scal, z, k)
        x = tr(scal, z)
        lw = np.stack([fit_logistic(x, y[:, j], c) for j in range(len(DEPTHS))])
        fits = [fit_ridge(x, logt[:, j], alpha) for j in range(len(DEPTHS))]
        return cls(tr, lw, np.stack([w for w, _ in fits]), np.array([v for _, v in fits]))

    def logits(self, scal, z) -> np.ndarray:
        x = self.transform(scal, z)
        return np.hstack([np.ones((len(x), 1)), x]) @ self.logit_w.T

    def predict(self, scal, z) -> tuple[np.ndarray, np.ndarray]:
        """``(p [n, 3], s [n, 3])``: calibrated P(correct) and expected seconds per depth."""
        x = self.transform(scal, z)
        a = np.hstack([np.ones((len(x), 1)), x])
        p = _sigmoid((a @ self.logit_w.T) / self.temperature)
        s = np.exp(a @ self.ridge_w.T + 0.5 * self.sigma2)
        return p, s


@dataclass
class Decision:
    depth: int
    p: list[float] | None
    s: list[float] | None
    utility: list[float] | None
    guard: str | None  # "has_tools" when the structural tool guard decided


@dataclass
class DepthRouter:
    """A frozen router: ``decide(request, z_pre)``; ``z_pre`` (``pool_prelude`` of the pristine prelude) is needed by
    kind ``prelude`` only."""

    kind: str
    model: DepthModel
    lam: float
    meta: dict
    sha256: str | None = None

    @property
    def needs_prelude(self) -> bool:
        return self.kind == "prelude"

    def raw(self, req: RouterRequest) -> np.ndarray:
        return (prelude_scalars if self.kind == "prelude" else prompt_features)(req)[None, :]

    def decide(self, req: RouterRequest, z_pre: np.ndarray | None = None) -> Decision:
        if req.has_tools:
            return Decision(TOOL_DEPTH, None, None, None, "has_tools")
        if self.needs_prelude:
            if z_pre is None:
                raise ValueError("a prelude router needs the request's prelude features")
            z = np.asarray(z_pre, dtype=np.float64).reshape(1, -1)
            if z.shape[1] != self.model.transform.pca.components.shape[1]:
                raise ValueError(f"prelude features of width {z.shape[1]}, the router was fitted on another width")
        else:
            z = None
        p, s = self.model.predict(self.raw(req), z)
        d = int(choose_depths(p, s, self.lam)[0])
        u = p - self.lam * s
        return Decision(d, p[0].tolist(), s[0].tolist(), u[0].tolist(), None)


# =====================================================================================================================
# artifact io (byte-deterministic npz)


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.lib.format.write_array(buf, np.require(arr, requirements="C"), allow_pickle=False)  # keeps 0-d
    return buf.getvalue()


def write_npz(path: str | Path, arrays: dict[str, np.ndarray]) -> str:
    """An ``np.load``-able ``.npz`` with fixed entry order and timestamps (same arrays -> same bytes); its sha256."""
    path = Path(path)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            zf.writestr(info, _npy_bytes(np.asarray(arrays[name])))
    return sha256_file(path)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def save_artifact(path: str | Path, router: DepthRouter) -> str:
    """Write ``router`` (arrays + JSON meta) to ``path``; returns the file's sha256."""
    m = router.model
    tr = m.transform
    arrays = {
        "logit_w": m.logit_w,
        "ridge_w": m.ridge_w,
        "sigma2": m.sigma2,
        "temperature": m.temperature,
        "scalar_mean": tr.scalars.mean,
        "scalar_std": tr.scalars.std,
    }
    if tr.pca is not None:
        arrays.update(
            z_mean=tr.pca.std.mean.astype(np.float32),
            z_std=tr.pca.std.std.astype(np.float32),
            pca_components=tr.pca.components.astype(np.float32),
            pca_score_std=tr.pca.score_std,
        )
    meta = {**router.meta, "kind": router.kind, "lambda": router.lam, "version": ROUTER_VERSION}
    arrays["meta"] = np.array(json.dumps(meta, sort_keys=True))
    return write_npz(path, arrays)


def load_artifact(path: str | Path, expect_sha256: str | None = None) -> DepthRouter:
    """The router saved at ``path``; refuses a file whose sha256 is not ``expect_sha256`` (when given)."""
    sha = sha256_file(path)
    if expect_sha256 is not None and sha != expect_sha256:
        raise ValueError(f"{path}: sha256 {sha}, expected {expect_sha256}")
    a = read_npz(path)
    meta = json.loads(str(a["meta"]))
    if meta.get("version") != ROUTER_VERSION or meta.get("kind") not in KINDS:
        raise ValueError(f"{path}: not a {ROUTER_VERSION} router artifact ({meta.get('version')}, {meta.get('kind')})")
    pca = None
    if "pca_components" in a:
        pca = Pca(
            Standardizer(a["z_mean"].astype(np.float64), a["z_std"].astype(np.float64)),
            a["pca_components"].astype(np.float64),
            a["pca_score_std"],
        )
    tr = Transform(meta["kind"], Standardizer(a["scalar_mean"], a["scalar_std"]), pca)
    model = DepthModel(tr, a["logit_w"], a["ridge_w"], a["sigma2"], a["temperature"])
    return DepthRouter(meta["kind"], model, float(meta["lambda"]), meta, sha)


# =====================================================================================================================
# feature files (``inkling2_elastic_eval.py --mode router_features``)


def save_features(path: str | Path, rows: list[dict], meta: dict) -> str:
    """Rows ``{"id", "z_pre" (or None), "prompt_features", "prelude_scalars", "has_tools", "probe_sec",
    "prompt_tokens", "prompt_ids_sha256"}`` -> one deterministic ``.npz``; returns its sha256."""
    arrays = {
        "ids": np.array([r["id"] for r in rows]),
        "prompt_ids_sha256": np.array([r["prompt_ids_sha256"] for r in rows]),
        "prompt_features": np.stack([r["prompt_features"] for r in rows]),
        "prelude_scalars": np.stack([r["prelude_scalars"] for r in rows]),
        "has_tools": np.array([bool(r["has_tools"]) for r in rows]),
        "probe_sec": np.array([float(r["probe_sec"]) for r in rows]),
        "prompt_tokens": np.array([int(r["prompt_tokens"]) for r in rows]),
        "meta": np.array(json.dumps(meta, sort_keys=True)),
    }
    if all(r.get("z_pre") is not None for r in rows):
        arrays["z_pre"] = np.stack([np.asarray(r["z_pre"], dtype=np.float32) for r in rows])
    return write_npz(path, arrays)


def load_features(paths: Iterable[str | Path]) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Concatenate feature files (shards of one data file); ``(arrays by name, [meta per file])``. Refuses repeated
    ids and files of different data / settings."""
    parts = [read_npz(p) for p in paths]
    metas = [json.loads(str(p.pop("meta"))) for p in parts]
    for m in metas[1:]:
        diff = [k for k in FEATURE_IDENTITY_KEYS if m.get(k) != metas[0].get(k)]
        if diff:
            raise ValueError(f"feature files differ in {diff}")
    names = set.intersection(*(set(p) for p in parts))
    out = {k: np.concatenate([p[k] for p in parts]) for k in sorted(names)}
    if len(set(out["ids"].tolist())) != len(out["ids"]):
        raise ValueError("feature files repeat an id")
    return out, metas


# =====================================================================================================================
# evaluation-only item strata (never router inputs)


_GROUP_OPS = re.compile(r"proc_(\d+)ops")


def stratum_of(item: dict) -> str:
    """The evaluation stratum of an item (CV stratification, gates, reports; NEVER a router feature): MATH by level
    (``math_L1-2`` / ``math_L3-4`` / ``math_L5``), procedural Python by op count (``proc_easy`` 2-3, ``proc_med`` 4-6,
    ``proc_hard`` 7+), BFCL as ``bfcl``, otherwise the domain."""
    d = item["domain"]
    if d == "math":
        try:
            lvl = int(str(item.get("level", "")).replace("Level", "").strip())
        except ValueError:
            return "math"
        return "math_L1-2" if lvl <= 2 else "math_L3-4" if lvl <= 4 else "math_L5"
    if d in ("proc_easy", "proc_med", "proc_hard"):
        return d
    if d == "proc":
        m = _GROUP_OPS.fullmatch(str(item.get("group", "")))
        n = int(m.group(1)) if m else len(item.get("composition") or ())
        if not n:
            return "proc"
        return "proc_easy" if n <= 3 else "proc_med" if n <= 6 else "proc_hard"
    if d.startswith("bfcl"):
        return "bfcl"
    return d


def resample_stratum(item: dict) -> str:
    """The stratum CV folds and bootstraps resample within: the prepared row's own ``stratum``
    (``prepare_mixed_workload_data.annotate``: e.g. ``ifeval_1c`` / ``ifeval_3c+``, ``math_L1`` .. ``math_L5``) when it
    has one, else :func:`stratum_of`. Gate families and G6 rungs use :func:`stratum_of` / :func:`family_of`."""
    return str(item["stratum"]) if item.get("stratum") else stratum_of(item)


def family_of(stratum: str) -> str:
    """The benchmark family of a stratum (the plan's 7: gsm8k, proc, math, crux, ifeval, mmlu_pro, bfcl)."""
    return stratum.split("_L")[0] if stratum.startswith("math") else "proc" if stratum.startswith("proc") else stratum


# =====================================================================================================================
# the pre-registered VarLoop cohort (research/elastic_loop/NEON-eval-budget.md Section 5.1, varloop_280): shared by the
# mixed builder (prepare_mixed_workload_data.py, which pins it in manifest_mixed.json) and router_gates.py (which
# recomputes it from the authenticated test rows before it seals a verdict on it)

VARLOOP_COUNTS = {
    "gsm8k": 40, "proc_easy": 24, "math": 48, "crux": 32, "proc_med": 16, "proc_hard": 16, "ifeval": 40,
    "mmlu_pro": 40, "bfcl": 24,
}  # fmt: skip
VARLOOP_N = sum(VARLOOP_COUNTS.values())  # 280


def varloop_cohort_ids(test: Sequence[dict], seed: str) -> list[str]:
    """The ids of the pre-registered VarLoop cohort of the sealed test split ``test`` (its prepared rows, in file
    order, each with ``id``, ``family``, ``stratum`` and ``difficulty``) under the build ``seed``: per family the
    :data:`VARLOOP_COUNTS` items dealt by keyed stratified sha256 (``elastic_loop.stratified_split`` over ``(stratum,
    difficulty)``, seed ``<seed>|varloop|<family>``), returned in split order. Pure and deterministic; ``ValueError``
    when a family has too few rows or a row lacks a field."""
    from competition import elastic_loop as E  # noqa: PLC0415 - torch-free; only the cohort needs it

    picked: set[str] = set()
    for family, n in VARLOOP_COUNTS.items():
        rows = [r for r in test if r["family"] == family]
        if len(rows) < n:
            raise ValueError(f"VarLoop cohort: {len(rows)} {family} test rows < {n}")
        dealt = E.stratified_split(
            rows, lambda r: (r["stratum"], str(r["difficulty"])), {"take": n, "rest": len(rows) - n},
            f"{seed}|varloop|{family}",
        )  # fmt: skip
        picked |= {r["id"] for r in dealt["take"]}
    ids = [r["id"] for r in test if r["id"] in picked]
    if len(ids) != VARLOOP_N:
        raise ValueError(f"VarLoop cohort: {len(ids)} ids, not {VARLOOP_N}")
    return ids


def varloop_subset_bytes(data: bytes, ids: Iterable[str]) -> bytes:
    """The VarLoop subset file of a JSONL split's bytes ``data``: its records (split on ``b"\\n"`` only, as written)
    whose ``id`` is one of ``ids``, byte for byte and in split order. The mixed builder's subset file (the cohort's
    rows written by its own JSONL writer, the writer of the split) is exactly this, so its sha256 is derivable from
    the authenticated split alone."""
    want = set(ids)
    return b"".join(line + b"\n" for line in data.split(b"\n") if line.strip() and json.loads(line)["id"] in want)


# =====================================================================================================================
# policy evaluation on paired per-depth outcomes


@dataclass
class Paired:
    """Per item: correctness ``y`` [n, 3] and seconds ``t`` [n, 3] at depths 1 / 2 / 3, ``has_tools`` [n], strata."""

    ids: list[str]
    y: np.ndarray
    t: np.ndarray
    has_tools: np.ndarray
    strata: list[str]

    def __post_init__(self):
        n = len(self.ids)
        if self.y.shape != (n, 3) or self.t.shape != (n, 3) or self.has_tools.shape != (n,) or len(self.strata) != n:
            raise ValueError("paired arrays disagree in shape")


def policy_stats(pr: Paired, depths: np.ndarray, overhead: np.ndarray | None = None) -> dict:
    """Accuracy, mean / total seconds, solves per GPU-minute and depth shares of a per-item depth assignment."""
    depths = np.asarray(depths)
    col = depths - 1
    rows = np.arange(len(depths))
    correct = pr.y[rows, col]
    secs = pr.t[rows, col] + (0.0 if overhead is None else overhead)
    n = len(depths)
    nt = ~pr.has_tools
    total = float(secs.sum())
    return {
        "n": n,
        "correct": int(correct.sum()),
        "accuracy": float(correct.mean()) if n else 0.0,
        "mean_s": float(secs.mean()) if n else 0.0,
        "total_s": total,
        "solves_per_gpu_min": 60.0 * float(correct.sum()) / total if total > 0 else 0.0,
        "depth_counts": {str(d): int((depths == d).sum()) for d in DEPTHS},
        "depth_shares": {str(d): float((depths == d).mean()) if n else 0.0 for d in DEPTHS},
        "nontool_depth3_share": float((depths[nt] == 3).mean()) if nt.any() else 0.0,
    }


def depth_constraints_ok(stats: dict) -> bool:
    """Every depth >= 15 % of items and >= 10 % of non-tool items at depth 3."""
    return (
        all(stats["depth_shares"][str(d)] >= MIN_DEPTH_SHARE for d in DEPTHS)
        and stats["nontool_depth3_share"] >= MIN_NONTOOL_DEPTH3_SHARE
    )


@dataclass
class StreamCost:
    """The routing overhead of a live routed stream, which depends on the depth sequence: per item ``base`` seconds
    that do not (the decision, the prelude probe) plus ``switch_s`` per weight switch. A request switches from the
    previous request's depth to its own; a ``probe`` request (prelude router, no tools) first restores the pristine
    weights (depth 3's) for the probe.

    Arrays are in item order. ``order`` (default: item order) is the stream's arrival order (item indices); the stream
    is a concatenation of segments (eval shards, each its own live stream): ``restart`` [n] marks the item that starts
    a segment and ``start_depth`` [n] that segment's saved starting state (the depth of its first routed record's
    ``prev_routed_to``). Default: one segment starting at depth 3 (pristine Mini). A permuted depth sequence keeps
    the segments and their starting states (they are the shards' loaded state, not a routing outcome)."""

    base: np.ndarray
    switch_s: float
    probe: np.ndarray
    order: np.ndarray | None = None
    restart: np.ndarray | None = None
    start_depth: np.ndarray | None = None

    def switches(self, depths: np.ndarray) -> np.ndarray:
        """Weight switches of each depth sequence (``depths`` [..., n] in item order)."""
        n = np.asarray(depths).shape[-1]
        order = np.arange(n) if self.order is None else np.asarray(self.order)
        restart = np.zeros(n, bool) if self.restart is None else np.asarray(self.restart, bool)
        start = np.full(n, TOOL_DEPTH) if self.start_depth is None else np.asarray(self.start_depth)
        restart, start = restart[order].copy(), start[order]
        restart[0] = True  # the stream's first request starts a segment (default state: depth 3)
        d = np.asarray(depths)[..., order]
        probe = np.asarray(self.probe, bool)[order]
        prev = np.concatenate([np.full((*d.shape[:-1], 1), TOOL_DEPTH), d[..., :-1]], axis=-1)
        prev = np.where(restart, start, prev)
        src = np.where(probe, TOOL_DEPTH, prev)
        return ((probe & (prev != TOOL_DEPTH)).astype(int) + (d != src)).sum(axis=-1)

    def total(self, depths: np.ndarray) -> np.ndarray:
        return float(np.sum(self.base)) + self.switch_s * self.switches(depths)


def shuffled_control(
    pr: Paired,
    depths: np.ndarray,
    overhead: np.ndarray | None = None,
    *,
    n_perm: int = PERMUTATIONS,
    seed: int = PERMUTATION_SEED,
    mask: np.ndarray | None = None,
    stream: StreamCost | None = None,
) -> dict:
    """Depth-count-preserving random routing: ``n_perm`` permutations of ``depths`` among the ``mask`` items (default:
    non-tool items; the tool guard is not learned, so tool items keep depth 3). One-sided p-values
    ``(1 + #{perm >= observed}) / (1 + n_perm)`` for accuracy and solves per GPU-minute. Seconds: the static arms'
    plus ``overhead`` per item (it moves with its item), or, with ``stream``, the overhead each depth SEQUENCE incurs
    (:class:`StreamCost`, for the observed routing and every permutation alike: a permuted sequence pays its own
    switches)."""
    depths = np.asarray(depths)
    mask = ~pr.has_tools if mask is None else np.asarray(mask)
    idx = np.flatnonzero(mask)
    over = np.zeros(len(depths)) if overhead is None else np.asarray(overhead, dtype=np.float64)
    rng = np.random.default_rng(seed)
    obs = policy_stats(pr, depths, over)
    cols = np.tile(depths - 1, (n_perm, 1))
    sub = depths[idx] - 1
    for b in range(n_perm):
        cols[b, idx] = rng.permutation(sub)
    rows = np.arange(len(depths))
    correct = pr.y[rows, cols].sum(axis=1)
    if stream is None:
        total = pr.t[rows, cols].sum(axis=1) + over.sum()
        obs_spm = obs["solves_per_gpu_min"]
    else:
        total = pr.t[rows, cols].sum(axis=1) + stream.total(cols + 1)
        obs_total = float(pr.t[rows, depths - 1].sum() + stream.total(depths))
        obs_spm = 60.0 * obs["correct"] / obs_total if obs_total > 0 else 0.0
    acc = correct / len(depths)
    spm = 60.0 * correct / total
    return {
        "n_perm": n_perm,
        "seed": seed,
        "overhead_model": "per-item" if stream is None else "stream (sequence-dependent switches)",
        "observed_accuracy": obs["accuracy"],
        "observed_spm": obs_spm,
        "shuffled_accuracy_mean": float(acc.mean()),
        "shuffled_accuracy_sd": float(acc.std()),
        "shuffled_spm_mean": float(spm.mean()),
        "delta_accuracy_pp": 100.0 * (obs["accuracy"] - float(acc.mean())),
        "p_acc": float((1 + np.sum(acc >= obs["accuracy"] - 1e-12)) / (1 + n_perm)),
        "p_spm": float((1 + np.sum(spm >= obs_spm - 1e-12)) / (1 + n_perm)),
    }


def oracle_depths(pr: Paired, unsolved: str = "deepest") -> np.ndarray:
    """Per item the fastest correct depth; an item no depth solves goes to depth 3 (``deepest``) or to its fastest
    depth (``fastest``)."""
    t = np.where(pr.y > 0, pr.t, np.inf)
    best = np.argmin(t, axis=1) + 1
    none = ~(pr.y > 0).any(axis=1)
    fallback = np.full(len(best), 3) if unsolved == "deepest" else np.argmin(pr.t, axis=1) + 1
    return np.where(none, fallback, best)


# =====================================================================================================================
# fitting


def stratified_folds(ids: Sequence[str], strata: Sequence[str], n_folds: int = N_FOLDS, seed: str = FOLD_SEED):
    """Fold index per item: within each stratum, items in keyed sha256 order dealt round robin, each stratum starting
    where the previous one stopped (balanced fold sizes)."""
    fold = np.zeros(len(ids), dtype=int)
    start = 0
    for s in sorted(set(strata)):
        members = [i for i in range(len(ids)) if strata[i] == s]
        members.sort(key=lambda i: hashlib.sha256(f"{seed}|{ids[i]}".encode()).hexdigest())
        for j, i in enumerate(members):
            fold[i] = (start + j) % n_folds
        start = (start + len(members)) % n_folds
    return fold


@dataclass
class FitInputs:
    """Paired outcomes plus the router's raw features: ``scal`` [n, m] (prelude scalars or prompt features) and, for
    kind ``prelude``, ``z`` [n, D]; ``overhead`` [n] seconds charged per item to the routed policy (probe time)."""

    kind: str
    paired: Paired
    scal: np.ndarray
    z: np.ndarray | None
    overhead: np.ndarray | None = None


def _oof(inp: FitInputs, folds: np.ndarray, fit_idx: np.ndarray, k_grid, c_grid, a_grid) -> dict:
    """OOF logits per (k, C) and OOF log-time means / variances per (k, alpha) on the ``fit_idx`` items."""
    y = inp.paired.y[fit_idx].astype(np.float64)
    logt = np.log(np.maximum(inp.paired.t[fit_idx], 1e-3))
    scal = inp.scal[fit_idx]
    z = inp.z[fit_idx] if inp.z is not None else None
    f = folds[fit_idx]
    logits = {(k, c): np.zeros_like(y) for k in k_grid for c in c_grid}
    mu = {(k, a): np.zeros_like(y) for k in k_grid for a in a_grid}
    var = {(k, a): np.zeros_like(y) for k in k_grid for a in a_grid}
    for fold in sorted(set(f.tolist())):
        tr, te = f != fold, f == fold
        for k in k_grid:
            tf = Transform.fit(inp.kind, scal[tr], z[tr] if z is not None else None, k)
            xtr = tf(scal[tr], z[tr] if z is not None else None)
            xte = tf(scal[te], z[te] if z is not None else None)
            ate = np.hstack([np.ones((len(xte), 1)), xte])
            for c in c_grid:
                w = np.stack([fit_logistic(xtr, y[tr, j], c) for j in range(3)])
                logits[(k, c)][te] = ate @ w.T
            for a in a_grid:
                for j in range(3):
                    w, v = fit_ridge(xtr, logt[tr, j], a)
                    mu[(k, a)][te, j] = ate @ w
                    var[(k, a)][te, j] = v
    return {"logits": logits, "mu": mu, "var": var, "y": y, "logt": logt}


def lambda_curve(pr: Paired, p: np.ndarray, s: np.ndarray, overhead: np.ndarray | None) -> list[dict]:
    """The OOF policy at every lambda of :data:`LAMBDA_GRID` (tool items at depth 3)."""
    out = []
    for lam in LAMBDA_GRID:
        d = choose_depths(p, s, lam, pr.has_tools)
        out.append({"lambda": lam, **policy_stats(pr, d, overhead)})
    return out


def freeze_lambda(curve: list[dict], ref_accuracy: float) -> dict | None:
    """The largest lambda whose policy keeps accuracy >= ``ref_accuracy`` - 1.5 pp and satisfies
    :func:`depth_constraints_ok`; ``None`` when no lambda does."""
    ok = [
        c
        for c in curve
        if c["accuracy"] >= ref_accuracy - ACC_TOLERANCE_PP / 100.0 - 1e-12 and depth_constraints_ok(c)
    ]
    return max(ok, key=lambda c: c["lambda"]) if ok else None


def _subset_inputs(inp: FitInputs, m: np.ndarray) -> FitInputs:
    return FitInputs(
        inp.kind,
        _subset(inp.paired, m),
        inp.scal[m],
        inp.z[m] if inp.z is not None else None,
        None if inp.overhead is None else inp.overhead[m],
    )


def _select(inp: FitInputs, folds: np.ndarray, k_grid, c_grid, a_grid) -> dict:
    """The whole selection on ``inp`` with CV ``folds``: ``(k, C)`` by mean OOF log loss, ``alpha`` by OOF log-time
    MSE, a temperature per depth where OOF ECE > 0.05, the OOF lambda curve and the frozen lambda point (``None``
    when infeasible)."""
    pr = inp.paired
    fit_idx = np.flatnonzero(~pr.has_tools)
    if len(fit_idx) < 2 * N_FOLDS:
        raise ValueError(f"{len(fit_idx)} non-tool items: too few to fit")
    oof = _oof(inp, folds, fit_idx, k_grid, c_grid, a_grid)
    y = oof["y"]
    ll = {
        key: float(np.mean([log_loss(_sigmoid(lg[:, j]), y[:, j]) for j in range(3)]))
        for key, lg in oof["logits"].items()
    }
    k, c = min(ll, key=lambda key: (ll[key], -1 if key[0] is None else key[0], key[1]))
    mse = {a: float(np.mean((oof["mu"][(k, a)] - oof["logt"]) ** 2)) for a in a_grid}
    alpha = min(mse, key=lambda a: (mse[a], a))
    logits = oof["logits"][(k, c)]
    raw_ece = [ece(_sigmoid(logits[:, j]), y[:, j]) for j in range(3)]
    temps = np.array(
        [fit_temperature(logits[:, j], y[:, j]) if raw_ece[j] > ECE_TEMPERATURE_THRESHOLD else 1.0 for j in range(3)]
    )
    # OOF predictions on every item (tool items: never routed by the model; placeholder rows)
    n = len(pr.ids)
    p_oof, s_oof = np.zeros((n, 3)), np.zeros((n, 3))
    p_oof[fit_idx] = _sigmoid(logits / temps)
    s_oof[fit_idx] = np.exp(oof["mu"][(k, alpha)] + 0.5 * oof["var"][(k, alpha)])
    curve = lambda_curve(pr, p_oof, s_oof, inp.overhead)
    ref_acc = policy_stats(pr, np.full(n, 3))["accuracy"]
    return {
        "k": k,
        "C": c,
        "alpha": alpha,
        "temperature": temps,
        "ll": ll,
        "mse": mse,
        "raw_ece": raw_ece,
        "fit_idx": fit_idx,
        "y": y,
        "logt": oof["logt"],
        "p_oof": p_oof,
        "s_oof": s_oof,
        "curve": curve,
        "frozen": freeze_lambda(curve, ref_acc),
    }


def _refit(inp: FitInputs, sel: dict) -> DepthModel:
    """The depth model on every non-tool item of ``inp`` with the hyperparameters ``sel`` chose."""
    fi = sel["fit_idx"]
    model = DepthModel.fit(
        inp.kind,
        inp.scal[fi],
        inp.z[fi] if inp.z is not None else None,
        sel["y"],
        sel["logt"],
        k=sel["k"],
        c=sel["C"],
        alpha=sel["alpha"],
    )
    model.temperature = sel["temperature"]
    return model


def nested_estimate(
    inp: FitInputs, folds: np.ndarray, k_grid, c_grid, a_grid
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Nested cross-validation of the whole selection: per outer fold, :func:`_select` on the other folds (5 inner
    folds of their own), a refit there, and predictions on the held-out fold. Returns ``(depths, p, s, per_fold)``:
    the held-out depth per item under its fold's frozen lambda (an outer fold whose training part has no feasible
    lambda gets the no-router system, depth 3, for every item), the held-out ``p`` / ``s`` (for the nested lambda
    curve) and what each outer fold chose. No label of an item informs any choice that routes it."""
    pr = inp.paired
    n = len(pr.ids)
    depths = np.full(n, TOOL_DEPTH)
    p_out, s_out = np.zeros((n, 3)), np.zeros((n, 3))
    per_fold = []
    for o in range(N_FOLDS):
        test = folds == o
        if not test.any():
            continue
        sub = _subset_inputs(inp, ~test)
        inner = stratified_folds(sub.paired.ids, sub.paired.strata, seed=f"{FOLD_SEED}|outer{o}")
        sel = _select(sub, inner, k_grid, c_grid, a_grid)
        te = np.flatnonzero(test & ~pr.has_tools)
        model = _refit(sub, sel)
        if len(te):
            p, s = model.predict(inp.scal[te], inp.z[te] if inp.z is not None else None)
            p_out[te], s_out[te] = p, s
        fz = sel["frozen"]
        if fz is not None and len(te):
            depths[te] = choose_depths(p, s, fz["lambda"])
        per_fold.append(
            {
                "fold": o,
                "n_test": int(test.sum()),
                "feasible": fz is not None,
                "lambda": None if fz is None else fz["lambda"],
                "k": sel["k"],
                "C": sel["C"],
                "alpha": sel["alpha"],
                "temperature": sel["temperature"].tolist(),
            }
        )
    return depths, p_out, s_out, per_fold


def _by_stratum(pr: Paired, depths: np.ndarray, overhead: np.ndarray | None) -> dict:
    return {
        s: policy_stats(_subset(pr, m), depths[m], None if overhead is None else overhead[m])
        for s in sorted(set(pr.strata))
        for m in [np.array([x == s for x in pr.strata])]
    }


def _curve_points(curve: list[dict]) -> list[dict]:
    keys = ("lambda", "accuracy", "mean_s", "depth_shares", "nontool_depth3_share")
    return [{k: c[k] for k in keys} for c in curve]


def fit_router(
    inp: FitInputs,
    *,
    k_grid: Sequence[int] = K_GRID,
    c_grid: Sequence[float] = C_GRID,
    a_grid: Sequence[float] = ALPHA_GRID,
    n_perm: int = PERMUTATIONS,
    meta: dict | None = None,
) -> tuple[DepthRouter | None, dict]:
    """Selection on all of calibration (5-fold stratified OOF; post-selection diagnostics), the nested estimate
    (:func:`nested_estimate`) with its shuffled control, and the full refit. ``(router or None, report)``: the
    router only when eligible (``report["eligible"]``: the selection found a feasible lambda AND the nested policy
    beats its count-preserving shuffled control at ``p_acc <`` :data:`SHUFFLE_P_ACC`); otherwise ``None`` and the
    report says why (``eligibility``)."""
    pr = inp.paired
    k_grid = tuple(k_grid) if inp.kind == "prelude" else (None,)
    folds = stratified_folds(pr.ids, pr.strata)
    sel = _select(inp, folds, k_grid, c_grid, a_grid)
    n = len(pr.ids)
    fit_idx = sel["fit_idx"]
    k, c, alpha, temps = sel["k"], sel["C"], sel["alpha"], sel["temperature"]
    fixed = {str(d): policy_stats(pr, np.full(n, d)) for d in DEPTHS}
    ref = fixed["3"]
    frozen = sel["frozen"]

    def versus_depth3(st: dict) -> dict:
        return {
            "vs_depth3_pp": 100.0 * (st["accuracy"] - ref["accuracy"]),
            "time_vs_depth3": st["mean_s"] / ref["mean_s"] if ref["mean_s"] else None,
        }

    report = {
        "kind": inp.kind,
        "n_items": n,
        "n_fit_items": int(len(fit_idx)),
        "n_tool_items": int(pr.has_tools.sum()),
        "folds": N_FOLDS,
        "fold_sizes": [int((folds == f).sum()) for f in range(N_FOLDS)],
        "grid": {"k": list(k_grid), "C": list(c_grid), "alpha": list(a_grid)},
        "oof_log_loss": {f"k={kk},C={cc}": v for (kk, cc), v in sorted(sel["ll"].items(), key=lambda kv: str(kv[0]))},
        "oof_logtime_mse": {str(a): v for a, v in sel["mse"].items()},
        "chosen": {"k": k, "C": c, "alpha": alpha},
        "oof_ece_raw": sel["raw_ece"],
        "temperature": temps.tolist(),
        "oof_auc": [auc(sel["p_oof"][fit_idx, j], sel["y"][:, j]) for j in range(3)],
        "fixed_depths": fixed,
        "oracle": {
            "unsolved_to_3": policy_stats(pr, oracle_depths(pr, "deepest")),
            "unsolved_to_fastest": policy_stats(pr, oracle_depths(pr, "fastest")),
        },
        "lambda_curve": sel["curve"],
        "freeze_rule": {
            "accuracy_floor": ref["accuracy"] - ACC_TOLERANCE_PP / 100.0,
            "min_depth_share": MIN_DEPTH_SHARE,
            "min_nontool_depth3_share": MIN_NONTOOL_DEPTH3_SHARE,
        },
        "feasible": frozen is not None,
    }
    if frozen is not None:
        # the policy an artifact of this fit exports: the full-calibration refit with exactly these choices
        report["policy"] = exported_policy(inp.kind, frozen["lambda"], k, c, alpha, temps)
        d_sel = choose_depths(sel["p_oof"], sel["s_oof"], frozen["lambda"], pr.has_tools)
        report["frozen"] = {  # chosen on these same OOF labels: optimistic, never a claim
            **frozen,
            **versus_depth3(frozen),
            "post_selection": True,
            "by_stratum": _by_stratum(pr, d_sel, inp.overhead),
        }
    else:
        # the nearest failures: the most accurate point, and the most accurate point meeting the depth shares
        report["nearest_failures"] = {
            "most_accurate": max(sel["curve"], key=lambda x: (x["accuracy"], x["lambda"])),
            "most_accurate_meeting_depth_shares": max(
                (x for x in sel["curve"] if depth_constraints_ok(x)),
                key=lambda x: (x["accuracy"], x["lambda"]),
                default=None,
            ),
        }
    d_nest, p_nest, s_nest, per_fold = nested_estimate(inp, folds, k_grid, c_grid, a_grid)
    nested = policy_stats(pr, d_nest, inp.overhead)
    sc = shuffled_control(pr, d_nest, inp.overhead, n_perm=n_perm)
    report["estimate"] = {
        "method": f"nested CV: {N_FOLDS} outer folds, the whole selection on {N_FOLDS} inner folds of each training "
        "part; an outer fold without a feasible lambda routes every held-out item to depth 3 (no router)",
        "policy": {
            **nested,
            **versus_depth3(nested),
            "by_stratum": _by_stratum(pr, d_nest, inp.overhead),
        },
        "meets_freeze_rule": bool(
            nested["accuracy"] >= ref["accuracy"] - ACC_TOLERANCE_PP / 100.0 - 1e-12 and depth_constraints_ok(nested)
        ),
        "outer_folds": per_fold,
        "lambda_curve": _curve_points(lambda_curve(pr, p_nest, s_nest, inp.overhead)),
        "shuffled_control": sc,
    }
    report["shuffle_ok"] = bool(sc["p_acc"] < SHUFFLE_P_ACC)
    report["eligible"] = bool(frozen is not None and report["shuffle_ok"])
    report["eligibility"] = (
        "eligible"
        if report["eligible"]
        else "no feasible lambda"
        if frozen is None
        else f"nested policy does not beat its shuffled control (p_acc {sc['p_acc']:.4f} >= {SHUFFLE_P_ACC})"
    )
    if not report["eligible"]:
        return None, report
    model = _refit(inp, sel)
    full_meta = {
        **(meta or {}),
        "policy": report["policy"],
        "hyperparameters": report["policy"]["hyperparameters"],
        "features": list(PRELUDE_SCALARS if inp.kind == "prelude" else PROMPT_FEATURES),
        "tool_guard_depth": TOOL_DEPTH,
        "oof_frozen_post_selection": {key: report["frozen"][key] for key in ("accuracy", "mean_s", "depth_shares")},
        "nested_estimate": {
            "accuracy": nested["accuracy"],
            "mean_s": nested["mean_s"],
            "depth_shares": nested["depth_shares"],
            "vs_depth3_pp": report["estimate"]["policy"]["vs_depth3_pp"],
            "shuffle_p_acc": sc["p_acc"],
        },
    }
    return DepthRouter(inp.kind, model, frozen["lambda"], full_meta), report


def _subset(pr: Paired, m: np.ndarray) -> Paired:
    return Paired(
        [i for i, keep in zip(pr.ids, m, strict=True) if keep],
        pr.y[m],
        pr.t[m],
        pr.has_tools[m],
        [s for s, keep in zip(pr.strata, m, strict=True) if keep],
    )


def auc(score: np.ndarray, y: np.ndarray) -> float | None:
    """ROC AUC (ties count half); ``None`` for a one-class column."""
    pos, neg = score[y > 0], score[y <= 0]
    if not len(pos) or not len(neg):
        return None
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def exported_policy(kind: str, lam: float, k, c: float, alpha: float, temperature) -> dict:
    """The identity of a deployable router policy: its kind, frozen lambda and hyperparameters (what an artifact of
    the full-calibration refit serves; :func:`artifact_policy` reads it back from the artifact itself)."""
    return {
        "kind": kind,
        "lambda": float(lam),
        "hyperparameters": {
            "k": None if k is None else int(k),
            "C": float(c),
            "alpha": float(alpha),
            "temperature": [float(x) for x in np.asarray(temperature).tolist()],
        },
    }


def artifact_policy(router: DepthRouter) -> dict:
    """:func:`exported_policy` of a loaded router, read from what it serves (kind, lambda, temperatures; a PCA of at
    most ``k`` components, ``k`` clipped by the fit's rank only, iff kind prelude) and its recorded ``k`` / ``C`` /
    ``alpha``; refuses an artifact whose recorded policy disagrees with them."""
    pca = router.model.transform.pca
    rec = router.meta.get("policy") or {}
    hp = rec.get("hyperparameters") or {}
    if not {"k", "C", "alpha"} <= set(hp):
        raise ValueError("the router artifact records no policy hyperparameters")
    k = hp["k"]
    if (pca is None) != (k is None) or (pca is not None and not 0 < pca.components.shape[0] <= k):
        raise ValueError(f"the router artifact serves a projection that is not its recorded k={k}")
    got = exported_policy(router.kind, router.lam, k, hp["C"], hp["alpha"], router.model.temperature)
    if rec != got:
        raise ValueError(f"the router artifact's recorded policy {rec} is not the policy it serves {got}")
    return got


def compare_routers(reports: dict[str, dict]) -> dict:
    """The plan's selection rule (NEON-adaptive-router-plan.md Section 2.2) over fit reports by kind, on eligible
    routers only (feasible AND beating the shuffled control on the nested estimate): none eligible -> ``ship: None``
    (no router; the plan's stop); one -> that one; both -> compare the two policies the freeze rule EXPORTS, each by
    its nested estimate (the estimate of the exported policy, whose shuffle significance made it eligible; never a
    lambda-curve point of another lambda, which no artifact serves). Prelude ships iff

    * it dominates (at least as accurate AND no slower); or
    * it is at least as accurate at matched latency (prompt-only no slower and not more accurate); or
    * it is >= 2 % faster at matched accuracy (prompt-only at least as accurate, but taking >=
      :data:`SELECTION_SPEEDUP` x the prelude seconds);

    otherwise prompt-only ships. A match that does not exist is unavailable, never a pass: a prompt router slower and
    more accurate wins unless prelude is >= 2 % faster. Each candidate carries its exported policy (``policy``:
    kind, lambda, hyperparameters), which the shipped artifact must equal (``fit_router.py`` refuses otherwise)."""
    why = {k: r.get("eligibility") for k, r in reports.items()}
    eligible = [k for k in KINDS if k in reports and reports[k].get("eligible")]

    def candidate(kind: str) -> dict:
        rep = reports[kind]
        pol = rep["estimate"]["policy"]
        return {
            "accuracy": pol["accuracy"],
            "mean_s": pol["mean_s"],
            "shuffle_p_acc": rep["estimate"]["shuffled_control"]["p_acc"],
            "policy": rep.get("policy"),
        }

    cands = {k: candidate(k) for k in eligible}
    base = {"eligible": eligible, "why": why, "candidates": cands}
    if not eligible:
        return {"ship": None, **base, "reason": "no eligible router", "policy": None}
    if len(eligible) == 1:
        k = eligible[0]
        return {"ship": k, **base, "reason": f"only {k} is eligible", "policy": cands[k]["policy"]}
    pf, pp = cands["prelude"], cands["prompt"]
    acc_ge = pf["accuracy"] >= pp["accuracy"] - 1e-12  # prelude at least as accurate
    dominates = acc_ge and pf["mean_s"] <= pp["mean_s"] + 1e-12
    lat_match = pp["mean_s"] <= pf["mean_s"] + 1e-12  # the prompt policy is at (or under) the prelude latency
    acc_match = pp["accuracy"] >= pf["accuracy"] - 1e-12  # the prompt policy is at (or over) the prelude accuracy
    acc_ok = lat_match and acc_ge
    speed_ok = acc_match and SELECTION_SPEEDUP * pf["mean_s"] <= pp["mean_s"] + 1e-12
    if dominates:
        ship, reason = "prelude", "prelude dominates prompt-only (at least as accurate, no slower)"
    elif acc_ok:
        ship, reason = "prelude", "prelude is at least as accurate as prompt-only at matched latency"
    elif speed_ok:
        ship, reason = "prelude", "prelude is >= 2 % faster than prompt-only at matched accuracy"
    elif lat_match:  # prompt no slower and more accurate
        ship, reason = "prompt", "prompt-only is more accurate at matched latency"
    else:  # prompt slower and more accurate; prelude not 2 % faster
        ship = "prompt"
        reason = (
            f"prompt-only is more accurate and prelude only {100 * (1 - pf['mean_s'] / pp['mean_s']):.2f} % faster "
            f"(needs >= {100 * (SELECTION_SPEEDUP - 1):.0f} %)"
        )
    return {
        "ship": ship,
        **base,
        "reason": "both eligible: " + reason,
        "policy": cands[ship]["policy"],
        "prelude_dominates": dominates,
        "matched_latency": {"available": lat_match, "prelude_not_less_accurate": acc_ok},
        "matched_accuracy": {
            "available": acc_match,
            "prelude_speedup": pp["mean_s"] / pf["mean_s"] if pf["mean_s"] else None,
            "required_speedup": SELECTION_SPEEDUP,
            "prelude_faster_enough": speed_ok,
        },
    }
