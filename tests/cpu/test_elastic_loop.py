"""``competition/elastic_loop.py``: MATH / GSM8K grading, the typed Python grader, the procedural straight-line Python
generator (determinism, verified gold, A/B composition holdout) and the split / interleave helpers."""

from __future__ import annotations

import ast
import random
from collections import Counter

import pytest

from competition import elastic_loop as E
from competition import silent_pyexec as PX


# --- MATH ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("so the answer is \\boxed{\\frac{1}{2}}.", "\\frac{1}{2}"),
        ("first \\boxed{3} then \\boxed{\\sqrt{2}+1}", "\\sqrt{2}+1"),
        ("nested \\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}", "\\left( 3, \\frac{\\pi}{2} \\right)"),
        ("\\fbox{7}", "7"),
        ("\\boxed 5 done", "5"),
    ],
)
def test_last_boxed(text, expected):
    assert E.last_boxed(text) == expected


def test_extract_falls_back_to_the_last_line_and_flags_empty():
    assert E.extract_math_answer("work\n\nThe answer is 42.") == (True, "42.")
    assert E.extract_math_answer("line one\n17") == (True, "17")
    assert E.extract_math_answer("   ") == (False, "")


@pytest.mark.parametrize(
    ("pred", "gold"),
    [
        ("\\boxed{\\dfrac{1}{2}}", "\\frac{1}{2}"),
        ("\\boxed{0.5}", "\\frac12"),
        ("\\boxed{1/2}", "\\frac{1}{2}"),
        ("\\boxed{10\\%}", "10"),
        ("\\boxed{90^\\circ}", "90"),
        ("\\boxed{\\$1,234}", "1234"),
        ("\\boxed{x = 5}", "5"),
        ("\\boxed{5\\text{ cm}}", "5"),
        ("\\boxed{\\left(3, \\frac{\\pi}{2}\\right)}", "(3,\\frac{\\pi}{2})"),
        ("\\boxed{2\\sqrt{2}}", "\\sqrt{8}"),
        ("\\boxed{\\frac{\\sqrt{3}}{3}}", "\\frac{1}{\\sqrt{3}}"),
        ("\\boxed{3, 1, 2}", "1,2,3"),
        ("\\boxed{-3.50}", "-\\frac{7}{2}"),
    ],
)
def test_math_equivalences(pred, gold):
    g = E.grade_math(pred, gold)
    assert g["parse_ok"] and g["correct"], g


@pytest.mark.parametrize(
    ("pred", "gold"),
    [
        ("\\boxed{\\frac{1}{3}}", "\\frac{1}{2}"),
        ("\\boxed{(3, 2]}", "(3,2)"),
        ("\\boxed{(1, 2)}", "(1,2,3)"),
        ("\\boxed{2\\sqrt{3}}", "\\sqrt{8}"),
        ("\\boxed{12}", "13"),
    ],
)
def test_math_non_equivalences(pred, gold):
    g = E.grade_math(pred, gold)
    assert g["parse_ok"] and not g["correct"], g


# grader v2: TeX argument parsing before whitespace removal (v1 left "\frac 34" as "\frac34")
FRAC_3_4 = [
    "\\frac 34",
    "\\frac34",
    "\\frac{3}{4}",
    "\\dfrac 34",
    "\\tfrac{3}{4}",
    "\\frac 3 4",
    "\\frac{3} 4",
    "\\frac3{4}",
    "\\dfrac{3}{4}",
    "\\cfrac34",
    "\\tfrac 3{4}",
    "$\\frac 34$",
    "3/4",
    "0.75",
]


@pytest.mark.parametrize("pred", FRAC_3_4)
@pytest.mark.parametrize("gold", ["\\frac 34", "\\frac{3}{4}", "\\dfrac34"])
def test_v2_frac_spellings_grade_identically(pred, gold):
    g = E.grade_math(f"\\boxed{{{pred}}}", gold)
    assert g["correct"] and g["grader_version"] == E.GRADER_VERSION, (pred, gold, g)


# grader v3 (review of 2026-12-02): no eval of model text, prose-only last-number fallback, unit conflicts
@pytest.mark.parametrize(
    ("pred", "gold", "want"),
    [
        ("So the answer: 1/2", "2", False),
        ("1/2", "2", False),
        ("So: 1,072", "1072", False),  # v4: no last-number fallback
        ("The total is 1,072 apples.", "1072", False),
        ("There are at most 5 solutions", "5", False),
        ("The answer is \\pm 5", "5", False),
        ("The value is 2^5", "5", False),
        ("\\boxed{1\\text{ cm}}", "1\\text{ m}", False),
        ("\\boxed{5 \\text{ cm}}", "5", True),
        ("\\boxed{2^{100}}", "1267650600228229401496703205376", True),
        ("\\boxed{1}", "10^{500}", False),
        ("\\boxed{x^2+2x+1}", "(x+1)^2", True),
        ("\\boxed{\\sin(\\pi)}", "0", True),
        ("\\boxed{12^{\\text{th}}\\text{ grade}}", "12", True),
        ("\\boxed{22\\text{ euros}}", "22", True),
        (
            "\\boxed{\\begin{pmatrix} \\frac15 \\\\[2pt] -\\frac{18}{5} \\end{pmatrix}}",
            "\\begin{pmatrix} 1/5 \\\\ -18/5 \\end{pmatrix}",
            True,
        ),
        ("\\boxed{\\begin{pmatrix} 1 \\\\ 2 \\end{pmatrix}}", "\\begin{pmatrix} 2 \\\\ 1 \\end{pmatrix}", False),
        ("\\boxed{\\begin{pmatrix} 1 & 2 \\end{pmatrix}}", "\\begin{pmatrix} 1 \\\\ 2 \\end{pmatrix}", False),
        ("(1, 2)", "2", False),
        ("5!", "5", False),
        ("It is 7 + 2", "2", False),
        ("We get 1 cm overall", "1 m", False),
        ("\\boxed{2.3.4}", "0.92", False),
        ("\\boxed{5\\text{ euros}}", "5\\text{ dollars}", False),
        ("\\boxed{" + "9" * 500 + "}", "1", False),
        ("\\boxed{\\frac{" + "9" * 350 + "}{1}}", "1", False),
    ],
)
def test_v3_grades(pred, gold, want):
    assert E.grade_math(pred, gold)["correct"] is want


@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').system('touch /tmp/elastic_pwned')",
        "(lambda: 1)()",
        "x.__class__",
        "eval(1)",
        "2^{2^{2^{2^{2}}}}",
        "(10^{40})^{1000}",
        "1" * 60,
    ],
)
def test_v3_safe_sympy_refuses_code_and_huge_powers(text):
    with pytest.raises(E.UnsupportedMath):
        E.safe_sympy(E.latex_to_sympy_text(text))
    assert not E.sympy_equal(text, "1")


def test_v3_sympy_worker_is_time_limited_and_recovers():
    import threading  # noqa: PLC0415
    import time  # noqa: PLC0415

    t = time.time()
    assert not E.sympy_equal("(x+1)^{1000}-(x-1)^{1000}", "0", timeout_s=1.0)  # killed, not hung
    assert time.time() - t < 30
    assert E.sympy_equal("2\\sqrt{3}", "\\sqrt{12}")  # a fresh worker after the kill
    out = []
    th = threading.Thread(target=lambda: out.append(E.sympy_equal("\\pi/2", "\\frac{\\pi}{2}")))
    th.start()
    th.join()
    assert out == [True]  # off the main thread too


def test_v3_safe_sympy_builds_expressions():
    import sympy  # noqa: PLC0415

    x = sympy.Symbol("x")
    assert E.safe_sympy("2x(x+1)") == 2 * x * (x + 1)
    assert E.safe_sympy("sqrt(8)/2") == sympy.sqrt(2)
    assert E.safe_sympy("pi/2") == sympy.pi / 2


def test_v3_physical_units():
    assert E.physical_units("1\\text{ cm}") == {"cm"}
    assert E.physical_units("3 meters") == {"m"}
    assert E.physical_units("x + m") == frozenset()  # no digit: a variable, not a unit
    assert E.math_equal("1\\text{ cm}", "1\\text{ m}") == (False, "units")


def test_v2_math_518_regression():
    # MATH algebra_518 (Stage 2 pilot): every non-collapsed arm answered \frac{3}{4} against gold \frac 34
    assert E.grade_math("so $\\boxed{\\frac{3}{4}}$", "\\frac 34")["correct"]
    assert E.normalize_math("\\frac 34") == E.normalize_math("\\frac{3}{4}") == "\\frac{3}{4}"


@pytest.mark.parametrize(
    ("raw", "norm"),
    [
        ("\\sqrt 2", "\\sqrt{2}"),
        ("\\sqrt2", "\\sqrt{2}"),
        ("\\sqrt{2}", "\\sqrt{2}"),
        ("\\sqrt[3] 2", "\\sqrt[3]{2}"),
        ("2\\sqrt 3", "2\\sqrt{3}"),
        ("\\sqrt23", "\\sqrt{2}3"),  # TeX: one-token argument
        ("\\frac\\pi2", "\\frac{\\pi}{2}"),
        ("\\frac 12x", "\\frac{1}{2}x"),
        ("\\frac{\\sqrt 3} 2", "\\frac{\\sqrt{3}}{2}"),
        ("\\frac{1}{\\frac 12}", "\\frac{1}{\\frac{1}{2}}"),
        ("-\\dfrac 7 2", "-\\frac{7}{2}"),
        ("\\left( \\frac 12, \\sqrt 3 \\right)", "(\\frac{1}{2},\\sqrt{3})"),
        ("\\frac", "\\frac"),  # missing arguments: left as written
        ("\\fraction", "\\fraction"),  # another control word
    ],
)
def test_v2_tex_arguments_are_braced(raw, norm):
    assert E.normalize_math(raw) == norm


@pytest.mark.parametrize(
    ("pred", "gold"),
    [
        ("\\sqrt 2", "\\sqrt{2}"),
        ("\\frac{\\sqrt 3}{2}", "\\frac{\\sqrt{3}}{2}"),
        ("\\dfrac\\pi 2", "\\frac{\\pi}{2}"),
        ("-\\frac 7 2", "-3.5"),
        ("\\left(\\frac 12, 3\\right)", "(\\frac{1}{2},3)"),
    ],
)
def test_v2_equivalences(pred, gold):
    assert E.grade_math(f"\\boxed{{{pred}}}", gold)["correct"], (pred, gold)


@pytest.mark.parametrize(
    ("pred", "gold"), [("\\frac 43", "\\frac{3}{4}"), ("\\frac 34", "\\frac{3}{5}"), ("\\sqrt 3", "\\sqrt{2}")]
)
def test_v2_non_equivalences(pred, gold):
    assert not E.grade_math(f"\\boxed{{{pred}}}", gold)["correct"], (pred, gold)


def test_every_grade_carries_the_grader_version():
    assert E.grade_item({"domain": "crux", "answer": "1"}, "1")["grader_version"] == E.GRADER_VERSION
    assert E.grade_item({"domain": "math", "answer": "1"}, "\\boxed{1}")["grader_version"] == E.GRADER_VERSION


def test_math_parse_failure_is_recorded():
    g = E.grade_math("", "3")
    assert (g["parse_ok"], g["correct"], g["method"]) == (False, False, "unparsed")


def test_gsm8k_gold_and_grade():
    gold = E.gsm8k_gold("Natalia sold 48/2 = <<48/2=24>>24 clips.\n#### 1,072")
    assert gold == "1072"
    assert E.grade_item({"domain": "gsm8k", "answer": gold}, "The total is \\boxed{1072}.")["correct"]
    assert E.grade_item({"domain": "gsm8k", "answer": gold}, "So: \\boxed{1,072}")["correct"]
    assert not E.grade_item({"domain": "gsm8k", "answer": gold}, "So: 1,072")["correct"]  # v4: no prose fallback


# --- Python ----------------------------------------------------------------------------------------------------------
def test_python_grader_is_the_typed_literal_grader():
    item = {"domain": "crux", "answer": "[1, True]"}
    assert E.grade_item(item, "[1, True]")["correct"]
    assert not E.grade_item(item, "[1, 1]")["correct"]
    g = E.grade_item(item, "not a literal at all (")
    assert (g["parse_ok"], g["correct"]) == (False, False)
    assert E.grade_item({"domain": "proc", "answer": "(1,)"}, "```python\n(1,)\n```")["correct"]


# --- normalization ---------------------------------------------------------------------------------------------------
def test_norm_code_ignores_names_whitespace_and_docstrings():
    a = "def f(x):\n    '''doc'''\n    y = x + 1\n    return y"
    b = "def g(n):\n    m = n+1\n    return m\n"
    c = "def f(x):\n    return x - 1"
    assert E.norm_code(a) == E.norm_code(b) != E.norm_code(c)
    assert E.norm_text("What is $\\frac{1}{2}$?") == E.norm_text("what is  \\dfrac{1}{2} ?")


# --- procedural generator ------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def executor():
    with PX.SafeExecutor(mode="strict", timeout_s=2.0) as ex:
        yield ex


def test_holdout_sets_partition_signatures():
    r = random.Random(0)
    a = {E.signature(E.draw_composition(r, "A")) for _ in range(300)}
    b = {E.signature(E.draw_composition(r, "B")) for _ in range(300)}
    assert a and b and not (a & b)
    assert all(E.composition_set(sig) == "A" for sig in a)


def test_generation_is_deterministic_verified_and_holdout_clean(executor):
    train = E.generate_proc("train", 24, seed=0, executor=executor)
    again = E.generate_proc("train", 24, seed=0, executor=executor)
    assert [it["code"] + it["call"] for it in train] == [it["code"] + it["call"] for it in again]
    dev = E.generate_proc("dev", 12, seed=0, executor=executor, avoid_codes={E.norm_code(it["code"]) for it in train})
    assert all(it["composition_set"] == "A" for it in train)
    assert all(it["composition_set"] == "B" for it in dev)
    assert not ({tuple(it["signature"]) for it in train} & {tuple(it["signature"]) for it in dev})
    assert not ({E.norm_code(it["code"]) for it in train} & {E.norm_code(it["code"]) for it in dev})
    for it in train + dev:
        tree = ast.parse(it["code"])
        loops = (ast.For, ast.While, ast.If, ast.IfExp, ast.ListComp, ast.Try)
        assert not any(isinstance(node, loops) for node in ast.walk(tree)), it["code"]
        res = executor.run(it["code"], it["call"])
        assert res.status == "ok" and PX.strict_equal(res.value, ast.literal_eval(it["answer"]))
        assert len(it["answer"]) <= E.MAX_ANSWER_CHARS
        assert E.grade_item(it, it["answer"])["correct"]
        assert it["prompt"] == PX.prompt_for(it["code"], it["call"])
    # the programs exercise reference semantics: every one holds an aliasing / in-place family
    assert all(set(it["composition"]) & E.ALIASING for it in train + dev)


# --- split helpers ---------------------------------------------------------------------------------------------------
def test_interleave_keeps_every_prefix_balanced():
    pools = {"m": [f"m{i}" for i in range(40)], "c": [f"c{i}" for i in range(35)], "p": [f"p{i}" for i in range(25)]}
    out = E.interleave_weighted(pools, {"m": 40, "c": 35, "p": 25})
    assert len(out) == 100 and len(set(out)) == 100
    for n in (20, 40, 60):
        counts = Counter(x[0] for x in out[:n])
        assert (
            abs(counts["m"] - 0.4 * n) <= 1 and abs(counts["c"] - 0.35 * n) <= 1 and abs(counts["p"] - 0.25 * n) <= 1
        )
    pair = E.interleave_weighted({"m": ["m0", "m1"], "c": ["c0", "c1"]}, {"m": 2, "c": 2})
    assert pair == ["m0", "c0", "m1", "c1"]


def test_stratified_split_exact_sizes_and_spread():
    items = [{"id": f"i{i}", "s": f"s{i % 5}"} for i in range(500)]
    out = E.stratified_split(items, lambda it: it["s"], {"dev": 32, "cal": 64, "test": 404}, seed="x")
    assert {k: len(v) for k, v in out.items()} == {"dev": 32, "cal": 64, "test": 404}
    ids = [it["id"] for v in out.values() for it in v]
    assert len(set(ids)) == 500
    dev_strata = Counter(it["s"] for it in out["dev"])
    assert set(dev_strata) == {f"s{i}" for i in range(5)} and max(dev_strata.values()) - min(dev_strata.values()) <= 1
    assert out == E.stratified_split(items, lambda it: it["s"], {"dev": 32, "cal": 64, "test": 404}, seed="x")


# --- GPU depth weight bank (CPU, tiny mock with Mini's module names) ------------------------------------------------
torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")


def _bank_module():
    import importlib  # noqa: PLC0415
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    here = Path(__file__).resolve().parents[2] / "scripts" / "benchmarks"
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    return importlib.import_module("inkling2_elastic_eval")


class _Proj(torch.nn.Module):
    def __init__(self, d, dtype):
        super().__init__()
        self.linear = torch.nn.Linear(d, d, bias=False, dtype=dtype)


class _Attn(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        for n in ("q_proj", "k_proj", "v_proj", "relative_position_bias", "o_proj"):
            setattr(self, n, _Proj(d, torch.bfloat16))


class _Gate(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.down_proj = torch.nn.Linear(d, d, bias=False, dtype=torch.bfloat16)
        self.forget_gate_proj = torch.nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.message_gate_proj = torch.nn.Linear(d, d, bias=False, dtype=torch.float32)


class _Layer(torch.nn.Module):
    def __init__(self, d, looped):
        super().__init__()
        self.self_attn = _Attn(d)
        if looped:
            for g in ("q", "k", "v", "mlp"):
                setattr(self, f"{g}_message_gate", _Gate(d))


class _LM(torch.nn.Module):
    def __init__(self, d, n_layers, loop):
        super().__init__()
        self.layers = torch.nn.ModuleList(_Layer(d, loop[0] <= i < loop[1]) for i in range(n_layers))


class _Inner(torch.nn.Module):
    def __init__(self, d, n_layers, loop):
        super().__init__()
        self.language_model = _LM(d, n_layers, loop)


class _Mock(torch.nn.Module):
    """Layers 1..2 of 4 looped: 4 x 5 = 20 attention modules + 2 x 4 x 3 = 24 gate projections."""

    def __init__(self, d=8, n_layers=4, loop=(1, 3)):
        super().__init__()
        from transformers import PretrainedConfig  # noqa: PLC0415

        self.config = PretrainedConfig(loop_num_passes=3)
        self.model = _Inner(d, n_layers, loop)
        self.loop = loop

    def forward(self, x):
        h = x
        layers = self.model.language_model.layers
        order = list(range(self.loop[0]))
        order += list(range(*self.loop)) * self.config.loop_num_passes + list(range(self.loop[1], len(layers)))
        for i in order:
            layer = layers[i]
            for n in ("q_proj", "k_proj", "v_proj", "relative_position_bias", "o_proj"):
                h = h + 0.1 * getattr(layer.self_attn, n).linear(h.bfloat16()).float()
            if hasattr(layer, "q_message_gate"):
                for g in ("q", "k", "v", "mlp"):
                    gate = getattr(layer, f"{g}_message_gate")
                    h = h + 0.1 * torch.sigmoid(gate.forget_gate_proj(h)) * gate.message_gate_proj(h)
                    h = h + 0.1 * gate.down_proj(h.bfloat16()).float()
        return h


def _manifest(model, passes):
    from halo.trainers.distillation.pass_distillation import text_tower_manifest  # noqa: PLC0415

    return text_tower_manifest(model, passes)


def _make_adapter(tmp_path, name, passes, seed):
    torch.manual_seed(seed)
    base = _Mock()
    torch.manual_seed(1234)  # adapter factors differ by seed, the base used to save them does not matter
    cfg = peft.LoraConfig(r=2, lora_alpha=4, target_modules=_manifest(base, passes)[0], init_lora_weights=False)
    torch.manual_seed(seed)
    pm = peft.get_peft_model(base, cfg)
    out = tmp_path / name
    pm.save_pretrained(out)
    return str(out)


@pytest.fixture()
def bank_setup(tmp_path):
    ev = _bank_module()
    torch.manual_seed(0)
    model = _Mock()
    p2 = _make_adapter(tmp_path, "p2", 2, seed=2)
    p1 = _make_adapter(tmp_path, "p1", 1, seed=1)
    pristine = {n: p.detach().clone() for n, p in model.named_parameters()}

    def merged_ref(adir):
        import copy  # noqa: PLC0415

        ref = copy.deepcopy(model)
        for n, p in ref.named_parameters():
            p.data.copy_(pristine[n])
        ref = peft.PeftModel.from_pretrained(ref, adir).merge_and_unload()
        return {n: p.detach().clone() for n, p in ref.named_parameters()}

    refs = {3: pristine, 2: merged_ref(p2), 1: merged_ref(p1)}
    bank = ev.GpuDepthWeightBank.build(model, p2, p1)
    return ev, model, bank, refs, p2, p1


def _live_equals(model, ref):
    return all(torch.equal(p, ref[n]) for n, p in model.named_parameters())


def test_bank_build_accounting_dtypes_and_pristine_restore(bank_setup):
    ev, model, bank, refs, _, _ = bank_setup
    rep = bank.report()
    assert {n: v["tensors"] for n, v in rep["sets"].items()} == {"pristine": 44, "p2": 44, "p1": 20}
    want = sum(t.numel() * t.element_size() for s in bank.sets.values() for t in s.values())
    assert rep["total_bytes"] == want == bank.total_bytes()
    # dtypes preserved: bf16 attention + gate down_proj, fp32 forget / message gates
    assert rep["sets"]["p2"]["dtypes"] == {"torch.bfloat16": 28, "torch.float32": 16}
    assert rep["sets"]["p1"]["dtypes"] == {"torch.bfloat16": 20}
    for n, t in bank.sets["p2"].items():
        assert t.dtype == dict(model.named_parameters())[n].dtype
    assert rep["adapters"]["p2"]["changed_by_merge"] == 44 and rep["adapters"]["p1"]["changed_by_merge"] == 20
    # after building, the live model is the untouched base, with no PEFT module left
    assert _live_equals(model, refs[3])
    assert not [n for n, _ in model.named_modules() if "lora_" in n]
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


def test_bank_switches_are_exact_and_count_copies(bank_setup):
    _, model, bank, refs, _, _ = bank_setup
    copies = {}
    for a, b in [(a, b) for a in (1, 2, 3) for b in (1, 2, 3)]:
        bank.switch_to(a)
        copies[(a, b)] = bank.switch_to(b)
        assert _live_equals(model, refs[b]), (a, b)
        assert model.config.loop_num_passes == b
    assert copies == {
        (1, 1): 0,
        (2, 2): 0,
        (3, 3): 0,
        (3, 2): 44,
        (3, 1): 20,
        (2, 1): 44,
        (1, 2): 44,
        (2, 3): 44,
        (1, 3): 20,
    }


def test_bank_p2_to_p1_restores_pristine_gates(bank_setup):
    _, model, bank, refs, _, _ = bank_setup
    bank.switch_to(2)
    bank.switch_to(1)
    gates = _manifest(model, 2)[1]
    live = dict(model.named_parameters())
    assert all(torch.equal(live[f"{g}.weight"], refs[3][f"{g}.weight"]) for g in gates)
    assert bank.live_equals("p1")["equal"]


def test_bank_random_switches_keep_forward_exact(bank_setup):
    _, model, bank, refs, _, _ = bank_setup
    x = torch.randn(3, 8)
    want = {}
    for d in (3, 2, 1):
        bank.switch_to(d)
        with torch.no_grad():
            want[d] = model(x)
    r = random.Random(0)
    for _ in range(200):
        bank.switch_to(r.choice((1, 2, 3)))
    for d in (1, 2, 3):
        bank.switch_to(d)
        with torch.no_grad():
            assert torch.equal(model(x), want[d])
        assert _live_equals(model, refs[d])


def test_bank_refuses_wrong_manifests(tmp_path):
    ev = _bank_module()
    model = _Mock()
    p2 = _make_adapter(tmp_path, "p2", 2, seed=2)
    p1 = _make_adapter(tmp_path, "p1", 1, seed=1)
    with pytest.raises(ValueError, match="expected 20"):
        ev.GpuDepthWeightBank.build(_Mock(), p2, p2)  # a 2-pass adapter (gates) as the 1-pass one
    with pytest.raises(ValueError, match="expected 44"):
        ev.GpuDepthWeightBank.build(model, p1, p1)  # no gates in the 2-pass slot


def test_gpu_bank_eval_four_arms_on_one_resident_model(tmp_path, monkeypatch):
    """``--gpu_bank`` eval with the Stage-3B arms: pristine ``mini:3`` + two 2-pass adapters + one 1-pass adapter all
    banked over ONE load; every ``use(name)`` leaves exactly that merged state live, in any switch order."""
    import argparse  # noqa: PLC0415
    import copy  # noqa: PLC0415
    import types  # noqa: PLC0415

    ev = _bank_module()
    torch.manual_seed(0)
    model = _Mock()
    pristine = {n: p.detach().clone() for n, p in model.named_parameters()}
    dirs = {
        "p2r16": _make_adapter(tmp_path, "p2r16", 2, seed=2),
        "p2r32": _make_adapter(tmp_path, "p2r32", 2, seed=3),
        "p1r32": _make_adapter(tmp_path, "p1r32", 1, seed=1),
    }
    refs = {"mini": pristine}
    for name, adir in dirs.items():
        ref = copy.deepcopy(model)
        for n, p in ref.named_parameters():
            p.data.copy_(pristine[n])
        ref = peft.PeftModel.from_pretrained(ref, adir).merge_and_unload()
        refs[name] = {n: p.detach().clone() for n, p in ref.named_parameters()}
    loads = []

    def fake_load(path, experts):
        loads.append(path)
        return model, {}, 0.0

    monkeypatch.setattr(ev, "load_checkpoint", fake_load)
    monkeypatch.setattr(ev, "mini_path", lambda: "MINI")
    monkeypatch.setattr(ev, "_spec", lambda: types.SimpleNamespace(Runner=lambda m: types.SimpleNamespace(model=m)))
    args = argparse.Namespace(
        models=",".join(f"{n}=adapter:{d}" for n, d in dirs.items()),
        gpu_bank=True,
        merge_adapter=True,
        experts="grouped_mm",
    )
    arms = ev.parse_arms("mini:3,p2r16:2,p2r32:2,p1r32:1")
    models = ev.Models(args, list(dict.fromkeys(m for m, _ in arms)))
    models.load_all()
    assert loads == ["MINI"]  # one resident Mini, no second load
    assert models.info["banked"] == "gpu"
    rep = models.info["gpu_bank"]
    assert {n: v["tensors"] for n, v in rep["sets"].items()} == {"pristine": 44, "p2r16": 44, "p2r32": 44, "p1r32": 20}
    assert {n: models.info["models"][n]["adapter"] for n in dirs} == dirs
    assert _live_equals(model, refs["mini"])
    r = random.Random(0)
    seq = ["p2r16", "mini", "p1r32", "p2r32", "p1r32", "p2r16", "p2r32", "mini"]
    seq += [r.choice(list(refs)) for _ in range(40)]
    for name in seq:
        models.use(name)
        assert models.bank.current == name
        assert _live_equals(model, refs[name]), name
    assert not [n for n, _ in model.named_modules() if "lora_" in n]
