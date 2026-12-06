#!/usr/bin/env python
"""Silent-PyExec (Play A): the generator (determinism, leakage-free splits, mutation sensitivity, bounded execution),
the exact typed-literal grader, the SFT recipes, and ``inkling2_silent_pyexec.py`` on the tiny Inkling-2-Mini
composite (left-padded batched greedy decoding token-identical to batch-1 greedy at 1/3/5 passes, on the stock
forward and the hook-free segment pipeline, with Play A's adapter merged or live; the eval loop end to end)."""

import argparse
import ast
import copy
import json

import pytest
import torch
import yaml
from peft import LoraConfig, get_peft_model

from competition import silent_pyexec as P
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.repo import REPO_ROOT, load_script_module
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

RECIPES = REPO_ROOT / "examples" / "sft" / "inkling2"


@pytest.fixture(scope="module")
def ex():
    with P.SafeExecutor("strict", timeout_s=2.0) as executor:
        yield executor


@pytest.fixture(scope="module")
def small_splits(ex):
    """Every split at 2-3 items per family (each train blueprint at least once)."""
    plan = P.split_blueprints(0)
    sizes = {"train": 4, "pilot_a": 2, "pilot_b": 2, "val": 3, "sealed": 3}
    return {s: P.generate_split(s, n, 0, ex, plan) for s, n in sizes.items()}


# --- blueprints and splits -------------------------------------------------------------------------------------------


def test_32_blueprints_8_per_family_with_key_mutations_and_disjoint_slot_and_role_names():
    assert len(P.BLUEPRINTS) == 32
    for bp in P.BLUEPRINTS:
        assert bp.family in P.FAMILIES and bp.name.startswith(bp.family)
        assert all(r.islower() for r in bp.roles) and len(set(bp.roles)) == len(bp.roles)
        knobs = bp.knobs(P.rng_for("t", bp.name), P.pools_for("train"))
        assert all(k.isupper() or k[0].isupper() for k in knobs), bp.name
        muts = bp.mutations(knobs)
        assert len(muts) >= 2, bp.name
        assert all(set(m) <= set(knobs) for m in muts.values()), bp.name


def test_the_blueprint_split_is_disjoint_complete_and_fixed_by_the_seed():
    plan = P.split_blueprints(0)
    assert plan == P.split_blueprints(0)
    seen = []
    for split in P.SPLITS:
        for fam in P.FAMILIES:
            names = plan[split][fam]
            assert len(names) == (4 if split == "train" else 1)
            assert all(P.BLUEPRINT_BY_NAME[n].family == fam for n in names)
            seen += names
    assert sorted(seen) == sorted(bp.name for bp in P.BLUEPRINTS)
    assert plan != P.split_blueprints(1)


def test_naming_pools_are_disjoint_and_hold_no_keyword_or_builtin():
    P.check_pools()


def test_generation_is_deterministic(ex):
    plan = P.split_blueprints(0)
    a = P.generate_split("pilot_a", 2, 0, ex, plan)
    b = P.generate_split("pilot_a", 2, 0, ex, plan)
    assert [x.to_json() for x in a] == [x.to_json() for x in b]
    c = P.generate_split("pilot_a", 2, 1, ex, P.split_blueprints(1))
    assert [x.item_hash for x in a] != [x.item_hash for x in c]


def test_splits_share_no_blueprint_identifier_structure_code_or_prompt(small_splits):
    overlaps = P.overlap_report(small_splits)
    assert overlaps and all(v == 0 for v in overlaps.values()), {k: v for k, v in overlaps.items() if v}
    for split, items in small_splits.items():
        assert {it.family for it in items} == set(P.FAMILIES)
        allowed = set(P.IDENT_POOLS[split]) | set(P.HELPER_POOLS[split])
        for it in items:
            assert P.identifiers(it.code) <= allowed, (split, P.identifiers(it.code) - allowed)


def test_every_item_reverifies_and_every_key_mutation_changes_the_answer(small_splits, ex):
    for items in small_splits.values():
        for it in items:
            checks = P.reverify(it, ex)
            assert all(checks.values()), (it.blueprint, checks)
            bp = P.BLUEPRINT_BY_NAME[it.blueprint]
            gold = "ok:" + P.typed_repr(ast.literal_eval(it.answer))
            for mut, key in it.mutations.items():
                assert key != gold
                assert P.render(bp, it.knobs, it.names, mut) != it.code


def test_items_are_bounded_typed_nontrivial_functions(small_splits):
    for items in small_splits.values():
        for it in items:
            value = ast.literal_eval(it.answer)
            assert type(value) in (int, str, list, tuple) and len(it.answer) <= P.MAX_REPR
            assert 6 <= len(it.code.splitlines()) <= 16
            assert "pass" not in it.code.split()  # unused mutation slots leave no trace
            assert it.prompt == P.prompt_for(it.code, it.call) and it.call.startswith("f(")
            args = ast.literal_eval("[" + it.call[2:-1] + "]")
            assert P.answer_ok(value, args) == (True, "")


def test_a_dropped_alias_changes_the_answer(ex):
    """The A1 skeleton with the alias replaced by a copy leaves the caller's list alone."""
    bp = P.BLUEPRINT_BY_NAME["A1_alias_append_pop"]
    knobs = {"ALIAS": "$xs", "M": 2, "R": 0, "OP": "+", "C": 1, "POP": "pop(0)", "RET": ""}
    names = {"xs": "a", "k": "n", "ys": "b", "v": "x"}
    code = P.render(bp, knobs, names)
    # 2 is even: append 3 -> [2, 3, 4, 3]; 3 is odd: pop(0) -> [3, 4, 3]; 4 is even: append 5 -> [3, 4, 3, 5]
    assert ex.run(code, "f([2, 3, 4], 3)").value == [3, 4, 3, 5]
    assert ex.run(P.render(bp, knobs, names, "no_alias"), "f([2, 3, 4], 3)").value == [2, 3, 4]


def test_structure_hash_ignores_names_and_constants_but_not_control_flow():
    bp = P.BLUEPRINT_BY_NAME["C3_for_else"]
    knobs = bp.knobs(P.rng_for("s"), P.pools_for("train"))
    a = P.render(bp, knobs, dict(zip(bp.roles, P.IDENT_POOLS["train"], strict=False)))
    b = P.render(bp, knobs, dict(zip(bp.roles, P.IDENT_POOLS["val"], strict=False)))
    assert a != b and P.structure_hash(a) == P.structure_hash(b)
    assert P.structure_hash(
        P.render(bp, knobs, dict(zip(bp.roles, P.IDENT_POOLS["val"], strict=False)), "else_always")
    ) != P.structure_hash(a)


def test_answer_ok_rejects_trivial_long_nested_and_copied_answers():
    assert P.answer_ok([3, 4], [[1]]) == (True, "")
    assert P.answer_ok(0, [])[0] is False and P.answer_ok(True, [])[0] is False
    assert P.answer_ok([], [])[0] is False and P.answer_ok("", [])[0] is False
    assert P.answer_ok([[1]], [])[1] == "nested_or_bool"
    assert P.answer_ok(list(range(10, 19)), [])[1] == "too_many_items"
    assert P.answer_ok("x" * 41, [])[1] == "too_long"
    assert P.answer_ok([1, 2], [[1, 2], 3])[1] == "equals_argument"
    assert P.answer_ok({1: 2}, [])[0] is False


# --- bounded execution -----------------------------------------------------------------------------------------------


def test_static_check_refuses_imports_dunders_and_io(ex):
    for src in (
        "import os\ndef f():\n    return 1",
        "def f():\n    return open('x')",
        "def f():\n    return ().__class__",
        "def f():\n    return eval('1')",
    ):
        assert ex.run(src, "f()").status == "rejected", src


def test_a_runaway_program_times_out_and_the_worker_is_replaced():
    with P.SafeExecutor("strict", timeout_s=0.5) as executor:
        res = executor.run("def f():\n    while True:\n        pass", "f()")
        assert res.status == "timeout"
        assert executor.run("def f(x):\n    return x * 2", "f(21)").value == 42
        assert executor.restarts == 1


def test_restricted_builtins_and_exceptions_are_results(ex):
    assert ex.run("def f():\n    return [1][3]", "f()").detail.startswith("IndexError")
    assert ex.run("def f():\n    return sorted([3, 1])", "f()").value == [1, 3]
    assert ex.run("def f():\n    return pow(2, 3)", "f()").status == "error"  # not in the allowlist


def test_crux_mode_allows_pure_stdlib_imports_only():
    with P.SafeExecutor("crux", timeout_s=2.0) as executor:
        assert executor.run("import math\ndef f(x):\n    return math.gcd(x, 6)", "f(4)").value == 2
        assert executor.run("import os\ndef f():\n    return 1", "f()").detail.startswith("ImportError")
        assert executor.run("def f():\n    return open('/etc/hosts')", "f()").detail.startswith("NameError")


# --- the grader ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, gold, correct, parseable",
    [
        ("[1, 2]", "[1, 2]", True, True),
        ("  [1,2]\n", "[1, 2]", True, True),
        ("(1, 2)", "[1, 2]", False, True),
        ("[1]", "(1,)", False, True),
        ("True", "1", False, True),
        ("1", "True", False, True),
        ("1.0", "1", False, True),
        ("[1, True]", "[1, 1]", False, True),
        ("'abc'", "'abc'", True, True),
        ('"abc"', "'abc'", True, True),
        ("abc", "'abc'", False, False),
        ("```python\n[3, 4]\n```", "[3, 4]", True, True),
        ("```\n'x'\n```", "'x'", True, True),
        ("Answer: 42", "42", True, True),
        ("The answer is (4, 'a')", "(4, 'a')", True, True),
        ("**Answer:** 7", "7", True, True),
        ("assert f([1]) == [2, 3]", "[2, 3]", True, True),
        ("f([1, (2)]) == 5", "5", True, True),
        ("result = 'q1'", "'q1'", True, True),
        ("`[5]`", "[5]", True, True),
        ("12.", "12", False, True),  # a float literal
        ("'ab'.", "'ab'", True, True),
        ("[1, 2]\nbecause the loop ...", "[1, 2]", True, True),
        ("", "1", False, False),
        ("[1, 2", "[1, 2]", False, False),
        ("{'a': 1, 'b': 2}", "{'b': 2, 'a': 1}", True, True),
        ("{1: 'a'}", "{True: 'a'}", False, True),
        ("{1, 2}", "{2, 1}", True, True),
        ("b'ab'", "b'ab'", True, True),
        ("'ab'", "b'ab'", False, True),
    ],
)
def test_grade_pyexec_is_exact_in_type_and_value(text, gold, correct, parseable):
    g = P.grade_pyexec(text, gold)
    assert (g["correct"], g["parseable"]) == (correct, parseable), g


def test_grade_pyexec_reports_truncation_and_status_apart():
    g = P.grade_pyexec("[1, 2", "[1, 2]", truncated=True)
    assert g == {"parseable": False, "truncated": True, "correct": False, "status": "unparseable", "pred_repr": None}
    assert P.grade_pyexec("", "1")["status"] == "empty"
    assert P.grade_pyexec("'1'", "1")["status"] == "wrong_type"
    assert P.grade_pyexec("2", "1")["status"] == "wrong_value"
    assert P.grade_pyexec("[1, 2]", "[1, 2]", truncated=True)["correct"] is True


def test_strict_equal_recurses_and_treats_nan_as_equal():
    assert P.strict_equal([1, (2, "a")], [1, (2, "a")])
    assert not P.strict_equal([1, (2, "a")], [1, [2, "a"]])
    assert P.strict_equal(float("nan"), float("nan"))
    assert not P.strict_equal({"a": [1]}, {"a": [True]})


# --- the SFT recipes -------------------------------------------------------------------------------------------------


def test_the_pyexec_recipes_differ_from_each_other_only_in_depth_and_output_dir():
    var = yaml.safe_load((RECIPES / "inkling2-mini-silent-pyexec.yaml").read_text())
    fixed = yaml.safe_load((RECIPES / "inkling2-mini-silent-pyexec-fixed3.yaml").read_text())
    sql = yaml.safe_load((RECIPES / "inkling2-mini-silent-sql.yaml").read_text())
    assert var.pop("loop_depth_schedule") == "cycle:1,2,3,4,5"
    assert var.pop("output_dir") == "checkpoints/inkling2-mini-silent-pyexec"
    assert fixed.pop("output_dir") == "checkpoints/inkling2-mini-silent-pyexec-fixed3"
    assert var == fixed
    assert var["dataset"] == ["../data/silent_pyexec/train_mix.jsonl"] and var["max_length"] == 1024
    assert var["lora_target_modules"] == sql["lora_target_modules"]
    assert var["reasoning_effort_field"] == "reasoning_effort"


# --- the GPU eval script on the tiny Inkling-2-Mini composite ---------------------------------------------------------


@pytest.fixture(scope="module")
def tiny():
    """``(eval_module, vocab, None)``: the eval script loaded under the Inkling2 patches."""
    apply_inkling2_patches()
    mod = load_script_module("scripts/benchmarks/inkling2_silent_pyexec.py", "inkling2_silent_pyexec_under_test")
    return mod, TINY_INKLING2_LOOP_TEXT["unpadded_vocab_size"], None


@pytest.fixture(scope="module")
def tiny_ckpt(tiny, tmp_path_factory):
    """``(model_dir, adapter_dir)``: the tiny composite and a random Play A adapter (the recipe's targets) on disk."""
    root = tmp_path_factory.mktemp("tiny_pyexec")
    torch.manual_seed(0)
    base = tiny_family_model(TINY_MOE_VLM_FAMILIES["inkling2_loop"]).eval()
    excite_messages(base)
    base.save_pretrained(root / "model")
    torch.manual_seed(3)
    regex = yaml.safe_load((RECIPES / "inkling2-mini-silent-pyexec.yaml").read_text())["lora_target_modules"]
    live = get_peft_model(
        copy.deepcopy(base),
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=regex, init_lora_weights=False),
    ).eval()
    live.save_pretrained(root / "play_a")
    return root / "model", root / "play_a"


def _load_args(model_dir, adapter_dir=None, adapter_mode="merge"):
    return argparse.Namespace(
        model_path=str(model_dir),
        dtype="float32",
        experts="eager",
        max_memory=None,
        adapter_dir=None if adapter_dir is None else str(adapter_dir),
        adapter_mode=adapter_mode,
    )


def _prompts(vocab, lengths=(5, 11, 8, 14, 3)):
    g = torch.Generator().manual_seed(7)
    return [torch.randint(3, vocab, (n,), generator=g).tolist() for n in lengths]


@pytest.mark.parametrize("passes", [1, 3, 5])
@pytest.mark.parametrize("manual", [False, True], ids=["stock", "segments"])
def test_left_padded_batches_decode_exactly_like_batch_one(tiny, tiny_ckpt, passes, manual):
    mod, vocab, _ = tiny
    model_dir, adapter_dir = tiny_ckpt
    R, _ = mod.SQL.load_model(_load_args(model_dir, adapter_dir))
    mod.SQL.set_passes(R, passes)
    R.manual = manual
    try:
        prompts = _prompts(vocab)
        singles = [mod.SQL.greedy(R, ids, 12, set())[0] for ids in prompts]
        rows, _, _ = mod.greedy_batch(R, prompts, 12, set(), pad_id=0)
        assert [t for t, _ in rows] == singles
        check = mod.batch_check(R, prompts, 3, 12, set(), 0)
        assert check["mismatched_items"] == 0
    finally:
        R.manual = False


def test_the_parity_check_catches_a_batch_that_ignores_its_padding(tiny, tiny_ckpt, monkeypatch):
    """Negative control: with the 2-D mask and per-row positions dropped, left-padded rows decode differently."""
    mod, vocab, _ = tiny
    model_dir, _ = tiny_ckpt
    R, _ = mod.SQL.load_model(_load_args(model_dir))
    real = mod.batch_forward

    def unmasked(R, ids, attn, pos, cache):
        width = cache.get_seq_length() + ids.shape[1]
        return real(
            R,
            ids,
            torch.ones(ids.shape[0], width, dtype=attn.dtype),
            torch.arange(width - ids.shape[1], width).expand(ids.shape[0], -1),
            cache,
        )

    monkeypatch.setattr(mod, "batch_forward", unmasked)
    check = mod.batch_check(R, _prompts(vocab), 5, 12, set(), 0)
    assert check["mismatched_items"] >= 3


def test_batched_rows_stop_on_their_own_stop_token(tiny, tiny_ckpt):
    mod, vocab, _ = tiny
    model_dir, _ = tiny_ckpt
    R, _ = mod.SQL.load_model(_load_args(model_dir))
    prompts = _prompts(vocab, (6, 9))
    full = [mod.SQL.greedy(R, ids, 10, set())[0] for ids in prompts]
    stop = {full[0][3]}
    want = [mod.SQL.greedy(R, ids, 10, stop)[0] for ids in prompts]
    rows, _, _ = mod.greedy_batch(R, prompts, 10, stop, pad_id=0)
    assert [t for t, _ in rows] == want and len(want[0]) <= 4


def test_a_live_adapter_batches_like_the_merged_one(tiny, tiny_ckpt):
    mod, vocab, _ = tiny
    model_dir, adapter_dir = tiny_ckpt
    merged, _ = mod.SQL.load_model(_load_args(model_dir, adapter_dir, "merge"))
    live, info = mod.SQL.load_model(_load_args(model_dir, adapter_dir, "peft"))
    base, _ = mod.SQL.load_model(_load_args(model_dir))
    prompts = _prompts(vocab)
    a = [t for t, _ in mod.greedy_batch(merged, prompts, 10, set(), 0)[0]]
    b = [t for t, _ in mod.greedy_batch(live, prompts, 10, set(), 0)[0]]
    c = [t for t, _ in mod.greedy_batch(base, prompts, 10, set(), 0)[0]]
    assert a == b and a != c and info["adapter_lora_modules"] > 0


class FakeTok:
    """Enough of a tokenizer for the eval loop: the release's special tokens at fixed small ids, a prompt ending at
    ``<|end_message|>``, and a decode that spells each id as a digit."""

    def __init__(self, special: list[str], vocab: int):
        self.ids = {t: 3 + i for i, t in enumerate(special)}
        self.unk_token_id = None
        self.vocab = vocab

    def convert_tokens_to_ids(self, t):
        return self.ids[t]

    def apply_chat_template(self, messages, tokenize=True, reasoning_effort=None, return_dict=True, **kw):
        text = messages[0]["content"]
        body = [20 + (ord(c) % 40) for c in text[-30:]] + ([60] if reasoning_effort == "none" else [61])
        ids = [self.ids["<|message_user|>"]] + body + [self.ids["<|end_message|>"]]
        return {"input_ids": ids} if return_dict else ids

    def decode(self, ids, skip_special_tokens=True):
        return "".join(str(i % 10) for i in ids)


def _items(tmp_path, n=6):
    rows = [
        {
            "id": f"x{i}",
            "prompt": "def f():\n    return " + "1" * (i + 2),
            "answer": repr(10 ** (i + 1)),
            "family": "ABCD"[i % 4],
        }
        for i in range(n)
    ]
    path = tmp_path / "items.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_the_eval_loop_runs_batched_resumes_and_summarizes(tiny, tiny_ckpt, tmp_path, monkeypatch):
    mod, vocab, _ = tiny
    model_dir, adapter_dir = tiny_ckpt
    monkeypatch.setattr(mod.SQL, "load_tokenizer", lambda path: FakeTok(mod.SQL.SPECIAL, vocab))
    data = _items(tmp_path)
    argv = [
        "eval",
        "--data",
        str(data),
        "--out",
        str(tmp_path / "out"),
        "--model_path",
        str(model_dir),
        "--adapter_dir",
        str(adapter_dir),
        "--dtype",
        "float32",
        "--experts",
        "eager",
        "--arms",
        "direct:1,direct:3",
        "--direct_max_new",
        "6",
        "--batch_size",
        "4",
        "--batch_check",
        "4",
        "--batch_check_tokens",
        "6",
    ]
    summary = mod.main(argv)
    assert summary["batch_size_effective"] == 4 and summary["batch_check"]["mismatched_items"] == 0
    for arm in ("direct:1", "direct:3"):
        s = summary["arms"][arm]
        assert s["n"] == 6 and set(s["by_group"]) == {"A", "B", "C", "D"}
        assert 0 <= s["parseable_rate"] <= 1 and s["batch_sizes"] == [2, 4]
    assert summary["paired"]["direct:1 vs direct:3"]["n"] == 6
    records = [json.loads(line) for line in (tmp_path / "out" / "records.jsonl").read_text().splitlines()]
    assert len(records) == 12
    # batch 1 reproduces the batched records token for token
    single = mod.main(argv[:-6] + ["--batch_size", "1", "--out", str(tmp_path / "out1")])
    recs1 = [json.loads(line) for line in (tmp_path / "out1" / "records.jsonl").read_text().splitlines()]
    key = lambda r: (r["arm"], r["id"])  # noqa: E731
    assert [(r["final_text"], r["correct"]) for r in sorted(records, key=key)] == [
        (r["final_text"], r["correct"]) for r in sorted(recs1, key=key)
    ]
    assert single["batch_size_effective"] == 1
    # resume skips everything already recorded
    again = mod.main(argv + ["--resume"])
    assert again["arms"]["direct:1"]["n"] == 6
    assert len((tmp_path / "out" / "records.jsonl").read_text().splitlines()) == 12


def test_mcnemar_and_summary_fields():
    mod = load_script_module("scripts/benchmarks/inkling2_silent_pyexec.py", "inkling2_silent_pyexec_summary")
    recs = []
    for i in range(10):
        for arm, ok in (("direct:1", i < 2), ("cot:3", i < 9)):
            recs.append(
                {
                    "arm": arm,
                    "id": str(i),
                    "group": "A",
                    "correct": ok,
                    "parseable": i < 9,
                    "truncated": i == 9,
                    "status": "x",
                    "thinking_tokens": 0,
                    "final_tokens": 3,
                    "generated_tokens": 4,
                    "latency_s": 1.0,
                    "gpu_s": 0.5,
                    "batch_size": 2,
                }
            )
    s = mod.summarize(recs, 1)
    assert s["arms"]["cot:3"]["acc"] == 0.9 and s["arms"]["direct:1"]["acc_among_parseable"] == 2 / 9
    assert s["arms"]["cot:3"]["truncation_rate"] == 0.1
    assert s["arms"]["cot:3"]["verified_solves_per_gpu_minute"] == pytest.approx(9 / (5 / 60))
    pair = s["paired"]["cot:3 vs direct:1"]
    assert (pair["only_first"], pair["only_second"]) == (7, 0)
    assert pair["mcnemar_p"] == pytest.approx(2 / 2**7)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
