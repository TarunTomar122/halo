"""Greedy self-speculative decoding (scripts/benchmarks/inkling2_specdec.py) on CPU toy models.

The toy causal model keeps its state ONLY in caches with the transformers semantics the real decoder relies on
(``DynamicSlidingWindowLayer`` with past recording, a full-attention ``DynamicLayer``, a short-conv state with past
recording): its logits are computed from what the caches hold, so a wrong crop count, a missing crop or a forward
under the wrong bank state changes the logits. Checked:

* the key property: spec token ids == serial greedy token ids, random toy models, several K (and adaptive tau);
* forced rejection at every offset 0..K, full acceptance (oracle drafts and draft == verifier), acceptance and
  rejection across the sliding-window boundary;
* after every round, each cache's next logits equal a clean replay of the committed prefix, and the recorded caches
  are back at their working size;
* the item's stop rule (the harness's ``StopRule``) inside an accepted block and the max_new cap mid-block;
* bank discipline (draft forwards under the draft, verify under the verifier, pristine restored at the end, also on
  an exception), the stats, and the arm syntax.
"""

from __future__ import annotations

import copy
import random
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "scripts" / "benchmarks"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import inkling2_specdec as SD  # noqa: E402

V, D, W, C = 12, 8, 6, 3  # vocab, width, sliding window, conv kernel


# ------------------------------------------------------------------------------------------------- toy caches
class SlidingLayer:
    """``DynamicSlidingWindowLayer`` over token ids (update / crop / record_past exactly as transformers 5.24.1)."""

    def __init__(self, window):
        self.W, self.keys, self.cum, self.record = window, [], 0, False

    def update(self, new):
        self.cum += len(new)
        full = self.keys + list(new)
        if not self.record:
            self.keys = full[-(self.W - 1) :]
            return full
        self.keys = full
        return full[-(self.W - 1 + len(new)) :]

    def crop(self, r):
        assert r >= 0
        if self.cum >= self.W:
            assert self.record, "crop beyond the window without past recording"
            if r == 0:
                self.keys = self.keys[-(self.W - 1) :]
            else:
                self.keys = self.keys[-(self.W - 1) - r : -r]
                self.cum -= r
        else:
            self.keys = self.keys[: len(self.keys) - r]
            self.cum = len(self.keys)


class FullLayer:
    def __init__(self):
        self.keys = []

    def update(self, new):
        self.keys = self.keys + list(new)
        return self.keys

    def crop(self, r):
        if r:
            self.keys = self.keys[:-r]


class ConvLayer:
    """The short-conv state of ``LinearAttentionLayer`` (no padding: prompts are longer than the kernel)."""

    def __init__(self, kernel):
        self.C, self.states, self.record = kernel, [], False

    def update(self, new):
        full = self.states + list(new)
        self.states = full if self.record else full[-self.C :]
        return full

    def crop(self, r):
        assert self.record, "conv crop without past recording"
        self.states = self.states[-self.C :] if r == 0 else self.states[-r - self.C : -r]


class ToyCache:
    def __init__(self):
        self.sl, self.fl, self.cv = SlidingLayer(W), FullLayer(), ConvLayer(C)

    @property
    def layers(self):
        return [self.sl, self.fl, self.cv]

    def seq(self):
        return len(self.fl.keys)

    def activate_recording(self):
        self.sl.record = self.cv.record = True

    def working_size_ok(self):
        return len(self.sl.keys) <= W - 1 and len(self.cv.states) <= C and self.sl.cum == self.seq()


class ToyModel:
    """Logits at absolute position p from the caches only: E[x_p] + sliding window (relative weights) + causal mean
    (full layer) + short conv, through tanh and an output matrix (float64)."""

    def __init__(self, seed, base=None, eps=0.0):
        g = torch.Generator().manual_seed(seed)
        if base is None:
            self.E = torch.randn(V, D, generator=g, dtype=torch.float64)
            self.U = torch.randn(V, D, generator=g, dtype=torch.float64) * 2
            self.ws = torch.randn(W, generator=g, dtype=torch.float64) * 0.7
            self.cw = torch.randn(C, generator=g, dtype=torch.float64) * 0.7
            self.gf = 0.8
        else:
            n = lambda t: t + eps * torch.randn(t.shape, generator=g, dtype=torch.float64)  # noqa: E731
            self.E, self.U, self.ws, self.cw, self.gf = n(base.E), n(base.U), n(base.ws), n(base.cw), base.gf

    def forward(self, cache: ToyCache, tokens):
        cum0, n = cache.seq(), len(tokens)
        vis = cache.sl.update(tokens)
        full = cache.fl.update(tokens)
        conv = cache.cv.update(tokens)
        last = cum0 + n - 1
        out = []
        for i in range(n):
            p = cum0 + i
            h = self.E[tokens[i]].clone()
            for q in range(max(0, p - W + 1), p + 1):
                idx = len(vis) - 1 - (last - q)
                assert idx >= 0, "sliding key missing"
                h += self.ws[p - q] * self.E[vis[idx]]
            h += self.gf * self.E[torch.tensor(full[: p + 1])].mean(0)
            for j in range(C):
                q = p - j
                if q < 0:
                    continue
                idx = len(conv) - 1 - (last - q)
                assert idx >= 0, "conv state missing"
                h += self.cw[j] * self.E[conv[idx]]
            out.append(self.U @ torch.tanh(h))
        return torch.stack(out)


class ToyBackend:
    """SpecBackend over two toy models sharing one 'bank': forwards check which weights are live."""

    def __init__(self, draft: ToyModel, verifier: ToyModel):
        self.models = {"draft": draft, "verifier": verifier}
        self.live = "draft"  # deliberately not the verifier: spec_decode must switch first
        self.dcache = self.vcache = None
        self.log = []

    def use_draft(self):
        self.live = "draft"
        self.log.append("D")

    def use_verifier(self):
        self.live = "verifier"
        self.log.append("V")

    def _need(self, who):
        assert self.live == who, f"{who} forward under {self.live}"

    def verifier_prefill(self, ids):
        self._need("verifier")
        self.vcache = ToyCache()
        lg = self.models["verifier"].forward(self.vcache, ids)[-1]
        self.vcache.activate_recording()
        return lg

    def draft_forward(self, tokens):
        self._need("draft")
        first = self.dcache is None
        if first:
            self.dcache = ToyCache()
        lg = self.models["draft"].forward(self.dcache, tokens)[-1]
        if first:
            self.dcache.activate_recording()
        self.log.append(f"d{len(tokens)}")
        return lg

    def verify_forward(self, tokens):
        self._need("verifier")
        self.log.append(f"v{len(tokens)}")
        return self.models["verifier"].forward(self.vcache, tokens)

    def crop_draft(self, n):
        for layer in self.dcache.layers:
            layer.crop(n)

    def crop_verifier(self, n):
        for layer in self.vcache.layers:
            layer.crop(n)

    def sync(self):
        pass

    def reset(self):
        self.kept = (self.dcache, self.vcache)
        self.dcache = self.vcache = None


def never(_toks):
    return False


def serial(model: ToyModel, prompt, max_new, done=never):
    cache = ToyCache()
    return SD.serial_greedy(
        lambda ids: model.forward(cache, ids)[-1], lambda t: model.forward(cache, [t])[-1], prompt, max_new, done
    )


def replay_check(be: ToyBackend, prompt):
    """A hook comparing each live cache's next logits with a clean replay of the committed prefix."""
    seen = []

    def hook(st):
        seen.append(st)
        if st["finished"]:  # cut by the stop rule / the cap: decoding ends, the caches are never used again
            return
        toks, pend = st["tokens"], st["draft_pending"]
        committed = list(prompt) + toks
        # verifier: holds committed[:-1]; its next input is the last emitted token
        assert be.vcache.seq() == len(committed) - 1
        assert be.vcache.working_size_ok()
        fresh = ToyCache()
        be.models["verifier"].forward(fresh, committed[:-1])
        want = be.models["verifier"].forward(fresh, committed[-1:])[-1]
        got = be.models["verifier"].forward(copy.deepcopy(be.vcache), committed[-1:])[-1]
        assert torch.allclose(got, want, atol=1e-10, rtol=0), "verifier cache != clean replay"
        # draft: holds committed minus its pending tokens, which are the committed tail
        assert committed[len(committed) - len(pend) :] == pend
        if be.dcache is not None:
            assert be.dcache.seq() == len(committed) - len(pend)
            assert be.dcache.working_size_ok()
            fresh = ToyCache()
            be.models["draft"].forward(fresh, committed[: len(committed) - len(pend)])
            want = be.models["draft"].forward(fresh, pend)[-1]
            got = be.models["draft"].forward(copy.deepcopy(be.dcache), pend)[-1]
            assert torch.allclose(got, want, atol=1e-10, rtol=0), "draft cache != clean replay"

    return hook, seen


def run_spec(draft, verifier, prompt, k, max_new, done=never, tau=None, override=None, check=True):
    be = ToyBackend(draft, verifier)
    hook, seen = replay_check(be, prompt) if check else (None, [])
    res = SD.spec_decode(be, prompt, k=k, max_new=max_new, done=done, tau=tau, override=override, hook=hook)
    return res, be, seen


def prompt_of(seed, n):
    rng = random.Random(seed)
    return [rng.randrange(V) for _ in range(n)]


# ----------------------------------------------------------------------------------------------------- property
@pytest.mark.parametrize("k", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("seed", range(6))
def test_spec_equals_serial_random_models(k, seed):
    ver = ToyModel(100 + seed)
    draft = ToyModel(200 + seed, base=ver, eps=0.35)  # correlated: a mix of acceptances and rejections
    prompt = prompt_of(seed, 3 + seed % 5)
    ref = serial(ver, prompt, 40)
    res, be, seen = run_spec(draft, ver, prompt, k, 40)
    assert res["tokens"] == ref
    st = res["stats"]
    assert st["rounds"] == len(seen) == len(st["accepted"]) > 0
    assert sum(st["accept_hist"]) == st["rounds"]
    assert st["verify_tokens"] == sum(w * c for w, c in enumerate(st["width_hist"]))
    assert be.live == "verifier" and be.log[-1] == "V"  # pristine restored
    assert st["nonfinite_logits"] is None and set(st["time_s"]) == {"total"}  # timed mode: counters only
    diag = SD.spec_decode(ToyBackend(draft, ver), prompt, k=k, max_new=40, done=never, diagnostics=True)
    assert diag["tokens"] == ref and diag["plan"] == res["plan"] and diag["stats"]["nonfinite_logits"] == 0


def test_mixed_acceptance_is_actually_exercised():
    """The property test's models (eps 0.35) reject at every offset and fully accept, pooled over its seeds."""
    acc = []
    for seed in range(6):
        ver = ToyModel(100 + seed)
        res, _, _ = run_spec(ToyModel(200 + seed, base=ver, eps=0.35), ver, prompt_of(seed, 3 + seed % 5), 4, 40)
        acc += res["stats"]["accepted"]
    assert set(acc) == {0, 1, 2, 3, 4}, sorted(set(acc))


@pytest.mark.parametrize("tau", [0.0, 0.5, 2.0, 1e9])
@pytest.mark.parametrize("seed", range(3))
def test_adaptive_tau_equals_serial(tau, seed):
    ver = ToyModel(300 + seed)
    draft = ToyModel(400 + seed, base=ver, eps=0.3)
    prompt = prompt_of(10 + seed, 5)
    res, _, seen = run_spec(draft, ver, prompt, 6, 40, tau=tau)
    assert res["tokens"] == serial(ver, prompt, 40)
    for s in seen:
        cap = 40 - s["before"] - 1
        if tau == 1e9:  # every proposal is below the margin: one proposal per round
            assert s["k"] == min(1, cap)
        if tau == 0.0:  # no margin is < 0: always the full block, unless the cap is closer
            assert s["k"] == min(6, cap)


# ---------------------------------------------------------------------------------------------- forced patterns
def oracle(ref, reject=None):
    """Draft = the serial continuation, except offset ``reject(round)`` gets a token the verifier cannot pick."""

    def override(rnd, j, pos, d):
        if pos >= len(ref):
            return d
        if reject is not None and j == reject(rnd):
            return (ref[pos] + 1) % V
        return ref[pos]

    return override


@pytest.mark.parametrize("k", [1, 3, 5])
def test_forced_rejection_at_every_offset(k):
    ver = ToyModel(11)
    draft = ToyModel(12, base=ver, eps=0.5)
    for prompt_len in (W - 2, W + 3):  # the first round crosses the sliding-window boundary / starts past it
        prompt = prompt_of(prompt_len, prompt_len)
        ref = serial(ver, prompt, 30)
        for off in range(k + 1):  # off == k: no rejection (full acceptance)
            res, _, seen = run_spec(draft, ver, prompt, k, 30, override=oracle(ref, lambda r, off=off: off))
            assert res["tokens"] == ref, (k, off)
            full_rounds = [s for s in seen if s["k"] == k]
            assert all(s["accepted"] == off for s in full_rounds), (k, off, [s["accepted"] for s in seen])


def test_rejection_pattern_mix_across_window():
    ver = ToyModel(21)
    draft = ToyModel(22, base=ver, eps=0.5)
    prompt = prompt_of(3, W - 1)
    ref = serial(ver, prompt, 50)
    rng = random.Random(0)
    plan = {}

    def reject(r):
        return plan.setdefault(r, rng.choice([None, 0, 1, 2, 3, 4]))

    res, _, seen = run_spec(draft, ver, prompt, 4, 50, override=oracle(ref, reject))
    assert res["tokens"] == ref
    assert len({s["accepted"] for s in seen}) >= 3


@pytest.mark.parametrize("k", [2, 4, 7])
def test_full_acceptance_draft_equals_verifier(k):
    ver = ToyModel(31)
    prompt = prompt_of(4, W - 2)  # round 1's verify of width k + 1 crosses the window
    res, be, seen = run_spec(ToyModel(31), ver, prompt, k, 41)
    assert res["tokens"] == serial(ver, prompt, 41)
    st = res["stats"]
    assert all(s["accepted"] == s["k"] for s in seen)
    full = [s for s in seen if s["k"] == k]
    assert st["accept_hist"][k] == len(full) > 0
    # full acceptance: the draft re-ingests [its last proposal, the bonus token] at the next round
    assert all(len(s["draft_pending"]) == 2 for s in full)
    assert "d2" in be.log
    assert st["tokens_per_round"] > k  # k + 1 per full round (the capped last round may emit fewer)


# ------------------------------------------------------------------------------------------------ stop and cap
def stop_setup():
    """Special ids for the harness's StopRule and a verifier scripted to think, answer and close the text message."""
    import inkling2_elastic_eval as EV  # noqa: PLC0415

    sp = {"<|message_model|>": 0, "<|content_text|>": 1, "<|content_thinking|>": 2, "<|end_message|>": 3,
          "<|content_model_end_sampling|>": 4, "<|message_user|>": 5, "<|message_system|>": 6, "<|endoftext|>": 7}  # fmt: skip
    return EV.StopRule(sp), sp


class ScriptModel:
    """Logits = one-hot of ``script[p + 1]`` at absolute position p (position from the cache), so the greedy
    continuation is the script; ``bad`` positions get another token (a draft that disagrees there)."""

    def __init__(self, script, bad=()):
        self.script, self.bad = script, set(bad)

    def forward(self, cache: ToyCache, tokens):
        cum0 = cache.seq()
        cache.sl.update(tokens)
        cache.fl.update(tokens)
        cache.cv.update(tokens)
        out = []
        for i in range(len(tokens)):
            p = cum0 + i + 1
            t = self.script[p] if p < len(self.script) else 8
            if p in self.bad:
                t = (t + 1) % V
            out.append(torch.nn.functional.one_hot(torch.tensor(t), V).double())
        return torch.stack(out)


def test_stop_rule_inside_an_accepted_block():
    rule, sp = stop_setup()
    prompt = [6, 9, 10, 11, 9, 3, 0]
    # thinking (its <|end_message|> must NOT stop), then a text message whose <|end_message|> stops mid-block
    gen = [2, 9, 10, 3, 0, 1, 11, 9, 3, 10, 10, 10, 10, 10, 10]
    script = prompt + gen
    ver = ScriptModel(script)
    ref = serial(ver, prompt, 50, rule.done)
    assert ref == gen[:9] and rule.done(ref)
    for k in (3, 4, 6, 8):
        res, _, seen = run_spec(ScriptModel(script), ver, prompt, k, 50, done=rule.done)
        assert res["tokens"] == ref, k
        assert seen[-1]["accepted"] >= 1  # the stop token came inside an accepted block (k >= 3 here)


def test_hard_stop_inside_block_and_first_token_stop():
    rule, sp = stop_setup()
    prompt = [6, 9, 10, 11]
    script = prompt + [2, 9, 9, 4, 9, 9, 9, 9]
    ver = ScriptModel(script)
    res, _, _ = run_spec(ScriptModel(script), ver, prompt, 5, 50, done=rule.done)
    assert res["tokens"] == [2, 9, 9, 4] == serial(ver, prompt, 50, rule.done)
    script = prompt + [7, 9, 9]  # <|endoftext|> as the prefill token: no round at all
    res, be, _ = run_spec(ScriptModel(script), ScriptModel(script), prompt, 5, 50, done=rule.done)
    assert res["tokens"] == [7] and res["stats"]["rounds"] == 0 and be.live == "verifier"


@pytest.mark.parametrize("max_new", [1, 2, 3, 7, 10, 11, 12, 13])
@pytest.mark.parametrize("k", [1, 4, 5])
def test_cap_reached_mid_block(max_new, k):
    ver = ToyModel(41)
    prompt = prompt_of(9, 5)
    ref = serial(ver, prompt, max_new)
    for draft in (ToyModel(41), ToyModel(42, base=ver, eps=0.35)):
        res, _, seen = run_spec(draft, ver, prompt, k, max_new)
        assert res["tokens"] == ref and len(res["tokens"]) == max_new
        # a round never drafts more than the cap can use: k + 1 <= the tokens still allowed
        assert all(s["k"] == min(k, max_new - s["before"] - 1) for s in seen)
        assert seen == [] if max_new == 1 else seen[-1]["finished"]


# ---------------------------------------------------------------------------------------------- bank and stats
def test_bank_switches_once_per_phase():
    ver = ToyModel(51)
    res, be, seen = run_spec(ToyModel(52, base=ver, eps=0.35), ver, prompt_of(2, 6), 4, 25)
    log = be.log
    assert log[0] == "V"  # the verifier prefill runs on pristine weights
    # per drafting round: D, draft forwards, V, one verify; never two consecutive switches to the same state
    assert all(not (a == b and a in "DV") for a, b in zip(log, log[1:], strict=False))
    drafting = sum(s["k"] > 0 for s in seen)  # the capped last round may be a plain verifier step (no switch)
    assert drafting >= len(seen) - 1
    assert log.count("D") == drafting and res["stats"]["switches"] == 1 + 2 * drafting
    assert log.count("V") == 1 + drafting + 1  # + the explicit restore at the end
    assert log[1] == "D" and log[2] == f"d{len(prompt_of(2, 6)) + 1}"  # the draft prefill: prompt + first token


def test_exception_restores_the_verifier():
    ver = ToyModel(61)
    be = ToyBackend(ToyModel(62), ver)
    calls = {"n": 0}
    orig = be.draft_forward

    def boom(tokens):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("boom")
        return orig(tokens)

    be.draft_forward = boom
    with pytest.raises(RuntimeError, match="boom"):
        SD.spec_decode(be, prompt_of(1, 5), k=4, max_new=30, done=never)
    assert be.live == "verifier" and be.dcache is None and be.vcache is None


def test_stats_and_time_breakdown():
    ver = ToyModel(71)
    res = SD.spec_decode(ToyBackend(ToyModel(72, base=ver, eps=0.35), ver), prompt_of(5, 6), k=3, max_new=30,
                         done=never, diagnostics=True)  # fmt: skip
    st = res["stats"]
    assert st["diagnostics"] is True
    assert st["protocol"] == SD.SPEC_PROTOCOL and st["k"] == 3 and st["tau"] is None
    assert set(st["time_s"]) == {"verify_prefill", "draft_prefill", "draft", "verify", "switch", "rollback", "host",
                                 "total"}  # fmt: skip
    assert all(v >= 0 for v in st["time_s"].values())
    assert abs(sum(v for kk, v in st["time_s"].items() if kk != "total") - st["time_s"]["total"]) < 1e-6
    assert 0 < res["prefill_s"] <= res["total_s"]
    assert st["draft_steps"] == st["verify_tokens"] - st["rounds"]
    emitted = len(res["tokens"]) - 1
    assert emitted <= sum(a + 1 for a in st["accepted"])
    assert st["tokens_per_round"] == pytest.approx(emitted / st["rounds"])


def test_nonfinite_logits_are_counted():
    ver = ToyModel(81)

    class NaNDraft(ToyModel):
        def forward(self, cache, tokens):
            out = super().forward(cache, tokens)
            out[-1, 0] = float("nan")
            return out

    nd = NaNDraft(81)
    res = SD.spec_decode(ToyBackend(nd, ver), prompt_of(1, 5), k=2, max_new=10, done=never, diagnostics=True)
    assert res["stats"]["nonfinite_logits"] >= 1
    res, _, _ = run_spec(NaNDraft(81), ver, prompt_of(1, 5), 2, 10, check=False)
    assert res["stats"]["nonfinite_logits"] is None  # the timed mode never scans


# ------------------------------------------------------------------------------------------------ timing fairness
class _Events:
    """A fake clock and an event log shared by both arms: every operation costs fake seconds; ``sync`` and ``clock``
    reads are logged so the tests can check where each arm's timer starts and stops."""

    COST = {"switch": 0.5, "fwd": 1.0, "cache": 0.25, "setup": 0.5}

    def __init__(self):
        self.now, self.log = 0.0, []

    def op(self, name, kind):
        self.now += self.COST.get(kind, 0.0)
        self.log.append(name)

    def clock(self):
        self.log.append("clock")
        return self.now

    def sync(self):
        self.log.append("sync")

    def done(self, rule_done):
        def d(toks):
            self.log.append("done")
            return rule_done(toks)

        return d


class _TimedToyBackend(ToyBackend):
    def __init__(self, draft, verifier, ev):
        super().__init__(draft, verifier)
        self.ev = ev

    def use_draft(self):
        self.ev.op("D", "switch")
        super().use_draft()

    def use_verifier(self):
        self.ev.op("V", "switch")
        super().use_verifier()

    def verifier_prefill(self, ids):
        self.ev.op("cache", "cache")
        self.ev.op("prefill", "fwd")
        return super().verifier_prefill(ids)

    def draft_forward(self, tokens):
        self.ev.op("draft", "fwd")
        return super().draft_forward(tokens)

    def verify_forward(self, tokens):
        self.ev.op("verify", "fwd")
        return super().verify_forward(tokens)

    def sync(self):
        self.ev.sync()

    def reset(self):
        self.ev.log.append("reset")
        super().reset()


def _serial_arm_events(monkeypatch, model, prompt, max_new, ev):
    """``greedy_one`` (the serial arm) on the toy model with the shared fake clock / sync / event log."""
    import types  # noqa: PLC0415

    import inkling2_elastic_eval as EV  # noqa: PLC0415

    class Cache:
        def __init__(self, config=None):
            ev.op("cache", "cache")
            self.toy = ToyCache()

    tfm = types.ModuleType("transformers")
    tfm.DynamicCache = Cache
    monkeypatch.setitem(sys.modules, "transformers", tfm)
    monkeypatch.setattr(EV, "_spec", lambda: types.SimpleNamespace(sync_all=ev.sync))

    def stock_forward(ids, cache, last=None):
        ev.op("prefill" if last == 1 else "step", "fwd")
        return model.forward(cache.toy, ids[0].tolist())

    R = types.SimpleNamespace(cfg=None, embed_device="cpu", stock_forward=stock_forward)
    rule = types.SimpleNamespace(done=ev.done(never))
    return EV.greedy_one(R, prompt, max_new, rule, setup=lambda: ev.op("setup", "setup"), clock=ev.clock)


def _timer_window(log):
    """(events strictly inside the timer, events after it): the timer runs from the first clock read (right after the
    first sync) to the clock read after the last sync."""
    first, last_sync = log.index("clock"), len(log) - 1 - log[::-1].index("sync")
    assert log[first - 1] == "sync" and log[last_sync + 1] == "clock"
    return log[first + 1 : last_sync], log[last_sync + 2 :]


def test_both_arms_use_the_same_outer_timer(monkeypatch):
    ver = ToyModel(111)
    draft = ToyModel(112, base=ver, eps=0.35)
    prompt = prompt_of(7, 6)
    ev_s, ev_p = _Events(), _Events()
    toks_s, pre_s, tot_s = _serial_arm_events(monkeypatch, ver, prompt, 25, ev_s)
    be = _TimedToyBackend(draft, ver, ev_p)
    res = SD.spec_decode(be, prompt, k=4, max_new=25, done=ev_p.done(never), clock=ev_p.clock)
    assert res["tokens"] == toks_s == serial(ver, prompt, 25)
    for ev in (ev_s, ev_p):
        assert ev.log.count("sync") == 2 and ev.log[0] == "sync" and ev.log[1] == "clock"  # one sync at each end
        inside, after = _timer_window(ev.log)
        assert "sync" not in inside
        assert inside.index("cache") < inside.index("prefill")  # cache construction and prefill: timed
        assert "done" not in after  # the last stop check is inside the timer
    inside_s, _ = _timer_window(ev_s.log)
    inside_p, after_p = _timer_window(ev_p.log)
    assert inside_s[0] == "setup"  # the serial arm selection is timed, like the speculative arm's verifier switch
    assert inside_p[0] == "V" and inside_p.count("D") > 0 and inside_p.count("verify") == res["stats"]["rounds"]
    assert after_p == ["V", "reset"]  # only the explicit restore + release run after the clock stops
    # the totals are exactly the fake cost of the timed operations (a prefill + steps / switches + forwards)
    n_steps = len(toks_s) - 1
    assert tot_s == pytest.approx(0.5 + 0.25 + 1.0 + n_steps * 1.0)
    st = res["stats"]
    n_sw = st["switches"]
    assert res["total_s"] == pytest.approx(0.5 * n_sw + 0.25 + 1.0 + st["draft_steps"] + st["rounds"])
    assert pre_s == pytest.approx(0.5 + 0.25 + 1.0) and res["prefill_s"] == pytest.approx(0.5 + 0.25 + 1.0)
    assert st["time_s"] == {"total": res["total_s"]}


def test_timed_mode_never_scans_or_syncs_per_phase(monkeypatch):
    ver = ToyModel(121)
    draft = ToyModel(122, base=ver, eps=0.35)
    ev = _Events()

    def no_scan(*a, **k):
        raise AssertionError("torch.isfinite in the timed path")

    monkeypatch.setattr(torch, "isfinite", no_scan)
    res = SD.spec_decode(_TimedToyBackend(draft, ver, ev), prompt_of(3, 6), k=3, max_new=30, done=never,
                         clock=ev.clock)  # fmt: skip
    assert ev.log.count("sync") == 2 and res["stats"]["diagnostics"] is False
    assert res["stats"]["nonfinite_logits"] is None
    monkeypatch.undo()
    ev = _Events()
    diag = SD.spec_decode(_TimedToyBackend(draft, ver, ev), prompt_of(3, 6), k=3, max_new=30, done=never,
                          clock=ev.clock, diagnostics=True)  # fmt: skip
    assert ev.log.count("sync") > 2 and diag["stats"]["nonfinite_logits"] == 0  # opt-in only
    assert diag["tokens"] == res["tokens"] and diag["plan"] == res["plan"]
    assert set(diag["stats"]["time_s"]) > {"switch", "verify", "draft", "total"}


def test_plan_replay_reproduces_the_round_boundaries():
    ver = ToyModel(131)
    prompt = prompt_of(5, 7)
    res, _, _ = run_spec(ToyModel(132, base=ver, eps=0.35), ver, prompt, 4, 30, check=False)
    assert len(res["plan"]) == res["stats"]["rounds"]
    widths = [len(p) + 1 for p in res["plan"]]
    assert [widths.count(w) for w in range(len(res["stats"]["width_hist"]))] == res["stats"]["width_hist"]
    seen = []
    # a different (bad) draft model: the plan, not the draft, decides the proposals
    rep = SD.spec_decode(ToyBackend(ToyModel(999), ver), prompt, k=4, max_new=30, done=never, plan=res["plan"],
                         on_verify=lambda r, before, props, vl: seen.append((r, before, props, vl.clone())))  # fmt: skip
    assert rep["tokens"] == res["tokens"] and rep["stats"]["accepted"] == res["stats"]["accepted"]
    assert rep["plan"] == res["plan"]
    assert seen[0][:3] == (-1, 0, []) and int(seen[0][3][0].argmax()) == res["tokens"][0]  # the prefill decides token 0
    seen = seen[1:]
    for (r, before, props, vl), a in zip(seen, res["stats"]["accepted"], strict=True):
        assert props == res["plan"][r] and vl.shape[0] == len(props) + 1
        for i in range(min(a + 1, len(res["tokens"]) - before)):  # row i decides token before + i
            assert int(vl[i].argmax()) == res["tokens"][before + i]
    bad = [list(p) for p in res["plan"]]
    bad[1] = bad[1] + [0] * 5  # more proposals than K allows
    with pytest.raises(RuntimeError, match="replay plan round 1"):
        SD.spec_decode(ToyBackend(ToyModel(999), ver), prompt, k=4, max_new=30, done=never, plan=bad)
    with pytest.raises(RuntimeError, match="plan exhausted"):
        SD.spec_decode(ToyBackend(ToyModel(999), ver), prompt, k=4, max_new=30, done=never, plan=res["plan"][:2])


# ------------------------------------------------------------------------------------------------------ arm syntax
def test_arm_syntax():
    assert SD.parse_spec_arm("mini:3") is None
    assert SD.parse_spec_arm("p2r32_v2:2") is None
    a = SD.parse_spec_arm("specp1:5")
    assert (a.draft, a.k, a.tau, a.arm, a.model) == ("p1", 5, None, "specp1:5", "specp1")
    b = SD.parse_spec_arm("specp1r64_v2:4:0.50")
    assert (b.draft, b.k, b.tau, b.arm) == ("p1r64_v2", 4, 0.5, "specp1r64_v2:4:0.5")
    for bad in ("specp1", "specp1:0", "specp1:33", "specp1:4:-1", "spec:4", "specp1:4:x", "specp1:4:1:2"):
        with pytest.raises(ValueError):
            SD.parse_spec_arm(bad)
    static, spec = SD.split_arms("mini:3, specp1:5,p2r32_v2:2,specp1:4:1.5")
    assert static == "mini:3,p2r32_v2:2" and [s.arm for s in spec] == ["specp1:5", "specp1:4:1.5"]
    with pytest.raises(ValueError):
        SD.split_arms("specp1:5,specp1:5.0".replace("5.0", "5"))


def test_harness_arms_unchanged_without_spec():
    from types import SimpleNamespace  # noqa: PLC0415

    import inkling2_elastic_eval as EV  # noqa: PLC0415

    args = SimpleNamespace(arms="p1r64_v2:1,p2r32_v2:2,mini:3", router="none", serve_arms=None, gpu_bank=False,
                           merge_adapter=True, models=None)  # fmt: skip
    assert EV.eval_arms(args) == (EV.parse_arms(args.arms), [])
    args = SimpleNamespace(arms="mini:3,specp1:5", router="none", serve_arms=None, gpu_bank=True, merge_adapter=True,
                           models="p1=adapter:/x")  # fmt: skip
    arms, spec = EV.eval_arms(args)
    assert arms == [("mini", 3)] and spec == [SD.SpecArm("p1", 5)]
    for bad in ({"gpu_bank": False}, {"models": "p1=path:/x"}, {"router": "domain"}):
        with pytest.raises(SystemExit):
            EV.eval_arms(SimpleNamespace(**{**vars(args), **bad}))


def test_first_divergence():
    assert SD.first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert SD.first_divergence([1, 2, 3], [1, 5, 3]) == 1
    assert SD.first_divergence([1, 2, 3], [1, 2]) == 2


# ------------------------------------------------------------------------------------- the GPU smoke's pure parts
def _smoke():
    import importlib.util  # noqa: PLC0415

    path = ROOT / "research" / "elastic_loop" / "router_v2" / "specdec_smoke.py"
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("specdec_smoke_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_smoke_selection_order_and_shards():
    SM = _smoke()
    rows = [{"id": f"x{i}", "domain": d} for i, d in enumerate(["math"] * 5 + ["proc_easy"] * 3 + ["bfcl_simple"])]
    sel = SM.select_items(rows, 4)
    assert len(sel) == 4 and {SM.CR.family(r["domain"]) for r in sel} == {"math", "proc", "bfcl"}
    assert SM.select_items(rows, 4) == sel  # deterministic
    assert sorted(r["id"] for r in SM.select_items(rows, None)) == sorted(r["id"] for r in rows)
    assert SM.select_items(rows, 100) == SM.select_items(rows, None)
    assert SM.arm_order(["specp1:5"], 0) == ["mini:3", "specp1:5"]
    assert SM.arm_order(["specp1:5"], 1) == ["specp1:5", "mini:3"]
    assert SM.parse_shard("1/3") == (1, 3) and SM.parse_shard(None) == (0, 1)
    with pytest.raises(SystemExit):
        SM.parse_shard("3/3")
    r = {"id": "a", "reasoning_content": "T", "content": "T", "pred": "T", "gold": "T", "correct": True}
    assert SM.strip_text(r) == {"id": "a", "correct": True}


def test_smoke_summary():
    SM = _smoke()

    def pair(i, ser_t, spec_t, ser_c, spec_c, ident, fam="math"):
        st = {"rounds": 4, "accepted": [1, 2, 3, 0], "accept_hist": [1, 1, 1, 1], "nonfinite_logits": 0,
              "time_s": {"draft": 1.0, "verify": 2.0}}  # fmt: skip
        return {"id": f"i{i}", "family": fam, "serial": {"correct": ser_c, "truncated": False, "total_sec": ser_t},
                "serial_identical_to_stored": True,
                "spec": {"specp1:5": {"correct": spec_c, "truncated": False, "total_sec": spec_t,
                                      "generated_token_ids": list(range(11)), "spec": st}},
                "identity": {"specp1:5": {"identical": ident, "first_divergence": None if ident else 3}}}  # fmt: skip

    s = SM.summarize([pair(0, 10, 6, True, True, True), pair(1, 20, 14, True, False, False, "proc")], ["specp1:5"])
    a = s["arms"]["specp1:5"]
    assert a["identical"] == 1 and a["divergent"][0]["first_divergence"] == 3
    assert a["wall_ratio"] == pytest.approx(20 / 30) and a["only_serial_correct"] == 1
    assert a["wall_ratio_identical_items"] == pytest.approx(0.6)
    assert a["wall_ratio_by_family"] == {"math": pytest.approx(0.6), "proc": pytest.approx(0.7)}
    lo, hi = a["wall_ratio_ci95"]
    assert 0.6 - 1e-9 <= lo <= hi <= 0.7 + 1e-9
    assert a["mean_tokens_per_round"] == pytest.approx(20 / 8) and a["accept_hist"] == [2, 2, 2, 2]
    assert SM.summarize([], ["specp1:5"]) == {"items": 0, "arms": {}}


class _DefectBackend(ToyBackend):
    """A verifier whose row deciding generated token ``bad_at`` prefers another token by a wide margin: a
    deterministic stand-in for a rollback / cache defect (the replay must reproduce it and call it a state mismatch)."""

    def __init__(self, draft, verifier, bad_at=None):
        super().__init__(draft, verifier)
        self.bad_at = bad_at

    def verifier_prefill(self, ids):
        self.n_prompt = len(ids)
        return super().verifier_prefill(ids)

    def verify_forward(self, tokens):
        seq0 = self.vcache.seq()
        out = super().verify_forward(tokens).clone()
        for i in range(len(tokens)):
            if self.bad_at is not None and seq0 - self.n_prompt + 1 + i == self.bad_at:
                out[i, (int(out[i].argmax()) + 1) % V] += 100.0
        return out



def _lora_files(d, tag="weights"):
    """A minimal weight-only LoRA adapter (bank-safe for check_lora_only): config + a one-tensor safetensors file
    whose metadata carries ``tag`` (so different tags give different digests)."""
    import json as _json  # noqa: PLC0415
    import struct  # noqa: PLC0415

    d.mkdir(parents=True, exist_ok=True)
    hdr = _json.dumps({"__metadata__": {"tag": str(tag)},
                       "base_model.model.layers.0.self_attn.q_proj.lora_A.weight":
                           {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()  # fmt: skip
    (d / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\0" * 4)
    (d / "adapter_config.json").write_bytes(b'{"r": 64, "bias": "none", "modules_to_save": null}')
    return d

def _expected_orders(SM, pairs, arms):
    """The family-stratified rotation (rotation_index) over an unsharded run's journal, which keeps selection order."""
    rot = SM.rotation_index([{"id": p["id"], "domain": p["domain"]} for p in pairs])
    return [SM.arm_order(arms, rot[p["id"]]) for p in pairs]


def _smoke_env(tmp_path, monkeypatch, n_items=5, n_fresh=0):
    """specdec_smoke.main on stubs: the toy model stands in for Mini (serial = the real greedy_one on a stub runner,
    spec = spec_decode on the toy backend, item m2 with a deterministic verifier defect), no GPU."""
    import json  # noqa: PLC0415
    import types  # noqa: PLC0415

    import inkling2_elastic_eval as EV  # noqa: PLC0415

    SM = _smoke()
    ver = ToyModel(91)
    drf = ToyModel(92, base=ver, eps=0.35)
    drf2 = ToyModel(93, base=ver, eps=0.2)  # a second draft adapter ("p1acc")
    drafts = {"p1": drf, "p1acc": drf2}
    _, sp0 = stop_setup()
    sp = {name: 100 + i for i, name in enumerate(sp0)}  # specials outside the toy vocabulary: every item runs to the cap
    rule = EV.StopRule(sp)
    prompts = {f"m{i}": [8 + i % 3, 9, 10, 11, 9 + i % 2] for i in range(n_items)}
    cal, data = [], []
    for iid, pr in prompts.items():
        cal.append({"arm": "mini:3", "id": iid, "domain": "math" if iid != "m4" else "proc_easy", "total_sec": 1.0,
                    "prefill_sec": 0.1, "decode_sec": 0.9, "prompt_token_ids": pr,
                    "generated_token_ids": serial(ver, pr, 20, rule.done)})  # fmt: skip
        data.append({"id": iid, "prompt": "TEXT-NEVER-WRITTEN", "domain": cal[-1]["domain"], "answer": "1"})
    for i in range(n_fresh):  # items of --data with no stored record (fresh-set mode)
        iid = f"f{i}"
        prompts[iid] = [8 + i % 4, 10, 9, 11, 10 + i % 2, 9]
        data.append({"id": iid, "prompt": "TEXT-NEVER-WRITTEN", "domain": ["math", "proc_easy", "bfcl_simple"][i % 3],
                     "answer": "1"})  # fmt: skip
    (tmp_path / "ids.txt").write_text("".join(f"f{i}\n" for i in range(n_fresh)))
    (tmp_path / "cal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in cal))
    (tmp_path / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))

    class FakeBank:
        """Tracks the live set (``Models.use``); ``corrupt``: the state whose live_equals fails (a bad restore)."""

        def __init__(self):
            self.current, self.corrupt = "pristine", None

        def live_equals(self, name):
            ok = self.current == name and name != self.corrupt
            return {"equal": ok, "mismatched": [] if ok else ["x.weight"], "n_mismatched": 0 if ok else 1}

        def report(self):
            return {"total_gib": 0.1}

    class Cache:
        def __init__(self, config=None):
            self.toy = ToyCache()

    calls = {"use": 0, "spec": [], "greedy": 0, "drafts": [], "uses": [], "models": None, "tokenizer": 0}

    def stock_forward(ids, cache, last=None):
        return ver.forward(cache.toy, ids[0].tolist())

    class FakeModels:
        def __init__(self, args, names):
            calls["models"] = {"names": list(names), "models": args.models}
            self.gpu_bank = FakeBank()
            calls["bank"] = self.gpu_bank
            self.R = types.SimpleNamespace(cfg=None, embed_device="cpu", stock_forward=stock_forward)

        def load_all(self):
            pass

        def use(self, name):
            calls["use"] += 1
            calls["uses"].append(name)
            self.gpu_bank.current = "pristine" if name == "mini" else name

    def fake_spec_one(models, sa, ids, max_new, rule_, done=None, **kw):
        calls["spec"].append(sorted(kw))
        calls["drafts"].append(sa.draft)
        if models.gpu_bank.current != "pristine":
            raise RuntimeError("spec_one entered with a non-pristine bank")
        be = _DefectBackend(drafts[sa.draft], ver, bad_at=3 if ids in (prompts["m2"], prompts.get("f1")) else None)
        return SD.spec_decode(be, ids, k=sa.k, tau=sa.tau, max_new=max_new, done=done or rule_.done,
                              lookup=sa.lookup, **kw)  # fmt: skip

    def fake_record(tok, sp_, item, m, passes, p_ids, toks, rule_, pre, tot, effort, bs, gpu):
        return {"arm": f"{m}:{passes}", "id": item["id"], "correct": len(toks) % 2 == 0, "truncated": False,
                "total_sec": tot, "prefill_sec": pre, "total_tokens": len(toks), "parse_ok": True,
                "reasoning_content": item["prompt"], "content": item["prompt"], "generated_token_ids": toks}  # fmt: skip

    real_greedy = EV.greedy_one

    def counting_greedy(*a, **k):
        calls["greedy"] += 1
        return real_greedy(*a, **k)

    tfm = types.ModuleType("transformers")
    def from_pretrained(*a, **k):
        calls["tokenizer"] += 1
        return object()

    tfm.AutoTokenizer = types.SimpleNamespace(from_pretrained=from_pretrained)
    tfm.DynamicCache = Cache
    monkeypatch.setitem(sys.modules, "transformers", tfm)
    monkeypatch.setenv("CODE_COMMIT", "c0ffee")
    for name, val in {"Models": FakeModels, "mini_path": lambda: "/fake/mini", "special_ids": lambda tok, *a: sp,
                      "warm_experts": lambda *a: None, "prompt_ids": lambda *a, **k: [9, 10],
                      "item_prompt_ids": lambda tok, item, effort, sp_: prompts[item["id"]],
                      "greedy_one": counting_greedy, "spec_one": fake_spec_one, "make_record": fake_record,
                      "_spec": lambda: types.SimpleNamespace(sync_all=lambda: None),
                      "set_passes": lambda R, n: None}.items():  # fmt: skip
        monkeypatch.setattr(EV, name, val)
    out = tmp_path / "out"
    argv = ["--records", str(tmp_path / "cal.jsonl"), "--data", str(tmp_path / "data.jsonl"), "--p1", str(_lora_files(tmp_path / "p1ad", "p1-original")),
            "--no_pin_check", "--arms", "specp1:3", "--n", "4", "--out", str(out), "--max_new_tokens", "20"]  # fmt: skip
    return SM, EV, argv, out, calls, prompts


def _rows(path):
    import json  # noqa: PLC0415

    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def test_smoke_main_end_to_end_with_stubs(tmp_path, monkeypatch):
    import json  # noqa: PLC0415

    SM, EV, argv, out, calls, prompts = _smoke_env(tmp_path, monkeypatch)
    assert SM.main(argv) == 0
    pairs = _rows(out / "pairs.jsonl")
    assert len(pairs) == 4 and {p["family"] for p in pairs} == {"math", "proc"}
    assert all(p["serial_identical_to_stored"] for p in pairs)
    assert calls["use"] >= 4  # the serial arm selection ran (inside greedy_one's timer, via setup)
    div = [p for p in pairs if not p["identity"]["specp1:3"]["identical"]]
    assert [p["id"] for p in div] == (["m2"] if "m2" in {p["id"] for p in pairs} else [])
    for p in div:
        idt = p["identity"]["specp1:3"]
        assert idt["first_divergence"] == 3
        dec = idt["decision"]
        # both replays reproduce their own path; the spec path's decision is decisive -> not a near-tie
        assert dec["reproduced"] and dec["verdict"] == "state_mismatch" and not dec["near_tie"]
        assert dec["serial"]["own_token"] == idt["serial_token"] and dec["spec"]["own_token"] == idt["spec_token"]
        assert dec["serial"]["margin"] > 0 and dec["spec"]["margin"] > 50
        assert dec["spec"]["before"] + dec["spec"]["row"] == 3 and dec["spec"]["width"] >= dec["spec"]["row"] + 1
    assert [p["order"] for p in pairs] == _expected_orders(SM, pairs, ["specp1:3"])
    # the timed spec runs had no diagnostics / replay kwargs; the replay ran with the plan in diagnostics mode
    timed = [c for c in calls["spec"] if not c]
    assert len(timed) >= 4 and ["diagnostics", "on_verify", "plan"] in calls["spec"]
    assert all(p["spec"]["specp1:3"]["spec"]["time_s"].keys() == {"total"} for p in pairs)
    text = (out / "records.jsonl").read_text() + (out / "pairs.jsonl").read_text() + (out / "summary.json").read_text()
    assert "TEXT-NEVER-WRITTEN" not in text
    s = json.loads((out / "summary.json").read_text())
    a = s["arms"]["specp1:3"]
    assert s["complete"] and a["items"] == 4 and a["identical"] == 4 - len(div)
    briefs = [{"id": p["id"], "first_divergence": 3, **SM._decision_brief(p["identity"]["specp1:3"]["decision"])}
              for p in div]  # fmt: skip
    assert a["divergent"] == briefs
    fw = a["wall_ratio_family_weighted"]
    assert fw["population"] == {"math": 4, "proc": 1} and fw["sampled"] == {"math": 3, "proc": 1}
    assert json.loads((out / "fingerprint.json").read_text())["code_commit"] == "c0ffee"
    # resume: nothing left to run, same summary, no duplicate rows
    n_greedy = calls["greedy"]
    assert SM.main(argv) == 0 and calls["greedy"] == n_greedy
    assert len(_rows(out / "pairs.jsonl")) == 4
    # a prompt rendering that differs from the cal record is refused
    monkeypatch.setattr(EV, "item_prompt_ids", lambda tok, item, effort, sp_: [1, 2, 3])
    with pytest.raises(SystemExit, match="rendered prompt ids differ"):
        SM.main([*argv[:-4], "--n", "0", "--out", str(tmp_path / "out2"), "--max_new_tokens", "20"])


def test_smoke_diagnostics_pass_is_untimed_and_opt_in(tmp_path, monkeypatch):
    SM, EV, argv, out, calls, prompts = _smoke_env(tmp_path, monkeypatch)
    assert SM.main([*argv, "--diagnostics"]) == 0
    for p in _rows(out / "pairs.jsonl"):
        d = p["spec"]["specp1:3"]["diagnostics"]
        assert d["tokens_equal_timed"] and d["plan_equal_timed"] and d["nonfinite_logits"] == 0
        assert {"switch", "verify", "draft", "rollback", "host", "total"} <= set(d["time_s"])
        assert p["spec"]["specp1:3"]["spec"]["diagnostics"] is False  # the timed record stays timed-mode


def test_smoke_resume_refuses_a_different_fingerprint(tmp_path, monkeypatch):
    SM, EV, argv, out, calls, prompts = _smoke_env(tmp_path, monkeypatch)
    assert SM.main(argv) == 0
    for flag, val, key in (("--max_new_tokens", "21", "max_new_tokens"), ("--n", "3", "n"),
                           ("--arms", "specp1:4", "arms"), ("--effort", "low", "effort")):  # fmt: skip
        bad = [*argv, "--effort", "high"]
        bad[bad.index(flag) + 1] = val
        with pytest.raises(SystemExit, match=rf"fingerprint differs in \[.*'{key}'"):
            SM.main(bad)
    with pytest.raises(SystemExit, match="shard"):
        SM.main([*argv, "--shard", "0/2"])
    monkeypatch.setenv("CODE_COMMIT", "deadbeef")
    with pytest.raises(SystemExit, match="code_commit"):
        SM.main(argv)
    # an older run's directory (results, no fingerprint) is refused too
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "pairs.jsonl").write_text((out / "pairs.jsonl").read_text())
    with pytest.raises(SystemExit, match="no fingerprint.json"):
        SM.main([*argv[:-6], "--out", str(legacy), "--max_new_tokens", "20"])


def test_smoke_resume_dedupes_and_reruns_an_interrupted_item(tmp_path, monkeypatch):
    SM, EV, argv, out, calls, prompts = _smoke_env(tmp_path, monkeypatch)
    assert SM.main(argv) == 0
    pairs, recs = _rows(out / "pairs.jsonl"), _rows(out / "records.jsonl")
    assert len(recs) == 8 and len({(r["id"], r["arm"]) for r in recs}) == 8
    # simulate: a duplicated pair + duplicated records (double flush), and the last item interrupted between its
    # records and its pair (records written, pair missing), and an incomplete pair (an arm missing)
    last = pairs[-1]["id"]
    import json  # noqa: PLC0415

    broken = dict(pairs[0], spec={})
    lines = [json.dumps(p) for p in pairs[:-1]] + [json.dumps(pairs[0]), json.dumps(broken)]
    (out / "pairs.jsonl").write_text("\n".join(lines) + "\n")
    (out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs + recs[:2]))
    n_greedy = calls["greedy"]
    assert SM.main(argv) == 0
    assert calls["greedy"] == n_greedy + 1  # only the interrupted item reran
    pairs2, recs2 = _rows(out / "pairs.jsonl"), _rows(out / "records.jsonl")
    assert sorted(p["id"] for p in pairs2) == sorted(p["id"] for p in pairs)  # exactly one pair per selected id
    assert len(recs2) == 8 and len({(r["id"], r["arm"]) for r in recs2}) == 8  # deduped by (id, arm)
    assert [p["id"] for p in pairs2][-1] == last
    s = json.loads((out / "summary.json").read_text())
    assert s["complete"] and s["items"] == 4 and s["missing_ids"] == 0


def test_smoke_incomplete_run_exits_nonzero(tmp_path, monkeypatch):
    import json  # noqa: PLC0415

    SM, EV, argv, out, calls, prompts = _smoke_env(tmp_path, monkeypatch)
    assert SM.main([*argv, "--time_budget_min", "0"]) == 3
    s = json.loads((out / "summary.json").read_text())
    assert not s["complete"] and s["missing_ids"] == 4
    assert SM.main(argv) == 0  # the resume (same fingerprint: the budget is not part of it) completes


def test_smoke_merge_shards(tmp_path, monkeypatch):
    import json  # noqa: PLC0415

    SM, EV, argv, out, calls, prompts = _smoke_env(tmp_path, monkeypatch)
    dirs = []
    for i in range(2):
        d = tmp_path / f"s{i}"
        assert SM.main([*argv[:-4], "--out", str(d), "--max_new_tokens", "20", "--shard", f"{i}/2"]) == 0
        dirs.append(str(d))
    merged = tmp_path / "merged"
    assert SM.main(["merge", "--records", str(tmp_path / "cal.jsonl"), "--out", str(merged), *dirs]) == 0
    s = json.loads((merged / "summary.json").read_text())
    assert s["items"] == 4 and s["arms"]["specp1:3"]["wall_ratio_family_weighted"]["population"] == {"math": 4,
                                                                                                    "proc": 1}
    with pytest.raises(SystemExit, match="cover"):
        SM.main(["merge", "--records", str(tmp_path / "cal.jsonl"), "--out", str(merged), dirs[0]])


# ------------------------------------------------------------------------------- two draft adapters in one run
def _adapter(tmp_path, name, payload=b"weights"):
    """A toy adapter dir (the two files the digests cover) and its --draft_sha value."""
    import hashlib  # noqa: PLC0415

    d = tmp_path / name
    d.mkdir(exist_ok=True)
    _lora_files(d, payload.decode() if isinstance(payload, bytes) else payload)
    shas = [hashlib.sha256((d / f).read_bytes()).hexdigest() for f in ("adapter_model.safetensors", "adapter_config.json")]
    return d, f"{name}={shas[0]}:{shas[1]}"


def _two_draft_argv(argv, tmp_path, arms="specp1:3,specp1acc:3:1.5"):
    d, sha = _adapter(tmp_path, "p1acc")
    out = list(argv)
    out[out.index("--arms") + 1] = arms
    return [*out, "--draft", f"p1acc={d}", "--draft_sha", sha], d


def test_smoke_two_drafts_in_one_run(tmp_path, monkeypatch):
    import json  # noqa: PLC0415

    SM, EV, argv, out, calls, prompts = _smoke_env(tmp_path, monkeypatch)
    argv2, d = _two_draft_argv(argv, tmp_path)
    assert SM.main(argv2) == 0
    A, B = "specp1:3", "specp1acc:3:1.5"
    # one load: Mini + both drafts, each its own merged set
    assert calls["models"] == {"names": ["mini", "p1", "p1acc"], "models": f"p1=adapter:{argv[argv.index('--p1') + 1]},p1acc=adapter:{d}"}
    # warm-up: every draft's path first, then every arm; then the switch check A -> verifier -> B -> verifier
    assert calls["drafts"][:4] == ["p1", "p1acc", "p1", "p1acc"]
    sw = ["mini", "p1", "mini", "p1acc", "mini"]
    assert calls["uses"][: len(sw) + 1] == [*sw, "mini"]
    pairs = _rows(out / "pairs.jsonl")
    assert len(pairs) == 4
    for p in pairs:
        assert set(p["spec"]) == {A, B} and set(p["identity"]) == {A, B}
        assert p["switch_check"] == ["pristine", "p1", "pristine", "p1acc", "pristine"]  # per item, untimed
    # the order rotates over all three arms, item by item
    assert [p["order"] for p in pairs] == _expected_orders(SM, pairs, [A, B])
    s = json.loads((out / "summary.json").read_text())
    assert s["arm_order"] == ["mini:3", A, B] and list(s["arms"]) == [A, B]
    assert s["vs_first"][B]["baseline"] == A and s["vs_first"][B]["items"] == 4
    for arm in (A, B):
        a = s["arms"][arm]
        assert a["items"] == 4 and a["sec_per_token"] > 0 and a["serial_sec_per_token_same_items"] > 0
        assert {"wall_ratio", "accuracy", "truncated", "partition_verdicts", "decision_verdicts"} <= set(a)
    assert s["serial"]["sec_per_token"] > 0
    fp = json.loads((out / "fingerprint.json").read_text())
    meta = json.loads((out / "meta.json").read_text())
    assert set(fp["adapters"]["p1"]) == {"adapter_model.safetensors", "adapter_config.json"}  # always digested now
    assert set(fp["adapters"]["p1acc"]) == {"adapter_model.safetensors", "adapter_config.json"}
    assert meta["adapters"] == fp["adapters"] and meta["drafts"] == {"p1": argv[argv.index("--p1") + 1], "p1acc": str(d)}
    assert meta["switch_check_warmup"]["ok"]
    assert SM.main(argv2) == 0  # resume: same adapters, nothing reruns
    assert len(_rows(out / "pairs.jsonl")) == 4


def test_smoke_fingerprint_refuses_a_different_adapter(tmp_path, monkeypatch):
    SM, EV, argv, out, calls, prompts = _smoke_env(tmp_path, monkeypatch)
    argv2, d = _two_draft_argv(argv, tmp_path)
    assert SM.main(argv2) == 0
    _, sha_new = _adapter(tmp_path, "p1acc", payload=b"other weights")  # another adapter in the same dir
    bad = list(argv2)
    bad[bad.index("--draft_sha") + 1] = sha_new
    with pytest.raises(SystemExit, match=r"fingerprint differs in \['adapters'\]"):
        SM.main(bad)
    # p1 too: a p1 dir that now has files (another adapter under --no_pin_check) is refused on resume
    _adapter(tmp_path, "p1acc")  # the original p1acc back: only p1 differs now
    p1, _ = _adapter(tmp_path, "p1other")
    bad2 = [*argv2]
    bad2[bad2.index("--p1") + 1] = str(p1)
    with pytest.raises(SystemExit, match=r"fingerprint differs in \['adapters'\]"):
        SM.main(bad2)


def test_smoke_draft_sha_is_required_and_checked_before_the_load(tmp_path, monkeypatch):
    SM, EV, argv, out, calls, prompts = _smoke_env(tmp_path, monkeypatch)
    argv2, d = _two_draft_argv(argv, tmp_path)
    i = argv2.index("--draft_sha")
    no_sha = argv2[:i] + argv2[i + 2 :]
    with pytest.raises(SystemExit, match="draft p1acc has no --draft_sha"):
        SM.main(no_sha)
    wrong = list(argv2)
    wrong[i + 1] = "p1acc=" + "0" * 64 + ":" + "1" * 64
    with pytest.raises(SystemExit, match="--draft_sha gives"):
        SM.main(wrong)
    for bad_val in ("p1acc=abc:def", "p1acc=" + "0" * 64):
        malformed = list(argv2)
        malformed[i + 1] = bad_val
        with pytest.raises(SystemExit, match="bad --draft_sha"):
            SM.main(malformed)
    stray = [*argv2, "--draft_sha", "p1=" + "0" * 64 + ":" + "1" * 64]
    with pytest.raises(SystemExit, match="spec_gate pin"):
        SM.main(stray)
    missing_file = list(argv2)
    (d / "adapter_config.json").unlink()
    with pytest.raises(SystemExit, match="is missing|needs adapter_config.json"):
        SM.main(missing_file)
    unknown = list(argv)
    unknown[unknown.index("--arms") + 1] = "specp1:3,specp1acc:3"
    with pytest.raises(SystemExit, match=r"not loaded"):
        SM.main(unknown)
    with pytest.raises(SystemExit, match="given twice"):
        SM.main([*argv, "--draft", "p1=/y"])
    with pytest.raises(SystemExit, match="bad draft name"):
        SM.main([*argv, "--draft", "mini=/y"])
    # none of these reached the tokenizer or the model load, nor wrote a fingerprint
    assert calls["models"] is None and calls["tokenizer"] == 0
    assert not (out / "fingerprint.json").exists()


def test_smoke_switch_check_failure_stops_the_run(tmp_path, monkeypatch):
    SM, EV, argv, out, calls, prompts = _smoke_env(tmp_path, monkeypatch)
    argv2, d = _two_draft_argv(argv, tmp_path)
    real = EV.Models

    def corrupting(args, names):
        m = real(args, names)
        m.gpu_bank.corrupt = "p1acc"  # the p1acc state does not match its banked set
        return m

    monkeypatch.setattr(EV, "Models", corrupting)
    with pytest.raises(SystemExit, match=r"warm-up switch check .* failed"):
        SM.main(argv2)
    assert calls["uses"][-1] == "mini"  # the check still ended on the verifier


def test_arm_order_rotates_over_three_arms():
    SM = _smoke()
    arms = ["specp1:12:3.0:look2x15", "specp1acc:12:3.0:look2x15"]
    orders = [SM.arm_order(arms, i) for i in range(4)]
    assert orders[0] == ["mini:3", *arms] and orders[3] == orders[0]
    assert [o[0] for o in orders[:3]] == ["mini:3", *arms]  # each arm runs first once per 3 items
    assert all(sorted(o) == sorted(["mini:3", *arms]) for o in orders)
    sa = SD.parse_spec_arm("specp1acc:12:3.0:look2x15@4608")
    assert (sa.draft, sa.k, sa.tau, sa.lookup.tag, sa.max_new) == ("p1acc", 12, 3.0, "look2x15", 4608)
    assert sa.arm == "specp1acc:12:3:look2x15@4608" and sa.cap(3072) == 4608


def test_summary_order_follows_arms_not_rotation(tmp_path, monkeypatch):
    import json  # noqa: PLC0415

    SM, EV, argv, out, calls, prompts = _smoke_env(tmp_path, monkeypatch)
    order = "specp1acc:3:1.5,specp1:3"  # the v4 arm first
    argv2, d = _two_draft_argv(argv, tmp_path, arms=order)
    assert SM.main(argv2) == 0
    s = json.loads((out / "summary.json").read_text())
    assert list(s["arms"]) == order.split(",") and s["arm_order"] == ["mini:3", *order.split(",")]
    assert list(s["vs_first"]) == ["specp1:3"] and s["vs_first"]["specp1:3"]["baseline"] == "specp1acc:3:1.5"
    # pure: items whose spec dicts hold the arms in rotated order summarize in the given order
    pairs = _rows(out / "pairs.jsonl")
    assert any(list(p["spec"]) != order.split(",") for p in pairs)
    assert list(SM.summarize(pairs, ["specp1:3", "specp1acc:3:1.5"])["arms"]) == ["specp1:3", "specp1acc:3:1.5"]


def test_freeze_ids_is_deterministic_and_excludes(tmp_path):
    import hashlib  # noqa: PLC0415
    import json  # noqa: PLC0415

    SM = _smoke()
    fams = ["math", "proc_easy", "proc_hard", "bfcl_simple", "ifeval", "cruxeval"]
    domains = {f"id{i}": fams[i % len(fams)] for i in range(60)}
    pool = sorted(domains, key=lambda x: hashlib.sha256(x.encode()).hexdigest())  # file order is irrelevant
    rows = [{"id": i, "domain": domains[i]} for i in pool]
    first = [r["id"] for r in SM.select_items(rows, 20)]
    got = SM.freeze_ids(pool, domains, 15, first)
    assert got == SM.freeze_ids(list(reversed(pool)), domains, 15, set(first))  # deterministic, order-free
    assert len(got) == len(set(got)) == 15 and not set(got) & set(first)
    rest = [r for r in rows if r["id"] not in set(first)]
    assert got == [r["id"] for r in SM.select_items(rest, 15)]  # the same stratification as select_items
    counts = {f: sum(SM.CR.family(domains[i]) == f for i in got) for f in {SM.CR.family(d) for d in fams}}
    assert max(counts.values()) - min(counts.values()) <= 1  # round-robin over the families
    with pytest.raises(SystemExit, match="remain"):
        SM.freeze_ids(pool, domains, 41, first)
    with pytest.raises(SystemExit, match="no domain"):
        SM.freeze_ids([*pool, "zz"], domains, 5)
    # the CLI: pool file, --exclude_select M (that run's selection), --exclude FILE; ids + .sha256 sidecar
    (tmp_path / "pool.txt").write_text("".join(i + "\n" for i in pool))
    (tmp_path / "data.jsonl").write_text("".join(json.dumps({"id": i, "domain": d, "prompt": "SECRET"}) + "\n"
                                                 for i, d in domains.items()))  # fmt: skip
    (tmp_path / "ex.txt").write_text(got[0] + "\n")
    base = ["freeze", "--pool", str(tmp_path / "pool.txt"), "--data", str(tmp_path / "data.jsonl"),
            "--exclude_select", "20", "--n", "15"]  # fmt: skip
    assert SM.main([*base, "--out", str(tmp_path / "a.txt")]) == 0
    raw = (tmp_path / "a.txt").read_bytes()
    assert raw.decode().split() == got
    assert (tmp_path / "a.txt.sha256").read_text() == f"{hashlib.sha256(raw).hexdigest()}  a.txt\n"
    assert SM.main([*base, "--exclude", str(tmp_path / "ex.txt"), "--out", str(tmp_path / "b.txt")]) == 0
    b = (tmp_path / "b.txt").read_text().split()
    assert got[0] not in b and len(b) == 15 and not set(b) & set(first)
    with pytest.raises(SystemExit, match="exists"):
        SM.main([*base, "--out", str(tmp_path / "a.txt")])


def test_family_weighted_ratio_on_a_synthetic_journal():
    SM = _smoke()
    # population: 100 math, 10 proc; sample: 2 math (ratio 0.5), 2 proc (ratio 1.0)
    rows = [("math", 10.0, 5.0), ("math", 30.0, 15.0), ("proc", 100.0, 100.0), ("proc", 300.0, 300.0)]
    fw = SM.family_weighted_ratio(rows, {"math": 100, "proc": 10})
    want = (50 * 20.0 + 5 * 400.0) / (50 * 40.0 + 5 * 400.0)  # weights population / sampled = 50 and 5
    assert fw["ratio"] == pytest.approx(want) and fw["weights"] == {"math": 50.0, "proc": 5.0}
    raw = sum(b for _, _, b in rows) / sum(a for _, a, _ in rows)
    assert raw == pytest.approx(420 / 440) and abs(fw["ratio"] - raw) > 0.1  # the weighting matters here
    lo, hi = fw["ci95"]
    assert lo <= fw["ratio"] <= hi and lo >= 0.5 and hi <= 1.0  # within-family resamples keep the family ratios
    assert fw["reps"] == 10_000 and fw["seed"] == 0 and fw["families_missing"] == []
    assert SM.family_weighted_ratio(rows, {"math": 100, "proc": 10}) == fw  # fixed seed: deterministic
    fw2 = SM.family_weighted_ratio(rows, {"math": 100, "proc": 10, "bfcl": 30})
    assert fw2["families_missing"] == ["bfcl"] and fw2["ratio"] == pytest.approx(want)
    with pytest.raises(ValueError):
        SM.family_weighted_ratio(rows, {"math": 100})
    # summarize carries both the raw and the weighted ratio
    pairs = [{"id": f"i{i}", "family": f, "serial": {"correct": True, "truncated": False, "total_sec": a},
              "spec": {"specp1:5": {"correct": True, "truncated": False, "total_sec": b, "generated_token_ids": [1, 2],
                                    "spec": {"rounds": 1, "accepted": [0], "accept_hist": [1], "nonfinite_logits": None,
                                             "time_s": {"total": b}}}},
              "identity": {"specp1:5": {"identical": True, "first_divergence": None}}}
             for i, (f, a, b) in enumerate(rows)]  # fmt: skip
    s = SM.summarize(pairs, ["specp1:5"], {"math": 100, "proc": 10})["arms"]["specp1:5"]
    assert s["wall_ratio"] == pytest.approx(raw) and s["wall_ratio_family_weighted"]["ratio"] == pytest.approx(want)


def test_divergence_judgement():
    SM = _smoke()
    assert SM.bf16_ulp(20.0) == 2.0 ** (4 - 7) and SM.bf16_ulp(1.0) == 2.0**-7
    near = SM.judge_decision({"own_logit": 20.0, "other_logit": 19.9, "margin": 0.1, "reproduced": True},
                             {"own_logit": 20.0, "other_logit": 19.95, "margin": 0.05, "reproduced": True})  # fmt: skip
    assert near["verdict"] == "near_tie" and near["near_tie"]
    bad = SM.judge_decision({"own_logit": 20.0, "other_logit": 19.9, "margin": 0.1, "reproduced": True},
                            {"own_logit": 25.0, "other_logit": 18.0, "margin": 7.0, "reproduced": True})  # fmt: skip
    assert bad["verdict"] == "state_mismatch"
    nd = SM.judge_decision({"own_logit": 20.0, "other_logit": 19.9, "margin": 0.1, "reproduced": False},
                           {"own_logit": 20.0, "other_logit": 19.9, "margin": 0.1, "reproduced": True})  # fmt: skip
    assert nd["verdict"] == "nondeterministic"


def test_partition_helpers():
    SM = _smoke()
    rng = random.Random(0)
    for n in (0, 1, 15, 16, 17, 245, 3000):
        ws = SM.random_widths(n, rng)
        assert sum(ws) == n and all(1 <= w <= SM.PARTITION_MAX_W for w in ws)
        js = SM.junk_lengths(ws, rng)
        assert len(js) == len(ws) and all(j >= 0 and w + j <= SM.PARTITION_MAX_W for w, j in zip(ws, js, strict=True))
    assert SM.judge_partitions(0.5, [-0.1, 0.6], [0.0]) == "numeric"
    assert SM.judge_partitions(-0.1, [-0.1, 0.6], []) == "numeric"  # the range is closed
    assert SM.judge_partitions(0.7, [-0.1, 0.6], [-0.2, 0.8]) == "rollback_sensitive"
    assert SM.judge_partitions(0.9, [-0.1, 0.6], [-0.2, 0.8]) == "outside_valid"
    assert SM.judge_partitions(0.1, [], []) == "outside_valid"


def test_partition_check_reproduces_the_serial_state_and_flags_a_defect(tmp_path, monkeypatch):
    """On the toy (float64) every valid chunking of the committed prefix, with or without rollbacks, must give the
    serial path's decision exactly (this pins the prefix / block indexing); the deterministic verifier defect of item
    m2 lies far outside them."""
    import json  # noqa: PLC0415
    import types  # noqa: PLC0415

    SM, EV, argv, out, calls, prompts = _smoke_env(tmp_path, monkeypatch)

    class LayeredCache:
        def __init__(self, config=None):
            self.toy = ToyCache()

        @property
        def layers(self):
            return self.toy.layers

    def activate(layers):
        for layer in layers:
            if hasattr(layer, "record"):
                layer.record = True

    def crop(layers, r):
        for layer in layers:
            layer.crop(r)

    monkeypatch.setattr(sys.modules["transformers"], "DynamicCache", LayeredCache)
    monkeypatch.setattr(EV, "_spec", lambda: types.SimpleNamespace(sync_all=lambda: None, activate_recording=activate,
                                                                   crop_layers=crop))  # fmt: skip
    assert SM.main([*argv, "--n", "0", "--partition_check", "all"]) == 0
    pairs = _rows(out / "pairs.jsonl")
    div = [p for p in pairs if not p["identity"]["specp1:3"]["identical"]]
    assert [p["id"] for p in div] == ["m2"]
    dec = div[0]["identity"]["specp1:3"]["decision"]
    pc = dec["partition_check"]
    assert dec["verdict"] == "state_mismatch" and pc["verdict"] == "outside_valid" and pc["m_spec"] > 50
    assert len(pc["clean"]) == 24 and len(pc["rollback"]) == 12 and set(pc["fixed"]) == {"prefill_all", "one_chunk",
                                                                                         "width1"}  # fmt: skip
    vals = list(pc["fixed"].values()) + pc["clean"] + pc["rollback"]
    assert pc["m_serial"] < 0 and all(abs(v - pc["m_serial"]) < 1e-9 for v in vals)
    assert pc["before"] + pc["row"] == 3 and pc["nonfinite_logits"] == 0 and pc["clean_stats"]["spec_token_wins"] == 0
    assert pc["block_from"] == "captured" and pc["verdict_random_only"] == "outside_valid"
    assert len(dec["spec"]["props"]) == pc["width"] - 1 and {pc["valid_min_from"], pc["valid_max_from"]} <= (
        set(pc["fixed"]) | {f"clean{i}" for i in range(24)})  # fmt: skip
    s = json.loads((out / "summary.json").read_text())
    assert [d["partition_verdict"] for d in s["arms"]["specp1:3"]["divergent"]] == ["outside_valid"]
    # mismatch-only mode runs it for the same decision; none (the default) never runs it
    out_m, out_n = tmp_path / "out_m", tmp_path / "out_n"
    i = argv.index("--out")
    base = argv[:i] + argv[i + 2 :]
    assert SM.main([*base, "--n", "0", "--out", str(out_m), "--partition_check", "mismatch"]) == 0
    assert "partition_check" in _rows(out_m / "pairs.jsonl")[[p["id"] for p in pairs].index("m2")]["identity"][
        "specp1:3"]["decision"]  # fmt: skip
    assert SM.main([*base, "--n", "0", "--out", str(out_n)]) == 0
    assert all("partition_check" not in (p["identity"]["specp1:3"].get("decision") or {})
               for p in _rows(out_n / "pairs.jsonl"))  # fmt: skip
    # the flag is part of the run fingerprint: a resume with another value is refused
    with pytest.raises(SystemExit, match="fingerprint differs"):
        SM.main([*base, "--n", "0", "--out", str(out_n), "--partition_check", "mismatch"])


def test_partition_check_edge_cases():
    SM = _smoke()
    # a token the prompt prefill decided: nothing to chunk, no model touched
    r = SM.partition_check(None, [1, 2], [5], {"before": 0, "row": 0, "width": 1, "props": []}, 5, 6, 0.3, -0.1)
    assert r["verdict"] == "not_applicable_prefill" and r["nonfinite_logits"] == 0


# ------------------------------------------------------------------------------------------- the Slurm job (stubbed)
LOCAL_CAL = Path.home() / "hfeval-private/cal_a1_mini3.jsonl"


def _job(tmp_path, env_extra, cal_bytes=None, limit="1-02:03:04"):
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    h = tmp_path / "h"
    tree = h / "halo-specdec"
    (h / "setup").mkdir(parents=True)
    (h / "setup" / "env.sh").write_text("export FROM_ENV_SH=1\n")
    (h / ".venv" / "bin").mkdir(parents=True)
    py = h / ".venv" / "bin" / "python"
    py.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$EL_HOME/py_args"; echo "HF_HOME=$HF_HOME" >> "$EL_HOME/py_args"\n')
    py.chmod(0o755)
    (tree / "_inputs" / "loop1_p1r64_v2_anneal").mkdir(parents=True)
    (tree / "_inputs" / "loop1_p1r64_v2_anneal" / "adapter_model.safetensors").write_bytes(b"x")
    (tree / "_inputs" / "cal_a1_mini3.jsonl").write_bytes(cal_bytes or b"not the pinned file\n")
    (tree / "CODE_COMMIT").write_text("0123abcdef0123abcdef\n")
    (tmp_path / "hf" / "hub").mkdir(parents=True)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name, body in {"squeue": f"echo {limit}", "nvidia-smi": "echo GPU 0"}.items():
        (bin_ / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_ / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "EL_HOME": str(h), "EL_HF_HOME": str(tmp_path / "hf"),
           "CAL_DATA": str(tmp_path / "data.jsonl"), "SLURM_JOB_ID": "1", **env_extra}  # fmt: skip
    (tmp_path / "data.jsonl").write_text("{}\n")
    job = ROOT / "research" / "elastic_loop" / "router_v2" / "halo-el-specdec.sbatch"
    return subprocess.run(["bash", str(job)], env=env, capture_output=True, text=True), h


def test_job_refuses_an_unpinned_cal_file(tmp_path):
    r, h = _job(tmp_path, {})
    assert r.returncode != 0 and "not the pinned cal_a1_mini3.jsonl" in r.stderr
    assert not (h / "py_args").exists()


@pytest.mark.skipif(not LOCAL_CAL.is_file(), reason="the pinned cal records are local-only")
def test_job_runs_the_smoke_with_the_slurm_limit(tmp_path):
    r, h = _job(tmp_path, {"N": "40", "ARMS": "specp1:5,specp1:4:1.5", "SHARD": "1/3"}, LOCAL_CAL.read_bytes())
    assert r.returncode == 0, r.stderr
    args = (h / "py_args").read_text().splitlines()
    assert args[0] == "-u" and args[1].endswith("specdec_smoke.py")
    kv = dict(zip(args[2:-1:2], args[3:-1:2], strict=True))  # the last line is HF_HOME
    assert kv["--arms"] == "specp1:5,specp1:4:1.5" and kv["--n"] == "40" and kv["--shard"] == "1/3"
    assert kv["--max_new_tokens"] == "3072" and kv["--experts"] == "grouped_mm"
    assert int(kv["--time_budget_min"]) == 1440 + 2 * 60 + 3 - 15  # the Slurm limit minus the reserve
    assert kv["--out"].endswith("results/router_v2/specdec/n40_specp1_5_specp1_4_1.5_1of3_0123abcd")
    assert "--diagnostics" not in args
    assert f"HF_HOME={tmp_path / 'hf'}" in args


# ---------------------------------------------------------------------------------------- bank exception safety
class _TinyLoop(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(3, 3, bias=False)
        self.b = torch.nn.Linear(3, 3, bias=False)
        self.c = torch.nn.Linear(3, 3, bias=False)
        self.config = type("Cfg", (), {"loop_num_passes": 3})()


def _tiny_bank():
    import inkling2_elastic_eval as EV  # noqa: PLC0415

    model = _TinyLoop()
    bank = EV.GpuDepthWeightBank(model, ["a.weight", "b.weight", "c.weight"])
    with torch.no_grad():  # two banked sets without PEFT: set x touches a, b; set y touches b, c
        bank.sets["x"] = {n: torch.full_like(bank.sets["pristine"][n], 1.0) for n in ("a.weight", "b.weight")}
        bank.sets["y"] = {n: torch.full_like(bank.sets["pristine"][n], 2.0) for n in ("b.weight", "c.weight")}
    return EV, model, bank


class _FailingCopies:
    """Make the ``fail_at``-th ``copy_`` on a bank parameter raise (after copying, so the tensor IS modified)."""

    def __init__(self, fail_at):
        self.n, self.fail_at = 0, fail_at

    def install(self, monkeypatch, bank):
        counter = self

        class P:
            def __init__(self, p):
                self.p = p

            def copy_(self, t):
                counter.n += 1
                self.p.copy_(t)
                if counter.n == counter.fail_at:
                    raise RuntimeError("copy failed")
                return self.p

        monkeypatch.setattr(bank, "_params", {n: P(p) for n, p in bank._params.items()})


def test_bank_failed_switch_forces_a_full_pristine_restore(monkeypatch):
    EV, model, bank = _tiny_bank()
    bank.use("x")
    assert bank.live_equals("x")["equal"] and not bank.dirty
    real = dict(bank._params)
    fc = _FailingCopies(fail_at=2)  # x -> y: restore a (copy 1), then b <- y (copy 2) raises mid-switch
    fc.install(monkeypatch, bank)
    with pytest.raises(RuntimeError, match="copy failed"):
        bank.use("y")
    monkeypatch.setattr(bank, "_params", real)
    # the failure forced every target back to pristine before any marker moved; nothing claims y
    assert bank.current == "pristine" and not bank.dirty and bank.depth is None
    assert bank.live_equals("pristine")["equal"]
    assert bank.use("y") > 0 and bank.live_equals("y")["equal"]


def test_bank_dirty_never_takes_the_noop_shortcut(monkeypatch):
    EV, model, bank = _tiny_bank()
    bank.use("x")
    real = dict(bank._params)
    _FailingCopies(fail_at=1).install(monkeypatch, bank)  # the switch fails at its first copy ...
    orig_force = bank.force_pristine

    def failing_force():  # ... and so does the forced restore
        bank.dirty = True
        raise RuntimeError("restore failed too")

    monkeypatch.setattr(bank, "force_pristine", failing_force)
    with pytest.raises(RuntimeError, match="restore failed too"):
        bank.use("pristine")
    assert bank.dirty and bank.current == "x"  # no marker moved
    monkeypatch.setattr(bank, "_params", real)
    monkeypatch.setattr(bank, "force_pristine", orig_force)
    with torch.no_grad():
        real["c.weight"].fill_(7.0)  # a corrupted tensor the "current" set does not even own
    assert bank.use("x") > 0  # dirty: use(current) is NOT a no-op; a full restore runs first
    assert bank.live_equals("x")["equal"] and not bank.dirty
    assert bank.switch_to(3) > 0 and bank.live_equals("pristine")["equal"]


def test_spec_one_restores_a_dirty_bank(monkeypatch):
    """spec_one's cleanup: an exception inside the decode with the bank left dirty -> full pristine restore and the
    verifier passes before the markers move; the original error propagates."""
    from types import SimpleNamespace  # noqa: PLC0415

    EV, model, bank = _tiny_bank()
    models = SimpleNamespace(info={"banked": "gpu"}, gpu_bank=bank, bank=SimpleNamespace(current="x"),
                             R=SimpleNamespace(passes=3))  # fmt: skip

    def boom(*a, **k):
        bank.use("x")
        bank.dirty = True  # as if a later switch had failed and its restore too
        raise RuntimeError("decode failed")

    monkeypatch.setattr(EV.SD, "spec_decode", boom)
    monkeypatch.setattr(EV, "RunnerSpecBackend", lambda *a, **k: object())
    with pytest.raises(RuntimeError, match="decode failed"):
        EV.spec_one(models, SD.SpecArm("x", 4), [1, 2], 8, SimpleNamespace(done=never))
    assert bank.live_equals("pristine")["equal"] and not bank.dirty and bank.current == "pristine"
    assert model.config.loop_num_passes == 3 and models.bank.current == "mini"


@pytest.mark.skipif(not LOCAL_CAL.is_file(), reason="the pinned cal records are local-only")
def test_job_diag_flag(tmp_path):
    r, h = _job(tmp_path, {"N": "4", "DIAG": "1"}, LOCAL_CAL.read_bytes())
    assert r.returncode == 0, r.stderr
    args = (h / "py_args").read_text().splitlines()
    assert args[-2] == "--diagnostics" and args.count("--diagnostics") == 1


# ------------------------------------------------------------------------------------- prompt-lookup rounds (v3)
LK = SD.Lookup(2, 15)


def run_look(draft, verifier, prompt, k, max_new, lookup=LK, done=never, tau=None, override=None, chunk=SD.CATCHUP_CHUNK,
             check=True):  # fmt: skip
    be = ToyBackend(draft, verifier)
    hook, seen = replay_check(be, prompt) if check else (None, [])
    res = SD.spec_decode(be, prompt, k=k, max_new=max_new, done=done, tau=tau, override=override, hook=hook,
                         lookup=lookup, catchup_chunk=chunk)  # fmt: skip
    return res, be, seen


def repetitive_prompt(seed, n=14):
    """A prompt with repeats (a random motif twice plus noise), so lookups hit from the first round."""
    rng = random.Random(seed)
    motif = [rng.randrange(V) for _ in range(5)]
    return [rng.randrange(V) for _ in range(2)] + motif + [rng.randrange(V)] + motif[: n - 8]


def test_ngram_index_matches_brute_force():
    rng = random.Random(0)
    for trial in range(60):
        lk = SD.Lookup(rng.choice([1, 2, 3]), rng.choice([1, 4, 15]), rng.choice([3, 4, 5]))
        if lk.min_n > lk.max_n:
            continue
        vocab = rng.choice([2, 3, 5, 12])
        ctx = [rng.randrange(vocab) for _ in range(rng.randrange(0, 6))]
        idx = SD.NgramIndex(lk, ctx)
        hits = 0
        while len(ctx) < 120:
            got = idx.propose()
            assert got == SD.lookup_reference(ctx, lk), (trial, len(ctx))
            if rng.random() < 0.3:  # propose() is not called at every round start (k = 0 rounds, draft rounds)
                got = idx.propose()
                assert got == SD.lookup_reference(ctx, lk)
            hits += bool(got[0])
            if got[0]:
                assert 1 <= len(got[0]) <= lk.L and lk.min_n <= got[1] <= lk.max_n
            new = [rng.randrange(vocab) for _ in range(rng.randrange(1, 9))]
            ctx += new
            idx.extend(new)
        assert vocab > 5 or hits > 0


def test_ngram_index_rule_details():
    lk = SD.Lookup(2, 3)
    # most recent earlier occurrence, largest n first, never past the current end
    ctx = [1, 2, 9, 1, 2, 8, 7, 1, 2]
    assert SD.NgramIndex(lk, ctx).propose() == ([8, 7, 1], 2)
    ctx = [5, 1, 2, 9, 0, 5, 1, 2, 8, 4, 1, 2]  # n = 3 ("5 1 2"? no: last 3 = "4 1 2" never seen) -> n = 2
    assert SD.NgramIndex(lk, ctx).propose() == ([8, 4, 1], 2)
    ctx = [3, 1, 2, 9, 3, 1, 2]  # n = 3 "3 1 2" at end 3 wins over the more recent n = 2? only one earlier occurrence
    assert SD.NgramIndex(lk, ctx).propose() == ([9, 3, 1], 3)
    assert SD.NgramIndex(lk, [4, 4]).propose() == ([4], 1) if lk.min_n == 1 else True
    assert SD.NgramIndex(SD.Lookup(1, 5), [4, 4]).propose() == ([4], 1)  # continuation cut at the current end
    assert SD.NgramIndex(lk, [1, 2, 3]).propose() == ([], 0)


@pytest.mark.parametrize("lk", [SD.Lookup(2, 15), SD.Lookup(3, 8), SD.Lookup(1, 4), SD.Lookup(4, 15)])
@pytest.mark.parametrize("k", [1, 3, 6])
@pytest.mark.parametrize("seed", range(5))
def test_lookup_equals_serial_random_models(lk, k, seed):
    ver = ToyModel(500 + seed)
    draft = ToyModel(600 + seed, base=ver, eps=0.35)
    prompt = repetitive_prompt(seed)
    ref = serial(ver, prompt, 60)
    res, be, seen = run_look(draft, ver, prompt, k, 60, lookup=lk)
    assert res["tokens"] == ref
    st, L = res["stats"], res["stats"]["lookup"]
    kinds = res["kinds"]
    assert len(kinds) == st["rounds"] == len(seen) and set(kinds) <= set("LDV")
    assert L["rounds"] == kinds.count("L") and L["draft_rounds"] == kinds.count("D")
    assert L["plain_rounds"] == kinds.count("V") and sum(L["accept_hist"]) == L["rounds"]
    assert st["switches"] == 1 + 2 * L["draft_rounds"]  # lookup rounds never switch the bank
    assert be.log.count("D") == L["draft_rounds"] and be.live == "verifier"
    assert L["proposed"] == sum(len(p) for p, c in zip(res["plan"], kinds, strict=True) if c == "L")
    assert L["accepted"] == sum(a for a, c in zip(st["accepted"], kinds, strict=True) if c == "L")
    assert sum(L["hits_by_n"].values()) == L["rounds"]
    assert all(s["k"] <= 60 - s["before"] - 1 for s in seen)
    assert all(len(p) <= (lk.L if c == "L" else k) for p, c in zip(res["plan"], kinds, strict=True))
    # timed and diagnostics modes agree; a replay with the plan and kinds reproduces everything
    diag = SD.spec_decode(ToyBackend(draft, ver), prompt, k=k, max_new=60, done=never, diagnostics=True, lookup=lk)
    assert diag["tokens"] == ref and diag["plan"] == res["plan"] and diag["kinds"] == kinds
    assert diag["stats"]["nonfinite_logits"] == 0
    rep = SD.spec_decode(ToyBackend(ToyModel(999), ver), prompt, k=k, max_new=60, done=never, plan=res["plan"],
                         plan_kinds=kinds, lookup=lk)  # fmt: skip
    assert rep["tokens"] == ref and rep["kinds"] == kinds and rep["stats"]["accepted"] == st["accepted"]


def test_lookup_patterns_are_exercised():
    """Over the property test's configurations: lookup hits, consecutive lookup rounds, a lookup round right after a
    fully accepted draft round, rejections inside lookup blocks and multi-token catch-ups (the long ones: below)."""
    seen_ll = seen_full_then_l = seen_reject = 0
    max_catchup = 0
    for seed in range(5):
        ver = ToyModel(500 + seed)
        for draft in (ToyModel(600 + seed, base=ver, eps=0.35), ver):  # ver as the draft: full acceptance
            for k in (1, 3, 6):
                prompt = repetitive_prompt(seed)
                res, _, _ = run_look(draft, ver, prompt, k, 60)
                kinds, acc, plan = res["kinds"], res["stats"]["accepted"], res["plan"]
                seen_ll += "LL" in kinds
                seen_full_then_l += any(kinds[i] == "D" and acc[i] == len(plan[i]) and kinds[i + 1] == "L"
                                        for i in range(len(kinds) - 1))  # fmt: skip
                seen_reject += any(c == "L" and a < len(p) for c, a, p in zip(kinds, acc, plan, strict=True))
                max_catchup = max(max_catchup, res["stats"]["lookup"]["catchup_max"])
    assert seen_ll and seen_full_then_l and seen_reject and max_catchup > 1


class ScheduledIndex:
    """A stand-in for ``NgramIndex`` whose hits follow a schedule (``"D"``: no hit, ``"L"``: a hit of 15 tokens, the
    proposals then set by ``override``): long stretches of lookup rounds after the draft cache has started."""

    schedule = "DLLLLLDLLLLLLLLDDLLLLLLLLLLLLLLLLLDLD"

    def __init__(self, lookup, context=()):
        self.calls = 0

    def extend(self, toks):
        pass

    def propose(self):
        c = self.schedule[self.calls % len(self.schedule)]
        self.calls += 1
        return ([0] * 15, 2) if c == "L" else ([], 0)


@pytest.mark.parametrize("chunk", [None, 1, 2, 5, 7, 256])
@pytest.mark.parametrize("seed", range(4))
def test_long_catchup_across_the_sliding_window(chunk, seed, monkeypatch):
    """Long runs of lookup rounds after the draft cache has started (scheduled hits, proposals = the serial
    continuation with a rejection now and then): the draft's catch-up spans far more than the toy sliding window (6)
    and the conv kernel (3); in one forward or in chunks, its cache must equal a clean replay (the hook checks after
    every round) and the output is serial greedy."""
    monkeypatch.setattr(SD, "NgramIndex", ScheduledIndex)
    ver = ToyModel(700 + seed)
    prompt = repetitive_prompt(seed, 16)
    ref = serial(ver, prompt, 400)

    def ov(rnd, j, pos, d):  # the serial continuation; every 7th round rejects at offset rnd % 5
        if pos >= len(ref):
            return d
        return (ref[pos] + 1) % V if rnd % 7 == 3 and j == rnd % 5 else ref[pos]

    res, be, seen = run_look(ToyModel(800 + seed, base=ver, eps=0.35), ver, prompt, 4, 400, override=ov, chunk=chunk)
    assert res["tokens"] == ref
    L = res["stats"]["lookup"]
    assert L["catchup_max"] > 2 * W and L["draft_rounds"] >= 3 and "LLLL" in res["kinds"]
    dl = [int(x[1:]) for x in be.log if x.startswith("d")]
    if chunk is None:
        assert L["catchup_forwards"] == L["catchup_rounds"] and max(dl[1:]) > W
    else:  # after the draft's first forward every catch-up forward holds <= chunk tokens
        assert max(dl[1:]) <= chunk
        if chunk < L["catchup_max"]:
            assert L["catchup_forwards"] > L["catchup_rounds"]


def test_catchup_on_the_draft_prefill_is_one_forward(monkeypatch):
    """When the first rounds are lookups, the draft's first forward (no past, no past recording yet) takes the
    prompt and every committed token at once, whatever the chunk; later catch-ups are chunked."""

    class Sched(ScheduledIndex):
        schedule = "LLLLD" + "LLLD" * 20

    monkeypatch.setattr(SD, "NgramIndex", Sched)
    ver = ToyModel(901)
    prompt = repetitive_prompt(3, 16)
    ref = serial(ver, prompt, 80)

    def ov(rnd, j, pos, d):
        return ref[pos] if pos < len(ref) else d

    res, be, _ = run_look(ToyModel(902, base=ver, eps=0.35), ver, prompt, 3, 80, override=ov, chunk=2)
    assert res["tokens"] == ref and res["kinds"].startswith("LLLLD")
    dl = [int(x[1:]) for x in be.log if x.startswith("d")]
    assert dl[0] == len(prompt) + 1 + 4 * 16 > W  # prompt + first token + four accepted lookup blocks of 15 + 1
    assert max(dl[1:]) <= 2


def test_stop_token_inside_a_lookup_block():
    rule, sp = stop_setup()
    prompt = [6, 9, 10, 11, 9, 3, 0]
    # thinking, a text message, then the text repeats "9 10 11" + <|end_message|>: the lookup proposes the stop
    gen = [2, 9, 10, 11, 8, 3, 0, 1, 8, 9, 10, 11, 3, 10, 10, 10, 10]
    script = prompt + gen
    ver = ScriptModel(script)
    ref = serial(ver, prompt, 50, rule.done)
    assert rule.done(ref) and ref[-1] == 3 and len(ref) == 13
    hit = 0
    for k in (1, 2, 3):
        for lk in (SD.Lookup(2, 15), SD.Lookup(1, 15), SD.Lookup(3, 4)):
            for bad in ((), (len(prompt) + 9,), (len(prompt) + 8, len(prompt) + 10)):
                res, _, seen = run_look(ScriptModel(script, bad=bad), ver, prompt, k, 50, lookup=lk, done=rule.done)
                assert res["tokens"] == ref
                last = seen[-1]
                hit += res["kinds"][-1] == "L" and last["before"] + last["accepted"] >= len(ref) - 1 > last["before"]
    assert hit  # the stop token came out of an accepted lookup block


@pytest.mark.parametrize("max_new", [1, 2, 3, 9, 16, 17, 23, 31])
def test_cap_inside_a_lookup_block(max_new):
    ver = ToyModel(41)
    prompt = repetitive_prompt(9)
    ref = serial(ver, prompt, max_new)
    for k in (1, 4, 5):
        for draft in (ver, ToyModel(42, base=ver, eps=0.35)):
            res, _, seen = run_look(draft, ver, prompt, k, max_new)
            assert res["tokens"] == ref and len(res["tokens"]) == max_new
            assert all(s["k"] <= max_new - s["before"] - 1 for s in seen)
            assert seen == [] if max_new == 1 else seen[-1]["finished"]


def test_cap_cut_inside_a_lookup_block_is_exercised():
    ver = ToyModel(41)
    prompt = repetitive_prompt(9)
    cut = 0
    for max_new in range(2, 40):
        res, _, seen = run_look(ver, ver, prompt, 4, max_new, lookup=SD.Lookup(1, 15))
        cut += bool(seen) and res["kinds"][-1] == "L" and seen[-1]["k"] == max_new - seen[-1]["before"] - 1 > 0
    assert cut


def test_lookup_arm_off_is_v2_exactly():
    """lookup=None: the same forwards, switches, plan and stats (no lookup key) as before v3."""
    ver = ToyModel(131)
    prompt = repetitive_prompt(5)
    a, be_a, _ = run_spec(ToyModel(132, base=ver, eps=0.35), ver, prompt, 4, 40)
    b = SD.spec_decode(ToyBackend(ToyModel(132, base=ver, eps=0.35), ver), prompt, k=4, max_new=40, done=never,
                       lookup=None, catchup_chunk=1)  # fmt: skip
    assert a["tokens"] == b["tokens"] and a["plan"] == b["plan"] and "lookup" not in a["stats"]
    assert set(a["kinds"]) <= {"D", "V"}
    log = [x for x in be_a.log]
    assert log.count("D") == a["stats"]["rounds"] - a["kinds"].count("V")


def test_lookup_arm_syntax_and_cap():
    a = SD.parse_spec_arm("specp1:12:3.0:look2x15")
    assert (a.k, a.tau, a.lookup, a.max_new, a.arm) == (12, 3.0, SD.Lookup(2, 15, 4), None, "specp1:12:3:look2x15")
    b = SD.parse_spec_arm("specp1:12:3.0:look2x15@4608")
    assert b.max_new == 4608 and b.arm == "specp1:12:3:look2x15@4608" and b.cap(3072) == 4608 and a.cap(3072) == 3072
    c = SD.parse_spec_arm("specp1:8:look3-5x8")
    assert c.tau is None and c.lookup == SD.Lookup(3, 8, 5) and c.arm == "specp1:8:look3-5x8"
    d = SD.parse_spec_arm("specp1:12:3.0@4608")
    assert d.lookup is None and d.arm == "specp1:12:3@4608"
    frozen = SD.parse_spec_arm("specp1:12:3.0")
    assert frozen == SD.SpecArm("p1", 12, 3.0) and frozen.arm == "specp1:12:3" and frozen.lookup is None
    for s in ("specp1:12:3.0:look2x15", "specp1:12:3.0:look2x15@4608", "specp1:8:look3-5x8", "specp1:12:3@4608"):
        assert SD.parse_spec_arm(SD.parse_spec_arm(s).arm) == SD.parse_spec_arm(s)  # the canonical name round-trips
    for bad in ("specp1:12:look0x15", "specp1:12:look3-2x15", "specp1:12:look2x0", "specp1:12:look2x33",
                "specp1:12:look2x15@0", "specp1:12:look2x15@99999", "specp1:12:look2", "specp1:12:3:4:look2x15",
                "specp1:12@", "specp1:12:look9x15"):  # fmt: skip
        with pytest.raises(ValueError):
            SD.parse_spec_arm(bad)
    _, arms = SD.split_arms("specp1:12:3.0,specp1:12:3.0:look2x15,specp1:12:3.0:look2x15@4608")
    assert [x.arm for x in arms] == ["specp1:12:3", "specp1:12:3:look2x15", "specp1:12:3:look2x15@4608"]
    with pytest.raises(ValueError, match="twice"):
        SD.split_arms("specp1:12:3:look2x15,specp1:12:3.0:look2x15")


# ------------------------------------------------------------------------- smoke v3: fresh set, multi-arm, caps
ARMS3 = "specp1:3,specp1:3:look2x15,specp1:3:look2x15@30"


def _fresh_argv(argv, tmp_path, out, arms=ARMS3, n="6"):
    a = [x for x in argv]
    i = a.index("--records")
    del a[i : i + 2]
    a[a.index("--out") + 1] = str(out)
    a[a.index("--arms") + 1] = arms
    a[a.index("--n") + 1] = n
    return [*a, "--ids", str(tmp_path / "ids.txt")]


def test_smoke_fresh_set_multi_arm(tmp_path, monkeypatch):
    import json  # noqa: PLC0415

    SM, EV, argv, out, calls, prompts = _smoke_env(tmp_path, monkeypatch, n_fresh=6)
    out = tmp_path / "fresh"
    fargv = _fresh_argv(argv, tmp_path, out)
    assert SM.main(fargv) == 0
    pairs = _rows(out / "pairs.jsonl")
    arms = ["specp1:3", "specp1:3:look2x15", "specp1:3:look2x15@30"]
    assert sorted(p["id"] for p in pairs) == [f"f{i}" for i in range(6)]
    assert {p["family"] for p in pairs} == {"math", "proc", "bfcl"}
    assert all(p["serial_identical_to_stored"] is None and p["serial_first_divergence_vs_stored"] is None for p in pairs)
    for p in pairs:
        assert p["serial"]["max_new_tokens"] == 20 and len(p["order"]) == 4
        assert p["spec"]["specp1:3"]["max_new_tokens"] == 20 and p["spec"]["specp1:3:look2x15"]["max_new_tokens"] == 20
        capped = p["spec"]["specp1:3:look2x15@30"]
        assert capped["max_new_tokens"] == 30 and capped["total_tokens"] == 30  # no stop token in the toy vocabulary
        assert capped["generated_token_ids"][:20] == p["spec"]["specp1:3:look2x15"]["generated_token_ids"]
        assert p["identity"]["specp1:3:look2x15@30"]["first_divergence"] in (20, 3)  # longer than serial / the defect
        assert "lookup" in p["spec"]["specp1:3:look2x15"]["spec"] and "lookup" not in p["spec"]["specp1:3"]["spec"]
    # the defect item f1: every arm diverges at 3; the lookup arms' replays (with their round kinds) reproduce it
    f1 = next(p for p in pairs if p["id"] == "f1")
    for arm in arms:
        dec = f1["identity"][arm]["decision"]
        assert f1["identity"][arm]["first_divergence"] == 3 and dec["reproduced"] and dec["verdict"] == "state_mismatch"
    recs = _rows(out / "records.jsonl")
    assert len(recs) == 6 * 4 and {r["max_new_tokens"] for r in recs if r["arm"].endswith("@30")} == {30}
    assert {r.get("spec_lookup", {}).get("L") for r in recs if "look" in r["arm"]} == {15}
    fp = json.loads((out / "fingerprint.json").read_text())
    assert fp["mode"] == "fresh" and fp["arm_caps"] == {arms[0]: 20, arms[1]: 20, arms[2]: 30}
    import hashlib  # noqa: PLC0415

    assert fp["ids_sha256"] == hashlib.sha256((tmp_path / "ids.txt").read_bytes()).hexdigest()
    s = json.loads((out / "summary.json").read_text())
    assert s["serial"]["identical_to_stored_cal"] is None and s["serial"]["max_new_tokens"] == [20]
    for arm in arms:
        a = s["arms"][arm]
        assert a["items"] == 6 and a["max_new_tokens"] == ([30] if "@" in arm else [20])
        assert {"wall_ratio", "wall_ratio_ci95", "wall_ratio_family_weighted", "accuracy", "only_spec_correct",
                "only_serial_correct", "truncated", "mean_tokens_per_round", "per_token_wall_ratio"} <= set(a)  # fmt: skip
        assert a["wall_ratio_family_weighted"]["population"] == {"bfcl": 2, "math": 2, "proc": 2}
        lk = a["lookup"]
        if "look" in arm:
            assert lk["rounds"] > 0 and lk["L"] == 15 and 0 < lk["share_of_rounds"] <= 1
            assert sum(lk["accept_hist"]) == lk["rounds"]
        else:
            assert lk is None
    vf = s["vs_first"]
    assert set(vf) == set(arms[1:]) and all(v["baseline"] == "specp1:3" and v["items"] == 6 for v in vf.values())
    assert vf["specp1:3:look2x15"]["token_identical"] == 6  # lossless arms emit the same tokens on the toy
    assert vf["specp1:3:look2x15@30"]["total_tokens"] == 180 and vf["specp1:3:look2x15@30"]["baseline_total_tokens"] == 120
    assert vf["specp1:3:look2x15"]["time_ratio_ci95"] is not None
    assert vf["specp1:3:look2x15"]["time_ratio_family_weighted"]["population"] == {"bfcl": 2, "math": 2, "proc": 2}
    text = (out / "records.jsonl").read_text() + (out / "pairs.jsonl").read_text() + (out / "summary.json").read_text()
    assert "TEXT-NEVER-WRITTEN" not in text
    # resume: nothing reruns
    n = calls["greedy"]
    assert SM.main(fargv) == 0 and calls["greedy"] == n
    # the fingerprint binds the mode, the ids and the caps
    (tmp_path / "ids2.txt").write_text("".join(f"f{i}\n" for i in (0, 1, 2, 3, 5, 4)))
    bad = [*fargv[:-1], str(tmp_path / "ids2.txt")]
    with pytest.raises(SystemExit, match="ids_sha256"):
        SM.main(bad)
    with pytest.raises(SystemExit, match="arm_caps|arms"):
        SM.main(_fresh_argv(argv, tmp_path, out, arms="specp1:3,specp1:3:look2x15,specp1:3:look2x15@31"))
    with pytest.raises(SystemExit, match="mode"):  # the stored-record run in the same --out
        SM.main([*argv[:-4], "--out", str(out), "--max_new_tokens", "20"])


def test_smoke_fresh_set_selection_and_guards(tmp_path, monkeypatch):
    SM, EV, argv, out, calls, prompts = _smoke_env(tmp_path, monkeypatch, n_fresh=6)
    rows = {str(r["id"]): r for r in EV.read_jsonl(tmp_path / "data.jsonl")}
    pool = SM.item_pool(None, str(tmp_path / "ids.txt"), rows)
    assert pool["mode"] == "fresh" and pool["recs"] == {} and pool["population"] == {"bfcl": 2, "math": 2, "proc": 2}
    sel = [r["id"] for r in SM.select_items(pool["pool"], 3)]
    assert sel == [r["id"] for r in SM.select_items(pool["pool"], 3)]  # deterministic
    assert {SM.CR.family(rows[i]["domain"]) for i in sel} == {"math", "proc", "bfcl"}  # stratified
    # a fresh run with --records as well refuses ids that have stored records
    (tmp_path / "mixed.txt").write_text("f0\nm1\n")
    with pytest.raises(SystemExit, match="stored records"):
        SM.item_pool(str(tmp_path / "cal.jsonl"), str(tmp_path / "mixed.txt"), rows)
    assert SM.item_pool(str(tmp_path / "cal.jsonl"), str(tmp_path / "ids.txt"), rows)["mode"] == "fresh"
    (tmp_path / "dup.txt").write_text("f0\nf0\n")
    with pytest.raises(SystemExit, match="duplicate"):
        SM.item_pool(None, str(tmp_path / "dup.txt"), rows)
    (tmp_path / "unknown.txt").write_text("f0\nzz\n")
    with pytest.raises(SystemExit, match="not in --data"):
        SM.item_pool(None, str(tmp_path / "unknown.txt"), rows)
    with pytest.raises(SystemExit, match="--records .* or --ids"):
        SM.item_pool(None, None, rows)
    # the fresh run renders prompts (no stored prompt ids to check against): a different rendering is fine
    out = tmp_path / "fresh"
    monkeypatch.setattr(EV, "item_prompt_ids", lambda tok, item, effort, sp_: prompts[item["id"]] + [9])
    assert SM.main(_fresh_argv(argv, tmp_path, out, arms="specp1:3:look2x15", n="2")) == 0


def test_smoke_decisions_flag(tmp_path, monkeypatch):
    SM, EV, argv, out, calls, prompts = _smoke_env(tmp_path, monkeypatch, n_fresh=6)
    for flag, want in (("first", {"specp1:3"}), ("none", set())):
        o = tmp_path / f"d_{flag}"
        assert SM.main([*_fresh_argv(argv, tmp_path, o), "--decisions", flag]) == 0
        f1 = next(p for p in _rows(o / "pairs.jsonl") if p["id"] == "f1")
        assert {a for a, v in f1["identity"].items() if "decision" in v} == want
        assert all(v["first_divergence"] == 3 for v in f1["identity"].values())


def test_smoke_merge_fresh_shards(tmp_path, monkeypatch):
    import json  # noqa: PLC0415

    SM, EV, argv, out, calls, prompts = _smoke_env(tmp_path, monkeypatch, n_fresh=6)
    dirs = []
    for i in range(3):
        d = tmp_path / f"s{i}"
        assert SM.main([*_fresh_argv(argv, tmp_path, d), "--shard", f"{i}/3"]) == 0
        dirs.append(str(d))
    merged = tmp_path / "merged"
    base = ["merge", "--ids", str(tmp_path / "ids.txt"), "--data", str(tmp_path / "data.jsonl"), "--out", str(merged)]
    assert SM.main([*base, *dirs]) == 0
    s = json.loads((merged / "summary.json").read_text())
    assert s["items"] == 6 and s["complete"] and set(s["vs_first"]) == {"specp1:3:look2x15", "specp1:3:look2x15@30"}
    assert s["fingerprint"]["mode"] == "fresh" and s["arms"]["specp1:3"]["wall_ratio_family_weighted"]["population"] == {
        "bfcl": 2, "math": 2, "proc": 2}  # fmt: skip
    with pytest.raises(SystemExit, match="mode"):  # merging fresh shards as a stored-record run
        SM.main(["merge", "--records", str(tmp_path / "cal.jsonl"), "--out", str(merged), *dirs])
    with pytest.raises(SystemExit, match="cover"):
        SM.main([*base, *dirs[:2]])


def test_check_lora_only_refuses_non_lora_adapters(tmp_path):
    import json as _json  # noqa: PLC0415

    SM = _smoke()
    ok = _lora_files(tmp_path / "ok")
    SM.check_lora_only("ok", ok)
    for name, cfg in (("mts", {"r": 64, "modules_to_save": ["lm_head"]}), ("bias", {"r": 64, "bias": "lora_only"})):
        d = _lora_files(tmp_path / name)
        (d / "adapter_config.json").write_text(_json.dumps(cfg))
        with pytest.raises(SystemExit, match="bank-safe"):
            SM.check_lora_only(name, d)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "adapter_model.bin").write_bytes(b"x")
    (tmp_path / "bin" / "adapter_config.json").write_text("{}")
    with pytest.raises(SystemExit, match="needs adapter_config.json and adapter_model.safetensors"):
        SM.check_lora_only("bin", tmp_path / "bin")


def test_rotation_is_family_stratified_and_shard_independent():
    SM = _smoke()
    rows = [{"id": f"{f}{i}", "domain": d} for f, d in (("c", "crux"), ("g", "gsm8k"), ("m", "math")) for i in range(6)]
    rot = SM.rotation_index(rows)
    arms = ["specA:3", "specB:3"]
    for fam in "cgm":  # each family sees every arm first equally often (6 items, 3 arms)
        firsts = [SM.arm_order(arms, rot[f"{fam}{i}"])[0] for i in range(6)]
        assert sorted(firsts) == sorted([SM.SERIAL, *arms] * 2)


def test_item_prompt_ids_renders_multi_turn_non_tool_rows(monkeypatch):
    import inkling2_elastic_eval as EV  # noqa: PLC0415

    seen = []
    monkeypatch.setattr(EV, "prompt_ids", lambda tok, prompt, effort, sp, tools=None, messages=None: seen.append(messages) or [1])
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    EV.item_prompt_ids(None, {"id": "x", "domain": "gen_chat", "prompt": "c", "messages": msgs}, "high", {})
    EV.item_prompt_ids(None, {"id": "y", "domain": "gen_chat", "prompt": "q"}, "high", {})
    assert seen == [msgs, None]
    with pytest.raises(ValueError, match="ending in the prompt"):
        EV.item_prompt_ids(None, {"id": "z", "domain": "gen_chat", "prompt": "other", "messages": msgs}, "high", {})
