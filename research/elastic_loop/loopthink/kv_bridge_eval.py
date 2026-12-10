#!/usr/bin/env python3
"""KV_BRIDGE_ALL eval: the loopthink arms (``loopthink_arms.run_arm``) on item files of any origin, item-major in one
process on the resident Mini, through the same setup, backend, bank guard and grader as ``loopthink_run.py run``
(``setup`` / ``guarded`` / ``EV.make_record``). It exists beside ``run`` because ``run`` accepts only the frozen cal-A
manifests, and this check also covers freshly generated items.

    kv_bridge_eval.py --items SET=ITEMS.jsonl[:ARMS] ... --kv_bridge CKPT_DIR --p1 DIR --hw_class HW --out OUT
                      [--records cal_a1_mini3.jsonl] [--ids SET=ids.txt] [--stock_ref SET=JOURNAL_DIR,...]

* ``--items calA=cal_mixed_360.jsonl:KV_BRIDGE_ALL --ids calA=w1c_ids.txt``: the rows of the file whose id is listed,
  each run on the arms after the colon (default: ``--arms``).
* ``--records``: cal-A's records; an item that has one must render to its stored prompt ids (the harness's check).
* ``--stock_ref calA=DIR,...``: journals holding a STOCK record of those items (the runaway cap of a non-STOCK arm is
  min(3072, 2 * L_stock + 256), plan 7.5.1); otherwise STOCK must be among the set's arms and runs first.
* ``--kv_bridge_b DIR`` with arm ``KV_BRIDGE_ALL_B``: a second bridge, run as KV_BRIDGE_ALL with that bridge installed
  (paired with ``--kv_bridge``'s ``KV_BRIDGE_ALL`` on the same items, process and GPUs). The gate and the paired
  deltas are reported for each bridge arm (``gate`` for KV_BRIDGE_ALL, ``gate_b`` for KV_BRIDGE_ALL_B).

Journal (resumable): ``records.jsonl`` (one row per item and arm, no item text), ``items.jsonl`` (completion marker),
``summary.json`` (accuracy, stop reasons, non-finite logits per set and arm, paired vs STOCK / KV_COPY_ALL where
present, and the declared gate). Exit 2 on any non-finite logits, 3 when stopped on the time budget."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (HERE, HERE.parent / "router_v2", ROOT / "scripts" / "benchmarks", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import loopthink_arms as LA  # noqa: E402

GATE = {"bridge_vs_stock_pp": -5.0, "bridge_vs_copy_pp": 30.0, "nonfinite": 0}
BRIDGE_B = "KV_BRIDGE_ALL_B"  # KV_BRIDGE_ALL with --kv_bridge_b installed
BRIDGE_ARMS = ("KV_BRIDGE_ALL", BRIDGE_B)


class EvalArm(SimpleNamespace):
    """``arm``: the record label; ``spec``: the loopthink arm run (``LA.Arm``); ``bridge``: "a" / "b" / None."""


def log(*a) -> None:
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}]", *a, flush=True)


def _sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_fingerprint(a, sets: list[dict]) -> dict:
    """Everything a stored row depends on: bridge weights, item / id files, reference journals, arms, decode settings.
    A resumed run must match it exactly."""
    refs = {str(p): _sha(p) for s in sets for d in s["stock_ref"] for p in sorted(Path(d).rglob("*.jsonl"))
            if p.name in ("records.jsonl", "items.jsonl")}  # fmt: skip
    out = {
        "bridge": {n: _sha(Path(a.kv_bridge) / n) for n in ("kv_bridge.safetensors", "kv_bridge_config.json")},
        "sets": [
            {
                "name": s["name"],
                "items": _sha(s["path"]),
                "ids": _sha(s["ids"]) if s["ids"] else None,
                "arms": [x.arm for x in s["arms"]],
            }
            for s in sets
        ],  # fmt: skip
        "refs": refs,
        "records": _sha(a.records) if a.records else None,
        "p1": _sha(Path(a.p1) / "adapter_model.safetensors"),
        "decode": {
            "effort": a.effort,
            "max_new_tokens": a.max_new_tokens,
            "experts": a.experts,
            "hw_class": a.hw_class,
        },
    }
    if getattr(a, "kv_bridge_b", None):
        out["bridge_b"] = {n: _sha(Path(a.kv_bridge_b) / n) for n in ("kv_bridge.safetensors", "kv_bridge_config.json")}
    return out


def parse_eval_arms(spec: str, has_b: bool = False) -> list[EvalArm]:
    """Loopthink arm specs plus ``KV_BRIDGE_ALL_B`` (KV_BRIDGE_ALL run with the second bridge; needs ``has_b``)."""
    tokens = [t.strip() for t in spec.split(",") if t.strip()]
    if BRIDGE_B in tokens and not has_b:
        raise ValueError(f"arm {BRIDGE_B} needs --kv_bridge_b")
    LA.parse_arms(",".join(t for t in tokens if t != BRIDGE_B) or "STOCK")  # empty / duplicate check
    if len(set(tokens)) != len(tokens) or not tokens:
        raise ValueError(f"arms {spec!r}: empty or duplicated")
    out = []
    for t in tokens:
        if t == BRIDGE_B:
            out.append(EvalArm(arm=BRIDGE_B, spec=LA.parse_arm("KV_BRIDGE_ALL"), bridge="b"))
        else:
            arm = LA.parse_arm(t)
            out.append(EvalArm(arm=arm.arm, spec=arm, bridge="a" if arm.bridge else None))
    return out


def parse_sets(items: list[str], ids: list[str], stock_ref: list[str], default_arms: str,
               has_b: bool = False) -> list[dict]:  # fmt: skip
    id_files = dict(x.split("=", 1) for x in ids)
    refs = dict(x.split("=", 1) for x in stock_ref)
    sets = []
    for spec in items:
        name, rest = spec.split("=", 1)
        path, _, arms = rest.partition(":")
        sets.append({"name": name, "path": path, "arms": parse_eval_arms(arms or default_arms, has_b),
                     "ids": id_files.get(name), "stock_ref": [d for d in refs.get(name, "").split(",") if d]})  # fmt: skip
    return sets


def load_rows(s: dict) -> list[dict]:
    rows = [json.loads(line) for line in Path(s["path"]).read_text().splitlines() if line.strip()]
    if s["ids"]:
        want = [line.strip() for line in Path(s["ids"]).read_text().splitlines() if line.strip()]
        by = {str(r["id"]): r for r in rows}
        missing = [i for i in want if i not in by]
        if missing:
            raise SystemExit(
                f"FAILED: set {s['name']}: {len(missing)} listed ids not in {s['path']} (e.g. {missing[:3]})"
            )
        rows = [by[i] for i in want]
    return rows


def journal_refs(dirs: list[str], ids: set[str]) -> tuple[dict[str, int], list[dict]]:
    """From the reference journals' records.jsonl (``complete`` items only: listed in that journal's items.jsonl):
    id -> STOCK generated length (the cap), and the STOCK / KV_COPY_ALL rows of ``ids`` as paired references
    (arm renamed ``ref:<ARM>``). Two journals that disagree on an item's arm (correctness or length) stop the run."""
    lengths: dict[str, int] = {}
    refs: dict[tuple[str, str], dict] = {}
    for d in dirs:
        for path in sorted(Path(d).rglob("records.jsonl")):
            marker = path.parent / "items.jsonl"
            complete = (
                {json.loads(x)["id"] for x in marker.read_text().splitlines() if x.strip()}
                if marker.exists()
                else set()
            )
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                iid = str(r.get("id"))
                if iid not in complete or iid not in ids:
                    continue
                if r.get("arm") == "STOCK":
                    lengths[iid] = int(r.get("total_tokens") or len(r.get("generated_token_ids") or []))
                if r.get("arm") in ("STOCK", "KV_COPY_ALL") and "correct" in r:
                    old = refs.get((iid, r["arm"]))
                    if old is not None and (old["correct"], old["total_tokens"]) != (
                        bool(r["correct"]), int(r.get("total_tokens") or 0)):  # fmt: skip
                        raise SystemExit(f"FAILED: reference journals disagree on {iid} {r['arm']}: {old['source']} "
                                         f"vs {path}")  # fmt: skip
                    nf = (r.get("loopthink") or {}).get("nonfinite_logits", 0)
                    refs[(iid, r["arm"])] = {"id": iid, "arm": f"ref:{r['arm']}", "correct": bool(r["correct"]),
                                             "nonfinite_logits": int(nf or 0),
                                             "stop_reason": (r.get("loopthink") or {}).get("stop_reason"),
                                             "total_tokens": int(r.get("total_tokens") or 0), "source": str(path)}  # fmt: skip
    return lengths, list(refs.values())


def gate_check(rows: list[dict], expected: dict[str, list[str]], bridge: str = "KV_BRIDGE_ALL") -> dict:
    """The declared gate, pooled over every expected item of every set: KV_BRIDGE_ALL accuracy >= STOCK - 5 pp and
    >= KV_COPY_ALL + 30 pp, and zero non-finite logits, all on the same items. Each item needs all three arms (an
    in-job row, else the ``ref:`` journal row); an item missing any arm leaves the gate without a verdict
    (``pass: None``, ``missing`` lists them)."""
    by: dict[tuple[str, str, str], dict] = {}
    for r in rows:
        arm = r["arm"].removeprefix("ref:")
        key = (r["set"], str(r["id"]), arm)
        if r["arm"].startswith("ref:") and key in by:
            continue  # an in-job row wins over a reference row
        by[key] = r
    arms = (bridge, "STOCK", "KV_COPY_ALL")
    items = [(s, str(i)) for s, ids in expected.items() for i in ids]
    missing = [f"{s}:{i}:{a}" for s, i in items for a in arms if (s, i, a) not in by]
    out: dict = {"declared": GATE, "bridge_arm": bridge, "n_items": len(items), "missing": missing[:20],
                 "n_missing": len(missing)}  # fmt: skip
    if missing or not items:
        out["pass"] = None
        return out
    correct = {a: sum(bool(by[(s, i, a)]["correct"]) for s, i in items) for a in arms}
    for ref, need, name in (("STOCK", GATE["bridge_vs_stock_pp"], "vs_stock"),
                            ("KV_COPY_ALL", GATE["bridge_vs_copy_pp"], "vs_copy")):  # fmt: skip
        delta = 100.0 * (correct[bridge] - correct[ref]) / len(items)
        out[name] = {"n_paired": len(items), "bridge_correct": correct[bridge], "ref_correct": correct[ref],
                     "delta_pp": round(delta, 2), "need_pp": need, "pass": delta >= need}  # fmt: skip
    nf = sum(int(by[(s, i, a)].get("nonfinite_logits") or 0) for s, i in items for a in arms)
    out["nonfinite"] = {"count": nf, "pass": nf == 0}
    out["pass"] = all(out[k]["pass"] for k in ("vs_stock", "vs_copy", "nonfinite"))
    return out


def summarize(rows: list[dict]) -> dict:
    by: dict[str, dict[str, dict]] = {}
    for r in rows:
        by.setdefault(r["set"], {}).setdefault(r["arm"], {})[r["id"]] = r
    out = {}
    for name, arms in by.items():
        s = {}
        for arm, recs in arms.items():
            n = len(recs)
            s[arm] = {"n": n, "correct": sum(bool(r["correct"]) for r in recs.values()),
                      "accuracy_pct": round(100.0 * sum(bool(r["correct"]) for r in recs.values()) / max(1, n), 2),
                      "nonfinite_logits": sum(int(r["nonfinite_logits"]) for r in recs.values()),
                      "stop_reasons": {k: sum(str(r["stop_reason"]) == k for r in recs.values())
                                       for k in sorted({str(r["stop_reason"]) for r in recs.values()})},
                      "mean_tokens": round(sum(r["total_tokens"] for r in recs.values()) / max(1, n), 1)}  # fmt: skip
        for br in BRIDGE_ARMS:
            for ref in ("STOCK", "KV_COPY_ALL", "ref:STOCK", "ref:KV_COPY_ALL", "KV_BRIDGE_ALL"):
                if ref == br or ref not in arms or br not in arms or (ref == "KV_BRIDGE_ALL" and br != BRIDGE_B):
                    continue
                common = sorted(set(arms[ref]) & set(arms[br]))
                b = sum(bool(arms[br][i]["correct"]) for i in common)
                c = sum(bool(arms[ref][i]["correct"]) for i in common)
                s[f"{br}_vs_{ref}"] = {"n_paired": len(common), "bridge_correct": b, "ref_correct": c,
                                       "delta_pp": round(100.0 * (b - c) / max(1, len(common)), 2),
                                       "only_bridge": sum(bool(arms[br][i]["correct"]) and not arms[ref][i]["correct"]
                                                          for i in common),
                                       "only_ref": sum(bool(arms[ref][i]["correct"]) and not arms[br][i]["correct"]
                                                       for i in common)}  # fmt: skip
        out[name] = s
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--items", action="append", required=True, help="SET=ITEMS.jsonl[:ARM,ARM,...]")
    p.add_argument("--ids", action="append", default=[], help="SET=ids.txt (keep only these rows, in this order)")
    p.add_argument("--stock_ref", action="append", default=[], help="SET=JOURNAL_DIR[,DIR...] (STOCK lengths)")
    p.add_argument("--arms", default="STOCK,KV_COPY_ALL,KV_BRIDGE_ALL")
    p.add_argument("--kv_bridge", required=True, help="the bridge checkpoint dir (kv_bridge.safetensors + config)")
    p.add_argument("--kv_bridge_b", default=None, help="a second bridge dir, run by arm KV_BRIDGE_ALL_B")
    p.add_argument("--records", default=None, help="cal_a1_mini3.jsonl: items with a record must render to its ids")
    p.add_argument("--p1", required=True, help="the p1 adapter dir (the harness loads it into the bank)")
    p.add_argument("--out", required=True)
    p.add_argument("--effort", default="high")
    p.add_argument("--max_new_tokens", type=int, default=3072)
    p.add_argument("--experts", default="grouped_mm")
    p.add_argument("--max_memory", default=None)
    p.add_argument("--hw_class", required=True)
    p.add_argument("--time_budget_min", type=float, default=None)
    a = p.parse_args(argv)
    t_start = time.time()

    import loopthink_backend as LB  # noqa: PLC0415
    try:
        import loopthink_run as LR  # noqa: PLC0415
    except ModuleNotFoundError as e:
        raise SystemExit(
            f"FAILED: {e}: this GPU driver runs inside the loopthink research harness (loopthink_run.py: job "
            "setup and model loading over two GPUs), which this branch does not carry; the arm, backend, gate "
            "and summary code here is importable and covered by tests/cpu"
        ) from None

    sets = parse_sets(a.items, a.ids, a.stock_ref, a.arms, has_b=bool(a.kv_bridge_b))
    rows_by_set = {s["name"]: load_rows(s) for s in sets}
    all_items = [r for rows in rows_by_set.values() for r in rows]
    recs = {}
    if a.records:
        import cal_records as CR  # noqa: PLC0415

        recs = {str(r["id"]): r for r in CR.merge_records([a.records], "mini:3")}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = run_fingerprint(a, sets)
    if (out / "meta.json").exists():
        prev = json.loads((out / "meta.json").read_text()).get("fingerprint")
        if prev != fingerprint:
            raise SystemExit(f"FAILED: {out} holds a run with other inputs (bridge, items, refs, arms or decode "
                             "settings); use a new --out")  # fmt: skip
    elif (out / "items.jsonl").exists():
        raise SystemExit(f"FAILED: {out} has rows but no meta.json; use a new --out")
    done = set()
    if (out / "items.jsonl").exists():
        done = {(r["set"], r["id"]) for r in map(json.loads, (out / "items.jsonl").read_text().splitlines()) if r}
    kept = (
        [json.loads(x) for x in (out / "records.jsonl").read_text().splitlines()]
        if (out / "records.jsonl").exists()
        else []
    )
    kept = [r for r in kept if (r["set"], r["id"]) in done]
    (out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))

    S = LR.setup(SimpleNamespace(p1=a.p1, experts=a.experts, max_memory=a.max_memory, hw_class=a.hw_class,
                                 effort=a.effort), True, all_items)  # fmt: skip
    import torch  # noqa: PLC0415

    dev = next(S.models.R.model.parameters()).device
    bridges = {"a": LB.load_kv_bridge(a.kv_bridge, dev)}
    if a.kv_bridge_b:
        bridges["b"] = LB.load_kv_bridge(a.kv_bridge_b, dev)
    for bridge in bridges.values():
        if sorted(bridge.layer_dims) != list(range(S.models.R.ls, S.models.R.le)):
            raise SystemExit(f"FAILED: bridge layers {sorted(bridge.layer_dims)} vs the model's loop")

    def install(arm: EvalArm) -> None:  # the bridge an arm writes with (installed before every bridge arm's run)
        LB.set_kv_bridge(bridges[arm.bridge] if arm.bridge else bridges["a"])

    probe = S.EV.prompt_ids(S.tok, "Say hi.", a.effort, S.sp)
    for arm in {x.arm: x for s in sets for x in s["arms"]}.values():
        install(arm)
        LR.guarded(S, lambda be, arm=arm: LA.run_arm(be, probe, arm.spec, "warmup", max_new=8, done=S.rule.done))
    meta = {"fingerprint": fingerprint, "args": vars(a), "load_s": round(S.load_s, 1), "runtime": S.runtime, "gate": GATE,
            "bridge": json.loads((Path(a.kv_bridge) / "kv_bridge_config.json").read_text()),
            "bridge_b": json.loads((Path(a.kv_bridge_b) / "kv_bridge_config.json").read_text()) if a.kv_bridge_b
            else None,
            "sets": {s["name"]: {"path": s["path"], "n": len(rows_by_set[s["name"]]), "arms": [x.arm for x in s["arms"]]}
                     for s in sets}}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    gold = {k for v in S.EV.GOLD_FIELDS.values() for k in v}
    stopped = False
    refs_all: list[dict] = []
    nonfinite = sum(int(r["nonfinite_logits"]) for r in kept)
    with open(out / "records.jsonl", "a") as fr, open(out / "items.jsonl", "a") as fi:
        for s in sets:
            ref_len, ref_rows = journal_refs(s["stock_ref"], {str(r["id"]) for r in rows_by_set[s["name"]]})
            refs_all.extend(dict(r, set=s["name"]) for r in ref_rows)
            names = [x.arm for x in s["arms"]]
            if "STOCK" not in names and any(LA.runaway_covered(x.spec.arm) for x in s["arms"]):
                missing = [str(r["id"]) for r in rows_by_set[s["name"]] if str(r["id"]) not in ref_len]
                if missing:
                    raise SystemExit(
                        f"FAILED: set {s['name']}: no STOCK arm and no --stock_ref length for {missing[:3]}"
                    )
            if "STOCK" in names and names[0] != "STOCK":
                raise SystemExit(f"FAILED: set {s['name']}: STOCK must run first ({names})")
            for k, item in enumerate(rows_by_set[s["name"]]):
                iid = str(item["id"])
                if (s["name"], iid) in done:
                    continue
                if a.time_budget_min is not None and (time.time() - t_start) / 60 > a.time_budget_min:
                    log("time budget reached; stopping (rerun to resume)")
                    stopped = True
                    break
                p_ids = S.EV.item_prompt_ids(S.tok, item, a.effort, S.sp)
                if iid in recs and p_ids != list(recs[iid]["prompt_token_ids"]):
                    raise SystemExit(f"FAILED: {iid}: rendered prompt ids differ from the cal record's")
                rule = S.tool_rule if item["domain"] in S.EV.E.TOOL_DOMAINS else S.rule
                stock_len = ref_len.get(iid)
                rows, brief = [], []
                for arm in s["arms"]:
                    cap = LA.arm_max_new(arm.spec.arm, stock_len, a.max_new_tokens)
                    det = LA.detect_token_loop if LA.runaway_covered(arm.spec.arm) else None
                    install(arm)
                    res = LR.guarded(S, lambda be, arm=arm, cap=cap, det=det: LA.run_arm(  # noqa: B023
                        be, p_ids, arm.spec, iid, max_new=cap, done=rule.done, loop_detector=det,  # noqa: B023
                        global_max_new=a.max_new_tokens))  # fmt: skip
                    r = S.EV.make_record(S.tok, S.sp, item, arm.arm, 3, p_ids, res["tokens"], rule, res["prefill_s"],
                                         res["total_s"], a.effort, 1, res["total_s"])  # fmt: skip
                    st = res["stats"]
                    if arm.arm == "STOCK":
                        stock_len = len(res["tokens"])
                    row = dict(LR.blind_strip(r, gold))
                    row.update(set=s["name"], arm=arm.arm, nonfinite_logits=int(st["nonfinite_logits"]),
                               stop_reason=st.get("stop_reason"), kv_overwritten_tokens=st.get("kv_overwritten_tokens"),
                               cap=cap, stock_len_for_cap=stock_len, hw_class=S.hw)  # fmt: skip
                    nonfinite += row["nonfinite_logits"]
                    rows.append(row)
                    brief.append(f"{arm.arm}: {r['total_tokens']} tok {'ok' if r['correct'] else 'x'} "
                                 f"[{st.get('stop_reason')}] {res['total_s']:.0f}s")  # fmt: skip
                for row in rows:
                    fr.write(json.dumps(row) + "\n")
                fr.flush()
                fi.write(json.dumps({"set": s["name"], "id": iid, "completed_at": round(time.time(), 3)}) + "\n")
                fi.flush()
                log(f"{s['name']} {k + 1}/{len(rows_by_set[s['name']])} {iid}: " + " | ".join(brief))
                torch.cuda.empty_cache()
            if stopped:
                break
    allrows = [json.loads(x) for x in (out / "records.jsonl").read_text().splitlines() if x.strip()]
    if refs_all:
        (out / "reference_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in refs_all))
    expected = {s["name"]: [str(r["id"]) for r in rows_by_set[s["name"]]] for s in sets}
    summary = {"summary": summarize(allrows + refs_all), "gate": gate_check(allrows + refs_all, expected),
               "gate_b": gate_check(allrows + refs_all, expected, BRIDGE_B) if a.kv_bridge_b else None,
               "nonfinite_logits": nonfinite, "complete": not stopped,
               "items_done": len({(r["set"], r["id"]) for r in allrows})}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(json.dumps(summary["summary"]))
    if nonfinite:
        return 2
    return 3 if stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
