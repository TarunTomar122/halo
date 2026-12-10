#!/usr/bin/env python3
"""The KV bridge inside confidence-gated skip verification: ``mini:3`` (``greedy_one``, pristine, 3 passes),
``skippld:1.96:look2x15`` (``inkling2_skippld.skippld_one``) and ``skippld_bridge:1.96:look2x15``
(``inkling2_skippld_bridge.skippld_bridge_one``: the same decoder; the verifier's catch-up writes the bridge's
pass-2/3 K/V for the tokens it needs no row of) on item files of any origin, item-major, one process on the resident
Mini, every arm of an item back to back on the same GPUs, in an order that rotates with the item's position.

    skip_bridge_eval.py --items SET=ITEMS.jsonl --ids SET=ids.txt --stock_ref SET=JOURNAL_DIR[,DIR] ...
                        --kv_bridge CKPT_DIR --p1 DIR --hw_class HW --out OUT [--records cal_a1_mini3.jsonl]

* ``--stock_ref``: journals holding a STOCK record of every item (``kv_bridge_eval.journal_refs``): the runaway cap
  of the skip arms is min(3072, 2 L_stock + 256) from that stored length (known before the item, so the cap does not
  depend on the arm order); ``mini:3`` runs to the global 3072 with no loop detector (loopthink 7.5).
* ``--records``: cal-A's records; an item that has one must render to its stored prompt ids.

Non-finite: no timed decode checks anything. After an item's timed decodes (outside every timer) each arm's prompt +
tokens get the same untimed teacher-forced scan (``inkling2_skippld.finite_scan``), and the bridge arm is replayed
once, untimed, with its backend counting non-finite values in every verifier row and bridged K/V
(``replay_nonfinite``; ``replay_tokens_identical`` says whether the replay emitted the timed tokens). A row's
``nonfinite`` is the sum.

Journal (resumable; other inputs are refused): ``records.jsonl`` (one row per item and arm, no item text),
``items.jsonl`` (completion marker), ``meta.json``, ``summary.json`` (``analyze_skip_bridge.analyze``). Exit 2 on
any non-finite value, 3 when stopped on the time budget."""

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

import analyze_skip_bridge as AN  # noqa: E402
import inkling2_skippld as SK  # noqa: E402
import inkling2_skippld_bridge as SB  # noqa: E402
import inkling2_specdec as SD  # noqa: E402
import kv_bridge_eval as KE  # noqa: E402
import loopthink_arms as LA  # noqa: E402

STOCK = AN.STOCK
DEFAULT_ARMS = f"{AN.STOCK},{AN.SKIP},{AN.BRIDGE}"
log = KE.log


def read_journal(out: Path, n_arms: int) -> tuple[set, list[dict]]:
    """(done items, their rows). A torn final line of either file is dropped; a malformed interior line is an error.
    An item is done only when its completion marker exists and it has exactly one row per arm (each arm once)."""

    def lines(path: Path) -> list[dict]:
        if not path.exists():
            return []
        raw = path.read_text().splitlines()
        rows = []
        for k, line in enumerate(raw):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if k == len(raw) - 1:
                    log(f"dropping a torn final line of {path}")
                    continue
                raise SystemExit(f"FAILED: malformed line {k + 1} of {path}") from None
        return rows

    marked = {(r["set"], r["id"]) for r in lines(out / "items.jsonl")}
    rows = lines(out / "records.jsonl")
    arms_of: dict = {}
    for r in rows:
        arms_of.setdefault((r["set"], r["id"]), []).append(r["arm"])
    done = {k for k in marked if len(arms_of.get(k, [])) == n_arms == len(set(arms_of[k]))}
    return done, [r for r in rows if (r["set"], r["id"]) in done]


def write_atomic(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(path)


def parse_arms(spec: str) -> list[tuple[str, str, object]]:
    out = []
    for part in [x.strip() for x in spec.split(",") if x.strip()]:
        ba = SB.parse_bridge_arm(part)  # before parse_skip_arm, whose DRAFT group would take "_bridge"
        if ba is not None:
            out.append((ba.arm, "bridge", ba))
            continue
        sk = SK.parse_skip_arm(part)
        if sk is not None:
            if sk.draft != SK.DEFAULT_DRAFT or sk.max_new is not None:
                raise SystemExit(f"FAILED: {part}: p1 draft only, no @CAP (the cap is the 7.5 rule's)")
            out.append((sk.arm, "skip", sk))
        elif part == STOCK:
            out.append((STOCK, "stock", None))
        else:
            raise SystemExit(f"FAILED: unknown arm {part!r}")
    names = [n for n, _, _ in out]
    if len(set(names)) != len(names) or STOCK not in names:
        raise SystemExit(f"FAILED: arms {names}: each once, {STOCK} required")
    return out


def rotate(names: list[str], idx: int) -> list[str]:
    r = idx % len(names)
    return names[r:] + names[:r]


def fingerprint(a, sets, arms, code_commit) -> dict:
    refs = {str(p): KE._sha(p) for s in sets for d in s["stock_ref"] for p in sorted(Path(d).rglob("*.jsonl"))
            if p.name in ("records.jsonl", "items.jsonl")}  # fmt: skip
    return {"eval": "skip_bridge", "code_commit": code_commit, "arms": [n for n, _, _ in arms],
            "skip_protocol": SK.SKIP_PROTOCOL, "bridge_protocol": SB.BRIDGE_PROTOCOL, "runaway_rule": LA.RUNAWAY_RULE,
            "bridge": {n: KE._sha(Path(a.kv_bridge) / n) for n in ("kv_bridge.safetensors", "kv_bridge_config.json")},
            "sets": [{"name": s["name"], "items": KE._sha(s["path"]), "ids": KE._sha(s["ids"]) if s["ids"] else None}
                     for s in sets],
            "refs": refs, "records": KE._sha(a.records) if a.records else None,
            "p1": KE._sha(Path(a.p1) / "adapter_model.safetensors"), "finite_scan": SK.FINITE_SCAN_METHOD,
            "decode": {"effort": a.effort, "max_new_tokens": a.max_new_tokens, "experts": a.experts,
                       "hw_class": a.hw_class, "max_memory": a.max_memory}}  # fmt: skip


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--items", action="append", required=True, help="SET=ITEMS.jsonl")
    p.add_argument("--ids", action="append", default=[], help="SET=ids.txt (keep only these rows, in this order)")
    p.add_argument("--stock_ref", action="append", default=[], help="SET=JOURNAL_DIR[,DIR...] (stored STOCK lengths)")
    p.add_argument("--arms", default=DEFAULT_ARMS)
    p.add_argument("--kv_bridge", required=True)
    p.add_argument("--records", default=None)
    p.add_argument("--p1", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--effort", default="high")
    p.add_argument("--max_new_tokens", type=int, default=3072)
    p.add_argument("--experts", default="grouped_mm")
    p.add_argument("--max_memory", default=None)
    p.add_argument("--hw_class", required=True)
    p.add_argument("--time_budget_min", type=float, default=None)
    a = p.parse_args(argv)
    t_start = time.time()

    import specdec_smoke as SM  # noqa: PLC0415
    try:
        import loopthink_run as LR  # noqa: PLC0415
    except ModuleNotFoundError as e:
        raise SystemExit(
            f"FAILED: {e}: this GPU driver runs inside the loopthink research harness (loopthink_run.py: job "
            "setup and model loading over two GPUs), which this branch does not carry; the arm, backend, gate "
            "and summary code here is importable and covered by tests/cpu"
        ) from None

    arms = parse_arms(a.arms)
    names = [n for n, _, _ in arms]
    by_name = {n: (k, x) for n, k, x in arms}
    sets = KE.parse_sets(a.items, a.ids, a.stock_ref, "STOCK")
    rows_by_set = {s["name"]: KE.load_rows(s) for s in sets}
    ref_len = {}
    for s in sets:
        lengths, _ = KE.journal_refs(s["stock_ref"], {str(r["id"]) for r in rows_by_set[s["name"]]})
        missing = [str(r["id"]) for r in rows_by_set[s["name"]] if str(r["id"]) not in lengths]
        if missing:
            raise SystemExit(f"FAILED: set {s['name']}: no stored STOCK length for {missing[:3]} (--stock_ref)")
        ref_len[s["name"]] = lengths
    all_items = [r for rows in rows_by_set.values() for r in rows]
    recs = {}
    if a.records:
        import cal_records as CR  # noqa: PLC0415

        recs = {str(r["id"]): r for r in CR.merge_records([a.records], "mini:3")}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(a, sets, arms, SM.code_commit())
    if (out / "meta.json").exists():
        if json.loads((out / "meta.json").read_text()).get("fingerprint") != fp:
            raise SystemExit(f"FAILED: {out} holds a run with other inputs; use a new --out")
    elif (out / "items.jsonl").exists():
        raise SystemExit(f"FAILED: {out} has rows but no meta.json; use a new --out")
    done, kept = read_journal(out, len(names))
    write_atomic(out / "records.jsonl", kept)
    write_atomic(out / "items.jsonl", [{"set": s_, "id": i_} for s_, i_ in sorted(done)])
    todo = [(s, k, item) for s in sets for k, item in enumerate(rows_by_set[s["name"]])
            if (s["name"], str(item["id"])) not in done]  # fmt: skip
    log(f"{len(all_items)} items, {len(done)} done, {len(todo)} to run; arms {names}")

    S = LR.setup(SimpleNamespace(p1=a.p1, experts=a.experts, max_memory=a.max_memory, hw_class=a.hw_class,
                                 effort=a.effort), True, all_items)  # fmt: skip
    import torch  # noqa: PLC0415

    from halo.models.kv_bridge import KVBridge  # noqa: PLC0415

    EV, models, R = S.EV, S.models, S.models.R
    if (out / "meta.json").exists():  # a resume: the same effective runtime (experts backend, placement, GPUs)
        prev_rt = json.loads((out / "meta.json").read_text()).get("runtime")
        if json.loads(json.dumps(S.runtime, default=str)) != prev_rt:
            raise SystemExit(f"FAILED: runtime differs from the journal's ({prev_rt} vs {S.runtime}); use a new --out")
    bridge = SB.place_bridge(KVBridge.load(a.kv_bridge).eval(), R)
    SB.check_bridge(bridge, R)

    def select_serial():
        models.use("mini")
        EV.set_passes(R, 3)

    def run(n, p_ids, cap, item_rule):
        kind, arm = by_name[n]
        G = a.max_new_tokens
        if kind == "stock":  # 7.5: STOCK exempt (global cap, no detector)
            g, pre, tot = EV.greedy_one(R, p_ids, G, item_rule, setup=select_serial)
            return {"tokens": g, "prefill_s": pre, "total_s": tot, "stats": None}
        stop = lambda t: LA.step_stop(t, item_rule.done, cap, G, LA.detect_token_loop)  # noqa: E731
        if kind == "skip":
            return SK.skippld_one(models, arm, p_ids, cap, stop)
        return SB.skippld_bridge_one(models, arm, p_ids, cap, stop, bridge)

    probe = EV.prompt_ids(S.tok, "Say hi.", a.effort, S.sp)
    for n in names:  # every timed path once (untimed)
        run(n, probe, 8, S.rule)
        if by_name[n][0] != "stock" and not models.gpu_bank.live_equals("pristine")["equal"]:
            raise SystemExit(f"FAILED: the bank is not pristine after the {n} warm-up")
    sw = SM.bank_switch_check(models, ["p1"])
    if not sw["ok"]:
        raise SystemExit(f"FAILED: warm-up switch check: {sw['failed']}")
    EV.set_passes(R, 3)
    meta = {"fingerprint": fp, "args": vars(a), "load_s": round(S.load_s, 1), "runtime": S.runtime,
            "criterion": AN.CRITERION, "bridge": json.loads((Path(a.kv_bridge) / "kv_bridge_config.json").read_text()),
            "sets": {s["name"]: {"path": s["path"], "n": len(rows_by_set[s["name"]])} for s in sets}}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")

    G = a.max_new_tokens
    stopped = False
    with open(out / "records.jsonl", "a") as fr, open(out / "items.jsonl", "a") as fi:
        for s, k, item in todo:
            if a.time_budget_min is not None and (time.time() - t_start) / 60 > a.time_budget_min:
                log("time budget reached; stopping (rerun to resume)")
                stopped = True
                break
            iid = str(item["id"])
            p_ids = EV.item_prompt_ids(S.tok, item, a.effort, S.sp)
            if iid in recs and p_ids != list(recs[iid]["prompt_token_ids"]):
                raise SystemExit(f"FAILED: {iid}: rendered prompt ids differ from the cal record's")
            item_rule = S.tool_rule if item["domain"] in EV.E.TOOL_DOMAINS else S.rule
            L_ref = ref_len[s["name"]][iid]
            cap = LA.arm_max_new("SKIPPLD", L_ref, G)
            order = rotate(names, k)
            res = {}
            for n in order:  # the timed decodes, back to back
                res[n] = run(n, p_ids, cap, item_rule)
                if by_name[n][0] != "stock" and not models.gpu_bank.live_equals("pristine")["equal"]:
                    raise SystemExit(f"FAILED: {iid} {n}: the bank is not pristine after the decode")
            scans = {n: SK.finite_scan(models, "p1", p_ids + res[n]["tokens"]) for n in order}  # untimed
            replays = {}
            for n in order:  # untimed: the bridge arm again, with its non-finite counters on
                if by_name[n][0] == "bridge":
                    stop = lambda t: LA.step_stop(t, item_rule.done, cap, G, LA.detect_token_loop)  # noqa: E731,B023
                    rp = SB.skippld_bridge_one(models, by_name[n][1], p_ids, cap, stop, bridge, check_nonfinite=True)
                    replays[n] = {"replay_nonfinite": int(rp["stats"]["bridge"]["nonfinite"]),
                                  "replay_tokens_identical": rp["tokens"] == res[n]["tokens"],
                                  "replay_tokens": len(rp["tokens"])}  # fmt: skip
                    if not models.gpu_bank.live_equals("pristine")["equal"]:
                        raise SystemExit(f"FAILED: {iid} {n}: the bank is not pristine after the replay")
            rows = []
            for n in order:
                kind, arm = by_name[n]
                x = res[n]
                g = x["tokens"]
                if kind == "stock":
                    r = EV.make_record(S.tok, S.sp, item, "mini", 3, p_ids, g, item_rule, x["prefill_s"],
                                       x["total_s"], a.effort, 1, x["total_s"])  # fmt: skip
                    stop_reason = LA.step_stop(g, item_rule.done, G, G, None)
                elif kind == "skip":
                    r = SK.skippld_record(S.tok, S.sp, item, arm, p_ids, x, item_rule, a.effort, cap)
                    stop_reason = (x["stats"]["stop_reason"], x["stats"]["loop_stop_info"])
                else:
                    r = SB.skippld_bridge_record(S.tok, S.sp, item, arm, p_ids, x, item_rule, a.effort, cap)
                    stop_reason = (x["stats"]["stop_reason"], x["stats"]["loop_stop_info"])
                st = x["stats"] or {}
                br = st.get("bridge")
                nf = int(scans[n]["nonfinite_rows"]) + int(replays.get(n, {}).get("replay_nonfinite", 0))
                row = {"set": s["name"], "id": iid, "arm": n, "order_pos": order.index(n), "order": order,
                       "domain": item["domain"], "correct": bool(r["correct"]), "parse_ok": r.get("parse_ok"),
                       "total_sec": float(x["total_s"]), "prefill_sec": float(x["prefill_s"]),
                       "total_tokens": len(g), "stop_reason": stop_reason[0] if stop_reason else None,
                       "loop_stop_info": stop_reason[1] if stop_reason else None, "cap": cap if kind != "stock" else G,
                       "stock_len_ref": L_ref, "nonfinite": nf, "finite_scan": scans[n], "hw_class": S.hw,
                       "first_divergence_vs_stock": None if kind == "stock" else
                       SD.first_divergence(res[STOCK]["tokens"], g) if STOCK in res else None,
                       "generated_token_ids_sha256": hashlib.sha256(json.dumps(g).encode()).hexdigest()}  # fmt: skip
                if st:
                    row.update(unverified_tokens=st["unverified_tokens"], unverified_share=st["unverified_share"],
                               verify_forwards=st["verify_forwards"], verify_tokens=st["verify_tokens"],
                               escalations=st["escalations"], esc_width_hist=st["esc_width_hist"],
                               skippld_src=x["src"])  # fmt: skip
                if br:
                    row["bridge"] = br
                    row.update(replays[n])
                rows.append(row)
                if kind == "stock":  # the record (text stripped) beside the compact row
                    r.update(arm=STOCK, max_new_tokens=G)
                fr.write(json.dumps({**row, "record": SM.strip_text(r)}) + "\n")
            fr.flush()
            sw = SM.bank_switch_check(models, ["p1"])
            if not sw["ok"]:
                raise SystemExit(f"FAILED: {iid}: bank switch check: {sw['failed']}")
            EV.set_passes(R, 3)
            fi.write(json.dumps({"set": s["name"], "id": iid, "completed_at": round(time.time(), 3)}) + "\n")
            fi.flush()
            t0 = next(r["total_sec"] for r in rows if r["arm"] == STOCK)
            log(f"{s['name']} {k + 1}/{len(rows_by_set[s['name']])} {iid}: " + " | ".join(
                f"{r['arm']}: {r['total_tokens']} tok {'ok' if r['correct'] else 'x'} {r['total_sec']:.0f}s "
                f"x{r['total_sec'] / t0:.2f} [{r['stop_reason']}] nf={r['nonfinite']}"
                + (f" unver={r['unverified_share']:.2f}" if "unverified_share" in r else "")
                + (f" bridged={r['bridge']['bridge_tokens']}" if "bridge" in r else "") for r in rows))  # fmt: skip
            torch.cuda.empty_cache()
    allrows = AN.load([str(out)])
    summary = AN.analyze(allrows, len(all_items))
    summary.update(complete=not stopped and len({(r["set"], r["id"]) for r in allrows}) == len(all_items),
                   items_done=len({(r["set"], r["id"]) for r in allrows}), items_total=len(all_items))  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    log("verdict (this journal alone): " + json.dumps(summary["verdict"]))
    if any(int(r.get("nonfinite") or 0) for r in allrows):
        return 2
    return 3 if stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
