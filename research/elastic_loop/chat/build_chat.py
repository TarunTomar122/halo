#!/usr/bin/env python3
"""Everyday-conversation check set (PREREG_v4.md, chat addendum): 30 open-ended English prompts from OpenAssistant
oasst2 (2023-11-05 "ready" trees, Apache-2.0), 15 single-turn and 15 multi-turn, chosen deterministically.

- single: a tree's root user prompt;
- multi: root user prompt -> its rank-0 assistant reply -> a user follow-up to that reply (the final user turn).

Filters (all turns): tree_state ready_for_export, lang en, not deleted, review_result true, no code fence (```), each
turn 40..1,500 characters, the conversation <= 4,000 characters, detoxify toxicity < 0.1 when present. Order:
sha256 of the final user message id, ascending; the first 15 of each kind. Rows: {id, domain "gen_chat", prompt (the
final user turn), messages (multi only: the full conversation, roles user/assistant), chat_kind, source}. Never prints
message text.

    python research/elastic_loop/chat/build_chat.py --trees oasst2_ready.trees.jsonl.gz --out DIR
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

SOURCE = "OpenAssistant/oasst2 2023-11-05_oasst2_ready.trees.jsonl.gz (Apache-2.0)"
N_EACH, MIN_C, MAX_C, MAX_TOTAL, MAX_TOX = 15, 40, 1500, 4000, 0.1


def ok(m: dict) -> bool:
    t = m.get("text") or ""
    tox = ((m.get("detoxify") or {}).get("toxicity"))
    return (m.get("lang") == "en" and not m.get("deleted") and m.get("review_result") is not False
            and "```" not in t and MIN_C <= len(t) <= MAX_C and (tox is None or tox < MAX_TOX))  # fmt: skip


def candidates(trees_path: Path) -> tuple[list[dict], list[dict]]:
    single, multi = [], []
    with gzip.open(trees_path, "rt") as f:
        for line in f:
            t = json.loads(line)
            if t.get("tree_state") != "ready_for_export":
                continue
            root = t["prompt"]
            if root.get("role") != "prompter" or not ok(root):
                continue
            single.append({"key": root["message_id"], "messages": [{"role": "user", "content": root["text"]}]})
            reps = sorted([r for r in root.get("replies") or [] if r.get("role") == "assistant" and ok(r)],
                          key=lambda r: (r.get("rank") is None, r.get("rank") or 0))  # fmt: skip
            if not reps:
                continue
            a = reps[0]
            ups = sorted([u for u in a.get("replies") or [] if u.get("role") == "prompter" and ok(u)],
                         key=lambda u: hashlib.sha256(u["message_id"].encode()).hexdigest())  # fmt: skip
            if not ups:
                continue
            msgs = [{"role": "user", "content": root["text"]}, {"role": "assistant", "content": a["text"]},
                    {"role": "user", "content": ups[0]["text"]}]  # fmt: skip
            if sum(len(m["content"]) for m in msgs) <= MAX_TOTAL:
                multi.append({"key": ups[0]["message_id"], "messages": msgs})
    return single, multi


def pick(c: list[dict], kind: str) -> list[dict]:
    c = sorted(c, key=lambda r: hashlib.sha256(r["key"].encode()).hexdigest())[:N_EACH]
    out = []
    for r in c:
        row = {"id": f"chat-{kind}-{hashlib.sha256(r['key'].encode()).hexdigest()[:10]}", "domain": "gen_chat",
               "prompt": r["messages"][-1]["content"], "chat_kind": kind, "source": SOURCE}  # fmt: skip
        if kind == "multi":
            row["messages"] = r["messages"]
        out.append(row)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--trees", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    trees = Path(a.trees)
    single, multi = candidates(trees)
    rows = pick(single, "single") + pick(multi, "multi")
    assert len(rows) == 2 * N_EACH and len({r["id"] for r in rows}) == len(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    ids = "".join(r["id"] + "\n" for r in rows).encode()
    (out / "chat30.jsonl").write_bytes(data)
    (out / "chat30_ids.txt").write_bytes(ids)
    man = {"source": SOURCE, "trees_sha256": hashlib.sha256(trees.read_bytes()).hexdigest(),
           "candidates": {"single": len(single), "multi": len(multi)}, "n_each": N_EACH,
           "filters": {"min_chars": MIN_C, "max_chars": MAX_C, "max_total": MAX_TOTAL, "max_toxicity": MAX_TOX},
           "data_sha256": hashlib.sha256(data).hexdigest(), "ids_sha256": hashlib.sha256(ids).hexdigest()}  # fmt: skip
    (out / "chat30_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: man[k] for k in ("candidates", "data_sha256", "ids_sha256", "trees_sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
