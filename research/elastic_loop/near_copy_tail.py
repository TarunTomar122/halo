"""The text-free similarity tail of a real mixed build (NEON-near-copy-closure.md, Decision 1).

A read-only diagnostic, run once on the cluster after ``prepare_mixed_workload_data.py`` has published a build that
passed every overlap check: it scores every training-side row the Stage-4+ corpus will hold (the frozen Stage-3
traces, the general prompt pool, the selected expansion prompts) against every eval row (the three mixed splits, the
earlier Elastic-Loop eval files and the general eval sets) by word 3-shingle overlap, and reports the highest-scoring
pairs below the screen's threshold. The near-copy screen itself is not re-run here; this is the empirical tail a human
adjudicates before GPU jobs are submitted.

Scores (on ``E.decontam_words`` 3-shingles of every prompt text a row carries, ``ev.row_prompts``):
``containment`` = shared shingles / the smaller row's shingles, ``jaccard`` = shared / union. Pairs are ranked by
containment, then jaccard. Text rows (math, GSM8K, general, IFEval, MMLU-Pro, BFCL) and Python rows (CRUX, procedural:
programs share operation templates by design, the screen's documented exemption) are ranked separately.

The JSON written to ``--out`` is TEXT-FREE: ids, ``source_set`` (``s3_traces`` | ``general_pool`` | ``expansion``),
domains, eval file names and scores only. ``--show_text`` prints the top pairs' texts (truncated) to stdout for the
adjudication, never to the file.

Usage (cluster, login node; CPU only, a few minutes):
  python research/elastic_loop/near_copy_tail.py --mixed_dir ~/halo-inkling/data/elastic_loop/mixed \\
      --elastic_dir ~/halo-inkling/data/elastic_loop --general_dir ~/halo-inkling/data/elastic_loop/general \\
      --s3_traces ~/halo-inkling/data/elastic_loop/traces/verified_traces_s3.jsonl \\
      --out ~/halo-inkling/data/elastic_loop/mixed/near_copy_tail.json [--top 20] [--show_text]
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts" / "benchmarks"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from competition import elastic_loop as E  # noqa: E402

SHINGLE = 3
PY_DOMAINS = frozenset(E.PY_DOMAINS)
GENERAL_POOL = "train_general_prompts_650.jsonl"
EXPANSION = "train_expansion_prompts_700.jsonl"
MIXED_SPLITS = ("cal_mixed_360.jsonl", "dev_mixed_160.jsonl", "test_mixed_680.jsonl")


def read_jsonl(path: Path) -> list[dict]:
    """JSONL rows split on "\\n" only (a U+2028 inside a prompt is not a row break)."""
    text = Path(os.path.expanduser(str(path))).read_text()
    return [json.loads(line) for line in text.split("\n") if line.strip()]


def row_texts(row: dict) -> list[str]:
    """Every prompt text a row carries: ``prompt``, its first user message, ``problem`` / ``question``, distinct."""
    msgs = row.get("messages") if isinstance(row.get("messages"), list) else []
    user = next((m.get("content") for m in msgs if isinstance(m, dict) and m.get("role") == "user"), None)
    out: list[str] = []
    for text in (row.get("prompt"), user, row.get("problem"), row.get("question")):
        if isinstance(text, str) and text.strip() and text not in out:
            out.append(text)
    return out


def shingles(row: dict) -> frozenset:
    """The union of the word 3-shingles of every text the row carries (a shorter text: its whole word tuple)."""
    out: set = set()
    for text in row_texts(row):
        words = E.decontam_words(text)
        out |= {tuple(words[i : i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)} or (
            {tuple(words)} if words else set()
        )
    return frozenset(out)


def say(*parts: str) -> None:
    sys.stdout.write(" ".join(parts) + "\n")


def kind(domain) -> str:
    return "python" if domain in PY_DOMAINS else "text"


def load(args) -> tuple[list[dict], list[dict]]:
    """``(training, evals)``: training rows tagged with ``source_set``, eval rows (one per id, every file named)."""
    mixed, elastic, general = (
        Path(os.path.expanduser(d)) for d in (args.mixed_dir, args.elastic_dir, args.general_dir)
    )
    training = []
    for source_set, path in (
        ("s3_traces", Path(os.path.expanduser(args.s3_traces))),
        ("general_pool", general / GENERAL_POOL),
        ("expansion", mixed / EXPANSION),
    ):
        training += [{**r, "_source_set": source_set} for r in read_jsonl(path)]
    files = [mixed / n for n in MIXED_SPLITS]
    files += sorted(p for p in elastic.glob("*.jsonl") if p.name.split("_")[0] in ("cal", "dev", "test"))
    files += sorted(general.glob("general_eval_*.jsonl"))
    evals: dict[str, dict] = {}
    for path in files:
        for r in read_jsonl(path):
            e = evals.setdefault(str(r["id"]), {**r, "_files": []})
            e["_files"].append(path.name)
    return training, list(evals.values())


def tail(training: list[dict], evals: list[dict], top: int) -> dict:
    """The top ``top`` pairs per kind (text / python) by containment, then jaccard, over EVERY training / eval pair
    sharing at least one shingle (no shingle is left out of nomination, however common), and the score histogram of
    all of them. The shared count of a pair is the number of the training row's shingles the eval row carries."""
    ev_sh = [shingles(r) for r in evals]
    index: dict[tuple, list[int]] = {}
    for j, sh in enumerate(ev_sh):
        for s in sh:
            index.setdefault(s, []).append(j)
    bins = (0.9, 0.7, 0.5, 0.3)
    heaps: dict[str, list] = {"text": [], "python": []}
    hist = {k: dict.fromkeys(map(str, bins), 0) for k in heaps}
    n_pairs, seq = 0, 0
    for r in training:
        sh = shingles(r)
        if not sh:
            continue
        hits = Counter(j for s in sh for j in index.get(s, ()))
        n_pairs += len(hits)
        for j, shared in hits.items():
            k = kind(evals[j].get("domain"))
            containment = shared / min(len(sh), len(ev_sh[j]))
            jaccard = shared / (len(sh) + len(ev_sh[j]) - shared)
            for b in bins:
                hist[k][str(b)] += containment >= b
            seq += 1
            item = (round(containment, 4), round(jaccard, 4), -seq, r, j, shared)
            if top <= 0:  # histogram only
                continue
            if len(heaps[k]) < top:
                heapq.heappush(heaps[k], item)
            elif item[:3] > heaps[k][0][:3]:
                heapq.heapreplace(heaps[k], item)
    out = {"training_rows": len(training), "eval_rows": len(evals), "candidate_pairs": n_pairs, "top": {}}
    for k, heap in heaps.items():
        ranked = sorted(heap, key=lambda x: (-x[0], -x[1], str(x[3]["id"]), str(evals[x[4]]["id"])))
        out["top"][k] = [
            {
                "training_id": str(r["id"]),
                "source_set": r["_source_set"],
                "training_domain": r.get("domain"),
                "eval_id": str(evals[j]["id"]),
                "eval_domain": evals[j].get("domain"),
                "eval_files": evals[j]["_files"],
                "kind": k,
                "shared_shingles": shared,
                "containment": c,
                "jaccard": jac,
                "_j": j,
            }
            for c, jac, _, r, j, shared in ranked
        ]
        out[f"{k}_containment_at_least"] = hist[k]
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mixed_dir", required=True)
    p.add_argument("--elastic_dir", required=True)
    p.add_argument("--general_dir", required=True)
    p.add_argument("--s3_traces", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--show_text", action="store_true", help="print the top pairs' texts to stdout (never the file)")
    args = p.parse_args(argv)
    training, evals = load(args)
    res = tail(training, evals, args.top)
    text_free = {
        **res,
        "top": {
            k: [{f: v for f, v in q.items() if not f.startswith("_")} for q in ps] for k, ps in res["top"].items()
        },
        "shingle_words": SHINGLE,
    }
    out = Path(os.path.expanduser(args.out))
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(text_free, indent=1) + "\n")
    os.replace(tmp, out)
    say(json.dumps({k: v for k, v in text_free.items() if k != "top"}, indent=1))
    by_id = {str(r["id"]): r for r in training}
    for k, ps in res["top"].items():
        say(f"\n== top {len(ps)} {k} pairs (containment, jaccard, training id [source_set] -> eval id [files])")
        for q in ps:
            say(f"{q['containment']:.3f} {q['jaccard']:.3f} {q['training_id']} [{q['source_set']}] -> "
                  f"{q['eval_id']} {q['eval_files']}")  # fmt: skip
            if args.show_text:
                say("   train:", " | ".join(row_texts(by_id[q["training_id"]]))[:300].replace("\n", " "))
                say("   eval: ", " | ".join(row_texts(evals[q["_j"]]))[:300].replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
