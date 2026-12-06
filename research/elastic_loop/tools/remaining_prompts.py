"""Write the teacher prompts (in original order) whose id no attempts_shard*.jsonl file has attempted yet."""

import collections
import json
import sys

src, out, *attempt_files = sys.argv[1:]
seen = set()
for f in attempt_files:
    with open(f) as fh:
        seen |= {json.loads(line)["id"] for line in fh if line.strip()}
with open(src) as fh:
    rows = [json.loads(line) for line in fh if line.strip()]
assert len({r["id"] for r in rows}) == len(rows), "duplicate ids in source"
left = [r for r in rows if r["id"] not in seen]
assert not seen - {r["id"] for r in rows}, "attempted ids missing from source"
with open(out, "w") as fh:
    fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in left)
key = next((k for k in ("domain", "source", "family") if k in rows[0]), None)
mix = dict(collections.Counter(r[key] for r in left)) if key else {}
print(f"source {len(rows)}, attempted {len(seen)}, remaining {len(left)} -> {out} {key}={mix}")  # noqa: T201
