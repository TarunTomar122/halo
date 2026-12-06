#!/usr/bin/env python
"""Router v4's job-side checks: OP1's checks (op1/op1_checks.py) reused for a SEPARATE v4 run, plus v4's own pins.
Every check is an explicit ``SystemExit`` (exit 1) with the reason.

  train-config    the v4 trainer config passes OP1's own check (the anneal recipe + op1/recipe.yaml overrides:
                  distill_alpha 1.0, forward KL at T = 1, apply_hard_labels false, LR 3e-5 cosine, 1 epoch, ...), equals
                  OP1's config apart from dataset / output_dir, trains the v4 rows into a v4 (not OP1) output dir;
                  optionally writes the job-private config (private rows, fresh output dir)
  copy-parent     the parent adapter (checkpoint-77) verified (weights AND config) and copied read-only (OP1's)
  adapter-sha     a checkpoint's adapter digests
  adapter-verify  a checkpoint's weights / config are the pinned bytes
  final-record    the final adapter's pin with the mask audit's eligible / trained / held-out counts (OP1's)
  verify-file     a file's sha256 is the pin
  snapshot        the Mini snapshot path is the pinned revision
  tree-digest     sha256 over every file of a tree (sorted relative paths and file digests; .git and caches skipped):
                  the container's /code must be the reviewed commit's export
  recipe          print one recipe_v4.yaml value (dotted key)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import yaml

import v4_common as V  # noqa: E402 - sets sys.path

import op1_checks as O  # noqa: E402
import recipe as rc  # noqa: E402

T = V.RECIPE["training"]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv"}


def train_config(config: Path) -> dict:
    """The v4 config: OP1's own check, then equal to OP1's config apart from the job keys, the v4 rows and a v4 dir."""
    got = O.train_config(config, rc.ROOT / rc.RECIPE["training"]["parent_config"], rc.RECIPE["training"]["overrides"])
    op1 = yaml.safe_load((V.ROOT / T["op1_config"]).read_text())
    keys = (set(got) | set(op1)) - set(O.JOB_KEYS)
    bad = {k: (got.get(k), op1.get(k)) for k in sorted(keys) if got.get(k) != op1.get(k)}
    V.need(not bad, f"{config} is not OP1's config apart from dataset / output_dir: {bad}")
    V.need(Path(got["dataset"][0]).name == V.RECIPE["data"]["rows_file"], f"{config}: the dataset is not the v4 rows")
    V.need(Path(str(got["output_dir"])).name == T["output_dir_name"] and "op1" not in str(got["output_dir"]),
           f"{config}: output_dir {got['output_dir']} is not a v4 dir")  # fmt: skip
    V.need(T["parent_adapter_sha256"] == rc.RECIPE["training"]["parent_adapter_sha256"]
           and T["parent_adapter_config_sha256"] == rc.RECIPE["training"]["parent_adapter_config_sha256"],
           "recipe_v4's parent is not OP1's checkpoint-77")  # fmt: skip
    return got


def private_config(config: Path, rows: Path, ckdir: Path, out: Path) -> dict:
    """``config`` with ONLY its dataset (the private rows) and output_dir (a FRESH v4 dir) set, written read-only."""
    V.need(Path(ckdir).name == T["output_dir_name"], f"{ckdir} is not named {T['output_dir_name']}")
    V.need(not os.path.lexists(ckdir), f"{ckdir} exists: v4 trains into a FRESH output dir")
    V.need(not os.path.lexists(out), f"{out} exists: a private config is written once per attempt")
    doc = yaml.safe_load(config.read_text())
    doc["dataset"] = [str(Path(rows).resolve())]
    doc["output_dir"] = str(ckdir)
    V.write_once(out, yaml.safe_dump(doc, sort_keys=True).encode())
    return {"train_config": str(out), "train_config_sha256": V.sha256_file(out)}


def tree_digest(root: Path) -> dict:
    files = []
    for d, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
        for n in sorted(names):
            p = Path(d) / n
            if n.endswith(".pyc"):
                continue
            rel = p.relative_to(root).as_posix()
            files.append(f"{rel}\0{'link:' + os.readlink(p) if p.is_symlink() else V.sha256_file(p)}")
    files.sort()
    return {"files": len(files), "tree_sha256": hashlib.sha256("\n".join(files).encode()).hexdigest()}


def lora_only(adir: Path) -> dict:
    """The live harness's bank-safety rule (specdec_smoke.check_lora_only): adapter_config.json without
    modules_to_save or a trained bias, and an adapter_model.safetensors holding only lora_A / lora_B tensors."""
    import struct  # noqa: PLC0415

    cfg_p, w_p = adir / "adapter_config.json", adir / "adapter_model.safetensors"
    V.need(cfg_p.is_file() and w_p.is_file(), f"{adir}: needs adapter_config.json and adapter_model.safetensors")
    cfg = json.loads(cfg_p.read_text())
    V.need(cfg.get("modules_to_save") in (None, []) and str(cfg.get("bias", "none")) == "none",
           f"{adir}: modules_to_save={cfg.get('modules_to_save')!r} bias={cfg.get('bias')!r}")  # fmt: skip
    with open(w_p, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        keys = [k for k in json.loads(f.read(n)) if k != "__metadata__"]
    bad = [k for k in keys if "lora_A" not in k and "lora_B" not in k]
    V.need(bool(keys) and not bad, f"{adir}: {len(bad)} non-LoRA tensors (e.g. {bad[:2]})")
    return {"lora_only": str(adir), "tensors": len(keys)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("train-config")
    s.add_argument("config")
    s.add_argument("--rows", default=None)
    s.add_argument("--ckdir", default=None)
    s.add_argument("--private_out", default=None)
    s = sub.add_parser("copy-parent")
    s.add_argument("checkpoint")
    s.add_argument("dest")
    s = sub.add_parser("adapter-sha")
    s.add_argument("checkpoint")
    s = sub.add_parser("adapter-verify")
    s.add_argument("checkpoint")
    s.add_argument("weights_sha")
    s.add_argument("--config_sha", default=None)
    s = sub.add_parser("final-record")
    for name in ("shas_json", "checkpoint", "rows_sha", "run_id", "eligible", "mask_audit"):
        s.add_argument(name)
    s = sub.add_parser("verify-file")
    s.add_argument("path")
    s.add_argument("sha")
    s = sub.add_parser("snapshot")
    s.add_argument("path")
    s = sub.add_parser("lora-only")
    s.add_argument("checkpoint")
    s = sub.add_parser("tree-digest")
    s.add_argument("root")
    s = sub.add_parser("recipe")
    s.add_argument("key")
    a = p.parse_args(argv)
    if a.cmd == "train-config":
        cfg = Path(a.config)
        train_config(cfg)
        doc = {"config": str(cfg), "config_sha256": V.sha256_file(cfg)}
        if a.private_out:
            V.need(bool(a.rows and a.ckdir), "--private_out needs --rows and --ckdir")
            doc.update(private_config(cfg, Path(a.rows), Path(a.ckdir), Path(a.private_out)))
        O.emit(doc)
    elif a.cmd == "copy-parent":
        O.emit(O.copy_parent(Path(a.checkpoint), T["parent_adapter_sha256"], Path(a.dest)))
    elif a.cmd == "adapter-sha":
        O.emit(O.adapter_sha(Path(a.checkpoint)))
    elif a.cmd == "adapter-verify":
        O.emit(O.adapter_verify(Path(a.checkpoint), a.weights_sha, a.config_sha))
    elif a.cmd == "final-record":
        doc = O.final_record(json.loads(a.shas_json), a.checkpoint, a.rows_sha, T["parent_adapter_sha256"], a.run_id,
                             int(a.eligible), Path(a.mask_audit))  # fmt: skip
        doc["schema"] = "v4-final-adapter-v1"
        print(json.dumps(doc, indent=1, sort_keys=True))
    elif a.cmd == "verify-file":
        V.pinned_bytes(a.path, a.sha, a.path)
        O.emit({"path": a.path, "sha256": a.sha})
    elif a.cmd == "lora-only":
        O.emit(lora_only(Path(a.checkpoint)))
    elif a.cmd == "snapshot":
        bad = V.mini_snapshot_problems(a.path)
        V.need(not bad, "; ".join(bad))
        O.emit({"snapshot": a.path})
    elif a.cmd == "tree-digest":
        O.emit(tree_digest(Path(a.root)))
    elif a.cmd == "recipe":
        v = V.RECIPE
        for k in a.key.split("."):
            v = v[k]
        print(v)


if __name__ == "__main__":
    main()
