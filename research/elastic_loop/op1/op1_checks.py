#!/usr/bin/env python
"""OP1's job-side checks (PLAN-op1-onpolicy-study.md v2), replacing the registered ``s4_checks`` ones (which require
the Stage-4 recipes, e.g. distill_alpha 0.5). Every check is an explicit ``SystemExit`` (exit 1) with the reason.

  verify-sets     the frozen sets manifest (bytes pinned by the operator), its R / E files and rendered-prompt pins
  train-config    the OP1 trainer config is the anneal recipe with exactly recipe.yaml's training overrides (dataset
                  and output_dir aside); optionally writes the job-private config (private rows, fresh output dir)
  copy-parent     the parent adapter (checkpoint-77) verified by sha256 (weights AND its registered config) and copied
                  into a new read-only directory
  adapter-sha     the sha256 of a checkpoint's adapter weights and config (the final adapter's pin)
  adapter-verify  a checkpoint's weights (and, given, config) are the pinned bytes
  rollout-status  how many R items the rollout journal holds (exit 0 complete, 3 incomplete)
  eval-status     how many E items an eval arm's records hold, after its run fingerprint (weights, the E data digest,
                  decoding) is verified (exit 0 complete, 3 incomplete, 1 a foreign or changed run)
  final-record    the final adapter's pin with the mask audit's eligible / trained / held-out counts
  out-path        a path OP1 may write (inside $H/op1, or a $H/checkpoints/op1-* dir; never a registered tree)
  out-dir         an OP1 output directory: created, confined before and after (resolved), no symlink (--shallow: the
                  directory itself; else nothing below it either)
  out-file        a file OP1 is about to write: no symlink, confined after resolution
  tee             validate a log file (as out-file), THEN open it (no symlink followed) and copy stdin to it and to
                  stdout; a refused file is never opened and nothing is read or written
  publish-preflight  on the real mount, publish a probe config exactly as the harness publishes a job's config
                  (inkling2_elastic_eval.persist_job_config: temp file, fsync, no-clobber hard link, temp unlinked,
                  directory fsync), verify it and the no-clobber refusal, then remove it; any failure exits 1
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import socket
import stat
import sys
from pathlib import Path

import yaml

import recipe as rc

from competition import elastic_loop as E

ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")
# keys the OP1 job sets itself (not recipe values)
JOB_KEYS = ("dataset", "output_dir")


def need(ok: bool, why: str) -> None:
    if not ok:
        raise SystemExit(f"op1 check FAILED: {why}")


def emit(doc: dict) -> None:
    print(json.dumps(doc, sort_keys=True), flush=True)


def verify_sets(sets_dir: Path, expected_sha: str, *, require_render: bool = True) -> dict:
    files = rc.RECIPE["sets"]["files"]
    mpath = sets_dir / files["manifest"]
    need(mpath.is_file() and not mpath.is_symlink(), f"{mpath} is missing or a symlink")
    blob = mpath.read_bytes()
    need(rc.sha256_bytes(blob) == expected_sha, f"{mpath} is not the pinned sets manifest {expected_sha[:12]}")
    m = json.loads(blob)
    out = {"manifest": str(mpath), "manifest_sha256": expected_sha}
    for role in ("R", "E"):
        path = sets_dir / m["sets"][role]["file"]
        need(
            path.is_file() and rc.sha256_file(path) == m["sets"][role]["sha256"],
            f"{path} is not the manifest's {role}",
        )
        want = sum(rc.RECIPE["sets"][role].values())
        need(
            m["sets"][role]["n"] == want == len(m["sets"][role]["ids"]),
            f"{role} holds {m['sets'][role]['n']}, not {want}",
        )
        if require_render:
            need(all(i["rendered_prompt_sha256"] for i in m["sets"][role]["items"]),
                 f"{role}: the manifest pins no rendered prompts (built with --no_render)")  # fmt: skip
        out[role] = str(path)
    return out


def train_config(config: Path, parent: Path, overrides: dict) -> dict:
    """The OP1 config must equal the parent (anneal) recipe with ``overrides`` applied, apart from JOB_KEYS."""
    got, base = yaml.safe_load(config.read_text()), yaml.safe_load(parent.read_text())
    want = {**base, **overrides}
    keys = (set(got) | set(want)) - set(JOB_KEYS)
    bad = {k: (got.get(k), want.get(k)) for k in sorted(keys) if got.get(k) != want.get(k)}
    need(not bad, f"{config} is not the anneal recipe with the OP1 overrides: {bad}")
    need(isinstance(got.get("dataset"), list) and len(got["dataset"]) == 1, f"{config}: not exactly one dataset")
    # the plan's loss, stated: forward KL at T = 1, KL only, no hard-label gate, verified labels and teacher parity
    fixed = {"distill_loss": "kl_divergence", "distill_temperature": 1.0, "distill_alpha": 1.0,
             "apply_hard_labels": False, "distill_topk": None, "teacher_loop_passes": 3, "student_loop_passes": 1,
             "verify_labels": True, "require_reasoning_labels": True, "verify_teacher_parity": True, "lora_r": 64,
             "lora_alpha": 128, "max_length": 2048, "seed": 42, "num_train_epochs": 1.0, "save_total_limit": 1,
             "learning_rate": 3.0e-05, "lr_scheduler_type": "cosine", "warmup_steps": 0.05, "test_size": 0.03,
             "per_device_train_batch_size": 1, "gradient_accumulation_steps": 8, "save_strategy": "epoch",
             "use_peft": True}  # fmt: skip
    bad = {k: (got.get(k), v) for k, v in fixed.items() if got.get(k) != v}
    need(not bad, f"{config}: the plan's fixed loss / layout is not this config's: {bad}")
    return got


def private_config(config: Path, rows: Path, ckdir: Path, out: Path) -> dict:
    """``config`` with ONLY its dataset (the private rows) and output_dir (the fresh OP1 checkpoint dir) set,
    written read-only."""
    doc = yaml.safe_load(config.read_text())
    doc["dataset"] = [str(rows.resolve())]
    doc["output_dir"] = str(ckdir)
    need(not os.path.lexists(out), f"{out} exists: a private config is written once per attempt")
    rc.write_once(out, yaml.safe_dump(doc, sort_keys=True).encode())  # confined, never through a symlink
    return {"train_config": str(out), "train_config_sha256": rc.sha256_file(out)}


def mask_report_problems(report: dict, expected_rows: int) -> list[str]:
    """Why the trainer label check's report over EVERY eligible row (``check_native_reasoning_labels``) is not the
    plan's mask (empty: it is). That check already refused any labelled prompt / padding position and any unlabelled
    thinking / transition / answer / answer-closing ``<|end_message|>``; here: every row was audited and holds a
    reasoning turn, and the template-added ``<|content_model_end_sampling|>`` after the answer close is present and
    masked in every row."""
    rows = report.get("rows", [])
    out = []
    if len(rows) != expected_rows:
        out.append(
            f"{len(rows)} rows audited, {expected_rows} eligible rows written (the trainer dropped or added rows)"
        )
    if report.get("reasoning_rows") != len(rows):
        out.append(f"{len(rows) - int(report.get('reasoning_rows') or 0)} rows hold no native reasoning turn")
    for r in rows:
        ends = r.get("end_sampling_supervised")
        if not ends:
            out.append(f"row {r.get('row')}: no template-added <|content_model_end_sampling|> after the answer")
        elif any(ends):
            out.append(f"row {r.get('row')}: the template-added <|content_model_end_sampling|> carries a label")
    return out


def adapter_sha(ckpt: Path) -> dict:
    out = {}
    for name in ADAPTER_FILES:
        path = ckpt / name
        need(path.is_file() and not path.is_symlink(), f"{path} is missing or a symlink")
        out[name] = rc.sha256_file(path)
    return out


def adapter_verify(ckpt: Path, weights_sha: str, config_sha: str | None = None) -> dict:
    """``adapter_sha(ckpt)`` when its weights are ``weights_sha`` and (given) its config is ``config_sha``."""
    shas = adapter_sha(ckpt)
    need(shas["adapter_model.safetensors"] == weights_sha, f"{ckpt}: adapter weights are not {weights_sha[:12]}")
    if config_sha is not None:
        need(shas["adapter_config.json"] == config_sha, f"{ckpt}: adapter_config.json is not {config_sha[:12]}")
    return shas


def parent_pins() -> dict:
    t = rc.RECIPE["training"]
    return {
        "adapter_model.safetensors": t["parent_adapter_sha256"],
        "adapter_config.json": t["parent_adapter_config_sha256"],
    }


def copy_parent(ckpt: Path, expected_sha: str, dest: Path) -> dict:
    """Verify the parent adapter's weights hash to ``expected_sha`` (which must be the recipe's checkpoint-77 digest)
    and its ``adapter_config.json`` to the registered config digest, then copy the adapter files into a NEW
    directory, read-only, and verify the copy."""
    want = rc.RECIPE["training"]["parent_adapter_sha256"]
    need(expected_sha == want, f"the pinned parent {expected_sha[:12]} is not the recipe's checkpoint-77 {want[:12]}")
    need(ckpt.name == rc.RECIPE["training"]["parent_checkpoint_name"], f"{ckpt} is not a checkpoint-77 directory")
    shas = adapter_verify(ckpt, expected_sha, parent_pins()["adapter_config.json"])
    need(not os.path.lexists(dest), f"{dest} exists: the parent copy is made once into a new directory")
    dest.mkdir(parents=True)
    for name in ADAPTER_FILES:
        shutil.copyfile(ckpt / name, dest / name)
        os.chmod(dest / name, stat.S_IRUSR | stat.S_IRGRP)
    os.chmod(dest, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)
    need(adapter_sha(dest) == shas, f"{dest}: the copy is not the parent's bytes")
    return {"parent": str(ckpt), "copy": str(dest), **{f"{k}_sha256": v for k, v in shas.items()}}


def final_record(
    shas: dict, checkpoint: str, rows_sha: str, parent_sha: str, job: str, eligible: int, audit_path: Path
) -> dict:
    """``final_adapter.json``: the final checkpoint's adapter digests and what produced it, with the PASSING mask
    audit's counts over the eligible rows (the trainer's split: ``trained_rows`` + ``held_out_rows`` = the eligible
    rows; the audit runs the run's own split at the same seed and test_size)."""
    doc = json.loads(audit_path.read_bytes())
    need(doc.get("pass") is True, f"{audit_path}: the mask audit did not pass")
    rows, train, held = doc.get("rows"), doc.get("train_rows"), doc.get("eval_rows")
    need(rows == eligible and isinstance(train, int) and isinstance(held, int) and train + held == rows,
         f"{audit_path}: audited {rows} = {train} trained + {held} held out, not the {eligible} eligible rows")  # fmt: skip
    return {**shas, "checkpoint": checkpoint, "rows_sha256": rows_sha, "parent_sha256": parent_sha, "job": job,
            "eligible_rows": eligible, "trained_rows": train, "held_out_rows": held,
            "mask_audit": {"path": str(audit_path), "sha256": rc.sha256_file(audit_path)}}  # fmt: skip


def rollout_status(attempts: Path, r_file: Path, arm: str) -> dict:
    ids = {r["id"] for r in rc.read_jsonl(r_file)}
    rows = rc.read_jsonl(attempts) if attempts.is_file() else []
    done = {a["id"] for a in rows if a.get("arm") == arm and a.get("id") in ids}
    return {"items": len(ids), "attempted": len(done), "journal_rows": len(rows), "complete": done == ids}


def fingerprint_problems(out_dir: Path, arm: str, e_sha: str, weights: dict | None) -> list[str]:
    """Why the eval run in ``out_dir`` is not THIS arm's single-arm run on the frozen E (empty: it is): its
    ``fingerprint.json`` (the harness's ``run_fingerprint``) must name the E bytes (``e_sha``), the recipe's decoding
    (effort, max_new_tokens, experts, the whole file, merged, no bank, no router) and the current grader, and load ONLY
    this arm's weights: ``weights`` (``{adapter_model.safetensors, adapter_config.json: sha256}``) for an adapter arm,
    the stock snapshot for ``mini`` (``weights`` None); its ``config.json`` batch size 1. The recorded tokenizer, an
    adapter arm's base model (no ``--models mini=path:`` override) and the ``mini`` arm's snapshot path must all be the
    registered Mini revision (recipe.yaml ``mini``: :func:`recipe.mini_snapshot_problems`)."""
    ev = rc.RECIPE["eval"]
    name = arm.split(":")[0]
    fpath, cpath = out_dir / "fingerprint.json", out_dir / "config.json"
    if not fpath.is_file():
        return [f"{fpath} is missing: the records cannot be bound to a run"]
    try:
        fp = json.loads(fpath.read_bytes())
    except ValueError:
        return [f"{fpath} is not JSON"]
    out = []
    want = {"data_sha256": e_sha, "limit": None, "start_idx": 0, "end_idx": None, "effort": ev["effort"],
            "max_new_tokens": ev["max_new_tokens"], "merge_adapter": True, "gpu_bank": False,
            "experts": ev["experts"], "grader_version": E.GRADER_VERSION}  # fmt: skip
    out += [f"{k} {fp.get(k)!r}, not {v!r}" for k, v in want.items() if fp.get(k) != v]
    out += rc.mini_snapshot_problems(fp.get("tokenizer"), "the recorded tokenizer")
    if (fp.get("router") or [None])[0] != "none" or fp.get("serve_arms") or fp.get("blind_outcomes"):
        out.append("a routed, serving or blind run")
    models = fp.get("models") or {}
    if set(models) != {name}:
        out.append(f"loads {sorted(models)}, not only {name}")
    m = models.get(name) or {}
    if weights is None:
        if m.get("spec") != "mini":
            out.append(f"{name} is {m.get('spec')!r}, not the stock snapshot")
        out += rc.mini_snapshot_problems(m.get("path"), f"{name}'s snapshot")
    else:
        if not str(m.get("spec", "")).startswith("adapter:") or m.get("files") != weights:
            out.append(f"{name}'s adapter files are not the pinned weights / config")
        out += rc.mini_snapshot_problems(m.get("base"), f"{name}'s adapter base")
        if "base_files" in m:
            out.append(f"{name}'s base is a --models mini=path: override, not the registered snapshot")
    try:
        batch = json.loads(cpath.read_bytes())["args"]["batch_size"] if cpath.is_file() else None
    except (ValueError, KeyError, TypeError):
        batch = None
    if batch != ev["batch_size"]:
        out.append(f"config.json batch_size {batch!r}, not {ev['batch_size']}")
    return out


def eval_status(records: Path, e_file: Path, arm: str, weights: dict | None = None, *, check_fp: bool = True) -> dict:
    """How many E items ``arm``'s records hold. Records exist only for a verified run (:func:`fingerprint_problems`,
    BEFORE a complete journal is skipped or analysed); a record of another arm or item fails too."""
    blob = e_file.read_bytes()
    ids = {r["id"] for r in rc.read_jsonl(e_file)}
    rows = rc.read_jsonl(records) if records.is_file() else []
    if rows and check_fp:
        bad = fingerprint_problems(records.parent, arm, rc.sha256_bytes(blob), weights)
        need(not bad, f"{records}: not {arm}'s run on the frozen E: {bad[:4]}")
    need(all(r.get("arm") == arm and r.get("id") in ids for r in rows), f"{records}: a record of another arm or item")
    done = {r["id"] for r in rows}
    need(len(done) == len(rows), f"{records}: a repeated record")
    return {"arm": arm, "items": len(ids), "done": len(done), "complete": done == ids}


def tee(path, kind: str = "op1", *, src: int = 0, dst: int | None = 1) -> int:
    """Validate ``path`` (:func:`recipe.check_output_file`: no symlink, confined), THEN open it (``O_NOFOLLOW``:
    a link swapped in after the check is still refused; a regular file only) and copy ``src`` to it and to ``dst``
    until EOF. A refused file raises before anything is opened, read or written. Returns the bytes copied."""
    p = rc.check_output_file(path, kind)
    # opened WITHOUT O_TRUNC; truncated only once the descriptor is a regular file with ONE link (a log hard-linked
    # to another file, e.g. a registered input, would otherwise be truncated before any check: confirm round 4)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o640)
    n = 0
    try:
        st = os.fstat(fd)
        need(stat.S_ISREG(st.st_mode), f"{p} is not a regular file")
        need(st.st_nlink == 1, f"{p} has {st.st_nlink} links: refused (never truncate a file linked elsewhere)")
        os.ftruncate(fd, 0)
        while chunk := os.read(src, 65536):
            view = memoryview(chunk)
            while view:
                view = view[os.write(fd, view) :]
            if dst is not None:
                try:
                    os.write(dst, chunk)
                except OSError:
                    dst = None  # the console went away: the log is still written
            n += len(chunk)
    finally:
        os.close(fd)
    return n


PREFLIGHT_TAG = "op1preflight"


def publish_preflight(d, kind: str = "op1") -> dict:
    """On the real mount holding ``d`` (an OP1 output directory, :func:`recipe.check_output_dir`): publish a probe
    config with the harness's own :func:`inkling2_elastic_eval.persist_job_config` (a temp file created exclusively,
    fsynced, hard-linked to its new name without clobbering, the temp unlinked, the directory fsynced), check the
    published bytes, its read-only mode and single link, that no temp file is left, and that a second hard link onto
    the published name is refused (no-clobber); then remove it. ``SystemExit`` (exit 1) on any failure."""
    import inkling2_elastic_eval as ev

    d = rc.check_output_dir(d, kind)
    job = f"preflight-{os.getpid()}-{secrets.token_hex(4)}"
    doc = {"preflight": True, "host": socket.gethostname()}
    path = d / f"config_{PREFLIGHT_TAG}.{job}.json"
    try:
        try:
            got = ev.persist_job_config(d, PREFLIGHT_TAG, job, doc)
        except OSError as e:
            need(False, f"publishing a job config in {d} failed ({type(e).__name__}: {e}): the harness cannot publish "
                        "its config on this mount")  # fmt: skip
        need(got == path and path.is_file() and not path.is_symlink(), f"{path} was not published as a regular file")
        st = path.stat()
        need(json.loads(path.read_bytes()) == {**doc, "job_id": job}, f"{path} does not hold the published bytes")
        need(not stat.S_IMODE(st.st_mode) & 0o222, f"{path} is writable ({oct(stat.S_IMODE(st.st_mode))})")
        need(st.st_nlink == 1, f"{path} has {st.st_nlink} links: the temp name was not removed")
        left = sorted(p.name for p in d.iterdir() if p.name.startswith(f".config_{PREFLIGHT_TAG}.{job}."))
        need(not left, f"temp files left in {d}: {left}")
        tmp = d / f".{PREFLIGHT_TAG}.{job}.clobber.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o444)
        try:
            os.write(fd, b"{}")
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.link(tmp, path)
            clobbered = "replaced"
        except FileExistsError:
            clobbered = None
        except OSError as e:
            clobbered = f"{type(e).__name__}: {e}"
        finally:
            os.unlink(tmp)
        need(clobbered is None, f"a hard link onto the existing {path.name} was not refused as existing ({clobbered}): "
                                "no no-clobber publish on this mount")  # fmt: skip
        need(json.loads(path.read_bytes()) == {**doc, "job_id": job}, f"{path} changed under the no-clobber check")
    finally:
        if os.path.lexists(path):
            os.unlink(path)
    dfd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    return {"ok": True, "dir": str(d.resolve()), "host": doc["host"], "published": path.name, "removed": True}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("verify-sets")
    s.add_argument("sets_dir")
    s.add_argument("expected_sha")
    s = sub.add_parser("train-config")
    s.add_argument("config")
    s.add_argument("--rows", default=None)
    s.add_argument("--ckdir", default=None)
    s.add_argument("--private_out", default=None)
    s = sub.add_parser("copy-parent")
    s.add_argument("checkpoint")
    s.add_argument("expected_sha")
    s.add_argument("dest")
    s = sub.add_parser("adapter-sha")
    s.add_argument("checkpoint")
    s = sub.add_parser("adapter-verify")
    s.add_argument("checkpoint")
    s.add_argument("weights_sha")
    s.add_argument("--config_sha", default=None)
    s = sub.add_parser("final-record")
    for name in ("shas_json", "checkpoint", "rows_sha", "parent_sha", "job", "eligible", "mask_audit"):
        s.add_argument(name)
    s = sub.add_parser("out-path")
    s.add_argument("kind", choices=("op1", "checkpoint"))
    s.add_argument("path")
    for name in ("out-dir", "out-file"):
        s = sub.add_parser(name)
        s.add_argument("kind", choices=("op1", "checkpoint"))
        s.add_argument("path")
        if name == "out-dir":
            s.add_argument("--shallow", action="store_true", help="the directory itself only (no symlink scan below)")
    s = sub.add_parser("tee")
    s.add_argument("kind", choices=("op1",))
    s.add_argument("path")
    s.add_argument("--quiet", action="store_true", help="the log only (no copy to stdout)")
    s = sub.add_parser("publish-preflight")
    s.add_argument("kind", choices=("op1",))
    s.add_argument("dir")
    s = sub.add_parser("rollout-status")
    s.add_argument("attempts")
    s.add_argument("r_file")
    s = sub.add_parser("eval-status")
    s.add_argument("records")
    s.add_argument("e_file")
    s.add_argument("arm")
    s.add_argument("--weights_sha", default=None, help="an adapter arm's adapter_model.safetensors sha256")
    s.add_argument("--config_sha", default=None, help="an adapter arm's adapter_config.json sha256")
    a = p.parse_args(argv)
    if a.cmd == "verify-sets":
        emit(verify_sets(Path(a.sets_dir), a.expected_sha))
    elif a.cmd == "train-config":
        t = rc.RECIPE["training"]
        cfg = Path(a.config)
        train_config(cfg, rc.ROOT / t["parent_config"], t["overrides"])
        doc = {"config": str(cfg), "config_sha256": rc.sha256_file(cfg)}
        if a.private_out:
            need(bool(a.rows and a.ckdir), "--private_out needs --rows and --ckdir")
            doc.update(private_config(cfg, Path(a.rows), Path(a.ckdir), Path(a.private_out)))
        emit(doc)
    elif a.cmd == "copy-parent":
        emit(copy_parent(Path(a.checkpoint), a.expected_sha, rc.check_output_file(a.dest)))
    elif a.cmd == "adapter-sha":
        emit(adapter_sha(Path(a.checkpoint)))
    elif a.cmd == "adapter-verify":
        emit(adapter_verify(Path(a.checkpoint), a.weights_sha, a.config_sha))
    elif a.cmd == "final-record":
        doc = final_record(json.loads(a.shas_json), a.checkpoint, a.rows_sha, a.parent_sha, a.job, int(a.eligible),
                           Path(a.mask_audit))  # fmt: skip
        print(json.dumps(doc, indent=1, sort_keys=True))
    elif a.cmd == "out-path":
        print(rc.check_output(a.path, a.kind).resolve())
    elif a.cmd == "out-dir":
        print(rc.check_output_dir(a.path, a.kind, recursive=not a.shallow).resolve())
    elif a.cmd == "out-file":
        print(rc.check_output_file(a.path, a.kind).resolve())
    elif a.cmd == "tee":
        tee(a.path, a.kind, dst=None if a.quiet else 1)
    elif a.cmd == "publish-preflight":
        emit(publish_preflight(Path(a.dir), a.kind))
    elif a.cmd == "rollout-status":
        st = rollout_status(Path(a.attempts), Path(a.r_file), rc.RECIPE["rollout"]["arm"])
        emit(st)
        sys.exit(0 if st["complete"] else 3)
    elif a.cmd == "eval-status":
        need(bool(a.weights_sha) == bool(a.config_sha), "an adapter arm needs both --weights_sha and --config_sha")
        weights = (
            {"adapter_config.json": a.config_sha, "adapter_model.safetensors": a.weights_sha}
            if a.weights_sha
            else None
        )
        need((weights is None) == (a.arm.split(":")[0] == "mini"), f"{a.arm}: pin its adapter (or none for mini)")
        st = eval_status(Path(a.records), Path(a.e_file), a.arm, weights)
        emit(st)
        sys.exit(0 if st["complete"] else 3)


if __name__ == "__main__":
    main()
