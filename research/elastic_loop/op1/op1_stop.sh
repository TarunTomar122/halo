#!/bin/bash
# OP1's A1-priority stop (PLAN-op1-onpolicy-study.md section 0; RUNBOOK.md "A1-priority stop"). Run it on the login node
# the moment A1 needs the slice (before A1's destination workers start, or whenever A1's deadline rule says so):
#   1. creates the stop flag $H/op1/STOP: from then on every OP1 job refuses to start (op1_common.sh), and the eval
#      job starts no further arm. The flag is written only when $H/op1 resolves to $H/op1 itself and STOP is no
#      symlink (never through a link into another tree); otherwise the stop still cancels (step 2) and then fails;
#   2. cancels EVERY Slurm job of this user whose name starts with "op1-" (recipe.yaml jobs.name_prefix; the jobs
#      refuse to run under any other name) and that is pending, running, configuring or completing, and nothing else;
#   3. waits until squeue lists none of them in any of those states (COMPLETING included: a job still releasing its
#      node holds the slice), and fails (exit 1) if any is still listed.
# Idempotent. The flag stays until the operator removes it (only after A1 frees the slice).
#   bash $H/halo-op1-<C>/research/elastic_loop/op1/op1_stop.sh
set -uo pipefail
H=${EL_HOME:-$HOME/halo-inkling}
PREFIX=op1-
ME=${USER:-$(id -un)}
WAIT_S=${OP1_STOP_WAIT_S:-120}
FLAG=$H/op1/STOP
STATES=PENDING,RUNNING,SUSPENDED,CONFIGURING,COMPLETING,REQUEUED,RESIZING

flag_ok=1
make_flag() {  # the flag, confined: $H/op1 is a real directory at $H/op1 (resolved) and STOP no symlink
  local hp
  [ ! -L "$H/op1" ] || { echo "FAILED: $H/op1 is a symlink: the stop flag is not written through it" >&2; return 1; }
  mkdir -p "$H/op1" || { echo "FAILED: cannot create $H/op1" >&2; return 1; }
  hp=$(cd "$H" && pwd -P) || { echo "FAILED: $H is not a directory" >&2; return 1; }
  [ "$(cd "$H/op1" && pwd -P)" = "$hp/op1" ] || { echo "FAILED: $H/op1 does not resolve to $hp/op1" >&2; return 1; }
  [ ! -L "$FLAG" ] || { echo "FAILED: $FLAG is a symlink: not written through it" >&2; return 1; }
  [ ! -e "$FLAG" ] || [ -f "$FLAG" ] || { echo "FAILED: $FLAG is not a regular file" >&2; return 1; }
  date -u +%FT%TZ > "$FLAG" || { echo "FAILED: cannot write $FLAG" >&2; return 1; }
  echo "stop flag $FLAG"
}
make_flag || flag_ok=0

op1_jobs() {  # the ids of this user's jobs named op1-* that are not yet gone (pending ... completing)
  squeue -h -u "$ME" -t "$STATES" -o '%i %j' \
    | awk -v p="$PREFIX" 'index($2, p) == 1 { print $1 }'
}

ids=$(op1_jobs) || { echo "FAILED: squeue" >&2; exit 1; }
if [ -n "$ids" ]; then
  echo "cancelling $(echo $ids)"
  # shellcheck disable=SC2086 - one id per word
  scancel $ids || { echo "FAILED: scancel $(echo $ids)" >&2; exit 1; }
fi
left=$ids
for _ in $(seq 0 2 "$WAIT_S"); do
  left=$(op1_jobs) || { echo "FAILED: squeue" >&2; exit 1; }
  [ -z "$left" ] && break
  sleep 2
done
if [ -n "$left" ]; then
  echo "FAILED: still listed (pending, running, configuring or completing) after ${WAIT_S}s: $(echo $left)" >&2
  exit 1
fi
if [ "$flag_ok" -ne 1 ]; then
  echo "FAILED: every op1-* job of $ME is gone, but the stop flag $FLAG could not be written safely (see above)" >&2
  exit 1
fi
echo "STOPPED: no op1-* job of $ME is pending, running, configuring or completing; $FLAG holds new OP1 jobs back"
