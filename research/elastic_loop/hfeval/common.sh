# Shared by upload_inputs.sh, launch.sh and fetch.sh (sourced; bash 3.2 compatible: they run on the participant's Mac).
# The Hub client is huggingface_hub 2.6.0 through uv (no install into any project env); HF_BIN / HFEVAL_PY / HFEVAL_HUB_PY
# replace it in tests. The token is never read here: the client finds the saved login (~/.cache/huggingface/token) on
# its own, and `hf jobs run --secrets HF_TOKEN` resolves it the same way and sends it as a Job secret.
HFEVAL_HUB_VERSION=2.6.0
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
die() { echo "FAILED: $*" >&2; exit 1; }
hf() {
  if [ -n "${HF_BIN:-}" ]; then "$HF_BIN" "$@"
  else uvx --quiet --from "huggingface_hub==$HFEVAL_HUB_VERSION" hf "$@"; fi
}
pyl() { "${HFEVAL_PY:-python3}" "$HERE/hfeval.py" "$@"; }  # local-only commands (stdlib)
pyh() {  # commands that talk to the Hub
  if [ -n "${HFEVAL_HUB_PY:-}" ]; then "$HFEVAL_HUB_PY" "$HERE/hfeval.py" "$@"
  else uv run --no-project --quiet --with "huggingface_hub==$HFEVAL_HUB_VERSION" python3 "$HERE/hfeval.py" "$@"; fi
}
q() { local a out=""; for a in "$@"; do out="$out $(printf '%q' "$a")"; done; echo "${out# }"; }
check_repo_id() { [[ $1 =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || die "$2=$1: expected <owner>/<name>"; }
