#!/bin/bash
# One Nebius AI Cloud H200 VM for the v4 jobs (BRIEF-v4-draft-retrain.md): create, use, delete. Cost guards:
#   - the VM's cloud-init schedules `shutdown -h +MAX_MIN` (default 300) at boot: compute billing stops even if the
#     laptop side dies (the boot disk still exists until `down`);
#   - `up` refuses when a halo-v4-* instance already exists (no accidental second VM);
#   - the boot disk is MANAGED: `down` deletes the instance and its disk together.
# Usage (profile `default`, project eu-north1 by default):
#   nebius_vm.sh up NAME            create + wait for SSH; prints the public IP (state in ~/.nebius-halo/NAME.env)
#   nebius_vm.sh ssh NAME [CMD...]   run a command (or a shell) on the VM as ubuntu
#   nebius_vm.sh push NAME SRC DST   rsync a local path to the VM
#   nebius_vm.sh pull NAME SRC DST   rsync a VM path back
#   nebius_vm.sh down NAME           delete the instance (and its managed boot disk)
#   nebius_vm.sh start NAME          restart a STOPPED instance (after a spot preemption or the self-shutdown)
#   nebius_vm.sh state NAME          the instance state (RUNNING / STOPPED / ...)
#   nebius_vm.sh list                halo-v4-* instances in the project
# env  PROJECT (project-e00y6r3bpr000z8wev7g0y = eu-north1)  SUBNET (vpcsubnet-e00pf9r9g03bbwx50h)  MAX_MIN (300)
#      SPOT (1: preemptible at the live spot price, about $1.40/h vs $5.40/h on demand for 1x H200 in eu-north1,
#      2026-12-05; on preemption the VM STOPS and keeps its disk: `start` it, the jobs resume)  PLATFORM (gpu-h200-sxm)  PRESET (1gpu-16vcpu-200gb)  DISK_GIB (400)  KEY (~/.ssh/nebius_halo)
set -euo pipefail
export PATH="$HOME/.nebius/bin:$PATH"
PROJECT=${PROJECT:-project-e00y6r3bpr000z8wev7g0y}
SUBNET=${SUBNET:-vpcsubnet-e00pf9r9g03bbwx50h}
PLATFORM=${PLATFORM:-gpu-h200-sxm}
PRESET=${PRESET:-1gpu-16vcpu-200gb}
DISK_GIB=${DISK_GIB:-400}
MAX_MIN=${MAX_MIN:-300}
SPOT=${SPOT:-1}
KEY=${KEY:-$HOME/.ssh/nebius_halo}
STATE=$HOME/.nebius-halo
mkdir -p "$STATE" && chmod 700 "$STATE"
die() { echo "FAILED: $*" >&2; exit 1; }
cmd=${1:-}; shift || true
name_ok() { [[ ${1:-} =~ ^halo-v4-[a-z0-9-]{1,30}$ ]] || die "NAME must match halo-v4-[a-z0-9-]+ (got '${1:-}')"; }
ip_of() { [ -f "$STATE/$1.env" ] || die "no state for $1"; . "$STATE/$1.env"; echo "$IP"; }
SSHO=(-i "$KEY" -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$STATE/known_hosts" -o ConnectTimeout=15 -o ServerAliveInterval=30)

instances() {
  nebius compute instance list --parent-id "$PROJECT" --format json |
    python3 -c 'import json,sys; [print(i["metadata"]["name"], i["metadata"]["id"], (i.get("status") or {}).get("state")) for i in json.load(sys.stdin).get("items", []) if i["metadata"]["name"].startswith("halo-v4-")]'
}

case "$cmd" in
list) instances ;;
up)
  NAME=${1:-}; name_ok "$NAME"
  [ -z "$(instances)" ] || { instances; die "a halo-v4-* instance already exists; 'down' it first"; }
  SPOT_FLAGS=(); [ "$SPOT" = 1 ] && SPOT_FLAGS=(--follows-spot-price --preemptible-on-preemption STOP --recovery-policy fail)
  PUB=$(cat "$KEY.pub")
  UD=$(cat <<EOF
#cloud-config
users:
  - name: ubuntu
    sudo: ALL=(ALL) NOPASSWD:ALL
    shell: /bin/bash
    ssh_authorized_keys:
      - $PUB
runcmd:
  - [ shutdown, -h, "+$MAX_MIN", "halo-v4 cost guard" ]
EOF
)
  OUT=$(nebius compute instance create --parent-id "$PROJECT" --name "$NAME" \
    --resources-platform "$PLATFORM" --resources-preset "$PRESET" \
    --boot-disk-attach-mode READ_WRITE --boot-disk-managed-disk-name "$NAME-boot" \
    --boot-disk-managed-disk-type network_ssd --boot-disk-managed-disk-size-gibibytes "$DISK_GIB" \
    --boot-disk-managed-disk-source-image-family-image-family ubuntu24.04-cuda13.0 \
    --network-interfaces "[{\"name\": \"eth0\", \"ip_address\": {}, \"public_ip_address\": {}, \"subnet_id\": \"$SUBNET\"}]" \
    --cloud-init-user-data "$UD" ${SPOT_FLAGS[@]+"${SPOT_FLAGS[@]}"} --format json)
  ID=$(echo "$OUT" | python3 -c 'import json,sys; print(json.load(sys.stdin)["metadata"]["id"])')
  for _ in $(seq 1 60); do
    IP=$(nebius compute instance get --id "$ID" --format json | python3 -c '
import json,sys
d = json.load(sys.stdin); n = ((d.get("status") or {}).get("network_interfaces") or [{}])[0]
print(((n.get("public_ip_address") or {}).get("address") or "").split("/")[0])')
    [ -n "$IP" ] && break; sleep 10
  done
  [ -n "${IP:-}" ] || die "no public IP for $ID"
  printf 'ID=%s\nIP=%s\nCREATED=%s\n' "$ID" "$IP" "$(date -u +%FT%TZ)" > "$STATE/$NAME.env"
  echo "instance $NAME $ID ip $IP (self-shutdown in $MAX_MIN min); waiting for ssh"
  for _ in $(seq 1 60); do ssh "${SSHO[@]}" "ubuntu@$IP" true 2>/dev/null && { echo "ssh ok"; exit 0; }; sleep 10; done
  die "ssh to $IP never came up (instance left running: 'down' it)"
  ;;
ssh) NAME=${1:-}; name_ok "$NAME"; shift; IP=$(ip_of "$NAME"); exec ssh "${SSHO[@]}" "ubuntu@$IP" "$@" ;;
push) NAME=$1; name_ok "$NAME"; IP=$(ip_of "$NAME"); rsync -a --timeout=120 -e "ssh ${SSHO[*]}" "$2" "ubuntu@$IP:$3" ;;
pull) NAME=$1; name_ok "$NAME"; IP=$(ip_of "$NAME"); rsync -a --timeout=120 -e "ssh ${SSHO[*]}" "ubuntu@$IP:$2" "$3" ;;
start) NAME=${1:-}; name_ok "$NAME"; ID=$(instances | awk -v n="$NAME" '$1==n{print $2}'); [ -n "$ID" ] || die "no instance $NAME"
  nebius compute instance start --id "$ID" && echo "started $NAME" ;;
state) NAME=${1:-}; name_ok "$NAME"; instances | awk -v n="$NAME" '$1==n{print $3}' ;;
down)
  NAME=${1:-}; name_ok "$NAME"
  ID=$(instances | awk -v n="$NAME" '$1==n{print $2}')
  [ -n "$ID" ] || die "no instance $NAME"
  nebius compute instance delete --id "$ID" && echo "deleted $NAME $ID"
  rm -f "$STATE/$NAME.env"
  ;;
*) sed -n '2,16p' "$0"; exit 2 ;;
esac
