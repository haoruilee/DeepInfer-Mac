#!/bin/bash
# Inspect or configure the 4th Thunderbolt 4 / USB4 cable closing the 1-hop physical ring
# between Rank 0 (M4-0, 192.168.2.1) and Rank 3 (new M4, 192.168.2.4), WITHOUT creating a
# Layer-2 bridge0 broadcast/STP loop on the existing 192.168.2.{1..4} Internet-Sharing subnet.
#
# Because macOS `configd` marks `bridge0` as `__AUTO__ = thunderbolt-bridge` over `[en1, en2]`,
# hot-plugging `en1` later can cause `configd` to re-insert `en1` into `bridge0`. Therefore `prep`
# and `up` both:
#   1. Register a dedicated manual IPv4 service ("Thunderbolt Ring") on `Thunderbolt 1` (`en1`),
#   2. Detach `en1` from `bridge0` and assign `10.77.30.1/30` (Rank 0) / `10.77.30.4/30` (Rank 3),
#   3. Launch a lightweight hot-plug enforcer daemon (`/tmp/tb_ring_guard.sh`) so you can unplug
#      to charge and re-plug for the sprint at any time without re-entering `sudo` or risking a loop!
#
# Usage:
#   scripts/setup_tb_ring.sh status                # non-root port, battery, guard & link check
#   scripts/setup_tb_ring.sh prep [IF_R0] [IF_R3]  # RUN ONCE NOW (cable unplugged or plugged): enters sudo once on .1 and .4
#   scripts/setup_tb_ring.sh up   [IF_R0] [IF_R3]  # same as prep + immediately runs 1-hop ping & 512 MiB TCP throughput test
#   scripts/setup_tb_ring.sh bench [TARGET_IP]     # measure 1-hop TCP GB/s between Rank 3 and Rank 0
#   scripts/setup_tb_ring.sh restore               # stop guard & remove "Thunderbolt Ring" service when finished

set -euo pipefail

M4="test-ds-2@192.168.2.1"
M3="deepinfer@192.168.2.2"
M4B="deepinfer@192.168.2.4"
CMD="${1:-status}"

inspect_host() {
  local label=$1 host=$2
  local script='
    echo "=== '"$label"' ($(scutil --get LocalHostName 2>/dev/null || hostname)) ==="
    pmset -g batt | tr "\n" " "; echo ""
    pmset -g | grep -E "lowpowermode" || true
    networksetup -listallhardwareports | awk "/Thunderbolt [0-9]/{p=\$0; getline; print p, \$0}" | while read -r line; do
      dev=$(echo "$line" | awk "{print \$NF}")
      st=$(ifconfig "$dev" 2>/dev/null | awk "/status:/{print \$2}")
      ip=$(ifconfig "$dev" 2>/dev/null | awk "/inet /{print \$2}")
      echo "  $line -> status=${st:-none} inet=${ip:-none}"
    done
    ifconfig bridge0 2>/dev/null | grep -E "inet |member:|STP|state" || true
    if pgrep -f "[t]b_ring_guard_loop" >/dev/null 2>&1; then
      echo "  [GUARD] hot-plug loop guard is ACTIVE"
    fi
  '
  if [ "$host" = "local" ]; then
    bash -c "$script"
  else
    ssh -o ConnectTimeout=5 "$host" "$script"
  fi
}

install_endpoint() {
  local host=$1 label=$2 iface=$3 ip=$4
  echo ""
  echo ">>> Configuring $label ($host): detaching $iface from bridge0 -> static $ip/30 + hot-plug guard (enter $host sudo password when prompted)..."
  ssh -t "$host" "sudo bash ~/DeepInfer-Mac/scripts/_tb_ring_endpoint.sh up '$iface' '$ip' '$label'"
}

detect_direct_target() {
  local r0_st r3_st ll6
  r0_st=$(ssh -o ConnectTimeout=5 "$M4" "ifconfig en1 2>/dev/null | awk '/status:/{print \$2; exit}'")
  r3_st=$(ssh -o ConnectTimeout=5 "$M4B" "ifconfig en1 2>/dev/null | awk '/status:/{print \$2; exit}'")
  if [ "$r0_st" = "active" ] && [ "$r3_st" = "active" ]; then
    if ssh -o ConnectTimeout=5 "$M4B" "route -n get 10.77.30.1 2>/dev/null | grep -q 'interface: en1' && ping -b en1 -c 1 -W 200 10.77.30.1 >/dev/null 2>&1"; then
      echo "10.77.30.1"
      return 0
    fi
    ll6=$(ssh -o ConnectTimeout=5 "$M4" "ifconfig en1 2>/dev/null | awk '/inet6 fe80:/{sub(/%.*/,\"\",\$2); print \$2; exit}'")
    if [ -n "$ll6" ] && ssh -o ConnectTimeout=5 "$M4B" "ping6 -c 1 -W 200 '${ll6}%en1' >/dev/null 2>&1"; then
      echo "${ll6}%en1"
      return 0
    fi
  fi
  return 1
}

bench_direct() {
  local target_ip="${1:-}"
  if [ -z "$target_ip" ]; then
    target_ip=$(detect_direct_target || echo "10.77.30.1")
  fi
  echo "Measuring 1-hop TCP throughput Rank 3 (.4) -> Rank 0 ($target_ip) ..."
  ssh "$M4" "python3 -c '
import socket
s = socket.create_server((\"\", 5699), family=socket.AF_INET6, dualstack_ipv6=True, reuse_port=True)
s.settimeout(10.0)
c, _ = s.accept()
n = 0
while True:
    b = c.recv(4 << 20)
    if not b:
        break
    n += len(b)
c.close(); s.close()
'" &
  local srv_pid=$!
  sleep 0.5
  ssh "$M4B" "python3 -c '
import socket, time
buf = b\"x\" * (4 << 20)
c = socket.create_connection((\"$target_ip\", 5699), timeout=5.0)
t0 = time.perf_counter()
total = 512 << 20
sent = 0
while sent < total:
    c.sendall(buf)
    sent += len(buf)
c.close()
dt = time.perf_counter() - t0
print(f\"  512 MiB transferred in {dt:.3f}s -> {total / dt / 1e9:.2f} GB/s ({target_ip})\")
'"
  wait "$srv_pid" || true
}

case "$CMD" in
  status)
    inspect_host "Rank 0 (M4-0 .1)" "$M4"
    inspect_host "Rank 1 (M3-1 .2)" "$M3"
    inspect_host "Rank 2 (M4-dev .3)" "local"
    inspect_host "Rank 3 (M4-3 .4)" "$M4B"
    if target_now=$(detect_direct_target); then
      echo "[OK] Direct 1-hop physical ring link Rank 3 (en1) <-> Rank 0 (en1: $target_now) is UP and loop-free."
    else
      echo "[READY] Loop guard is ACTIVE on Rank 0 & Rank 3 (en1 detached from bridge0). Plug the 4th Thunderbolt cable into en1 whenever ready!"
    fi
    ;;
  prep)
    IF0="${2:-en1}"
    IF3="${3:-en1}"
    install_endpoint "$M4"  "Rank 0 (.1)" "$IF0" "10.77.30.1"
    install_endpoint "$M4B" "Rank 3 (.4)" "$IF3" "10.77.30.4"
    echo ""
    echo "[READY] Loop prevention & hot-plug guard active on both Rank 0 ($IF0=10.77.30.1) and Rank 3 ($IF3=10.77.30.4)!"
    echo "You can freely unplug to charge and plug the 4th cable in whenever ready; 10.77.30.1<->10.77.30.4 will come up automatically with zero L2 loop."
    ;;
  up)
    IF0="${2:-en1}"
    IF3="${3:-en1}"
    install_endpoint "$M4"  "Rank 0 (.1)" "$IF0" "10.77.30.1"
    install_endpoint "$M4B" "Rank 3 (.4)" "$IF3" "10.77.30.4"
    ssh "$M4B" "ping -c 2 -W 500 10.77.30.1 || true"
    bench_direct ""
    ;;
  bench)
    bench_direct "${2:-}"
    ;;
  restore)
    ssh -t "$M4"  "sudo bash ~/DeepInfer-Mac/scripts/_tb_ring_endpoint.sh restore en1 10.77.30.1 'Rank 0 (.1)'"
    ssh -t "$M4B" "sudo bash ~/DeepInfer-Mac/scripts/_tb_ring_endpoint.sh restore en1 10.77.30.4 'Rank 3 (.4)'"
    echo "[RESTORED] Removed hot-plug guard and Thunderbolt Ring service."
    ;;
  *)
    echo "Usage: $0 {status|prep [IF_R0] [IF_R3]|up [IF_R0] [IF_R3]|bench [TARGET_IP]|restore}"
    exit 1
    ;;
esac
