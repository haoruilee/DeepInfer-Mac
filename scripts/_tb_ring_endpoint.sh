#!/bin/bash
# Root-side endpoint helper invoked via `sudo` by `scripts/setup_tb_ring.sh`.
# Detaches the dedicated ring Thunderbolt interface (e.g., en1) from macOS's auto-managed
# `bridge0`, assigns its static /30 IP, and keeps a lightweight hot-plug guard active so
# macOS `configd` (`__AUTO__ = thunderbolt-bridge`) never re-attaches `en1` to `bridge0`
# when the 4th Thunderbolt cable is unplugged for charging and hot-plugged for sprints.

set -euo pipefail

MODE="${1:-up}"
IFACE="${2:-en1}"
IP="${3:-10.77.30.1}"
LABEL="${4:-endpoint}"

if [ "$MODE" = "restore" ]; then
  REJOIN_BRIDGE=1
  if [ "${TB_RING_NO_BRIDGE:-0}" = "1" ]; then
    REJOIN_BRIDGE=0
  fi
  for arg in "$@"; do
    if [ "$arg" = "--no-bridge" ]; then
      REJOIN_BRIDGE=0
    fi
  done
  pkill -f "[t]b_ring_guard_loop" 2>/dev/null || true
  rm -f /tmp/tb_ring_guard_loop.sh /tmp/tb_ring_guard.log
  networksetup -removenetworkservice "Thunderbolt Ring" 2>/dev/null || true
  # On macOS 26, removing the network service leaves a residual L3/IP binding on
  # $IFACE, causing `ifconfig bridge0 addm $IFACE` to fail with ENOTSUP.
  ipconfig set "$IFACE" NONE 2>/dev/null || true
  ifconfig "$IFACE" down 2>/dev/null || true
  cur_ip=$(ifconfig "$IFACE" 2>/dev/null | awk '/inet /{print $2; exit}')
  if [ -n "${cur_ip:-}" ]; then
    ifconfig "$IFACE" -alias "$cur_ip" 2>/dev/null || true
  fi
  if [ "$REJOIN_BRIDGE" = "1" ]; then
    ifconfig bridge0 addm "$IFACE" 2>/dev/null || true
    ifconfig "$IFACE" up 2>/dev/null || true
    echo "  [$LABEL] Restored default Thunderbolt configuration ($IFACE rejoined bridge0)."
  else
    # Leave $IFACE detached/down (e.g. as a loop-break in a 4-cable ring).
    echo "  [$LABEL] Cleared Thunderbolt Ring on $IFACE (left detached from bridge0; --no-bridge)."
  fi
  exit 0
fi

pkill -f "[t]b_ring_guard_loop" 2>/dev/null || true

PORT_NAME=$(networksetup -listallhardwareports | awk -v d="$IFACE" '/Hardware Port:/{p=substr($0,16)} $2==d{print p; exit}')
if [ -n "$PORT_NAME" ]; then
  networksetup -createnetworkservice "Thunderbolt Ring" "$PORT_NAME" 2>/dev/null || true
  networksetup -setmanual "Thunderbolt Ring" "$IP" 255.255.255.0 "" 2>/dev/null || true
  networksetup -setv6LinkLocal "Thunderbolt Ring" 2>/dev/null || true
fi

ifconfig bridge0 deletem "$IFACE" 2>/dev/null || true
ifconfig "$IFACE" inet "$IP" netmask 255.255.255.0 up

cat > /tmp/tb_ring_guard_loop.sh <<'EOF'
#!/bin/bash
IFACE="$1"
IP="$2"
while true; do
  if ifconfig bridge0 2>/dev/null | grep -Eq "member: ${IFACE}([[:space:]]|$)"; then
    ifconfig bridge0 deletem "$IFACE" 2>/dev/null || true
  fi
  cur_ip=$(ifconfig "$IFACE" 2>/dev/null | awk '/inet /{print $2; exit}')
  if [ "$cur_ip" != "$IP" ]; then
    ifconfig "$IFACE" inet "$IP" netmask 255.255.255.0 up 2>/dev/null || true
  fi
  sleep 1
done
EOF
chmod +x /tmp/tb_ring_guard_loop.sh
nohup /tmp/tb_ring_guard_loop.sh "$IFACE" "$IP" >/tmp/tb_ring_guard.log 2>&1 </dev/null &
sleep 0.3

echo "  [$LABEL] bridge0 status (only active chain port should remain):"
ifconfig bridge0 | grep -E "inet |member:" || true
echo "  [$LABEL] $IFACE dedicated 1-hop ring interface:"
ifconfig "$IFACE" | grep -E "status:|inet " || true
