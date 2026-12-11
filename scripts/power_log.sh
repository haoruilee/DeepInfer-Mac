#!/bin/bash
# Battery telemetry every 5 s -> ~/runs/power.log:  epoch  percent  millivolts  milliamps  external(Yes/No)
# On battery, volts x amps is the whole machine's draw (SoC, SSD, display), which is what a
# tokens-per-joule figure needs. Start: nohup scripts/power_log.sh > /dev/null 2>&1 &
mkdir -p ~/runs
while true; do
  ioreg -rn AppleSmartBattery | awk -v t="$(date +%s)" '
    /"CurrentCapacity" =/ {p=$3} /"Voltage" =/ {v=$3} /"ExternalConnected" =/ {e=$3}
    /"InstantAmperage" =/ {a=$3; if (a > 9223372036854775807) a -= 18446744073709551616}
    END {print t, p, v, a, e}' >> ~/runs/power.log
  sleep 5
done
