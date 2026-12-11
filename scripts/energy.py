"""Energy of a run from the battery telemetry (scripts/power_log.sh) of the three Macs.

Usage: energy.py TAG     reads ~/runs/cold_index.txt for the run's start and end, each machine's
~/runs/power.log (M4 and M3 over ssh), and the run's logs for the token count.
Prints mean watts per machine, joules, and tokens per joule. Only meaningful on battery: with
the charger in, the battery current is not the machine's draw (the script says so).
"""

import json
import subprocess
import sys
from pathlib import Path

TAG = sys.argv[1]
HOSTS = {"M4": "test-ds-2@192.168.2.1", "M3": "deepinfer@192.168.2.2", "dev": None, "M4-2": "deepinfer@192.168.2.4"}
runs = Path.home() / "runs"
t0, t1 = next((int(a), int(b)) for tag, a, b in (ln.split() for ln in (runs / "cold_index.txt").read_text().splitlines()) if tag == TAG)


def read(host, path):
    if host is None:
        p = Path(path).expanduser()
        return p.read_text() if p.exists() else ""
    return subprocess.run(["ssh", "-o", "ConnectTimeout=5", host, f"cat {path} 2>/dev/null"], capture_output=True, text=True).stdout


tokens, ep_tokens, total_j, total_w = 0, 0, 0.0, 0.0
for r, (name, host) in enumerate(HOSTS.items()):
    log = read(host, f"~/runs/{TAG}_r{r}.log")
    for ln in log.splitlines():
        if ln.startswith("{"):
            d = json.loads(ln)
            tokens = max(tokens, d.get("tokens", 0))
            ep_tokens += d.get("tokens_this_rank", 0)
    rows = [ln.split() for ln in read(host, "~/runs/power.log").splitlines()]
    rows = [(int(t), int(p), int(v), int(a), e) for t, p, v, a, e in (x for x in rows if len(x) == 5) if t0 <= int(t) <= t1]
    if not log or not rows:
        continue
    watts = [-v * a / 1e6 for _, _, v, a, _ in rows]
    mean = sum(watts) / len(watts)
    plugged = any(e == "Yes" for *_, e in rows)
    print(f"{name}: {mean:5.1f} W mean ({min(watts):.1f}-{max(watts):.1f}), battery {rows[0][1]}% -> {rows[-1][1]}%"
          + ("   [charger connected: not the machine's draw]" if plugged else ""))
    total_w += mean
    total_j += mean * (t1 - t0)
tokens = tokens or ep_tokens
if tokens and total_j > 0:
    print(f"{TAG}: {tokens} tokens in {t1 - t0} s wall (load and prefill included), {total_w:.1f} W, {total_j / 1e3:.1f} kJ, "
          f"{tokens / total_j:.2f} tokens/J, {total_j / tokens:.2f} J/token")
else:
    print(f"{TAG}: tokens {tokens}, joules {total_j:.0f} (no token count in the logs, or no telemetry in the window)")
