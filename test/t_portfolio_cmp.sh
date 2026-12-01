#!/bin/bash
# Every portfolio setup on a board, CPU and GPU-guided: rounds, time, vias, length, unrouted.
#   test/t_portfolio_cmp.sh v3 [JOBS]      (CPU setups JOBS at a time; GPU setups one at a time)
b=${1:-v3}; jobs=${2:-8}
cd "$(dirname "$0")/.."
setups="8,2.5 8,1.5 11,2.5 6,2.5 10,1.5 13,2.5 7,1.5 15,2.5 9,2.0 12,1.5 5,2.0 8,1.0"
for s in $setups; do echo "$s"; done | xargs -P "$jobs" -I{} sh -c '.venv/bin/python test/t_golden.py '"$b"' --setup {} --tag pf-cpu-{} > /dev/null 2>&1'
for s in $setups; do .venv/bin/python test/t_golden.py "$b" --setup "$s" --gpu --tag "pf-gpu-$s" > /dev/null 2>&1; done
.venv/bin/python - "$b" <<'PY'
import json, sys
setups = "8,2.5 8,1.5 11,2.5 6,2.5 10,1.5 13,2.5 7,1.5 15,2.5 9,2.0 12,1.5 5,2.0 8,1.0".split()
print("%-8s | %-34s | %-34s" % ("setup", "CPU: rounds  time  vias  length unr", "GPU: rounds  time  vias  length unr"))
tot = {"cpu": [], "gpu": []}
for s in setups:
    row = []
    for k in ("cpu", "gpu"):
        try:
            r = json.load(open("test/out/pf-%s-%s.json" % (k, s)))["summary"]
            row.append("%6d %6.1f %5d %7.1f %3d" % (r["rounds"], r["t_run"], r["vias"], r["length"], r["unrouted"]))
            tot[k].append(r)
        except Exception as e:
            row.append("failed: %s" % e)
    print("%-8s | %-34s | %-34s" % (s, row[0], row[1]))
for k in ("cpu", "gpu"):
    R = tot[k]
    if R:
        full = [r for r in R if r["unrouted"] == 0]
        print("%s: fully routed %d/%d; time median %.1f s, sum %.0f s; rounds median %d; best vias %s"
              % (k, len(full), len(R), sorted(r["t_run"] for r in R)[len(R) // 2], sum(r["t_run"] for r in R),
                 sorted(r["rounds"] for r in R)[len(R) // 2], min((r["vias"] for r in full), default="-")))
PY
