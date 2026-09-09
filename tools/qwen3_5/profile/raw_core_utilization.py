"""Dump raw per-runtime, per-core utilisation for a few steady-decode samples.

Mean 22-25% with max ~100% has two very different explanations: four cores each
busy ~22% of the time, or one core busy ~90% and three idle. Those imply
opposite conclusions about whether TP is parallelising at all, so read the raw
values rather than a summary statistic.
"""

import json
import sys

path = sys.argv[1]
shown = 0
for line in open(path):
    line = line.strip()
    if not line.startswith("{"):
        continue
    try:
        d = json.loads(line)
    except Exception:
        continue
    rts = d.get("neuron_runtime_data", [])
    per_rt = []
    total_completed = 0
    for rt in rts:
        rep = rt.get("report", {})
        ex = rep.get("execution_stats", {})
        total_completed += ex.get("execution_summary", {}).get("completed", 0) or 0
        ncc = rep.get("neuroncore_counters") or {}
        cores = ncc.get("neuroncores_in_use") or {}
        per_rt.append({
            "pid": rt.get("pid"),
            "cores": {cid: round(c.get("neuroncore_utilization", -1), 2)
                      for cid, c in cores.items() if isinstance(c, dict)},
        })
    if total_completed == 0:
        continue
    shown += 1
    print(f"--- sample (completed across runtimes = {total_completed}) ---")
    for r in per_rt:
        print(f"   pid={r['pid']} cores={r['cores']}")
    if shown >= 4:
        break
