"""Summarise a neuron-monitor JSON-lines stream.

Reads neuron-monitor output on stdin and reports, per sample, the runtime's
own view of device execution: how many model executions completed, the NRT
device_latency vs total_latency, and per-core utilisation. This is the
cheapest way to split an inter-token interval into device-busy and
everything-else without perturbing the workload the way a full NTFF capture
does.
"""

import json
import sys

samples = []
for line in sys.stdin:
    line = line.strip()
    if not line.startswith("{"):
        continue
    try:
        d = json.loads(line)
    except Exception:
        continue
    for rt in d.get("neuron_runtime_data", []):
        rep = rt.get("report", {})
        ex = rep.get("execution_stats", {})
        lat = ex.get("latency_stats") or {}
        ncc = rep.get("neuroncore_counters") or {}
        cores = ncc.get("neuroncores_in_use") or {}
        utils = {}
        for cid, c in cores.items():
            if isinstance(c, dict):
                u = c.get("neuroncore_utilization")
                if u is not None:
                    utils[cid] = u
        samples.append({
            "completed": ex.get("execution_summary", {}).get("completed", 0),
            "device_latency": lat.get("device_latency"),
            "total_latency": lat.get("total_latency"),
            "utils": utils,
        })

if not samples:
    print("no samples parsed")
    sys.exit()

active = [s for s in samples if s["completed"]]
print(f"samples={len(samples)}  active(with completions)={len(active)}")

tot_exec = sum(s["completed"] for s in samples)
print(f"total completed executions: {tot_exec}")


def stat(key):
    vals = [s[key] for s in active if isinstance(s[key], (int, float))]
    if not vals:
        # latency may be a dict of percentiles
        dicts = [s[key] for s in active if isinstance(s[key], dict)]
        if dicts:
            print(f"{key}: dict sample -> {json.dumps(dicts[0])[:300]}")
        else:
            print(f"{key}: none reported")
        return
    vals.sort()
    print(f"{key}: n={len(vals)} mean={sum(vals)/len(vals):.6f} "
          f"p50={vals[len(vals)//2]:.6f} max={vals[-1]:.6f}")


stat("device_latency")
stat("total_latency")

allu = {}
for s in active:
    for cid, u in s["utils"].items():
        allu.setdefault(cid, []).append(u)
for cid in sorted(allu):
    v = allu[cid]
    print(f"core {cid}: utilisation mean={sum(v)/len(v):.2f}% "
          f"max={max(v):.2f}%  (n={len(v)})")
