#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fit per-layer marginal cost from a stack-depth ladder, and report tier 1.

A probe's latency is not proportional to its depth. Building the inputs,
dispatching to four ranks, collecting four results and synchronising costs the
same amount whether the NEFF holds 4 layers or 64, so a 4-layer probe divided
by 4 overstates a layer badly. Fitting

    latency(L) = fixed + per_layer * L

across several depths separates the two, and only the slope is a layer cost.

The fit is also the instrument for the **full model -> layers** gap: with
``per_layer`` measured, ``64 * per_layer`` is what 64 layers of arithmetic
cost, and everything a serving step spends beyond that (plus the embedding and
head, measured separately) is integration -- scheduling, memory placement,
inter-layer copies and synchronisation.

Usage::

  python tools/qwen3_5/fit_depth_ladder.py --dir /mnt/s3/fs2/data/qwen38-tier1-depth
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(d: Path, tag: str) -> dict | None:
    f = d / tag / "result.json"
    if not f.exists():
        return None
    return json.loads(f.read_text())


def fit(points: list[tuple[int, float]]) -> tuple[float, float, float]:
    """Least squares latency = fixed + per_layer * L. Returns (fixed, per, r2)."""
    L = np.array([p[0] for p in points], dtype=float)
    y = np.array([p[1] for p in points], dtype=float)
    A = np.vstack([np.ones_like(L), L]).T
    (fixed, per), *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = fixed + per * L
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return float(fixed), float(per), 1.0 - ss_res / ss_tot if ss_tot else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=Path("/mnt/s3/fs2/data/qwen38-tier1-depth"))
    ap.add_argument("--depths", type=int, nargs="+", default=[4, 16, 32, 64])
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()

    out: dict = {"fits": {}, "outside_layers": {}}
    for batch in (1, 8):
        pts = []
        for L in args.depths:
            r = load(args.dir, f"stack{L}-b{batch}")
            if r:
                pts.append((L, r["median_ms"]))
        if len(pts) < 2:
            print(f"batch {batch}: only {len(pts)} depth(s), no fit yet")
            continue
        fixed, per, r2 = fit(pts)
        out["fits"][batch] = {
            "points": pts, "fixed_ms": fixed, "per_layer_ms": per,
            "r2": r2, "layers64_ms": 64 * per,
        }
        print(f"\n=== batch {batch} ===")
        for L, y in pts:
            print(f"  L={L:<3d} median {y:8.3f} ms   (naive /L = {y / L:6.3f})")
        print(f"  fit: fixed {fixed:.3f} ms + {per:.4f} ms/layer   R^2={r2:.5f}")
        print(f"  64 layers of marginal cost: {64 * per:.3f} ms")
        if pts:
            shallow = pts[0]
            print(f"  naive {shallow[0]}-layer extrapolation would say "
                  f"{shallow[1] / shallow[0] * 64:.3f} ms "
                  f"({shallow[1] / shallow[0] * 64 / (64 * per):.2f}x the fit)")

    for batch in (1, 8):
        # Prefer the reduced head probe when it exists: the unreduced one also
        # times shipping [batch, 248320] logits from four ranks back through
        # the executor, which is the head's cost many times over.
        ht = (load(args.dir, f"headtail-reduced-b{batch}")
              or load(args.dir, f"headtail-b{batch}"))
        dh = load(args.dir, f"decoderhead64-b{batch}")
        s64 = load(args.dir, f"stack64-b{batch}")
        e = {}
        if dh and s64:
            e["norm_plus_lm_head_ms"] = dh["median_ms"] - s64["median_ms"]
        if ht and dh and s64:
            # head-tail is embedding + norm + lm_head; subtracting the
            # norm+head estimate leaves the embedding.
            e["embedding_ms"] = ht["median_ms"] - e.get("norm_plus_lm_head_ms", 0.0)
            e["head_tail_total_ms"] = ht["median_ms"]
        if dh:
            e["decoder_head64_ms"] = dh["median_ms"]
        if s64:
            e["stack64_ms"] = s64["median_ms"]
        if e:
            out["outside_layers"][batch] = e
            print(f"\n=== batch {batch}: work outside the layers ===")
            for k, v in e.items():
                print(f"  {k:<26} {v:8.3f} ms")
            # A head probe that returns full logits also times shipping them
            # back through the executor -- ~32 MB per call at batch 8 against
            # 4 MB at batch 1 -- which swamps the head and can drive derived
            # quantities negative. Say so rather than printing an impossible
            # number as though it were a measurement.
            if e.get("embedding_ms", 0.0) < 0:
                print("  !! embedding_ms is negative, so these head probes are "
                      "not measuring the head.\n     Re-run the head-tail and "
                      "decoder-head probes with --reduce-output.")
            for k in ("decoder_head64_ms", "head_tail_total_ms"):
                if e.get(k, 0.0) > 100:
                    print(f"  !! {k} exceeds a whole serving step; same cause, "
                          f"same fix (--reduce-output).")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
