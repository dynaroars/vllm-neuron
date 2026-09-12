#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Decompose one layer NEFF into kernel work and surrounding work.

This answers the *second* gap in a three-tier comparison: between a complete
layer and the kernel that does its central computation. The layer contains more
than the kernel -- normalisations, projections, cache reads and writes, layout
changes -- and the point of this script is to say how much more, from a
measured profile rather than from reading the source.

**On attribution completeness.** ``bir_debug_info_source_location`` is baked
into the NEFF at compile time and survives only where the compiler kept the
framework's line. On a real layer roughly half the instruction time comes back
NULL -- overwhelmingly ``MATMUL``/``LDWEIGHTS`` pairs whose framework origin
was lost in lowering. Dropping those would understate exactly the operations
that matter, so this script reports two columns:

* ``direct_us`` -- instructions whose own row carries a source location. No
  inference of any kind.
* ``assigned_us`` -- direct, plus unattributed instructions assigned to the
  temporally nearest attributed instruction **on the same engine**. This is an
  inference and is labelled as one; the ``unattributed_frac`` line says how
  much of the total it rests on.

Read the two together. Where they tell the same story the decomposition is
safe; where they disagree, only ``direct_us`` is evidence.

Wall-clock per engine comes from ``ActiveTime`` (interval-merged), never from
summing ``Instruction.duration_ns``: instructions overlap both within an engine
and across engines, so a sum of durations is not a duration.

Usage::

  python tools/qwen3_5/attribute_layer_profile.py --profile gdn-b8-fixed
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

NE_DEFAULT = Path("~/.local/share/neuron-profile/profiles/global").expanduser()

# Which bucket a source location belongs to. Order matters: first match wins.
# "kernel" is code that exists to be a kernel -- nkilib, and this repo's own
# NKI dispatchers. Everything else in the model package is the surrounding
# implementation the layer needs in order to call one.
BUCKETS = (
    ("nkilib kernel", re.compile(r"/nkilib/")),
    ("repo NKI kernel", re.compile(r"/nki_\w+\.py")),
    ("GDN torch core", re.compile(r"gated_deltanet\.py:(2[6-9]\d|3[0-3]\d)$")),
    ("GDN projections", re.compile(r"gated_deltanet\.py:(53[0-9]|59\d|6[0-6]\d)$")),
    ("GDN state cache", re.compile(r"gated_deltanet\.py:(7[0-9]\d|8\d\d)$")),
    ("GDN other", re.compile(r"gated_deltanet\.py")),
    ("attention/norm", re.compile(r"attention\.py")),
    ("model other", re.compile(r"/vllm_neuron/")),
)


def bucket_of(src: str) -> str:
    if not isinstance(src, str):
        return "unattributed"
    for name, pat in BUCKETS:
        if pat.search(src):
            return name
    return "other"


def merged_active_ms(df: pd.DataFrame) -> float:
    """Union of [start, end) intervals, in milliseconds.

    Summing durations double-counts overlap; this does not.
    """
    if df.empty:
        return 0.0
    iv = df[["start_ts", "end_ts"]].to_numpy()
    iv = iv[np.argsort(iv[:, 0])]
    total, cur_s, cur_e = 0, iv[0, 0], iv[0, 1]
    for s, e in iv[1:]:
        if s > cur_e:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return (total + cur_e - cur_s) / 1e6


def assign_unattributed(inst: pd.DataFrame) -> pd.Series:
    """Nearest attributed instruction on the same engine, by start time.

    An explicitly inferential step: an unattributed instruction takes the
    bucket of whichever attributed instruction on its engine starts closest to
    it in time. It is the right shape of guess -- the compiler emits an
    operation's instructions contiguously -- but it is still a guess.
    """
    out = inst["bucket"].copy()
    opaque = ("unattributed", "PE transpose (caller unknown)")
    for engine, grp in inst.groupby("engine"):
        # Transposes are not anchors either: they have no framework origin, so
        # assigning a neighbour to them would name nothing.
        known = grp[~grp.bucket.isin(opaque)].sort_values("start_ts")
        unknown = grp[grp.bucket == "unattributed"]
        if known.empty or unknown.empty:
            continue
        if len(known) == 1:
            out.loc[unknown.index] = known.bucket.values[0]
            continue
        idx = np.searchsorted(known.start_ts.values, unknown.start_ts.values)
        idx = np.clip(idx, 1, len(known) - 1)
        left, right = known.start_ts.values[idx - 1], known.start_ts.values[idx]
        pick = np.where(
            np.abs(unknown.start_ts.values - left)
            <= np.abs(right - unknown.start_ts.values),
            idx - 1,
            idx,
        )
        out.loc[unknown.index] = known.bucket.values[pick]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", required=True, help="neuron-explorer display name")
    ap.add_argument("--data-path", type=Path, default=NE_DEFAULT)
    ap.add_argument("--top-lines", type=int, default=20)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()

    d = args.data_path / f"{args.profile}@latest"
    inst = pd.read_parquet(d / "Instruction.parquet")
    summary = pd.read_parquet(d / "Summary.parquet").iloc[0]
    active = pd.read_parquet(d / "ActiveTime.parquet")

    inst["bucket"] = inst.bir_debug_info_source_location.map(bucket_of)

    # Tensor-engine transposes are held out of the temporal assignment and
    # given their own line. They carry no framework attribution at all, and on
    # a decode layer they are large enough (90% of all tensor-engine FLOPs) to
    # dominate whichever bucket they were assigned to -- which would look like
    # evidence that that bucket transposes, when the profile says only that
    # the transposes ran nearby. Keeping them separate makes the honest claim:
    # they exist and they are big, and this profile does not name their caller.
    is_tr = inst.adjusted_flops_transpose.fillna(0) > 0
    inst.loc[is_tr & (inst.bucket == "unattributed"), "bucket"] = "PE transpose (caller unknown)"
    inst["assigned"] = assign_unattributed(inst)
    inst.loc[inst.bucket == "PE transpose (caller unknown)", "assigned"] = (
        "PE transpose (caller unknown)"
    )

    total_ms = float(summary.total_time) * 1e3
    un_frac = float(
        inst.loc[inst.bucket == "unattributed", "duration_ns"].sum()
        / inst.duration_ns.sum()
    )

    # The hardware ceiling this NEFF ran against, derived from the profile's
    # own numbers rather than asserted: achieved bandwidth divided by the
    # reported utilisation is the peak the tool measured against. On this host
    # it comes out at 722 GB/s per core, 2.89 TB/s across four -- which is
    # Trainium2's published HBM bandwidth, so the derivation is checkable.
    achieved_bw = (summary.hbm_read_bytes + summary.hbm_write_bytes) / summary.total_time
    peak_bw = achieved_bw / summary.mbu_estimated_percent
    peak_flops = peak_bw * summary.peak_flops_bandwidth_ratio

    rows = []
    for b in sorted(set(inst.assigned)):
        direct = inst[inst.bucket == b]
        asg = inst[inst.assigned == b]
        hbm = float(asg.hbm_read_bytes.fillna(0).sum() + asg.hbm_write_bytes.fillna(0).sum())
        flops = float(asg.adjusted_flops.fillna(0).sum())
        transp = float(asg.adjusted_flops_transpose.fillna(0).sum())
        wall = merged_active_ms(asg)
        rows.append(
            {
                "bucket": b,
                "direct_us": direct.duration_ns.sum() / 1e3,
                "assigned_us": asg.duration_ns.sum() / 1e3,
                "wallclock_ms": wall,
                "instructions": int(len(asg)),
                "hbm_MB": hbm / 1e6,
                "GFLOP": flops / 1e9,
                "transpose_frac": transp / flops if flops else float("nan"),
                # Utilisation against the ceiling, over this bucket's own
                # active wall clock. Buckets overlap in time, so these are
                # per-bucket intensities, not shares of one budget.
                "MBU_%": 100 * hbm / (wall / 1e3) / peak_bw if wall else float("nan"),
                "MFU_%": 100 * flops / (wall / 1e3) / peak_flops if wall else float("nan"),
            }
        )
    table = pd.DataFrame(rows).sort_values("assigned_us", ascending=False)

    lines = (
        inst[inst.bucket != "unattributed"]
        .groupby("bir_debug_info_source_location")
        .agg(us=("duration_ns", lambda s: s.sum() / 1e3), n=("duration_ns", "size"))
        .sort_values("us", ascending=False)
        .head(args.top_lines)
    )
    lines.index = lines.index.str.replace(r".*/(?=[\w]+\.py)", "", regex=True)

    engines = (
        active.groupby("engine")
        .apply(lambda g: merged_active_ms(g), include_groups=False)
        .sort_values(ascending=False)
    )

    pd.set_option("display.width", 200)
    print(f"=== {args.profile} ===")
    print(f"total_time            {total_ms:.3f} ms   (wall clock, whole NEFF)")
    print(f"unattributed_frac     {un_frac:.3f}   of summed instruction time")
    print(f"\n--- engine active time (interval-merged wall clock) ---")
    print(engines.to_string(float_format=lambda v: f"{v:.3f} ms"))
    print(f"\n--- decomposition ---")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(f"\n--- top attributed source lines ---")
    print(lines.to_string(float_format=lambda v: f"{v:.1f}"))
    print(f"\n--- hardware ceiling (derived from this profile) ---")
    print(f"  achieved HBM bandwidth   {achieved_bw / 1e9:8.1f} GB/s")
    print(f"  peak HBM bandwidth       {peak_bw / 1e9:8.1f} GB/s per core"
          f"  ({4 * peak_bw / 1e12:.3f} TB/s over 4 cores)")
    print(f"  peak compute             {peak_flops / 1e12:8.1f} TFLOP/s per core")
    tf = summary.adjusted_transpose_flops / summary.adjusted_hardware_flops
    print(f"  transposes               {100 * tf:8.1f} % of all tensor-engine FLOPs")
    print(f"  useful (non-transpose)   "
          f"{(summary.adjusted_hardware_flops - summary.adjusted_transpose_flops) / 1e9:8.3f} GFLOP")

    print(f"\n--- roofline position (from Summary) ---")
    for k in (
        "mbu_estimated_percent",
        "mfu_estimated_percent",
        "mfu_max_achievable_estimated_percent",
        "hfu_estimated_percent",
        "mm_arithmetic_intensity",
        "peak_flops_bandwidth_ratio",
        "dma_transfer_count",
        "dma_transfer_average_bytes",
        "hbm_read_bytes",
        "hbm_write_bytes",
        "spill_reload_bytes",
    ):
        print(f"  {k:<38} {summary[k]}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "profile": args.profile,
                    "total_time_ms": total_ms,
                    "unattributed_frac": un_frac,
                    "engine_active_ms": engines.to_dict(),
                    "decomposition": table.to_dict("records"),
                    "top_lines": lines.us.to_dict(),
                    "summary": {k: float(summary[k]) for k in summary.index
                                if isinstance(summary[k], (int, float, np.floating))},
                },
                indent=2,
            )
            + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
