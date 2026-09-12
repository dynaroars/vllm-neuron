#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Count how many times each HBM source region is read in one execution.

A decode step is bandwidth-bound, so the question "how many bytes does this
layer move" is close to the question "how fast is it". That makes re-reads
expensive in a way re-computation is not, and a re-read is invisible in every
aggregate: total bytes, transfer count and average transfer size all look
merely large rather than doubled.

This groups the profile's DMA instructions by the source region they read --
``src_table_offset_imm`` plus ``src_table_index`` out of the operand string --
and reports the multiplicity. A weight region should appear once per step. Two
means the step pays twice for it.

Measured on this model (2026-09-12): in the GDN decoder layer, 91 of 95
distinct source regions are read exactly twice, for 116.1 MB moved out of
58.1 MB of distinct bytes -- the GDN projection weights, read twice per step.

Usage::

  python tools/qwen3_5/check_weight_reread.py --profile gdn-b8-fixed
"""

from __future__ import annotations

import argparse
import collections
import re
from pathlib import Path

import pandas as pd

NE_DEFAULT = Path("~/.local/share/neuron-profile/profiles/global").expanduser()


def field(operands: str, key: str) -> str | None:
    m = re.search(rf"{key}=(\S+)", str(operands))
    return m.group(1) if m else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--data-path", type=Path, default=NE_DEFAULT)
    ap.add_argument("--min-bytes", type=float, default=1e5,
                    help="Ignore transfers below this size; the interest is in "
                         "weight-scale movement, not control traffic.")
    args = ap.parse_args()

    d = args.data_path / f"{args.profile}@latest"
    inst = pd.read_parquet(d / "Instruction.parquet")
    inst["hbm_read"] = inst.hbm_read_bytes.fillna(0)
    big = inst[inst.hbm_read >= args.min_bytes].copy()
    if big.empty:
        print(f"{args.profile}: no HBM reads at or above {args.min_bytes:.0f} B")
        return 0

    big["region"] = [
        (field(o, "src_table_offset_imm"), field(o, "src_table_index"))
        for o in big.operands
    ]
    # Transfers whose operand string carries no source offset cannot be told
    # apart, so counting them would collapse many distinct regions into one
    # key and report it as read a hundred times. They are dropped and reported
    # separately: an unparsed transfer is missing evidence, not a re-read.
    unparsed = big[big.region.map(lambda r: r[0] is None)]
    big = big[big.region.map(lambda r: r[0] is not None)]
    if big.empty:
        print(f"{args.profile}: no transfer carried a parseable source offset")
        return 0
    counts = collections.Counter(big.region)
    hist = dict(sorted(collections.Counter(counts.values()).items()))
    distinct_bytes = big.groupby("region").hbm_read.first().sum()
    moved = big.hbm_read.sum()

    print(f"=== {args.profile} ===")
    print(f"transfers >= {args.min_bytes / 1e3:.0f} KB   {len(big)} parsed, "
          f"{len(unparsed)} unparsed ({unparsed.hbm_read.sum() / 1e6:.1f} MB, excluded)")
    print(f"distinct source regions       {len(counts)}")
    print(f"reads per region (histogram)  {hist}")
    print(f"distinct bytes                {distinct_bytes / 1e6:8.1f} MB")
    print(f"bytes actually moved          {moved / 1e6:8.1f} MB")
    print(f"re-read amplification         {moved / distinct_bytes:8.2f}x")
    waste = moved - distinct_bytes
    if waste > 0:
        print(f"avoidable if read once        {waste / 1e6:8.1f} MB per layer per step")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
