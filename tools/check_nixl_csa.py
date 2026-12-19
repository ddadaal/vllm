# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check equal-TP, equal-block-size CSA pull traces (one run per directory).

Set kv_connector_extra_config.csa_audit_dir to a private, writable directory
on each side. Copy rank-*.jsonl from P and D into separate directories. Run
python tools/check_nixl_csa.py P D --tp 8 --bytes <NIXL byte counter delta>.
Only pages actually requested by a READ are compared (P may have a prefix).
Debug traces can reveal repeated cache content; remove after use.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load(path, phases):
    pages = {}
    reads = []
    with path.open() as f:
        for line in f:
            x = json.loads(line)
            phase = x["phase"]
            if phase == "READ" and phases == "CD":
                reads.append(x)
                continue
            if phase not in phases:
                raise ValueError(f"Unknown phase {phase} in {path}")
            for block, digest in zip(x["ids"], x["hashes"], strict=True):
                key = (x["request"], phase, x["group"], x["region"], block)
                if key in pages or len(digest) != 64 or x["width"] <= 0:
                    raise ValueError(f"Duplicate or malformed record: {key}")
                pages[key] = (x["width"], digest)
    return pages, reads


def check(producer, consumer, tp):
    totals = Counter()
    requests = defaultdict(Counter)
    groups = defaultdict(Counter)
    examples = []
    expected = None
    for rank in range(tp):
        name = f"rank-{rank}.jsonl"
        p, _ = load(producer / name, "AB")
        d, reads = load(consumer / name, "CD")
        seen = set()
        for x in reads:
            pid, did = x["producer"], x["request"]
            if x["by_region"] or x["ratio"] != 1 or rank != x["rank"]:
                raise ValueError(
                    "Requires matching TP ranks, group plans and block sizes"
                )
            if (pid, did) in seen:
                raise ValueError("Multiple reads per rank and request are unsupported")
            seen.add((pid, did))
            n = 0
            for g, src, dst in x["pairs"]:
                ids = zip(x["src"][g], x["dst"][g], strict=True)
                for pos, (i, j) in enumerate(ids):
                    n += 1
                    ab = [p[pid, phase, g, src, i] for phase in "AB"]
                    cd = [d[did, phase, g, dst, j] for phase in "CD"]
                    values = ab + cd
                    size = values[0][0]
                    row = Counter(pages=1, bytes=size, remapped=int(i != j))
                    for step, pair in enumerate(("AB", "BC", "CD")):
                        if values[step] != values[step + 1]:
                            row[pair] += 1
                            if len(examples) < 10:
                                examples.append(
                                    (pid, did, rank, g, src, dst, pos, i, j, pair)
                                )
                    totals.update(row)
                    requests[pid].update(row)
                    groups[g].update(row)
            if n != x["count"] or not n:
                raise ValueError(f"READ coverage mismatch {n} != {x['count']}")
        if not seen or (expected is not None and seen != expected):
            raise ValueError(f"Missing or unmatched READs on rank {rank}")
        expected = seen
    return dict(totals=totals, requests=requests, groups=groups, examples=examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("producer", type=Path)
    parser.add_argument("consumer", type=Path)
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--bytes", type=int, required=True)
    args = parser.parse_args()
    result = check(args.producer, args.consumer, args.tp)
    print(json.dumps(result))
    stats = result["totals"]
    if (
        not stats["pages"]
        or stats["bytes"] != args.bytes
        or any(stats[k] for k in ("AB", "BC", "CD"))
    ):
        raise SystemExit(1)
