# scripts/prepare_criteo.py
# Real dataset: Criteo display ads (train.txt) -> data/criteo.bag
#   python scripts\prepare_criteo.py <path to train.txt> [max_rows]
# One ad = one bag of exactly 26 indices (its 26 categorical columns).
# Get train.txt from Criteo yourself: its terms must be accepted by the person downloading it.
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ebag import pair_hash, write_bag

OUT = "data/criteo.bag"
CATS = 26
CHUNK = 64 * 1024 * 1024
COLS = np.arange(1, CATS + 1, dtype=np.uint32)


def work(job):
    path, a, b = job
    vals = []
    with open(path, "rb") as f:
        f.seek(a)
        for line in f.read(b - a).splitlines():
            p = line.split(b"\t")
            if len(p) == 40:                                  # label + 13 numbers + 26 categories
                vals += [int(x, 16) if x else 0 for x in p[14:]]
    v = np.array(vals, dtype=np.uint32)
    n = len(v) // CATS
    return pair_hash(np.tile(COLS, n), v), np.full(n, CATS, dtype=np.int64)   # column + value


def chunks(path, limit):
    size, cuts = min(os.path.getsize(path), limit), [0]
    with open(path, "rb") as f:
        while cuts[-1] < size:
            f.seek(min(cuts[-1] + CHUNK, size))
            f.readline()
            cuts.append(f.tell())
    return [(path, a, b) for a, b in zip(cuts, cuts[1:])]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python scripts\\prepare_criteo.py <train.txt> [max_rows]")
    max_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 10_000_000
    t0 = time.time()
    os.makedirs("data", exist_ok=True)
    parts, rows = [], 0
    jobs = chunks(sys.argv[1], max_rows * 400)                # a row is about 240 bytes
    with ProcessPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 2) // 2))) as ex:
        for h, n in ex.map(work, jobs):
            keep = min(len(n), max_rows - rows)
            if keep > 0:
                parts.append((h[:keep * CATS], n[:keep]))
                rows += keep
    if not rows:
        sys.exit("No valid rows found: expected 40 tab-separated columns.")
    stats = write_bag(OUT, parts)
    stats["source"] = "Criteo display advertising, first %d rows" % rows
    json.dump(stats, open("data/criteo.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))
    print(f"Saved {OUT} in {time.time() - t0:.0f} s")
