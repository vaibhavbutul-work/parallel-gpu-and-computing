# scripts/ebag.py
# Shared helpers: text -> tokens -> hashes, and the .bag file format read by embedding_bag.cu.
# The dashboard uses the same functions, so typed text lands on the same rows as the dataset.
import re
import zlib

import numpy as np

WORD = re.compile(r"[a-z]+")
TABLE_SIZES = (10_000_000, 20_000_000, 40_000_000)


def pair_hash(a, b):
    """Hash of a word pair from the two word hashes (order matters). Works on uint32 arrays."""
    a = np.asarray(a, dtype=np.uint64)
    b = np.asarray(b, dtype=np.uint64)
    h = (a * np.uint64(0x9E3779B1) + b * np.uint64(0x85EBCA77) + np.uint64(0x165667B1)) & np.uint64(0xFFFFFFFF)
    h ^= h >> np.uint64(15)
    h = (h * np.uint64(0xC2B2AE3D)) & np.uint64(0xFFFFFFFF)
    h ^= h >> np.uint64(13)
    return h.astype(np.uint32)


def text_tokens(text):
    """[(token, hash)] for typed text: all words first, then all neighbouring word pairs."""
    words = WORD.findall(text.lower())
    if not words:
        return []
    hw = np.array([zlib.crc32(w.encode()) for w in words], dtype=np.uint32)
    out = list(zip(words, hw.tolist()))
    if len(words) > 1:
        pairs = pair_hash(hw[:-1], hw[1:]).tolist()
        out += [(f"{a} {b}", h) for a, b, h in zip(words, words[1:], pairs)]
    return out


def write_bag(path, parts):
    """parts: list of (hashes uint32[], bag lengths int64[]). Returns a stats dict."""
    lens = np.concatenate([p[1] for p in parts]).astype(np.int64)
    off = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=off[1:])
    with open(path, "wb") as f:
        f.write(b"EBAG0001")
        np.array([len(lens), off[-1]], dtype=np.int64).tofile(f)
        off.tofile(f)
        for h, _ in parts:
            h.astype(np.uint32).tofile(f)
    stats = {"bags": int(len(lens)), "indices": int(off[-1]), "min_len": int(lens.min()),
             "mean_len": round(float(lens.mean()), 2), "median_len": float(np.median(lens)),
             "max_len": int(lens.max()), "rows_used": {}}
    for V in TABLE_SIZES:                       # how much of each table the whole dataset uses
        seen = np.zeros(V, dtype=bool)
        for h, _ in parts:
            seen[h % np.uint32(V)] = True
        stats["rows_used"][str(V)] = int(seen.sum())
    return stats
