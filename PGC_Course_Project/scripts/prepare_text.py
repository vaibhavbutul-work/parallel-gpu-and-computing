# scripts/prepare_text.py
# Alphabetical dataset: Wikipedia text (enwik9) -> data/text.bag
#   python scripts\prepare_text.py
# One sentence = one bag. Its indices are its words plus its neighbouring word pairs.
import html
import json
import os
import re
import sys
import time
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ebag import WORD, pair_hash, write_bag

ZIP = "data/raw/enwik9.zip"
RAW = "data/raw/enwik9"
OUT = "data/text.bag"
MIN_WORDS, MAX_WORDS = 3, 128      # skip fragments; cut very long "sentences" (lists, tables)
CHUNK = 32 * 1024 * 1024

TEXT = re.compile(r"<text[^>]*>(.*?)</text>", re.S)
MARKUP = [
    (re.compile(r"<!--.*?-->|<ref[^>/]*/>|<ref.*?</ref>|<math>.*?</math>", re.S), " "),
    (re.compile(r"\{\{[^{}]*\}\}"), " "),
    (re.compile(r"\{\|.*?\|\}", re.S), " "),
    (re.compile(r"<[^>]*>"), " "),
    (re.compile(r"\[\[(?:image|file|category|[a-z\-]{2,12}):[^\]]*\]\]", re.I), " "),
    (re.compile(r"\[\[[^\]|]*\|([^\]]*)\]\]"), r"\1"),
    (re.compile(r"\[?https?://\S*"), " "),
    (re.compile(r"&[a-z]+;"), " "),
]
SENT = re.compile(r"[.!?]\s|\n")


def work(rng):
    with open(RAW, "rb") as f:
        f.seek(rng[0])
        raw = f.read(rng[1] - rng[0]).decode("utf-8", "ignore")
    cache, hashes, lens = {}, [], []
    for m in TEXT.finditer(raw):
        t = html.unescape(m.group(1))
        if t[:9].lower() == "#redirect":
            continue
        for rx, sub in MARKUP:
            t = rx.sub(sub, t)
        for s in SENT.split(t.lower()):
            w = WORD.findall(s)[:MAX_WORDS]
            if len(w) < MIN_WORDS:
                continue
            for x in w:
                h = cache.get(x)
                if h is None:
                    h = cache[x] = zlib.crc32(x.encode())
                hashes.append(h)
            lens.append(len(w))
    # Per sentence: words first, then pairs (same order as ebag.text_tokens).
    hw = np.array(hashes, dtype=np.uint32)
    n = np.array(lens, dtype=np.int64)
    if len(n) == 0:
        return hw, n
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    out_start = 2 * start - np.arange(len(n))        # each earlier bag holds 2n-1 indices
    within = np.arange(len(hw)) - np.repeat(start, n)
    base = np.repeat(out_start, n)
    out = np.empty(int((2 * n - 1).sum()), dtype=np.uint32)
    out[base + within] = hw
    first = np.nonzero(within < np.repeat(n, n) - 1)[0]
    out[(base + np.repeat(n, n) + within)[first]] = pair_hash(hw[first], hw[first + 1])
    return out, 2 * n - 1


def chunks(size):
    """Byte ranges that begin at a <page> tag, so no article is cut in half."""
    cuts = [0]
    with open(RAW, "rb") as f:
        for p in range(CHUNK, size, CHUNK):
            f.seek(p)
            k = f.read(8 * 1024 * 1024).find(b"<page>")
            if k >= 0 and p + k > cuts[-1]:
                cuts.append(p + k)
    return list(zip(cuts, cuts[1:] + [size]))


if __name__ == "__main__":
    t0 = time.time()
    if not os.path.exists(RAW):
        if not os.path.exists(ZIP):
            sys.exit(f"Download https://mattmahoney.net/dc/enwik9.zip to {ZIP} first.")
        with zipfile.ZipFile(ZIP) as z:
            z.extract("enwik9", "data/raw")
    jobs = chunks(os.path.getsize(RAW))
    with ProcessPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 2) // 2))) as ex:
        parts = [p for p in ex.map(work, jobs) if len(p[1])]
    stats = write_bag(OUT, parts)
    stats["source"] = "enwik9 (first 10^9 bytes of English Wikipedia)"
    json.dump(stats, open("data/text.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))
    print(f"Saved {OUT} in {time.time() - t0:.0f} s")
