# scripts/show_example.py
# Shows one Embedding-Bag step by step: words -> row numbers -> vectors -> one combined vector.
#   python scripts\show_example.py "the river flows into the sea" [mean|sum]
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from ebag import text_tokens  # noqa: E402

V, D, SHOW = 10_000_000, 32, 6
text = sys.argv[1] if len(sys.argv) > 1 else "the river flows into the sea"
mode = sys.argv[2] if len(sys.argv) > 2 else "mean"
tokens = text_tokens(text)
if not tokens or mode not in ("mean", "sum"):
    sys.exit('usage: python scripts\\show_example.py "some English words" [mean|sum]')

p = subprocess.Popen([os.path.join(ROOT, "embedding_bag.exe"), "--serve"], text=True,
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def ask(cmd, last):
    if cmd:
        p.stdin.write(cmd + "\n")
        p.stdin.flush()
    while True:
        line = p.stdout.readline()
        if not line:
            sys.exit("embedding_bag.exe stopped unexpectedly")
        ev = json.loads(line)
        if ev["ev"] == "error":
            sys.exit("Error: " + ev["msg"])
        if ev["ev"] == last:
            return ev


def nums(v):
    return " ".join(f"{x:7.4f}" for x in v[:SHOW]) + "  ..."


gpu = ask(None, "ready")["gpu"]
ask(f"load {V} {D}", "loaded")
print(f'Text : "{text}"')
print(f"Table: {V:,} rows x {D} dimensions on {gpu}\n")
print("STEP 1-2: each word (and word pair) -> row number -> vector")
print(f"{'item':<16}{'row':>10}   first {SHOW} of {D} values of that row, read from GPU memory")
vecs = []
for tok, h in tokens:
    v = np.array(ask(f"row {h % V}", "row")["values"], dtype=np.float32)
    vecs.append(v)
    print(f"{tok[:15]:<16}{h % V:>10}   {nums(v)}")

hand = np.sum(vecs, axis=0, dtype=np.float32)
if mode == "mean":
    hand = hand / len(vecs)
r = ask(f"run {mode} synthetic 1 0 50 5 {len(tokens)} " + " ".join(str(h) for _, h in tokens), "result")
warp = np.array(r["output"], dtype=np.float32)
diff = float(np.max(np.abs(hand - warp)))
print(f"\nSTEP 3: Embedding-Bag ({mode}) of these {len(tokens)} vectors -> one vector")
print(f"{'NumPy check':<29}{nums(hand)}")
print(f"{'CUDA warp kernel':<29}{nums(warp)}")
print(f"\nLargest difference NumPy vs warp: {diff:.1e}")
print(f"CPU vs naive error: {r['err_naive']:.1e} | CPU vs warp error: {r['err_warp']:.1e} | "
      f"{'PASS' if r['pass'] and diff < 1e-3 else 'FAIL'}")
print("Note: table values are generated, not trained, so the numbers carry no word meaning.")
p.stdin.write("quit\n")
p.stdin.flush()
