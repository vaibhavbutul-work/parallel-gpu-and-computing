# dashboard/server.py
# Live dashboard. Run from the PGC_Course_Project folder:  python dashboard\server.py
# Then open http://localhost:8000
# Uses only the Python standard library + numpy, and only listens on this computer.
import ctypes
import json
import os
import queue
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import compare  # noqa: E402
from ebag import text_tokens  # noqa: E402

PORT = int(os.environ.get("PORT", "8000"))
EXE = os.path.join(ROOT, "embedding_bag.exe")
SIZES = [(10_000_000, 32), (20_000_000, 32), (40_000_000, 32), (10_000_000, 64), (10_000_000, 128)]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# Without this, Windows may move the hidden CUDA program to slow CPU cores and CPU times jump around.
HIGH_PRIORITY = getattr(subprocess, "HIGH_PRIORITY_CLASS", 0)
MIN_CYCLE = 0.5            # seconds between live runs, so the graph is readable
WARM_MS = 200              # GPU warm-up before timing, so a power-saving clock does not distort it


def find_datasets():
    out = {}
    for name in ("text", "criteo"):
        if os.path.exists(os.path.join(ROOT, "data", name + ".bag")):
            try:
                with open(os.path.join(ROOT, "data", name + ".json")) as f:
                    out[name] = json.load(f)
            except (OSError, ValueError):
                out[name] = {}
    return out


DATASETS = find_datasets()


def free_ram():
    class M(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + \
                   [(n, ctypes.c_ulonglong) for n in "total avail tp ap tv av ex".split()]
    m = M()
    m.len = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.avail


def on_battery():
    st = (ctypes.c_ubyte * 12)()       # SYSTEM_POWER_STATUS; byte 0 is 0 when unplugged
    return bool(ctypes.windll.kernel32.GetSystemPowerStatus(st)) and st[0] == 0


class Hub:
    """Sends every event to every open browser tab."""

    def __init__(self):
        self.clients, self.lock = set(), threading.Lock()

    def add(self):
        q = queue.Queue(maxsize=500)
        with self.lock:
            self.clients.add(q)
        return q

    def drop(self, q):
        with self.lock:
            self.clients.discard(q)

    def send(self, ev):
        with self.lock:
            for q in self.clients:
                try:
                    q.put_nowait(ev)
                except queue.Full:
                    pass


hub = Hub()


class EngineError(Exception):
    pass


class Engine:
    """Talks to `embedding_bag.exe --serve`, which keeps the table loaded between runs."""

    def __init__(self):
        self.p, self.table, self.gpu = None, None, ""

    def start(self):
        if self.p and self.p.poll() is None:
            return
        self.table = None
        self.p = subprocess.Popen([EXE, "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, encoding="utf-8", cwd=ROOT, creationflags=NO_WINDOW | HIGH_PRIORITY)
        self.gpu = self.read()["gpu"]
        for name in DATASETS:
            self.ask(f"data {name} data/{name}.bag", "data")

    def read(self):
        line = self.p.stdout.readline()
        if not line:
            raise EngineError("The CUDA program stopped unexpectedly. Press Run to restart it.")
        ev = json.loads(line)
        if ev["ev"] == "error":
            raise EngineError(ev["msg"])
        return ev

    def ask(self, cmd, last, forward=False):
        try:
            self.p.stdin.write(cmd + "\n")
            self.p.stdin.flush()
        except OSError:
            raise EngineError("The CUDA program stopped unexpectedly. Press Run to restart it.")
        while True:
            ev = self.read()
            if forward:
                hub.send(ev)
            if ev["ev"] == last:
                return ev

    def ensure_table(self, V, D):
        if self.table == (V, D):
            return
        gb = V * D * 4 / 1e9
        old = self.table[0] * self.table[1] * 4 if self.table else 0
        self.table = None
        hub.send({"ev": "loading", "V": V, "D": D, "gb": gb})
        if free_ram() + old < V * D * 4 + 300e6:
            hub.send({"ev": "notice", "msg": f"This table needs {gb:.2f} GB of RAM and less is free. "
                                             "Close other apps, or the CPU time will be wrong."})
        self.ask(f"load {V} {D}", "loaded", forward=True)
        self.table = (V, D)


class Runner(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.cv, self.cfg, self.engine, self.count = threading.Condition(), None, Engine(), 0

    def submit(self, cfg):          # also used to change settings during a continuous run
        with self.cv:
            self.cfg = cfg
            self.cv.notify()

    def stop(self):
        self.submit(None)

    def compare(self, cfg):
        """All five comparison parameters, sent to the page after every step."""
        steps, rows = compare.plan(cfg["dataset"], 3), []
        for i, (source, B) in enumerate(steps):
            if self.cfg is not cfg:            # Stop was pressed
                hub.send({"ev": "compare_stopped"})
                return
            hub.send({"ev": "compare_step", "i": i + 1, "n": len(steps), "source": source, "B": B})
            r = self.engine.ask(f"measure {cfg['mode']} {source} {B} {WARM_MS} 5 9", "measure")
            rows.append(r)
            hub.send({"ev": "compare", "cfg": cfg, "done": i + 1 == len(steps), "data": compare.summarise(rows)})

    def run(self):
        while True:
            with self.cv:
                if self.cfg is None:
                    hub.send({"ev": "idle"})
                while self.cfg is None:
                    self.cv.wait()
                cfg = self.cfg
            t0 = time.time()
            try:
                self.engine.start()
                self.engine.ensure_table(cfg["V"], cfg["D"])
                if cfg["compare"]:
                    self.compare(cfg)
                    with self.cv:
                        if self.cfg is cfg:
                            self.cfg = None
                    continue
                self.count += 1
                tokens = text_tokens(cfg["text"])
                hub.send({"ev": "begin", "run": self.count, "cfg": cfg,
                          "tokens": [[t, h % cfg["V"]] for t, h in tokens[:64]], "n_tokens": len(tokens)})
                hashes = " ".join(str(h) for _, h in tokens)
                self.engine.ask(f"run {cfg['mode']} {cfg['dataset']} {cfg['B']} {self.count * 7919} {WARM_MS} 5 "
                                f"{len(tokens)} {hashes}", "result", forward=True)
                ok = True
            except (EngineError, OSError, ValueError) as e:
                hub.send({"ev": "error", "msg": str(e)})
                ok = False
            with self.cv:
                if self.cfg is cfg and not (ok and cfg["continuous"]):
                    self.cfg = None
                if self.cfg is not None:       # wakes early if the settings change or Stop is pressed
                    self.cv.wait(max(0.0, MIN_CYCLE - (time.time() - t0)))


runner = Runner()


def poll_gpu():
    cmd = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
           "--format=csv,noheader,nounits", "-l", "1"]
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, creationflags=NO_WINDOW)
    except OSError:
        return
    for line in p.stdout:
        try:
            u, used, total, temp = [float(x) for x in line.split(",")[:4]]
        except ValueError:
            continue
        hub.send({"ev": "gpu", "util": u, "used": used, "total": total, "temp": temp, "battery": on_battery()})


def parse_config(d):
    V, D, B = int(d["V"]), int(d["D"]), int(d["B"])
    if (V, D) not in SIZES:
        raise ValueError("unknown table size")
    if not 1 <= B <= 100_000:
        raise ValueError("bags must be 1 to 100000")
    if d["mode"] not in ("sum", "mean"):
        raise ValueError("mode must be sum or mean")
    if d["dataset"] != "synthetic" and d["dataset"] not in DATASETS:
        raise ValueError("dataset not prepared")
    return {"V": V, "D": D, "B": B, "mode": d["mode"], "dataset": d["dataset"],
            "text": str(d.get("text", ""))[:2000], "continuous": bool(d.get("continuous")), "compare": bool(d.get("compare"))}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def reply(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def local(self):               # other websites must not be able to drive this server
        if self.headers.get("Host", "").rsplit(":", 1)[0] in ("localhost", "127.0.0.1"):
            return True
        self.reply(403, {"error": "local use only"})
        return False

    def do_GET(self):
        if not self.local():
            return
        if self.path == "/":
            with open(os.path.join(ROOT, "dashboard", "index.html"), "rb") as f:
                self.reply(200, f.read(), "text/html; charset=utf-8")
        elif self.path == "/api/info":
            self.reply(200, {"datasets": DATASETS, "sizes": SIZES, "built": os.path.exists(EXE)})
        elif self.path == "/api/events":
            self.events()
        else:
            self.reply(404, {"error": "not found"})

    def events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        q = hub.add()
        try:
            while True:
                try:
                    data = f"data: {json.dumps(q.get(timeout=10))}\n\n"
                except queue.Empty:
                    data = ": still here\n\n"
                self.wfile.write(data.encode())
                self.wfile.flush()
        except OSError:
            pass
        finally:
            hub.drop(q)
            self.close_connection = True

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(min(n, 100_000))
        if not self.local():
            return
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.reply(415, {"error": "JSON only"})
        if self.path == "/api/stop":
            runner.stop()
            return self.reply(200, {"ok": True})
        if self.path == "/api/run":
            try:
                runner.submit(parse_config(json.loads(body)))
            except (ValueError, KeyError, TypeError) as e:
                return self.reply(400, {"error": str(e)})
            return self.reply(200, {"ok": True})
        self.reply(404, {"error": "not found"})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False    # on Windows, reuse would let two servers share the port


if __name__ == "__main__":
    if not os.path.exists(EXE):
        sys.exit("embedding_bag.exe not found. Build it first: scripts\\build.bat")
    srv = Server(("127.0.0.1", PORT), Handler)
    runner.start()
    threading.Thread(target=poll_gpu, daemon=True).start()
    print(f"Dashboard: http://localhost:{PORT}   datasets: {', '.join(['synthetic', *DATASETS])}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
