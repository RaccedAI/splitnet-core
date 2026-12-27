"""Run from the repo root after a ggml build. See docs/LEFT-OUT.md for the two-host setup."""
import argparse
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen


parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=int, default=3600)
parser.add_argument("--peer", help="dedicated second bridge hosting layers 12:24")
parser.add_argument("--key", help="test bridge key admitted by --peer")
args = parser.parse_args()
if bool(args.peer) != bool(args.key) or args.seconds < 1:
    parser.error("supply --peer and --key together, and a positive duration")

model = "models/Qwen3.5-0.8B-Q4_K_M"
home, peer, api = "127.0.0.1:17100", "127.0.0.1:17101", "127.0.0.1:18080"
procs = {}


def start(name, *cmd):
    procs[name] = subprocess.Popen(cmd, stderr=subprocess.DEVNULL)


def idle(kept):
    """A disconnected peer disappearing from the snapshot must not look like a drained pipeline."""
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        for name, p in procs.items():
            if p.poll() is not None:
                raise RuntimeError(f"{name} exited with {p.returncode}")
        try:
            with urlopen(f"http://{api}/v1/network", timeout=5) as r:
                net = json.load(r)
        except OSError:
            time.sleep(0.2)
            continue
        for m in net["models"] or []:
            if m["id"] != Path(model).name or not m["complete"]:
                continue
            nodes = [c for g in m["chunks"] for c in g["consumers"]]
            if len(nodes) != 2 or sum(bool(c.get("bridge")) for c in nodes) != 1:
                raise RuntimeError("expected one consumer on each of two bridges")
            if args.peer and nodes[0]["host"] == nodes[1]["host"]:
                raise RuntimeError("the two consumers report the same host")
            if all(c["sessions"] == 0 and c.get("kept", 0) == kept for c in nodes):
                return
        time.sleep(0.2)
    raise RuntimeError(f"pipeline did not settle at 0 live, {kept} kept per stage")


def stream(fault=None):
    body = {"messages": [{"role": "user", "content": "Count from 1 to 100, in words."}],
            "temperature": 0, "max_tokens": 64, "stream": True, "trace": True}
    req = Request(f"http://{api}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    count = attempt = prompt = 0
    usage = None
    with urlopen(req, timeout=120) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                if not usage or not count or count != usage["completion_tokens"] or prompt != usage["prompt_tokens"] or fault and attempt < 2:
                    raise RuntimeError(f"incomplete stream: {count} tokens, attempt {attempt}, usage {usage}")
                return count
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage", usage)
            if "trace" not in event:
                continue
            step = event["trace"]
            if step["attempt"] != attempt:
                fed = step["tokens_in"] + step.get("cached", 0)
                if not attempt:
                    prompt = fed
                if fed != prompt + count or step["attempt"] <= attempt:
                    raise RuntimeError("invalid replay boundary")
                attempt = step["attempt"]
            count += 1
            if count == 1 and fault:
                if fault == "cancel":
                    return
                p = procs[fault]
                p.kill()  # only a child of this test; the stream must replay at least once
                p.wait()
                time.sleep(2)
                start(fault, *p.args)
    raise RuntimeError("stream closed before [DONE]")


def soak():
    idle(0)
    stream()
    idle(1)
    began = restart = time.monotonic()
    samples = []
    streams = tokens = faults = 0
    while time.monotonic() - began < args.seconds:
        fault = None
        if time.monotonic() >= restart:
            fault = "consumer" if args.peer or faults % 2 == 0 else "peer"
            restart += 60
            faults += 1
        tokens += stream(fault)
        streams += 1
        idle(1)
        pids = ",".join(str(p.pid) for p in procs.values())
        rss = subprocess.check_output(["ps", "-o", "rss=", "-p", pids], text=True)
        samples.append(sum(map(int, rss.split())) / 1024)
        if fault:
            print(f"{streams} streams, recovered after restarting {fault}, local RSS {samples[-1]:.1f} MiB", flush=True)
    stream("cancel")
    idle(0)
    n = max(1, len(samples) // 5)
    early, late = (statistics.median(s) for s in (samples[n:2*n] or samples, samples[-n:]))
    print(f"{time.monotonic()-began:.1f}s: {streams} streams, {tokens} tokens, {faults} recoveries, "
          f"0 live/kept after cancel, local RSS {early:.1f} -> {late:.1f} MiB")
    if late - early > 64:
        raise RuntimeError("median local RSS grew by more than 64 MiB after warmup")


with tempfile.TemporaryDirectory() as tmp:
    key = args.key or f"{tmp}/home"
    other, auth = f"{tmp}/other", f"{tmp}/authorized_keys"
    try:
        if not args.peer:
            pub = subprocess.check_output(["bin/bridge", "-key", other, "-print-key"], text=True)
            Path(auth).write_text("roles=bridge " + pub)
        start("home", "bin/bridge", "-listen", home, "-key", key, "-authorized-keys", auth,
              *(["-peer", args.peer] if args.peer else []))
        if not args.peer:
            start("peer", "bin/bridge", "-listen", peer, "-key", other, "-peer", home, "-authorized-keys", auth)
            start("head", "bin/consumer", "-model", model, "-layers", "12:24", "-bridge", peer, "-key", other, "-direct=false")
        start("consumer", "bin/consumer", "-model", model, "-layers", "0:12", "-bridge", home, "-key", key, "-direct=false")
        start("server", "bin/server", "-model", model, "-bridge", home, "-listen", api, "-key", key, "-admin-token", f"{tmp}/admin")
        soak()
    finally:
        for p in procs.values():
            p.terminate()
        for p in procs.values():
            p.wait()
