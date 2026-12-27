"""Run from the repo root after a ggml build.

Local: python3 internal/server/testdata/soak.py --seconds 3600
Two hosts: on the peer, unpack this checkout with bin/bridge, bin/consumer and the
0.8B model dir, then from the Mac:
  python3 internal/server/testdata/soak.py --peer HOST:MAPPED --key KEYFILE \\
    --ssh root@HOST --ssh-port PORT --remote DIR
The peer bridge listens on 0.0.0.0:17101; --peer is the address the Mac dials.
"""
import argparse
import json
import shlex
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen


parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=int, default=3600)
parser.add_argument("--peer", help="address of the second bridge hosting layers 12:24")
parser.add_argument("--key", help="home bridge key admitted by --peer")
parser.add_argument("--ssh", help="user@host that runs the peer bridge and layers 12:24")
parser.add_argument("--ssh-port", type=int, default=22)
parser.add_argument("--remote", default="splitnet-soak", help="remote directory with bin/ and models/")
parser.add_argument("--remote-listen", default="0.0.0.0:17101", help="peer bridge listen address on --ssh")
args = parser.parse_args()
if args.seconds < 1:
    parser.error("duration must be positive")
if bool(args.peer) != bool(args.key) or bool(args.peer) != bool(args.ssh):
    parser.error("supply --peer, --key and --ssh together")

model = "models/Qwen3.5-0.8B-Q4_K_M"
home, peer, api = "127.0.0.1:17100", "127.0.0.1:17101", "127.0.0.1:18080"
idle_wait, stream_wait = (180, 180) if args.peer else (60, 120)
procs, logs, remote = {}, {}, {}
logdir = Path("logs/soak")
logdir.mkdir(parents=True, exist_ok=True)


def start(name, *cmd):
    logs[name] = open(logdir / f"{name}.log", "ab")
    procs[name] = subprocess.Popen(cmd, stdout=logs[name], stderr=logs[name])


def ssh(script, check=True):
    return subprocess.run(
        ["ssh", "-n", "-p", str(args.ssh_port), "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
         "-o", "ConnectTimeout=10", args.ssh, script],
        check=check, capture_output=True, text=True)


def rstart(name, *cmd):
    helper = (
        "import json,os,subprocess,sys;"
        "d=json.loads(sys.argv[1]);"
        "os.chdir(d['cwd']);"
        "os.makedirs('soak',exist_ok=True);"
        "log=open(d['log'],'ab');"
        "p=subprocess.Popen(d['cmd'],stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True);"
        "print(p.pid)"
    )
    payload = json.dumps({"cwd": args.remote, "log": f"soak/{name}.log", "cmd": list(cmd)})
    out = ssh("python3 -c " + shlex.quote(helper) + " " + shlex.quote(payload)).stdout.strip().splitlines()
    remote[name] = next((line for line in reversed(out) if line.isdigit()), "")
    if not remote[name]:
        raise RuntimeError(f"remote {name} did not start: {out!r}")


def rkill(name):
    pid = remote.get(name)
    if pid:
        ssh(f"kill -9 -{pid} {pid}", check=False)
        ssh(f"while kill -0 {pid} 2>/dev/null; do sleep 0.1; done", check=False)


def rss_mib(text):
    parts = text.split()
    if not parts:
        raise RuntimeError("no RSS samples")
    return sum(map(int, parts)) / 1024


def alive():
    for name, p in procs.items():
        if p.poll() is not None:
            raise RuntimeError(f"{name} exited with {p.returncode}")
    for name, pid in remote.items():
        if ssh(f"kill -0 {pid}", check=False).returncode:
            raise RuntimeError(f"remote {name} exited")


def idle(kept):
    """A disconnected peer disappearing from the snapshot must not look like a drained pipeline."""
    deadline = time.monotonic() + idle_wait
    while time.monotonic() < deadline:
        alive()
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
    with urlopen(req, timeout=stream_wait) as r:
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
                if fault in remote:
                    rkill(fault)
                    time.sleep(2)
                    rstart(fault, *remote_cmd[fault])
                else:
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
    local_samples, remote_samples = [], []
    streams = tokens = faults = 0
    kinds = ("consumer", "head", "peer") if args.peer else ("consumer", "peer")
    while time.monotonic() - began < args.seconds:
        fault = None
        if time.monotonic() >= restart:
            fault = kinds[faults % len(kinds)]
            restart += 60
            faults += 1
        tokens += stream(fault)
        streams += 1
        idle(1)
        pids = ",".join(str(p.pid) for p in procs.values())
        local_samples.append(rss_mib(subprocess.check_output(["ps", "-o", "rss=", "-p", pids], text=True)))
        if remote:
            remote_samples.append(rss_mib(ssh(f"ps -o rss= -p {','.join(remote.values())}").stdout))
        if fault:
            extra = f", remote RSS {remote_samples[-1]:.1f} MiB" if remote_samples else ""
            print(f"{streams} streams, recovered after restarting {fault}, local RSS {local_samples[-1]:.1f} MiB{extra}", flush=True)
    stream("cancel")
    idle(0)
    def span(samples):
        n = max(1, len(samples) // 5)
        return tuple(statistics.median(s) for s in (samples[n:2 * n] or samples, samples[-n:]))
    early, late = span(local_samples)
    msg = (f"{time.monotonic()-began:.1f}s: {streams} streams, {tokens} tokens, {faults} recoveries, "
           f"0 live/kept after cancel, local RSS {early:.1f} -> {late:.1f} MiB")
    if remote_samples:
        rearly, rlate = span(remote_samples)
        msg += f", remote RSS {rearly:.1f} -> {rlate:.1f} MiB"
        if rlate - rearly > 64:
            raise RuntimeError("median remote RSS grew by more than 64 MiB after warmup")
    print(msg)
    if late - early > 64:
        raise RuntimeError("median local RSS grew by more than 64 MiB after warmup")


remote_cmd = {}
with tempfile.TemporaryDirectory() as tmp:
    key = args.key or f"{tmp}/home"
    other, auth = f"{tmp}/other", f"{tmp}/authorized_keys"
    try:
        if not args.peer:
            pub = subprocess.check_output(["bin/bridge", "-key", other, "-print-key"], text=True)
            Path(auth).write_text("roles=bridge " + pub)
        start("home", "bin/bridge", "-listen", home, "-key", key, "-authorized-keys", auth,
              *(["-peer", args.peer] if args.peer else []))
        if args.peer:
            pub = subprocess.check_output(["bin/bridge", "-key", key, "-print-key"], text=True).strip()
            ssh(f"mkdir -p {shlex.quote(args.remote)}/soak && printf '%s\\n' {shlex.quote('roles=bridge ' + pub)} "
                f"> {shlex.quote(args.remote)}/soak/authorized_keys")
            remote_cmd["peer"] = ("bin/bridge", "-listen", args.remote_listen, "-key", "soak/peer.key",
                                  "-authorized-keys", "soak/authorized_keys")
            remote_cmd["head"] = ("bin/consumer", "-model", model, "-layers", "12:24", "-bridge", "127.0.0.1:17101",
                                  "-key", "soak/peer.key", "-direct=false")
            rstart("peer", *remote_cmd["peer"])
            rstart("head", *remote_cmd["head"])
        else:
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
        for f in logs.values():
            f.close()
        for name in list(remote):
            rkill(name)
