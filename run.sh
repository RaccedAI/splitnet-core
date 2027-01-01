#!/usr/bin/env bash
# Runs a whole network on this machine: a bridge, N consumers sharing its GPU (equal layer ranges of one GGUF model
# dir, like split -n), and the OpenAI-compatible server, with the web UI when web/dist is built.
#   ./run.sh [model dir] [chunks]     defaults: models/Qwen3.5-0.8B-Q4_K_M, 3 (chunks: 1 to the model's layer count)
# Equal ranges that cut an Inkling-2-Mini loop core are refused, as split -n refuses them.
# The model dir holds one .gguf file (or the files of a split one) next to the config, tokenizer and chat template
# files of the original repo, which the server reads.
# Loopback ports: the bridge on BASE (7100, TCP and UDP), the server on PORT (8080). Logs: logs/$PORT/*.log, so a network on
# other ports keeps its own. Ctrl-C stops everything, and so does any process exiting.
# EXTRA=1 starts a second consumer for chunk 1, so the first layer range is a consumer group of two.
# DIRECT=0 keeps every frame on the bridge's relay (no direct links between the consumers).
# GPUS=n, on a host with n NVIDIA GPUs, runs consumer i on GPU i mod n (CUDA_VISIBLE_DEVICES).
# CONSUMER_FLAGS is passed to every consumer, e.g. CONSUMER_FLAGS="-gpu-weights 8GiB -expert-bias 0.5".
# BRIDGE_FLAGS is passed to the bridges it starts, e.g. BRIDGE_FLAGS="-hidden deflate".
# Keys: every process here shares ~/.splitmesh/key (created on first start) and a bridge admits its own key, so nothing
# has to be approved for a local run.
# BRIDGE=host[:7100] uses the bridge that is already running there instead of starting one: the consumers and the server
# dial it. The server stays local; direct consumer links can then reach other hosts. That bridge must admit this machine's key.
# FED=1 runs two bridges that peer (BASE and BASE+1) with every second consumer on the second one and the server on
# the first, so each session crosses both. Their keys, and the one the consumers and the server use, are made in .fed/
# and nothing in ~/.splitmesh is read or changed.
set -euo pipefail
cd "$(dirname "$0")"
MODEL=${1:-models/Qwen3.5-0.8B-Q4_K_M}
N=${2:-3}
BASE=${BASE:-7100}
PORT=${PORT:-8080}
BRIDGE=${BRIDGE:-}
FED=${FED:-0}
GPUS=${GPUS:-}
DIRECT=${DIRECT:-1}
CONSUMER_FLAGS=${CONSUMER_FLAGS:-}
BRIDGE_FLAGS=${BRIDGE_FLAGS:-}
[ -z "$GPUS" ] || [[ $GPUS =~ ^[1-9][0-9]{0,2}$ ]] || { echo "GPUS must be a GPU count, not $GPUS"; exit 1; }
[ "$DIRECT" = 1 ] || CONSUMER_FLAGS="-direct=false $CONSUMER_FLAGS"
# the largest num_hidden_layers: Qwen3.8-Flash-Next's config lists its MTP block's (1) before the text model's
L=$(grep -o '"num_hidden_layers": *[0-9]*' "$MODEL/config.json" 2> /dev/null | grep -o '[0-9]*$' | sort -n | tail -n 1 || true)
[ -n "$L" ] || { echo "no num_hidden_layers in $MODEL/config.json (is $MODEL a model dir?)"; exit 1; }
[[ $N =~ ^[1-9][0-9]{0,3}$ ]] && [ "$N" -le "$L" ] || { echo "chunks must be 1..$L, not $N"; exit 1; }
PORTS="$BASE $PORT"
[ -z "$BRIDGE" ] || PORTS=$PORT
[ "$FED" != 1 ] || { [ -z "$BRIDGE" ] || { echo "FED=1 starts its own two bridges: it takes no BRIDGE"; exit 1; }; PORTS="$BASE $((BASE + 1)) $PORT"; }
for p in $PORTS; do
  if (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then echo "port $p is in use (another network?); set BASE / PORT"; exit 1; fi
done
API=127.0.0.1:$PORT
B=127.0.0.1:$BASE
if [ -n "$BRIDGE" ]; then
  case $BRIDGE in *:*) B=$BRIDGE ;; *) B=$BRIDGE:7100 ;; esac
else
  CONSUMER_FLAGS="-udp 127.0.0.1:0 $CONSUMER_FLAGS"
fi
./build.sh > /dev/null
if ! err=$(bin/split -model "$MODEL" -n "$N" -check 2>&1); then
  echo "$err"
  case $err in *inkling2_loop\ core*) echo "pass explicit ranges such as 0:6,6:18,18:24" ;; esac
  exit 1
fi
LOGS=logs/$PORT
mkdir -p "$LOGS" && rm -f "$LOGS"/*.log

PIDS=
trap 'kill $PIDS 2>/dev/null || true; wait' EXIT
trap 'exit 130' INT TERM
start() { local log=$LOGS/$1.log; shift; "$@" > "$log" 2>&1 & PIDS="$PIDS $!"; }

KEY=
if [ "$FED" = 1 ]; then
  F=.fed
  mkdir -p $F
  # each bridge admits the other's key as a bridge; the second one also admits the first one's as a consumer, since
  # that is the key the consumers and the server use here
  echo "roles=bridge $(bin/bridge -key $F/b2.key -print-key 2> /dev/null)" > $F/b1.authorized_keys
  echo "roles=consumer,server,bridge $(bin/bridge -key $F/b1.key -print-key 2> /dev/null)" > $F/b2.authorized_keys
  KEY="-key $F/b1.key"
  B2=127.0.0.1:$((BASE + 1))
  # shellcheck disable=SC2086
  start bridge bin/bridge -listen "$B" -key $F/b1.key -authorized-keys $F/b1.authorized_keys $BRIDGE_FLAGS
  # shellcheck disable=SC2086
  start bridge2 bin/bridge -listen "$B2" -key $F/b2.key -authorized-keys $F/b2.authorized_keys -peer "$B" $BRIDGE_FLAGS
elif [ -z "$BRIDGE" ]; then
  # shellcheck disable=SC2086
  start bridge bin/bridge -listen "$B" $BRIDGE_FLAGS
fi
for i in $(seq 0 $((N - 1))); do
  CB=$B
  [ "$FED" != 1 ] || [ $((i % 2)) = 0 ] || CB=$B2
  # shellcheck disable=SC2086
  start "consumer$((i + 1))" env ${GPUS:+CUDA_VISIBLE_DEVICES=$((i % GPUS))} \
    bin/consumer -model "$MODEL" -layers "$((i * L / N)):$(((i + 1) * L / N))" -bridge "$CB" $KEY $CONSUMER_FLAGS
done
X=
if [ "${EXTRA:-0}" = 1 ]; then
  # shellcheck disable=SC2086
  start consumer1b env ${GPUS:+CUDA_VISIBLE_DEVICES=0} bin/consumer -model "$MODEL" -layers "0:$((L / N))" -bridge "$B" $KEY $CONSUMER_FLAGS
  X=" + a second for chunk 1"
fi
UI=
[ -d web/dist ] && UI="-ui web/dist"
# shellcheck disable=SC2086
start server bin/server -model "$MODEL" -bridge "$B" -listen "$API" $KEY ${KEY:+-admin-token .fed/admin_token} $UI

alive() { for p in $PIDS; do kill -0 "$p" 2>/dev/null || return 1; done; }
die() { echo "$1; stopping the network. Last log lines:"; tail -n 3 "$LOGS"/*.log; exit 1; }
SECONDS=0   # ponytail: a fixed 300 s, plenty for a large model read from a cold disk; make it a variable if a slower one needs more
until curl -sf -m 10 "http://$API/health" > /dev/null; do
  alive || die "a process exited"
  [ "$SECONDS" -lt 300 ] || die "no healthy network after 300 s"
  sleep 1
done
echo "up: $N consumers$X of $MODEL ($L layers), bridge $B, http://$API/ (logs in $LOGS/, Ctrl-C stops)"
while alive; do sleep 1; done
die "a process exited"
