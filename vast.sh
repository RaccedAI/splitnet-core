#!/usr/bin/env bash
# Rents a scenario of the compute estimate on vast.ai and runs a consumer of this checkout on every instance:
#   ./vast.sh run <model id> [A|B|C]   A: 8 instances, B (default): 4, C: 2; each has one 32 GB GPU and a DISK GB disk (default 100)
#   ./vast.sh cleanup <run-id>         destroys only the instances rented by the run whose id it printed
# The model is one the bridge hosts or seeds (go run ./cmd/pull -bridge $BRIDGE -list shows the ids): instance i pulls chunk
# i mod N + 1 of its N chunks through the bridge and hosts it, so 3 chunks go 1,2,3,1 on 4 instances, 1,2,3,1,2,3,1,2 on 8.
# GPUs: the Tesla V100S on offer first, then Tesla V100 32GB (the same Volta chip) for the rest, cheapest first.
# Each instance builds ggml v1.4.0 for its GPU with the image's CUDA 12.4 (CUDA 13 dropped Volta), which takes some
# minutes (the engine needs ggml 1.1.0 or newer; 1.4.0 has not been built on a V100 yet), and then bin/consumer and
# bin/pull from this checkout's go.mod, cmd/ and internal/ (uncommitted changes included) with the local Go version.
# Its key is new, so the bridge sees it twice: first a pull request for its chunk,
# which you approve in a server's UI (it waits up to 30 min), then a consumer request, which run leaves pending.
# Requests are printed as they come; keep logs/vast/<run-id>/ until cleanup. It holds the instance ids and logs.
# Instances stay up when a step fails, to debug over ssh (the summary shows the command); cleanup drops them.
# HF='owner/repo pattern...' skips the bridge for the weights, for a model nobody seeds: every instance pulls layer range
# i of N of that Hugging Face repo's model (pull -layers: the range's tensors, not the whole model) and hosts it (N
# instances, the layer count from models/<model id>/config.json, the server's model dir), so only its consumer request
# comes to the bridge, and DISK need only hold that range:
#   HF='bartowski/Qwen3.8-Flash-Next-GGUF Qwen3.8-Flash-Next-Q4_K_M/*.gguf' ./vast.sh run Qwen3.8-Flash-Next-Q4_K_M
# HOPS=k, with HF, cuts the layers into k ranges instead of one per instance: instance i hosts range i mod k + 1, so a
# token's path is k consumers long and the instances make N / k such paths. Half of Flash-Next does not fit a 32 GB card,
# so HOPS=2 goes with CONSUMER_FLAGS='-gpu-weights 29GiB': the routed experts that do not fit stay in host memory.
# GEO is a regex the offer's location ("Poland, PL") must match: every token goes round all the instances, so one across an
# ocean slows every token. GEO='(PL|GB|DE|BG)$' keeps them in those four countries.
# CONSUMER_FLAGS is passed to every consumer, e.g. CONSUMER_FLAGS="-gpu-weights 29GiB -expert-stats".
# Env: BRIDGE (required, host:7100), VAST_API_KEY (default: the file `vastai set api-key` writes),
# SSH_KEY (default ~/.ssh/id_ed25519, else ~/.ssh/id_rsa; its .pub is attached to each instance). Needs Go and jq.
set -euo pipefail
cd "$(dirname "$0")"
BRIDGE=${BRIDGE:-}
HF=${HF:-}
HF_REV=${HF_REV:-}
DISK=${DISK:-100}
GEO=${GEO:-}
CONSUMER_FLAGS=${CONSUMER_FLAGS:-}
# nvidia/cuda:12.4.1-cudnn-devel plus build-essential and curl, vast's own base image; it needs driver CUDA >= 12.4
IMAGE=vastai/base-image:cuda-12.4.1-auto
die() { echo "$*" >&2; exit 1; }

# vast METHOD PATH [curl args]: one call of the REST API (docs.vast.ai/api-reference); --retry covers its 429s
vast() { curl -fsS --retry 5 -X "$1" -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' "https://console.vast.ai/api$2" "${@:3}"; }

cleanup() {
  local dir="logs/vast/$1" file id rc=0
  [[ -d $dir/instances && ! -L $dir && ! -L $dir/instances ]] || die "no instance records for run $1"
  # One empty file per outstanding rental. Check the whole list before the first DELETE.
  local records=("$dir"/instances/*)
  for file in "${records[@]}"; do
    id=${file##*/}
    [[ $id =~ ^[1-9][0-9]*$ && -f $file && ! -L $file && ! -s $file ]] || die "missing or invalid instance records for run $1"
  done
  for file in "${records[@]}"; do
    id=${file##*/}
    if vast DELETE "/v0/instances/$id/" | jq -e '.success == true' > /dev/null; then
      rm "$file"
      echo "destroyed $id"
    else
      echo "could not destroy $id" >&2
      rc=1
    fi
  done
  return $rc
}

# deploy ID CHUNK HOST PORT: ships the source, builds it on the instance (ggml first), pulls the chunk (with HF the
# CHUNK-th of nchunks layer ranges of the repo's model, cut out as it is fetched) and starts its consumer
deploy() {
  local s h=root@$3 t=0 layers=
  [ -z "$HF" ] || layers=$((($2 - 1) * L / nchunks)):$(($2 * L / nchunks))
  s=(ssh "${SSH_OPTS[@]}" -p "$4")
  until "${s[@]}" "$h" true; do
    t=$((t + 1))
    [ "$t" -lt 18 ] || { echo "ssh -p $4 $h never answered"; return 1; }
    sleep 10
  done
  COPYFILE_DISABLE=1 tar --no-xattrs -czf - go.mod cmd internal | "${s[@]}" "$h" 'rm -rf splitmeshai && mkdir splitmeshai && tar -xzf - -C splitmeshai'
  "${s[@]}" "$h" "$(printf 'GOV=%q MODEL=%q CHUNK=%q BRIDGE=%q HF=%q HF_REV=%q LAYERS=%q FLAGS=%q' "$GOV" "$MODEL" "$2" "$BRIDGE" "$HF" "$HF_REV" "$layers" "$CONSUMER_FLAGS") bash -s" << 'EOF'
set -euo pipefail
cd splitmeshai
export PATH=/usr/local/go/bin:/usr/local/cuda/bin:$PATH # nvcc is not on the PATH of an ssh command
[ -x /usr/local/go/bin/go ] || curl -fsSL "https://go.dev/dl/$GOV.linux-amd64.tar.gz" | tar -C /usr/local -xz
if ! pkg-config --exists ggml 2> /dev/null; then # the README's Linux recipe; 70 is Volta, the only chip rented here
  { command -v cmake && command -v pkg-config; } > /dev/null ||
    { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -yqq cmake pkg-config; }
  curl -fsSL https://github.com/ggml-org/ggml/archive/refs/tags/v1.4.0.tar.gz | tar -xz
  cmake -S ggml-1.4.0 -B ggml-1.4.0/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF
  cmake --build ggml-1.4.0/build -j "$(nproc)"
  cmake --install ggml-1.4.0/build # into /usr/local
  ldconfig
fi
go build -tags ggml -o bin/ ./cmd/consumer ./cmd/pull
if [ -n "$HF" ]; then # a chunk file of its layers alone, under the id the server's model dir gives
  read -ra hf <<< "$HF"
  if [ -n "$HF_REV" ]; then
    bin/pull -rev "$HF_REV" -layers "$LAYERS" -model-id "$MODEL" -out "models/$MODEL-chunk$CHUNK" "${hf[@]}"
  else
    bin/pull -layers "$LAYERS" -model-id "$MODEL" -out "models/$MODEL-chunk$CHUNK" "${hf[@]}"
  fi
else
  bin/pull -bridge "$BRIDGE" -model "$MODEL" -chunk "$CHUNK" -wait 30m
fi
set -- -model "models/$MODEL-chunk$CHUNK"
# shellcheck disable=SC2086
setsid nohup bin/consumer "$@" -bridge "$BRIDGE" $FLAGS > consumer.log 2>&1 < /dev/null &
for _ in $(seq 300); do # it loads its layers onto the GPU before it dials
  grep -qsE 'awaiting approval|joined the bridge|key refused' consumer.log && break
  kill -0 $! 2> /dev/null || break
  sleep 1
done
# ggml runs the chunk on the CPU when it cannot use the GPU, which is no use here
if grep -q 'ggml: CUDA' consumer.log && l=$(grep -E 'awaiting approval|joined the bridge' consumer.log); then
  echo "consumer up: $(tail -n 1 <<< "$l")"
else
  tail -n 30 consumer.log
  exit 1
fi
EOF
}

run() {
  MODEL=${1:-}
  local scen=${2:-B} n L list block nchunks q offers have i=0 offer gpu price chunk body id x info st host port
  local dir run_id ids= insts= bad=0
  [ -n "$BRIDGE" ] || die "set BRIDGE to the bridge host:7100"
  [[ $MODEL =~ ^[A-Za-z0-9._@-]{1,64}$ ]] || die "usage: BRIDGE=host:7100 ./vast.sh run <model id> [A|B|C]   (ids: go run ./cmd/pull -bridge \$BRIDGE -list)"
  case $scen in A) n=8 ;; B) n=4 ;; C) n=2 ;; *) die "scenario is A (8 instances), B (4) or C (2), not $scen" ;; esac
  local sk=${SSH_KEY:-}
  [ -n "$sk" ] || for sk in ~/.ssh/id_ed25519 ~/.ssh/id_rsa; do [ ! -f "$sk" ] || break; done
  [ -f "$sk.pub" ] || die "no ssh key pair: set SSH_KEY to a private key with its .pub next to it"
  [[ $DISK =~ ^[1-9][0-9]{1,3}$ ]] || die "DISK is GB of disk per instance, not $DISK"

  if [ -n "$HF" ]; then # the largest num_hidden_layers, as run.sh reads it
    L=$(grep -o '"num_hidden_layers": *[0-9]*' "models/$MODEL/config.json" 2> /dev/null | grep -o '[0-9]*$' | sort -n | tail -n 1 || true)
    [ -n "$L" ] || die "HF needs the server's model dir models/$MODEL with its config.json, for the layer count"
    nchunks=${HOPS:-$n}
    [[ $nchunks =~ ^[1-9][0-9]*$ ]] && [ "$nchunks" -le "$n" ] && [ "$nchunks" -le "$L" ] ||
      die "HOPS is the layer ranges of a path, 1 to $n (scenario $scen's instances) and at most $MODEL's $L layers, not $nchunks"
    echo "$MODEL from Hugging Face ($HF): $L layers in $nchunks ranges"
  else
    echo "chunks of $MODEL on $BRIDGE (if this machine's key is new there, approve its pull request):"
    list=$(go run ./cmd/pull -bridge "$BRIDGE" -list)
    block=$(awk -v m="$MODEL: " '/^[^ ]/ {on = index($0, m) == 1} on' <<< "$list")
    [ -n "$block" ] || die "$list"$'\n'"the bridge hosts no model $MODEL"
    echo "$block"
    nchunks=$(grep -c '^  chunk ' <<< "$block" || true)
    [ "$nchunks" -ge 1 ] && [ "$nchunks" -le "$n" ] || die "$MODEL has $nchunks chunks; scenario $scen has $n instances"
  fi

  # every V100S is unverified, so those stay in; deverified hosts, which failed vast's checks, do not, and neither do
  # hosts that bill over $0.01 per GB downloaded: every instance pulls its weights (one asked $4.69 for Flash-Next's 120 GB)
  q='{"gpu_name": {"in": ["Tesla V100S", "Tesla V100"]}, "gpu_ram": {"gte": 32000}, "num_gpus": {"eq": 1},
      "disk_space": {"gte": '$DISK'}, "cuda_max_good": {"gte": 12.4}, "cpu_arch": {"eq": "amd64"}, "rentable": {"eq": true},
      "rented": {"eq": false}, "type": "on-demand", "allocated_storage": '$DISK', "limit": 200}'
  offers=$(vast POST /v0/bundles/ -d "$q" | jq -r --arg geo "$GEO" '.offers
    | map(select(.verification != "deverified" and (.geolocation // "" | test($geo)) and .inet_down_cost <= 0.01))
    | sort_by(.gpu_name != "Tesla V100S", .dph_total) | .[] | [.id, .gpu_name, (.dph_total * 1000 | round / 1000)] | @tsv')
  have=$(grep -c . <<< "$offers" || true)
  [ "$have" -ge "$n" ] || die "vast.ai has $have fitting V100S / V100 32GB offers; scenario $scen needs $n"

  mkdir -p logs/vast
  dir=$(mktemp -d logs/vast/run-XXXXXXXX)
  run_id=${dir##*/}
  mkdir "$dir/instances"
  echo "cleanup: ./vast.sh cleanup $run_id"
  while [ "$i" -lt "$n" ] && IFS=$'\t' read -r offer gpu price; do
    chunk=$((i % nchunks + 1))
    body=$(jq -cn --arg image "$IMAGE" --arg label "splitmesh-$MODEL-chunk$chunk" --argjson disk "$DISK" \
      '{client_id: "me", image: $image, disk: $disk, runtype: "ssh_proxy", label: $label, cancel_unavail: true}')
    id=$(vast PUT "/v0/asks/$offer/" -d "$body" | jq -r '.new_contract // empty' || true)
    [ -n "$id" ] || { echo "offer $offer is gone, trying the next one"; continue; }
    [[ $id =~ ^[1-9][0-9]*$ ]] || die "invalid instance id for offer $offer"
    : > "$dir/instances/$id" || die "could not record rented instance $id; destroy it manually on vast.ai"
    ids="$ids $id:$chunk"
    # the account's keys reach only instances created after them, and on a shared account they may not be yours
    vast POST "/v0/instances/$id/ssh/" -d "$(jq -cn --arg k "$(cat "$sk.pub")" '{ssh_key: $k}')" > /dev/null || break
    echo "rented $id: $gpu at \$$price/h for chunk $chunk"
    i=$((i + 1))
  done <<< "$offers"
  if [ "$i" -lt "$n" ]; then
    [ -z "$ids" ] || cleanup "$run_id" || die "could not destroy all rentals; retry ./vast.sh cleanup $run_id"
    die "got $i of $n instances ready (offers ran out, or see the error above); rolled back this run"
  fi

  echo "waiting for them to start (a first pull of the image takes minutes)"
  SECONDS=0
  for x in $ids; do
    id=${x%:*} st=
    until info=$(vast GET "/v0/instances/$id/" | jq -c .instances) && st=$(jq -r '.actual_status // ""' <<< "$info") && [ "$st" = running ]; do
      case $st in exited | unknown | offline) die "instance $id is $st: $(jq -r '.status_msg // ""' <<< "$info")" ;; esac
      [ "$SECONDS" -lt 1800 ] || die "instance $id is still ${st:-starting} after 30 min"
      sleep 10
    done
    insts+="$id ${x#*:} $(jq -r '"\(.ssh_host) \(.ssh_port) \(.gpu_name)"' <<< "$info")"$'\n'
  done

  GOV=$(go env GOVERSION)
  SSH_OPTS=(-i "$sk" -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$dir/known_hosts"
    -o ConnectTimeout=10 -o ServerAliveInterval=15 -o LogLevel=ERROR)
  local what="asks the bridge as pull for its chunk (approve it), downloads it"
  [ -z "$HF" ] || what="downloads its layers from Hugging Face"
  echo "deploying: each instance builds (ggml takes minutes), $what and starts a consumer, whose own"
  echo "request then stays pending. Requests:"
  while read -r id chunk host port gpu; do
    [ -n "$id" ] || continue
    deploy "$id" "$chunk" "$host" "$port" < /dev/null 2>&1 | tee "$dir/$id.log" |
      grep --line-buffered 'awaiting approval' | while IFS= read -r l; do echo "  $id chunk $chunk: ${l##*: }"; done &
  done <<< "$insts"
  wait

  echo
  while read -r id chunk host port gpu; do
    [ -n "$id" ] || continue
    st=$(grep '^consumer up: ' "$dir/$id.log" | tail -n 1 || true)
    case $st in
      *'awaiting approval'*) st="consumer request pending: ${st##*: }" ;;
      ?*) st="consumer connected" ;;
      *) st="FAILED: $(tail -n 1 "$dir/$id.log") ($dir/$id.log)" bad=1 ;;
    esac
    echo "$id  $gpu  chunk $chunk  ssh -p $port root@$host  $st"
  done <<< "$insts"
  [ "$bad" = 0 ]
}

cmd=${1:-}
[ $# -eq 0 ] || shift
case $cmd in
  run) ;;
  cleanup) [[ $# -eq 1 && $1 =~ ^run-[[:alnum:]]{8}$ ]] || die "usage: ./vast.sh cleanup <run-id>" ;;
  *) die "usage: BRIDGE=host:7100 ./vast.sh run <model id> [A|B|C]   or   ./vast.sh cleanup <run-id>" ;;
esac
command -v jq > /dev/null || die "needs jq (brew install jq)"
KEY=${VAST_API_KEY:-$(cat "${XDG_CONFIG_HOME:-$HOME/.config}/vastai/vast_api_key" 2> /dev/null || true)}
[ -n "$KEY" ] || die "no vast.ai API key: set VAST_API_KEY, or save it once with: vastai set api-key <key>"
$cmd "$@"
