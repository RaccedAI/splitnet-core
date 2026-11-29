#!/usr/bin/env bash
# Deploys the bridge to a public Linux host as a systemd service, so consumers, servers, pull clients and peer bridges anywhere
# can dial in:
#   ./deploy.sh [user@host]     default: ubuntu@racccoin.org (bridge-ai.racccoin.org points at it)
# Then consumers, servers and pull run with -bridge bridge-ai.racccoin.org:7100. The host must let in TCP 7100 for all of them
# and UDP 7100 for the consumers' STUN requests: without the UDP port they make no direct links and every frame takes the relay.
# A splitnet-bridge unit on that host also listens on 7100, and nothing of splitnet can talk to this bridge: stop it first
# (systemctl disable --now splitnet-bridge).
# The bridge admits the keys in /var/lib/splitmesh-bridge/authorized_keys on the host and appends to that file when you approve
# a connection request in a server's UI. Approving takes a server the bridge already admits, so the first server's key has to be
# added by hand (a refused peer logs the line to add; the path in that hint is its own machine's, not this file):
#   ssh ubuntu@racccoin.org "echo '<line>' | sudo tee -a /var/lib/splitmesh-bridge/authorized_keys"
# Its own key stays in /var/lib/splitmesh-bridge/key across updates, since peers pin it on first contact (the bridge logs it at
# startup, and the end of this script shows that line). Consumers can stop and start again, or be replaced by another split or
# model, without a bridge restart. Another bridge peers with this one by dialing it (bridge -peer bridge-ai.racccoin.org:7100):
# its request is approved like any other. Rerun to update. Logs: journalctl -u splitmesh-bridge.
# BRIDGE_FLAGS is added to the bridge's command line, e.g. BRIDGE_FLAGS="-hidden deflate" ./deploy.sh. The unit is written
# anew by every run, so one without the variable takes its flags away again.
set -euo pipefail
cd "$(dirname "$0")"
HOST=${1:-ubuntu@racccoin.org}
ARCH=$(ssh "$HOST" uname -m | sed 's/x86_64/amd64/;s/aarch64/arm64/')
CGO_ENABLED=0 GOOS=linux GOARCH=$ARCH go build -trimpath -o "dist/bridge-linux-$ARCH" ./cmd/bridge
scp -q "dist/bridge-linux-$ARCH" "$HOST:splitmesh-bridge"
# the lines for the host have nothing for this shell to expand but the flags
ssh "$HOST" sudo sh -e <<EOF
install -m 755 splitmesh-bridge /usr/local/bin/ && rm splitmesh-bridge
cat > /etc/systemd/system/splitmesh-bridge.service <<'UNIT'
[Unit]
Description=splitmesh bridge (consumers, servers, pull clients and peer bridges dial in on 7100)

[Service]
# creates the file as the service user, so approvals can append to it even when root added a line to it first
ExecStartPre=/usr/bin/touch /var/lib/splitmesh-bridge/authorized_keys
ExecStart=/usr/local/bin/splitmesh-bridge -listen :7100 -authorized-keys /var/lib/splitmesh-bridge/authorized_keys -key /var/lib/splitmesh-bridge/key${BRIDGE_FLAGS:+ $BRIDGE_FLAGS}
DynamicUser=yes
StateDirectory=splitmesh-bridge
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable -q splitmesh-bridge
systemctl restart splitmesh-bridge
sleep 1
# not up: say why (port 7100 taken, most likely) instead of only "activating"
systemctl is-active -q splitmesh-bridge || { journalctl -u splitmesh-bridge -n 5 -o cat --no-pager; exit 1; }
systemctl is-active splitmesh-bridge
journalctl -u splitmesh-bridge -n 2 -o cat --no-pager
EOF
