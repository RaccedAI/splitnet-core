#!/usr/bin/env bash
# Builds bin/{bridge,consumer,server,split,pull}, and the web UI into web/dist when yarn is installed. consumer runs the
# model on the GPU through ggml by cgo (Metal on macOS, CUDA on Linux), which it finds through pkg-config: brew install
# pkg-config ggml on macOS; on Linux a CMake install with -DGGML_CUDA=ON. Without them everything still builds, and
# consumer can only seed files (-seed-only). TAGS= builds that way on purpose. On a host without a C compiler:
#   CGO_ENABLED=0 go build -o bin/ ./cmd/...
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${TAGS+x}" ]; then
  if pkg-config --print-errors --exists ggml; then TAGS=ggml; else TAGS=; echo "no ggml found by pkg-config (its reason is above): consumer is built to seed files only" >&2; fi
fi
VERSION=$(git describe --tags --always --dirty 2>/dev/null || echo dev)
COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
LDFLAGS="-X splitmeshai/internal/version.Version=$VERSION -X splitmeshai/internal/version.Commit=$COMMIT"
go build -ldflags "$LDFLAGS" ${TAGS:+-tags $TAGS} -o bin/ ./cmd/...
if [ -d web ] && command -v yarn > /dev/null; then
  # ponytail: yarn install only while web/node_modules is missing (it takes seconds even when nothing changed, and run.sh
  # builds on every start); after a web/yarn.lock change, run yarn --cwd web install --frozen-lockfile
  [ -d web/node_modules ] || (cd web && yarn install --frozen-lockfile)
  (cd web && yarn build)
else
  echo "no yarn (or no web/): skipped the web UI" >&2
fi
ls -la bin/
