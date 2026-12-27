#!/usr/bin/env bash
# Packages the apps into dist/ and the local Docker image store:
#   consumer       dist/consumer-<os>-<arch>                              this host only: cgo against this host's ggml (Metal or CUDA), which the
#                                                                         machine that runs it needs too; built without ggml it only seeds files
#   split, pull    dist/{split,pull}-{darwin-arm64,linux-amd64,linux-arm64}
#   bridge         image splitmesh-bridge:{amd64,arm64}
#   app            image splitmesh-app:{amd64,arm64}                      server + web UI; mount the model dir for its tokenizer, config and chat template
# Run them on one network, e.g. with the consumers on this host:
#   mkdir -p keys    # the containers run as uid 65534 and keep ~/.splitmesh here (key, authorized_keys, admin_token): on Linux chmod 777 keys
#                    # (what they create there is uid 65534's with mode 0600, so on Linux read it with sudo: sudo cat keys/admin_token)
#   docker network create splitmesh
#   docker run -d --network splitmesh --name bridge -p 127.0.0.1:7100:7100 -p 127.0.0.1:7100:7100/udp -v $PWD/keys:/home/.splitmesh splitmesh-bridge:arm64
#   docker run -d --network splitmesh --name app -p 127.0.0.1:8080:8080 -v $PWD/models:/models:ro -v $PWD/keys:/home/.splitmesh splitmesh-app:arm64 -listen :8080 -model /models/Qwen3.5-0.8B-Q4_K_M -bridge bridge:7100
#   bin/consumer -model models/Qwen3.5-0.8B-Q4_K_M -layers 0:8 -bridge 127.0.0.1:7100       # likewise 8:16 and 16:24
# Both containers share keys/key, so the bridge admits the app as its own host. The consumers have the key of this host, which
# the bridge does not know: they wait as connection requests until you approve them in the UI (http://127.0.0.1:8080, with the
# token from keys/admin_token: sudo cat on Linux). The bridge's key lives in keys/ and the consumers pin it on first contact: keep that directory.
# Needs Go; the images also need yarn and a running Docker (skipped where docker isn't installed, e.g. a GPU box).
set -euo pipefail
cd "$(dirname "$0")"
rm -rf dist
VERSION=$(git describe --tags --always --dirty 2>/dev/null || echo dev)
COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
LDFLAGS="-X splitmeshai/internal/version.Version=$VERSION -X splitmeshai/internal/version.Commit=$COMMIT"
TAGS=ggml
pkg-config --print-errors --exists ggml || { TAGS=; echo "no ggml found by pkg-config (its reason is above): the consumer is built to seed files only" >&2; }
go build -trimpath -ldflags "$LDFLAGS" ${TAGS:+-tags $TAGS} -o "dist/consumer-$(go env GOOS)-$(go env GOARCH)" ./cmd/consumer
for t in darwin/arm64 linux/amd64 linux/arm64; do
  for c in split pull; do
    CGO_ENABLED=0 GOOS=${t%/*} GOARCH=${t#*/} go build -trimpath -ldflags "$LDFLAGS" -o "dist/$c-${t%/*}-${t#*/}" "./cmd/$c"
  done
done
checksums() {
  if command -v sha256sum >/dev/null; then
    (cd dist && sha256sum * > SHA256SUMS)
  else
    (cd dist && shasum -a 256 * > SHA256SUMS)
  fi
}
command -v docker > /dev/null || { echo "no docker: skipped the app and bridge images"; checksums; ls -l dist; exit 0; }
(cd web && yarn install --frozen-lockfile && yarn build)
for a in amd64 arm64; do
  d=dist/image-$a
  CGO_ENABLED=0 GOOS=linux GOARCH=$a go build -trimpath -ldflags "$LDFLAGS" -o "$d/" ./cmd/server ./cmd/bridge
  cp -R web/dist "$d/ui"
  mkdir "$d/home"   # a HOME the server and bridge can write to (~/.splitmesh/key)
  docker build --platform "linux/$a" -t "splitmesh-app:$a" -f - "$d" <<'EOF'
FROM scratch
COPY server /server
COPY ui /ui
COPY --chown=65534:65534 home /home
ENV HOME=/home
USER 65534:65534
ENTRYPOINT ["/server", "-ui", "/ui"]
EOF
  docker build --platform "linux/$a" -t "splitmesh-bridge:$a" -f - "$d" <<'EOF'
FROM scratch
COPY bridge /bridge
COPY --chown=65534:65534 home /home
ENV HOME=/home
USER 65534:65534
ENTRYPOINT ["/bridge"]
EOF
  rm -rf "$d"
done
checksums
ls -l dist
docker images --filter reference='splitmesh-*'
