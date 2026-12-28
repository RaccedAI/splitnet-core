#!/usr/bin/env bash
# Builds this host's GitHub Release zip: dist/splitnet-<tag>-<os>-<arch>.zip
# with bridge, consumer, server, split, pull, the web UI and LICENSE.
# Needs Go, yarn, zip, and ggml 1.2.0 where pkg-config finds it.
# The consumer links that ggml; the machine that runs it needs ggml too.
# A cmake-built Mac ggml records @rpath install names, so the consumer is
# rewritten to Homebrew's ggml paths (`brew install ggml` on Apple silicon).
#   ./release.sh v0.1.0
set -euo pipefail
cd "$(dirname "$0")"
tag=${1:?usage: release.sh <tag>}
platform="$(go env GOOS)-$(go env GOARCH)"
case "$platform" in
  darwin-arm64|linux-amd64) ;;
  *) echo "release zip is darwin-arm64 or linux-amd64, not $platform" >&2; exit 1 ;;
esac
pkg-config --exists ggml || { echo "ggml is required to build the consumer (pkg-config ggml)" >&2; exit 1; }
command -v zip >/dev/null || { echo "zip is required" >&2; exit 1; }
TAGS=ggml ./build.sh
test -f web/dist/index.html
name="splitnet-${tag}-${platform}"
rm -rf "dist/$name" "dist/$name.zip"
mkdir -p "dist/$name"
cp bin/bridge bin/consumer bin/server bin/split bin/pull LICENSE "dist/$name/"
cp -R web/dist "dist/$name/ui"
"dist/$name/consumer" -version
if [ "$platform" = darwin-arm64 ]; then
  libs=$(otool -L "dist/$name/consumer")
  if [[ "$libs" == *'@rpath/libggml'* ]]; then
    brew_lib=/opt/homebrew/opt/ggml/lib
    install_name_tool -change @rpath/libggml.1.dylib "$brew_lib/libggml.1.dylib" "dist/$name/consumer"
    install_name_tool -change @rpath/libggml-base.1.dylib "$brew_lib/libggml-base.1.dylib" "dist/$name/consumer"
    codesign --force -s - "dist/$name/consumer"
  fi
fi
(cd dist && zip -r "$name.zip" "$name")
ls -l "dist/$name.zip"
