# Release process

Splitnet Core is released from git tags. A maintainer runs the manual
[Release workflow](../.github/workflows/release.yml), which publishes a
GitHub Release.

## Cut a release

1. Confirm `main` is green.
2. Tag the commit: `git tag -a v0.1.0 -m "v0.1.0"` and push the tag.
3. Run the Release workflow for that tag. It builds
   `splitnet-v0.1.0-darwin-arm64.zip` and `splitnet-v0.1.0-linux-amd64.zip`
   (bridge, consumer, server, split, pull, the web UI and LICENSE),
   `splitnet-v0.1.0-src.zip`, and `SHA256SUMS`, then attaches them to the
   GitHub Release. Notes name the commit, the supported models and
   platforms, and that this is an alpha.

Each packaged binary prints its version and commit:

```bash
./server -version
```

`./build.sh` stamps the same values into `bin/`. `./package.sh` still
writes host and cross-built files under `dist/` for local packaging.

## Compatibility

- Go version: the one in `go.mod`
- ggml: 1.4.0, found by `pkg-config`; the consumer in a release zip needs
  it on the machine that runs the model
- Hosts: Apple silicon with Metal; Linux amd64 with NVIDIA CUDA; without
  ggml a consumer can only seed files. Inkling-2 attention on Apple silicon
  currently runs on the CPU with ggml 1.4.0.
- Models: Qwen3.5-0.8B, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling-2-Small, Inkling-2-Mini
- Release zips are darwin/arm64 and linux/amd64
- `./package.sh` also builds `split` and `pull` for linux/arm64
- `consumer` is built for the packaging host, because it links that host's ggml
- Bridge and server Docker images, when Docker is present, are linux/amd64
  and linux/arm64

A consumer, server and bridge of one release speak the same protocol. Mix
them only with builds that still share that protocol.
