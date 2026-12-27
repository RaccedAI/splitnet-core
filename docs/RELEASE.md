# Release process

Splitnet Core is released from git tags. This repository does not publish a
GitHub Release by itself; a tag workflow builds the artifacts and checksums
so a maintainer can attach them.

## Cut a release

1. Confirm `main` is green.
2. Tag the commit: `git tag -a v0.1.0 -m "v0.1.0"` and push the tag.
3. Run `./package.sh` on a machine with Go. Docker is optional; without it
   the script still writes `dist/` binaries and `dist/SHA256SUMS`.
4. Publish a GitHub Release for the tag. Attach every file in `dist/` except
   directories, plus `SHA256SUMS`. Write notes that name the commit, the
   supported models and platforms, and any compatibility change.

Each packaged binary prints its version and commit:

```bash
dist/pull-linux-amd64 -version
```

`./build.sh` stamps the same values into `bin/`.

## Compatibility

- Go version: the one in `go.mod`
- ggml: 1.2.0, found by `pkg-config`
- Hosts: Apple silicon with Metal; Linux with NVIDIA CUDA; without ggml a
  consumer can only seed files
- Models: Qwen3.5-0.8B, Qwen4-35B-A3B, Qwen3.8-Flash-Next
- `split` and `pull` are built for darwin/arm64, linux/amd64 and linux/arm64
- `consumer` is built for the packaging host, because it links that host's ggml
- Bridge and server Docker images, when Docker is present, are linux/amd64
  and linux/arm64

A consumer, server and bridge of one release speak the same protocol. Mix
them only with builds that still share that protocol.
