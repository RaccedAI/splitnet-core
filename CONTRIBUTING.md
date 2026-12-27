# Contributing

Splitnet Core is licensed under AGPL-3.0-only. By opening a pull request you
agree that your contribution is licensed the same way.

## Build and test

Follow the [README Quick start](README.md#quick-start) for Go, ggml and the
optional web UI. Supported models and platforms are listed in the
[README](README.md#supported-models-and-platforms).

```bash
./build.sh
gofmt -l .
go vet ./cmd/... ./internal/...
go test -race -short -count=1 ./cmd/... ./internal/...
yarn --cwd web test
yarn --cwd web build
```

Inference tests need ggml and the local model fixtures:

```bash
go test -tags ggml -timeout 90m -count=1 ./internal/ggml
```

## Pull requests

- Keep the change small and describe why it is needed.
- Add or update a test when behaviour changes.
- Do not commit model weights, keys, tokens or logs that contain prompts.
- Run the commands above before asking for review.

## Bugs

Open a [GitHub issue](https://github.com/RaccedAI/splitnet-core/issues) with:

- `bin/server -version` or the commit
- the model and how it was pulled (`-rev` if you set one)
- the platform, GPU and ggml version
- the command you ran and the logs

Report security problems as described in [SECURITY.md](SECURITY.md), not in a
public issue.
