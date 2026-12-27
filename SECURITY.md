# Security

## Reporting a vulnerability

Report security issues privately. Do not open a public GitHub issue, and do
not include exploit details, keys or tokens in a public place.

Use GitHub's private vulnerability reporting on
[RaccedAI/splitnet-core](https://github.com/RaccedAI/splitnet-core/security)
if it is enabled. Otherwise contact the maintainers through the repository
owner and include:

- the affected version or commit (`bin/server -version`)
- the impact
- steps to reproduce, sent privately

## What is in scope

The bridge, server, consumer, pull and split tools, and the web UI in this
repository.

Generation endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/tokens`)
require no credentials. A public deployment must put a reverse proxy in front
that terminates TLS, authenticates clients and applies per-client rate limits.
See [Public hosting](README.md#public-hosting).

The admin token protects connection approval and expert steering. It does not
protect generation.
