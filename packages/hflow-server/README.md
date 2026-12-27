# hflow-server

The workspace REST API serves one HFlow data root. Use it to browse episodes
and quality evidence, preview curation SQL, pin manifests, and monitor or
trigger ingest runs. It ships separately so pipeline workers can install the
`hflow` SDK without a web server.

Run these commands from a trusted [HFlow checkout](https://github.com/Hebbian-Robotics/hflow).
The CLI imports the project's pipeline at startup, even in read-only mode.

```bash
uv sync --locked
uv run hflow serve --data-root ./data
```

The server prints its URL and listens on `127.0.0.1` by default.
**There is no authentication.** Anyone who can reach the server can read
the workspace. Use `--read-only` to disable saved-query edits, manifest
pinning and run triggers. See the [server guide](../../docs/SERVE.md)
for configuration and remote access.

Local workspaces can run offline. Bucket-backed workspaces and remote
Airflow runtimes use their configured network services. Saved queries and
pinned manifests work on both local and bucket roots. HTTP downloads of
media, canonical episodes and pinned manifests require a local root.

## Building a client

Use `/api/v1` for requests and `/api/openapi.json` for the OpenAPI schema.
The response models live in `hflow_server/_contract.py`. The server disables
the interactive API docs to avoid loading scripts and styles from a CDN.

The package ships without a frontend. To serve your own build, point
`HFLOW_UI_ASSETS` at a directory containing `index.html` or package the
assets under `hflow_server/static/` in a wheel.
