# Serve the workspace REST API: `hflow serve`

`hflow serve` is a local read-mostly server over one data root: it answers
questions about episodes and their quality evidence, compiles curation SQL,
pins manifests, monitors and triggers ingest runs, and describes the
registered pipeline. The server never rewrites or deletes an episode -- the
only files it writes are the manifests you pin and its own small state file.
It can trigger an ingest run, though, which the runtime then writes through
the normal pipeline; `--read-only` refuses that along with the other writes.

**The REST API is the product surface, not an implementation detail of some
frontend.** Every fact a browser could show is reachable from `/api/v1`, and
the OpenAPI schema at `/api/openapi.json` describes all of it -- so a
workspace UI is a *client*, and you can build or swap one without touching
this package. The server ships no frontend of its own; point
`HFLOW_UI_ASSETS` at a directory containing an `index.html` to serve one, or
install a wheel that packages assets under `hflow_server/static/`.

For a ready-made SQL browser over a local catalog, use
[`hflow catalog ui`](./CATALOG.md#explore-in-duckdb-ui). That command launches
DuckDB UI and can be opened before an ingest begins. It is separate from this
workspace REST API and is not an HFlow frontend.

It ships as a separate package, `hflow-server`, on purpose: pipeline workers
install the `hflow` wheel into every task venv, and they should never carry a
web server. **It is not published to PyPI yet** -- until the first release,
run it from a clone:

```bash
git clone https://github.com/Hebbian-Robotics/hflow.git
cd hflow
uv sync --locked  # installs hflow and hflow-server
uv run hflow serve
uv run hflow serve --data-root ./data --no-browser
```

Starting the server prints its URL (`http://127.0.0.1:4356/`) and opens your
browser. With no assets installed, that URL serves a page pointing at the
API. There is no login: see [Trust posture](#trust-posture) for what that
means and when it stops being appropriate.

**Start the server from a trusted project.** The CLI follows the
[project defaults](./RUNTIME.md#the-one-rule-the-apps-data-root-is-the-runtimes-data-root)
for both the workspace and the pipeline. It imports and executes a discovered
pipeline once at startup, even with `--read-only`. Without a pipeline you
can still browse the catalog and curate manifests.

## What the API exposes

These are API capabilities, not browser screens. A frontend supplied through
`HFLOW_UI_ASSETS` or any other HTTP client can use them:

- **Episodes data** -- the corpus over the catalog's
  wide `episodes` view (task, operator, status, quality measurements as
  columns). Filters compile to DuckDB SQL server-side, and the response
  includes SQL that can be used with `hflow curate`. `orchestrator_run_id`
  filters to what one orchestrated run recorded, which is the join from a run
  the runs endpoints are reporting on back to the corpus it produced.
- **Episode data** -- one recording's dossier: status and quarantine tags, contact
  sheets, every check run with its declared version, measurements with
  their producing step, intervals, tags, append history, and a canonical-MCAP
  download for local files.
- **Curation** -- catalog schema and SQL execution with result rows,
  per-column statistics, and the coverage report (which checks ran over how
  much of the corpus). Pinning a manifest freezes a query's
  result as an immutable Parquet manifest under `<data_root>/manifests/`,
  recorded with its SQL, row count, and coverage in the Manifests registry.
  The server uses the same writer and naming convention as `hflow dataset create`.
  Bucket workspaces support saved queries and pinned manifests. Downloading
  manifests or media over HTTP requires a local data root.
- **Runs** -- the ingest runtime's health, recent runs with their trigger
  configuration, per-stage activity, and the same trigger operation used by
  `hflow ingest`. The server looks for a rendered local bundle first, then
  a [remote runtime](./ENVIRONMENT.md#runtime-configuration). Without a
  runtime the API reports why it cannot trigger a run. Use `hflow ingest`
  for in-process execution.
- **Pipeline data** -- the generated DAG plus the registered steps by stage, with
  explicit versions, critical flags, and resource requirements, and the
  versions actually observed in the catalog. The data nests each stage's
  steps inside its `process_batch` node, which is where they run, instead of
  inventing dependency edges between them. Without a loaded pipeline the
  graph still shows the stage topology.

## Flags

| flag | meaning |
|---|---|
| `--data-root` | workspace to browse, overriding `HFLOW_DATA_ROOT` and `hflow.toml` |
| `--host` | bind address (default `127.0.0.1`; widening past loopback exposes your corpus) |
| `--port` | default `4356`, auto-retries upward when taken |
| `--no-browser` | do not open a browser (headless machines, tunnels) |
| `--read-only` | refuse manifest pinning, saved-query edits, and run triggering |
| `--pipeline` | use `path/to/pipeline.py[:app]` in place of the discovered pipeline |

## Trust posture

**The server is unauthenticated.** Anyone who can reach the bound address
can read workspace data. By default they can also edit saved queries, pin
manifests, and trigger ingest runs. `--read-only` disables these operations
while leaving read access unchanged.

Keep the default `127.0.0.1` binding for local use. To connect from another
machine, forward the port over SSH (`ssh -L 4356:127.0.0.1:4356 host`).
If you bind a network interface, put an authenticating reverse proxy in
front of the server and firewall the port itself. See the
[hosting guide](./HOSTING.md) for multi-user deployments.

A loopback binding limits incoming connections. Bucket workspaces and remote
Airflow runtimes still make outbound requests. Pipeline imports and supplied
UI assets can also run code that accesses the network. The server publishes
the OpenAPI JSON directly to avoid loading third-party scripts from a CDN.

Airflow credentials stay server-side. The server confines media requests to
the data root and runs curation SQL on a
[constrained DuckDB connection](./CATALOG.md). It stores saved queries and
the manifest registry in `<data_root>/curation/state.json`. The ingest
runtime writes episodes, media, and catalog rows.

## See also

- [Catalog tables and curation API](./CATALOG.md) -- the views and SQL idioms
  the episode and curation endpoints use
- [Runtime guide](./RUNTIME.md) -- the Airflow runtime the run endpoints address
- [Hosting HFlow](./HOSTING.md) -- the data-plane contract for operating
  workspaces for other people, whose seams (bucket data roots, scoped
  credentials, constrained SQL, remote runtime addressing) are the ones this
  server reads through
