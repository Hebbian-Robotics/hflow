# Serve the workspace REST API: `hflow serve`

`hflow serve` exposes one workspace through `/api/v1`. Read the running
server's OpenAPI schema at `/api/openapi.json` for the exact routes,
parameters and [response models](../packages/hflow-server/src/hflow_server/_contract.py).

The server ships without a frontend. To host one, set `HFLOW_UI_ASSETS`
to a directory containing an `index.html` or install a wheel that packages
assets under `hflow_server/static/`.

For a ready-made SQL browser over a local catalog, use
[`hflow catalog ui`](./CATALOG.md#explore-in-duckdb-ui). That command launches
DuckDB UI and can be opened before an ingest begins. It is separate from this
workspace REST API and is not an HFlow frontend.

The separate [`hflow-server` package](../packages/hflow-server/) keeps web
dependencies out of pipeline workers. Start it from a clone.

```bash
git clone https://github.com/Hebbian-Robotics/hflow.git
cd hflow
uv sync --locked
uv run hflow serve
```

Starting the server prints its URL and opens your browser. The server
tries higher ports if the requested port is busy. With no assets installed,
the landing page points to the API. Review the [trust posture](#trust-posture)
before exposing a workspace.

**Start the server from a trusted project.** The CLI follows the
[project defaults](./RUNTIME.md#the-one-rule-the-apps-data-root-is-the-runtimes-data-root)
for both the workspace and the pipeline. It imports and executes a discovered
pipeline once at startup, even with `--read-only`. Without a pipeline you
can still browse the catalog and curate manifests.

## What the API exposes

- **Episodes**. Filter the [wide view](./CATALOG.md#the-view-surface) and
  reuse the returned SQL in `hflow curate`. Filter by `orchestrator_run_id`
  to see the current rows recorded by one run. Inspect one episode's
  history, checks, measurements, quarantine tags, intervals and media.
- **Curation**. Preview SQL, inspect coverage and statistics, save queries
  and pin immutable Parquet manifests under `<data_root>/manifests/`.
  Bucket workspaces support saved queries and pins. Downloading manifests
  or media over HTTP requires a local data root.
- **Runs**. Check runtime health and stage activity, inspect runs and
  trigger ingest. The server looks for a local bundle before a
  [remote runtime](./ENVIRONMENT.md#runtime-configuration). Without
  either, use `hflow ingest` for in-process execution.
- **Pipeline**. Inspect the DAG and compare registered step versions with
  the catalog. Each stage's `process_batch` node contains its steps.
  The stage topology remains available without a loaded pipeline.

## Flags

Use `uv run hflow serve --help` for the installed CLI's options, defaults
and pipeline discovery rules. For a headless, read-only session over a
specific data root, run

```bash
uv run hflow serve --data-root ./data --no-browser --read-only
```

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
[constrained DuckDB connection](./CATALOG.md#query-from-python-or-the-cli). It stores saved queries and
the manifest registry in `<data_root>/curation/state.json`. The ingest
runtime writes episodes, media, and catalog rows.

## See also

- [Catalog tables and curation API](./CATALOG.md) -- the views and SQL idioms
  the episode and curation endpoints use
- [Runtime guide](./RUNTIME.md) -- the Airflow runtime the run endpoints address
- [Hosting HFlow](./HOSTING.md) covers isolation and credentials for hosted workspaces.
