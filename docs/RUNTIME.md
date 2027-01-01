# Run HFlow pipelines with Airflow

Use `await app.test("episode_0001.mcap")` to iterate locally. When you need
scheduler retries, mapped batches or per-task logs, run the same pipeline
with Airflow. `hflow up` provisions a local runtime with Docker Compose,
`hflow ingest` submits episodes and `hflow curate` queries the resulting catalog.

## `hflow ingest` without a runtime

Unless you [select a remote Airflow](#remote-runtimes---airflow-url) or pass
`--bundle-dir`, `hflow ingest` looks for a rendered bundle at
`<data-root>/runtime` (local roots only), then `./runtime`. A
`docker-compose.yaml` marks a bundle, even if its containers are stopped.
If neither location has a bundle, HFlow imports your pipeline and runs the
stages **in this process** with the same stage order and failure budgets as a
scheduled run.

From a project with `pipeline.py` and a recording at
`./data/episodes-in/run_0001.mcap`, pass the path relative to the data root.
Your shell expands wildcards in the working directory, so list the recording
paths explicitly when the two directories differ.

```bash
hflow ingest episodes-in/run_0001.mcap
```

In-process runs have no scheduler retries, per-task logs, or Airflow UI.
HFlow records a source that failed to produce an episode in the
[`ingest_failures`](./CATALOG.md) table. Use `--profile` to select stages
and `--pipeline` to override the [project defaults](#the-one-rule-the-apps-data-root-is-the-runtimes-data-root).
`--online` only affects scheduled runs. Passing `--bundle-dir` requires a
valid bundle and disables the in-process fallback.

### Re-ingesting costs only what is not already current

When a profile includes `sync`, HFlow always runs it first. It reuses a
canonical episode when its source bytes, pipeline version, format version and
FFmpeg build still match. Later stages use the [catalog planner](../src/hflow/stage_planning.py)
to select outstanding steps for that episode ID and step version. Errors and
quarantine skips remain eligible for retry. Bump a step's version after
retuning a threshold to rerun it on existing episodes.

```text
sync: 400 processed, 0 quarantined, 0 errors
meta: 3 processed, 0 quarantined, 0 errors, 397 already current
```

Airflow skips stages with no outstanding work. If you deleted a generated
artifact such as a contact sheet, its catalog rows can still look current.
Force a rerun with `--all-stages` in-process or set `"all_stages": true` in
the Airflow trigger configuration for the master or an individual sub-DAG.

```bash
hflow ingest --all-stages episodes-in/run_0001.mcap
```

Repeat `--step` to select specific checks, enrichments or media steps in
either mode. Keep episode URIs together, with flags before or after the list.

```bash
hflow ingest episodes-in/run_0001.mcap --profile metadata-backfill \
  --step episode_duration --step timestamp_regularity
```

The profile must enable each selected step’s stage. An unknown or disabled
step causes in-process ingest to exit with code 2 before reading any episode.
Unselected steps write no rows and remain available to a later run.

## Prerequisites

- **Docker with Compose v2** (the `docker compose` subcommand). That is the
  entire requirement: Airflow is never a pip dependency of HFlow. The SDK
  renders files and speaks the REST API; it never imports Airflow.
- **~2 GB of one-time downloads.** The first `up` pulls the Airflow and
  Postgres images and builds the task venv; later starts reuse both.
- **Windows: use WSL2.** Run HFlow inside a WSL2 distribution (with Docker
  Desktop's WSL2 backend), and keep the data root on the Linux filesystem:
  the bundle records your Unix UID for container file ownership and bind-mounts
  the data root, both of which assume a Linux-side path.

### Global flags

Use `hflow --help` for global flags and `hflow ingest --help` for supported
profiles and ingest options. For scripts, see [Exit codes](./FORMAT.md#exit-codes).

## What `up` builds: anatomy of the bundle

```bash
hflow up --pipeline pipeline.py --data-root ./data
```

(or, equivalently, `app.run()` under an `if __name__ == "__main__":` guard in
the pipeline file itself; unguarded, the runtime's own workers would re-run
it when they import your pipeline.)

By default, `up` renders a local bundle at `<data-root>/runtime`. Override
the path with `--bundle-dir`. Inspect the rendered configuration from the
bundle directory without printing credentials.

```bash
docker compose config --services
docker compose config --images
cat hflow-bundle.json
```

| Path | What to expect |
|---|---|
| `docker-compose.yaml` | Airflow with LocalExecutor and Postgres. HFlow rewrites the file on every render. |
| `.env` | Generated secrets, API port and bind host, image tags and UID. Created once at `0600`. Existing values override new render settings. |
| `dags/` | Generated [master and stage DAGs](#the-five-ingest-dags-a-master-and-four-stage-sub-dags). |
| `user/` | Read-only mount of the pipeline file's directory, refreshed on each render. The [project copier](../src/hflow/runtime/_bundle.py) excludes the local data root, bundle and common development directories. Keep secrets outside the copied directory. |
| `logs/` | Airflow task logs, readable from the host. |
| `hflow-bundle.json` | Machine-readable deployment settings and DAG IDs for both `up` and `deploy`. |

Two properties matter when running multiple projects on one machine.

- **A unique Compose project name.** Without one, Compose names every project
  after the bundle directory's basename (`runtime` for every default bundle),
  and two bundles on one machine would silently adopt each other's containers
  and share volumes (`down --volumes` in one would wipe the other's database).
  Each bundle gets a name derived from its absolute path.
- **The user venv.** The worker carries two Python environments: Airflow's
  own, and a venv built from **your project** inside a named volume, with
  `uv`, which the Airflow image ships. A `uv.lock` beside your pipeline
  installs exactly the versions you locked; otherwise a `pyproject.toml` is
  resolved, and a `requirements.txt` applies on top either way (so
  `--requirements` remains, for one that lives somewhere else). Every DAG task
  runs in *your* venv via `@task.external_python`, so your dependencies and
  Airflow's dependencies never meet. The venv is keyed to a content hash of your
  project files and the exact HFlow install target: unchanged inputs skip the
  rebuild entirely; a changed dependency or HFlow version rebuilds exactly
  once, and editing the pipeline itself rebuilds nothing. Provisioning refuses
  to finish if your project resolves a different HFlow than the one that
  rendered the DAGs, naming the version to pin. Provisioning also pre-warms HFlow's pinned
  ffmpeg into the same volume, so the download happens under your eyes at `up`
  time instead of stalling the first task (best-effort: air-gapped
  provisioning still succeeds, and the task-time fallback remains).

When launched from an installed wheel, the task venv installs the exact same
HFlow version from PyPI. An editable install instead infers its source checkout
automatically so local changes reach the runtime. Pass
`--hflow-source /path/to/hflow` only to override that development checkout.

## The loop

**1. `up`.** Wait for the services to start and every generated DAG to
register. The command prints the Airflow UI URL, credentials, ingest DAG ID,
bundle path and an ingest command for this bundle.

**2. `ingest`.** Trigger the master DAG over episode files, by path **relative
to the data root** (they resolve against `/opt/airflow/data` inside the
containers, so absolute host paths and `../` escapes are rejected before
anything is triggered):

```bash
hflow ingest episodes-in/run_0001.mcap episodes-in/run_0002.mcap
```

On a local data root, a URI must also land inside the data root after
symlinks are followed: a file or directory symlink that leads outside it is
refused when the episode is processed and counted as that episode's error. To
keep recordings on another disk, mount that disk inside the data root or point
the data root itself at it.

Use `--profile` to choose stages. The default `full` runs them all.
`metadata-backfill` runs checks and catalog registration, while `relabel`
runs enrichments. Both reuse existing canonical files. Use
[`--step` for a narrower selection](#re-ingesting-costs-only-what-is-not-already-current).
For a rig submitting each recording as it lands, add `--online` to avoid
batch staggering.

You can also submit a run to Airflow's REST API v2 `dagRuns` endpoint.
For example, the CLI spelling `--profile metadata-backfill` corresponds to
`metadata_backfill` in the run configuration.

```json
{
  "logical_date": null,
  "conf": {
    "uris": ["episodes-in/run_0001.mcap"],
    "profile": "metadata_backfill",
    "mode": "batch",
    "step_names": ["episode_duration", "timestamp_regularity"]
  }
}
```

Omit `step_names` for all registered steps in the profile. Use
`"mode": "online"` for immediate processing. Python clients can use
[`AirflowClient.ingest`](../src/hflow/runtime/_client.py) to build and send the request.

**3. Watch it in the Airflow UI.** Log in with the printed credentials
for per-task status, logs, retries and reruns. The optional
[workspace server](./SERVE.md) also shows run information.

**4. `curate`.** Every processed episode appended rows to the Parquet catalog
under the data root, the same files whether the run came from `app.test(...,
record=True)` or the DAG:

```bash
hflow curate "SELECT episode_id, uri FROM episodes WHERE status = 'ok'" \
    -o manifest.parquet
```

See [the catalog guide](./CATALOG.md) for the views and the query patterns.

## The five ingest DAGs: a master and four stage sub-DAGs

The master runs in Airflow's environment. It checks the profile and mode,
then triggers enabled stages in sequence. A disabled stage appears as
**skipped**. A **deferred** trigger is waiting for its sub-DAG to finish.
A failed stage stops the chain. Filter by pipeline stem in the Airflow UI
and open the master's **Docs** tab for the profile table generated with
your bundle.

To inspect the stage order, DAG IDs, profiles and gate tasks before
starting Airflow, pass your master DAG ID to HFlow's topology API.

```python
from hflow.runtime import ingest_dag_topology

for stage in ingest_dag_topology("pipeline_ingest").stages:
    print(stage.dag.dag_id, stage.enabling_profiles)
    print(" → ".join(task.task_id for task in stage.dag.tasks))
```

Each stage runs in the pipeline environment. You can rerun a stage directly
from its own DAG using the same episode URIs.

1. **Plan.** Group episodes by the steps they still need. Batch mode
   balances file sizes within each group and staggers starts. Set
   `batch_count` in the trigger configuration to override the count per
   group. Online mode starts one batch per group immediately and ignores
   `batch_count`.
2. **Process.** A mapped task runs the stage for each episode in its batch
   and records results in the catalog. A corrupt recording or a step error
   counts against the stage's budget while other episodes continue.
3. **Gate.** The [stage runner](../src/hflow/stage_execution.py) computes
   `run_failure_budget` from the number of episodes the stage actually ran.
   Each stage fails if errors exceed that budget or every episode errors.
   The metadata stage also compares quarantines against the budget
   separately. Quarantine tags the episode. Gate failures preserve data
   and completed work.

## The one rule: the App's data root is the runtime's data root

Your `--data-root` directory is mounted at `/opt/airflow/data` inside every
container, and that is where episode URIs resolve and outputs land. The
recommended shape is to construct the App **without** a `data_root` argument:

```python
app = hflow.App("my-pipeline")
```

Locally, an `hflow.toml` at the root of your project supplies the same root
to the CLI, so `hflow curate` and `hflow stale` stop needing `--catalog`, and
`hflow manifest` stops needing `--pipeline`:

```toml
data_root = "./data"        # or gs://…, s3://…, az://…
pipeline = "pipeline.py"    # optional; ./pipeline.py is assumed
```

HFlow looks for the nearest `hflow.toml` in the working directory or its
ancestors. Relative paths in the file resolve against its own directory.

- **Data root** — an explicit `--data-root` or `data_root=` wins, followed by
  `HFLOW_DATA_ROOT`, the file's `data_root`, then `./data`.
- **Pipeline** — `--pipeline` wins, followed by the file's `pipeline`, then
  `pipeline.py` beside `hflow.toml` (in the working directory if there is no
  project file).

Keep runtime URLs and credentials in the
[environment](./HOSTING.md#the-environment-injection-contract).

The generated process task exports `HFLOW_DATA_ROOT=/opt/airflow/data` before
importing your pipeline, so the same file runs unedited in the dev loop
(where the root falls back to `./data`, or whatever you export) and inside
the runtime. An explicit `data_root=` literal still works, but then it must
be exactly the runtime's root:

```python
app = hflow.App("my-pipeline", data_root="/opt/airflow/data")
```

An App pointing anywhere else would silently write into the container
filesystem, so the rule is enforced twice: a **render-time warning** when `up`
sees a differing `data_root=` literal in your pipeline file (best-effort
textual scan, minutes earlier than the real check), and a **run-time
refusal**, where the process task raises before touching any episode when the
imported App's `data_root` differs. The mounted directory is shared both
ways: the catalog and canonical episodes the containers write are ordinary
files on your host.

Model and service configuration belongs to the step that consumes it. To make
one of those environment variables available in the Compose runtime, allowlist
it explicitly and repeat the option as needed:

```bash
export OPENROUTER_API_KEY="..."
hflow up --pass-env OPENROUTER_API_KEY
```

Forwarding is by name only: values never land in `docker-compose.yaml` or
`hflow-bundle.json`, and a requested variable that is absent from the launch
environment is refused. `hflow deploy --pass-env NAME` records the names in the
bundle manifest and generated `DEPLOY.md` so the platform operator knows what
every task environment must provide.

## Bucket data roots: `--data-root gs://bucket/prefix`

To process recordings directly from an object store, use the bucket prefix
as the data root.

```bash
hflow up --pipeline pipeline.py --data-root gs://my-bucket/robot-data
hflow ingest landing/run_0001.mcap
```

- **No data mount.** The App receives the bucket URL as its data root.
  Episode URIs resolve relative to that prefix.
- **The task venv gets the `[bucket]` extra** (obstore) and every task spools
  through an etag-validated local mirror under the containers'
  `XDG_CACHE_HOME` (the user-venv volume), so downloads persist across
  container restarts and are shared by all stages.
- **The bundle defaults to `./runtime`** (a bucket has no local directory to
  host it; override with `--bundle-dir`), and XCom's file store moves to the
  bundle-local `xcom/` directory. If your default data root is local and
  already has a bundle, pass `--bundle-dir ./runtime` to `ingest`, `status`,
  and `down` to select the bucket deployment.
- **Credentials pass through, never in.** GCS: on GCE/GKE the containers
  reach the instance metadata server and need nothing at all; elsewhere the
  renderer mounts your `GOOGLE_APPLICATION_CREDENTIALS` file (or gcloud's
  application-default-credentials file) read-only. S3/Azure: the standard
  environment variables (`AWS_ACCESS_KEY_ID`…, `AZURE_STORAGE_ACCOUNT_NAME`…)
  are wired through as `${VAR}` references for the variables set in your
  shell at render time (variable *names* only; values never land in the
  bundle). Export the credentials before `up` (and before any later
  `docker compose up`), and re-run `up` after changing *which* variables you
  use.

Canonical episodes, contact sheets, sync-completion markers, and catalog
appends all publish back to the bucket; `hflow curate --catalog
gs://my-bucket/robot-data/catalog` then works from any machine with read
access.

## Remote runtimes: `--airflow-url`

`ingest` and `status` can address a runtime that is not on this machine --
a team Airflow, or a hosted workspace whose operator handed you a URL, a DAG
id, and a credential ([docs/HOSTING.md](./HOSTING.md)). No bundle directory
is involved:

```bash
export HFLOW_AIRFLOW_TOKEN=...   # or HFLOW_AIRFLOW_USERNAME + HFLOW_AIRFLOW_PASSWORD
hflow ingest episodes-in/run_0001.mcap \
  --airflow-url https://workspace.example.com --dag-id kitchen_ingest
hflow status --airflow-url https://workspace.example.com --dag-id kitchen_ingest
```

To reuse the same workspace across commands, export `HFLOW_AIRFLOW_URL`
and `HFLOW_AIRFLOW_DAG_ID`. See [environment settings](./ENVIRONMENT.md#runtime-configuration)
for credential and bundle precedence. Remote `status` reports health,
DAG registration and recent runs over the REST API.

## `status`: diagnostics

```bash
hflow status
```

prints the API URL, Airflow's own per-component health, and the
`docker compose ps` service table, plus a plain-language hint for each
unhealthy component, because component names don't explain consequences:

```text
health:  UNHEALTHY (dag_processor=unhealthy, metadatabase=healthy, ...)
hint:    dag_processor is unhealthy: DAG files are not being parsed, so the
         ingest DAG never appears or updates -- check `docker compose logs
         airflow-dag-processor`
```

Inspect a service with `docker compose --file data/runtime/docker-compose.yaml logs <service>`.

## `down`: what stops, what survives

```bash
hflow down              # stop containers; all state survives
hflow down --volumes    # full reset: also remove the named volumes
```

Plain `down` stops the containers; the next `up` is fast. `--volumes`
additionally discards the two named volumes:

- **the Postgres volume**, Airflow's metadata DB: run history, task states,
  the admin user (recreated from `.env` on the next `up`);
- **the user-venv volume**: the built venv and the pinned-ffmpeg cache; the
  next `up` rebuilds and re-downloads both.

Your **data root is not a volume** and is never touched by `down`: episodes,
the catalog, and manifests survive even a `--volumes` reset. So does the
bundle's `.env` (it's a file, and re-renders preserve it); delete the bundle
directory itself if you want fresh secrets.

## Bring-your-own Airflow: `hflow deploy`

If you already operate an Airflow 3 deployment (Astronomer, Amazon MWAA,
Cloud Composer, or self-managed), skip the Compose runtime entirely:

```bash
hflow deploy --pipeline pipeline.py --data-root-uri s3://my-bucket/robot-data
```

This emits plain files under `./deploy/` (or the directory passed with
`--output-dir`) and calls no platform API. Use `--requirements` to provide a
user requirements file for the task venv; it has the same meaning here as for
`hflow up`. The output contains the same
five ingest DAGs the Compose runtime generates (one set of templates, rendered
against your data root and your workers' venv interpreter, overridable with
`--venv-python`; each file is named after its dag id so synced dags/ folders
never collide),
your `user/` files, an `.airflowignore` so platforms that sync `user/` inside
the dags folder never parse your pipeline in Airflow's own environment, and a
**`DEPLOY.md`** with the concrete values already filled in: where `dags/` and
`user/` go per platform, the `HFLOW_USER_DIR` environment variable that
tells the DAG where `user/` landed, the task venv's package list, and the
trigger call.

The data root must be a supported object-store prefix (`s3://`, `gs://`, or
Azure) or an absolute filesystem path every worker mounts. Relative paths
cannot mean the same thing on remote workers, so they are refused at render
time. Bucket deployments install the `hflow[bucket]` extra in the task venv,
use the provider's standard credentials, and spool processing through an
etag-validated local mirror. Set `HFLOW_MIRROR_DIR` to place that cache on
appropriate worker-local storage. Canonical episodes, artifacts, completion
markers, catalog appends, and curation manifests publish back to the bucket.

## Troubleshooting

**An ingest DAG never appears / `ingest` keeps 404ing.** Health can be green
while a DAG file fails to import; component health says nothing about
parsing. Check the parser's logs:

```bash
docker compose --file data/runtime/docker-compose.yaml logs airflow-dag-processor
```

`up` itself waits for registration and, on timeout, points here; a 404 from
`ingest` prints the same hint (right after a fresh `up`, the DAG may still
be parsing; retry in a few seconds).

**Port 8080 is taken.** For a bundle that does not exist yet, pass the port:
`hflow up --api-port 9090` (1 to 65535; anything outside that is refused before
the bundle is rendered). For one already rendered, the `.env` on disk wins
(re-renders never overwrite a preserved `.env`, so `--api-port` does nothing
there and editing does stick): `hflow down`, edit `API_PORT`, `hflow up`
again. The API binds to `127.0.0.1` by default (`API_BIND_HOST` in `.env`
widens it deliberately), so two bundles on different ports coexist fine.

**`up` failed partway.** Whatever started is deliberately left running: the
state *is* the diagnosis. `hflow status` to look, `docker compose ... logs
<service>` to dig, `hflow down` to clear it.

**Edited the pipeline, runtime still runs the old code.** `user/` is a copy,
refreshed at render time: re-run `hflow up` (idempotent; running
containers pick up the new files, secrets survive).

## Runtime overhead

Airflow scheduling and interpreter startup add seconds per task.

Use `app.test()` for local iteration. For scheduled processing, submit
several episodes in one `ingest` call to share scheduling costs across
a batch. Select a `--profile` to limit the stages. Use `--online` to
remove the stagger between batch starts.

## See also

- [Porting guide](./PORTING.md): wrapping your existing QC code; the
  `app.test()` dev loop this page graduates from
- [Architecture](./ARCHITECTURE.md): why the runtime is provisioned, not
  imported; deployment modes; the failure taxonomy behind the gate
- [Catalog and curation](./CATALOG.md): querying what the runs recorded
- [How HFlow fits the robotics data stack](./INTEGRATIONS.md): the boundary
  between HFlow, Airflow, object storage, and downstream tools
