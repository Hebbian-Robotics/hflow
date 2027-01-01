# Hosting HFlow: the data-plane contract

HFlow operates one [single-tenant workspace](./ARCHITECTURE.md#tenancy)
per data root. Operators hosting multiple teams provide authentication,
access controls and isolation between workspaces. An external service can
submit work and track results using manifests, states and references.
Episode bytes stay in the workspace and its workers.

For stateless containers or batch workers without a durable catalog, use the
[embedded worker workflow](./how-to/run-embedded-workers.md):
`App.process_many(record=False)` with a task-local workspace and caller-owned
result delivery. The bucket-workspace requirements below describe durable,
remotely accessible workspaces, not a requirement to persist stateless jobs.

## The workspace

[`Workspace`](../src/hflow/workspace.py) defines the layout under a data
root. `Workspace.ensure_identity()` creates `workspace.json` only when
absent. Preserve that marker when you move a workspace to keep its ID.

Two rules a hosted workspace must follow:

- **Bucket data roots only.** Local roots record host-absolute paths as
  durable catalog URIs; those are dead on arrival across any client/server
  split. Bucket roots record `gs://`/`s3://`/`az://` URLs, which any
  authorized reader can resolve.
- **Scoped credentials per workspace.** `BucketStorageRoot(url,
  store_options=...)` injects explicit per-root store configuration
  (credentials, region, endpoint) instead of mutating the process
  environment, so one process can hold several workspaces' distinct,
  least-privilege credentials. Storage-level isolation is only real when
  each workspace's credential reaches exactly its own prefix.

## What crosses the control boundary

| Artifact | How to use it |
|---|---|
| [Pipeline manifest](../src/hflow/manifest.py) | Run `hflow manifest` or `App.manifest()` in the author's environment. Producing the manifest executes pipeline declarations. Treat the registered steps, versions and gates as the author's claims. |
| [Bundle manifest](../src/hflow/runtime/_bundle.py) | Provision from `hflow-bundle.json`, emitted by `hflow up` and `hflow deploy`. It lists the runtime configuration and the names of forwarded environment variables. |
| [Trigger configuration](../src/hflow/runtime/_client.py) | Call `AirflowClient.ingest()` to build and submit the Airflow DAG run. Supply a stable `dag_run_id` for retries. |
| Run states | Use `hflow status --airflow-url ...` or `hflow.runtime.describe_remote_status` for health, registration and recent runs without local files. |
| [Catalog facts](./CATALOG.md) | Exchange URIs, measurement values, coverage reports and stale lists. Media stays in the workspace. |

## Driving a workspace remotely

`hflow ingest`/`hflow status` address a runtime by URL instead of a local
bundle directory ([RUNTIME.md](./RUNTIME.md#remote-runtimes---airflow-url)).
`AirflowClient` authenticates with either the Compose bundle's
username/password flow or a **pre-issued bearer token**
(`hflow.runtime.BearerToken`) -- the shape where a control plane mints
scoped, expiring tokens per workspace and the SDK never sees an admin
password.

## The environment injection contract

Use the [environment reference](./ENVIRONMENT.md#runtime-configuration) for
variable names, defaults, and remote runtime selection. Generated DAG tasks
export `HFLOW_DATA_ROOT` before importing the pipeline, so an App without an
explicit `data_root` uses the deployment's workspace.

On shared workers, point `HFLOW_MIRROR_DIR` at per-job ephemeral storage to
keep tenant data out of a shared cache. If you manage the media tools, bake
them into the worker image and set `HFLOW_FFMPEG` and `HFLOW_FFPROBE`
(see licensing below).

Step configuration and credentials stay in the customer's own client code via
the environment, exactly like the examples. `hflow up --pass-env NAME` forwards
an explicit variable into Compose services by name without writing its value to
the bundle; `hflow deploy --pass-env NAME` records the same operator requirement
in the bundle manifest and generated `DEPLOY.md`.

## Run semantics live in the library

Use [`hflow.stage_execution`](../src/hflow/stage_execution.py) for the
same batch planning, pipeline loading, per-episode accounting and
[budget gates](./RUNTIME.md#the-five-ingest-dags-a-master-and-four-stage-sub-dags)
as the generated DAGs. Bundles pin HFlow to the renderer's version.
`App.process_many()` provides bounded in-process concurrency and ordered
reports without stage budgets or retries.

Hosted executors can limit a stage invocation to registered steps without
forking those semantics:

```python
from hflow.stage_execution import process_stage_batch

counts = await process_stage_batch(
    app,
    episode_uris,
    "meta",
    orchestrator_run_id=run_id,
    step_names={"camera_integrity", "hand_activity"},
)
```

The filter is optional: omitting it retains complete-stage execution. Unknown
names or names from another stage fail before episode I/O, unselected steps
write no catalog outcome, and partial metadata runs preserve quarantine from
unselected gates. The built-in Airflow bundle exposes the same operation
through repeatable `hflow ingest --step NAME` flags and the SDK's
`AirflowClient.ingest(..., step_names=...)` argument.

Configure shared schedulers through the [runtime bundle](../src/hflow/runtime/_bundle.py).

- Assign each pipeline a unique `dag_id`. For example, the master
  `acme__kitchen_ingest` produces the stage DAG `acme__kitchen_sync`.
- `task_queue` stamps every stage task with an Airflow queue, so a
  workspace's tasks route to its own worker pool. LocalExecutor ignores it.
- Set `xcom_objectstorage_url` to a shared bucket for multi-host execution.
  Small payloads travel through the metadata database. The default
  `file://` store can therefore appear to work until workers on different
  hosts need to share a larger batch plan.
- `api_bind_host` widens the api-server bind past loopback for a data plane
  fronted by its own gateway; the Postgres password is generated per bundle.

## Trust model

**The workspace is the trust boundary.** Inside one workspace, pipeline code
is trusted: the two-venv split is *dependency* isolation, not a security
boundary. Today, task processes can reach the runtime's ambient environment
-- including the workspace's storage credentials -- and have unrestricted
network egress (the documented enrichment pattern requires egress). The
generated-code path validates identifiers and quotes user-supplied literals.
For tenant SQL, use [constrained curation](./CATALOG.md#query-from-python-or-the-cli).
The default DuckDB connection allows local file access.

Consequences for a hosted deployment:

- Isolation between customers is **infrastructure per workspace** --
  separate compute, separate bucket (or rigorously scoped per-prefix
  credentials), separate Airflow -- not anything inside the engine.
- Per-workspace isolation does **not** contain a supply-chain compromise
  *within* a workspace. Customer `requirements.txt` installs run arbitrary
  code as root at provision time, task processes hold the workspace's storage
  credentials, and egress is open -- one malicious dependency can exfiltrate
  that workspace's corpus. Mitigations (dependency lockfiles/scanning,
  short-lived scoped storage credentials, an egress policy) are the
  operator's infrastructure to provide today; see the limits below.

## Current limits

- **No metering or quotas.** `check_runs.duration_s` records per-step wall
  time, but everything in the catalog is written by the pipeline's own code
  -- treat it as informational, and meter from your orchestrator and storage
  inventory instead.
- **No deletion, retention, or erasure operation.** The catalog is
  append-only and quarantine never deletes. Robot episodes are video of
  real places and people: if your workspaces hold personal data, plan
  retention and erasure obligations at the storage layer, because the
  engine offers no episode-level erasure today.
- **No remote catalog result-submission API.** Catalog-recording workers write
  the catalog directly, so those workers need credentials for its store.
  Embedded workers can instead disable catalog appends and return in-memory
  reports through their caller's result channel; that does not populate a
  durable HFlow catalog.
- **No tenant-facing log or metrics API.** Observability is Airflow's own
  UI and task logs on the workspace.
- **The [workspace server](./SERVE.md#trust-posture) is unauthenticated.**
  Enforce per-user identity and workspace access at your gateway and block
  direct access to the server.
- **Budget for idle services.** The [Airflow stack](./RUNTIME.md#runtime-overhead)
  consumes several GB of RAM even between runs.
- **Reprocessing after upgrades.** `pipeline_version` incorporates
  `hflow.behavior.TRANSFORM_BEHAVIOR_VERSION`. A package release alone
  leaves this identity unchanged. After a behavior version change, use
  `hflow stale` to identify sources for reprocessing. Curation queries
  can pin exact versions while the catalog contains mixed results.
- **ffmpeg licensing**: the pinned build is BtbN's **GPL** variant (it
  carries the H.264 encoder the canonical transform needs). GPL source
  obligations attach to **redistribution** -- shipping worker images or
  bundles that contain it triggers them, not running it server-side --
  and a commercial deployment encoding H.264/H.265 at scale should review
  codec patent posture. Bake an operator-managed binary via
  `HFLOW_FFMPEG` when that review says so.

## See also

- [Workspace tenancy](./ARCHITECTURE.md#tenancy)
- [RUNTIME.md](./RUNTIME.md) -- the Compose runtime, bucket data roots, and
  remote runtime addressing
- [CATALOG.md](./CATALOG.md) -- the catalog's tables, views, and concurrency
  idioms
