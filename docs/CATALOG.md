# Query and curate Physical AI datasets

Use SQL to select episodes for a dataset and write a Parquet manifest.
[DuckDB](https://duckdb.org/) reads the catalog directly from Parquet
files under your data root without a database service.

## Recording runs

Use `app.process()` for ingest. In the development loop, `app.test()` only
writes to the catalog when you pass `record=True`. Both report the
[append result](../src/hflow/catalog.py) through `report.catalog_entry`.

```python
report = await app.process("episode_0001.mcap")
if entry := report.catalog_entry:
    print(entry.episode_id, entry.run_fingerprint, entry.written)
```

Ingest stores canonical outputs under
`<data_root>/episodes/<stem>-<source-identity-hash>/` so sources with the
same basename can coexist.

For a targeted backfill, `step_names=` records only the selected registered
steps:

```python
report = await app.process(
    "episode_0001.mcap",
    stages={hflow.Stage.META},
    step_names={"camera_integrity"},
)
```

Unselected steps do not receive `skipped` rows and therefore remain eligible
for later execution. A partial metadata run retains existing quarantine from
unselected or errored critical checks; successfully re-running a selected gate
replaces that gate's prior quarantine state.

Each append writes `<episode_id>-<run_fingerprint>.parquet` in each
[episode table](../src/hflow/catalog.py) under `<data_root>/catalog/`.
To see the exact columns and types available in your workspace, run this
in [DuckDB UI](#explore-in-duckdb-ui) or on an open catalog connection.

```sql
SELECT table_name, column_name, data_type
FROM information_schema.columns
WHERE table_schema = 'main'
ORDER BY table_name, ordinal_position
```

The separate [ingest failure ledger](../src/hflow/ingest_ledger.py) records
attempts that produced no episode row. Use `source_uri` to identify the
recording, since it may never have acquired an `episode_id`. For triage,
read the original `error_type` and `message` alongside `failure_kind`.
The classification is a heuristic preserved at write time. Ingest classifies
`SourceNotConforming` as `source-unsupported` and unknown failures as
`infrastructure`.

These durability rules govern writes:

- **Content identity.** The [episode ID](../src/hflow/catalog.py) is a prefix
  of the canonical file's SHA-256 digest. A new `pipeline_version` changes
  the canonical bytes and therefore the episode ID.
- **Create-if-absent**: an append whose `(episode_id, run_fingerprint)` file
  already exists is a no-op (`written=False`). Consecutive identical outcomes
  deduplicate. If an outcome recurs after a different append for the same
  episode or source, it gets a new occurrence fingerprint and timestamp.
  For a single critical check,
  error → success → identical error ends with `status = 'unverified'`, and
  success → error → identical success ends with `status = 'ok'`.
- **Append, never overwrite**: when a check's results are no longer comparable,
  bump its explicit version. Re-running then adds rows under the new
  `check_version` next to the old ones. The corpus is assumed permanently
  mixed-version; curation picks.
- **Provenance, not identity**: `orchestrator_run_id` records which
  orchestrated run recorded the row (the generated Airflow DAGs pass their
  stage sub-DAG's own run id; a local run records NULL). It is deliberately
  outside `run_fingerprint`, or a rerun producing the same outcome would stop
  deduplicating. So it names the run that FIRST recorded an occurrence, and since
  filters read the latest row per source, selecting on it answers "whose work
  is the current answer" rather than "which runs ever touched this".

Every table file in an append carries the same `recorded_at` timestamp.
The writer creates the dependent files first. Creating the `episodes`
file commits the append. The winner repairs only the dependent files that
already existed, since a concurrent writer or crashed attempt may have
given them a different timestamp. Replaying a committed append repairs
any remaining mismatch.

`App.process` reuses the canonical file's content ID for the append when
the local device, inode, size, modification time and status change time
still match. A change during a check or enrichment triggers a fresh hash.
A standalone `Catalog.append_episode` always hashes the file it receives.

### Occurrences and delayed retries

The outcome hash still depends only on content and versions. First occurrences
keep their existing filenames. A recurring outcome's `run_fingerprint` is
`<outcome-hash>.<scope-hash>`, where the scope hashes the preceding append's
episode identity and fingerprint. It contains no random value and does not
change canonical bytes, `episode_id`, `pipeline_version`, or check versions.
The preceding append is selected using the same timestamp/fingerprint ordering
as curation. Selective-stage runs participate in this history too, so a full
run cannot replay an old success over a later metadata-only failure. Checks
omitted from a selective run retain their own latest recorded results.

Without an explicit execution identity, identical current content is treated
as a retry; identical historical content is treated as a new occurrence. Content
alone cannot tell a delayed retry from a fresh execution. Callers that need
retries to remain idempotent across intervening executions must persist an
`execution_id` **before the first attempt** and reuse it:

```python
report = await app.process("episode_0001.mcap", execution_id="durable-task-attempt-42")
```

`Catalog.append_episode()` accepts the same argument. With an explicit id, the
scope hashes that id instead of the predecessor. The same id and outcome always
address the original append, even after another execution commits or a writer
crashes before returning. A new execution must get a new id. If a retry actually
produces a different outcome, that different content still gets its own append.
Do not reuse an id across fresh executions that may return to an older outcome.
The scheduler's provenance-only `orchestrator_run_id` is not used as this token.

Implicit appends scan episode history, including syncing the bucket mirror.
Explicit execution IDs avoid this scan. Concurrent outcomes are ordered by
`recorded_at` and fingerprint. Synchronize worker clocks
to keep time ordering meaningful.

## Querying

HFlow stores the catalog as Parquet and queries it with DuckDB 2.0.
The `~` and `!~` operators match anywhere in a string. For list lambdas
use `lambda value: expression`.

### Explore in DuckDB UI

Start DuckDB's browser UI over the default local catalog:

```bash
hflow catalog ui
```

The command works before the first ingest. It creates the empty catalog root,
opens the UI at `http://127.0.0.1:4213`, and waits for the first completed
append. When that append lands, HFlow replaces the empty in-memory relations
with the normal Parquet-backed views on the same DuckDB connection. The open UI
can then query `episodes`, `measurements`, `check_runs`, and the other views
listed below. Start the explorer first, then trigger the runtime in another
terminal.

Point it at another local catalog or keep it headless with:

```bash
hflow catalog ui --catalog data/egocentric/catalog
hflow catalog ui --catalog data/egocentric/catalog --no-browser
```

Object-store catalogs work the same way when the optional bucket backend is
installed (`uv sync --extra bucket`) and provider credentials are available:

```bash
hflow catalog ui --catalog s3://robot-data/production/catalog --no-browser
hflow catalog ui --catalog gs://robot-data/production/catalog --no-browser
```

For bucket catalogs, `catalog ui` validates the existing `format_version`
marker and never creates or changes objects in the bucket. It syncs append-only
Parquet table files into the local mirror under `HFLOW_MIRROR_DIR` (or
`$XDG_CACHE_HOME/hflow/mirrors`) before DuckDB opens, then re-syncs on its poll
interval so the first and later completed appends become visible in the open UI
without a restart. The default poll interval is 0.5 seconds; each tick lists the
catalog table prefixes and downloads only the files the mirror still lacks,
which is fine for an interactive laptop session. DuckDB reads the mirror only
and continues to listen on loopback. A valid empty bucket catalog -- marker
present, no Parquet rows yet -- starts the UI and waits for its first completed
append the same way a local empty catalog does. Local catalogs may still be
created on startup when the directory does not exist yet; remote catalogs must
already exist.

DuckDB UI listens on loopback. When HFlow is running on another machine, run
the second command there and forward the port from your laptop:

```bash
ssh -N -L 4213:127.0.0.1:4213 user@remote-host
```

Then open `http://127.0.0.1:4213` on the laptop. The first launch needs network
access so DuckDB can install its `ui` extension and the browser can load the UI
assets. DuckDB UI is an unrestricted local SQL explorer, so keep the port on
loopback and use a tunnel instead of exposing it publicly.

This command is separate from [`hflow serve`](./SERVE.md). `catalog ui` is
DuckDB's browser over the catalog (local or synced from a bucket). `serve` is
HFlow's optional workspace REST API and does not ship a browser client.

### Query from Python or the CLI

Curation takes exactly one read-only `SELECT` statement. Common table
expressions count, and so do the SELECTs that do not start with the word:
`FROM episodes WHERE status = 'ok'`, a parenthesized `(SELECT ...)`, and
`VALUES` are all accepted. Anything that is not one read-only SELECT is
refused before it reaches the catalog, including multiple statements, DDL,
`PIVOT` (DuckDB rewrites it into a `CREATE` followed by a `SELECT`), and the
introspection forms `DESCRIBE`, `SUMMARIZE`, `SHOW` and `PRAGMA`. Those last
four parse as SELECT but describe columns rather than selecting episodes, so
a manifest built from one has no `episode_id` and every consumer refuses it.

```python
import hflow

report = hflow.curate(
    "data/catalog",
    "SELECT episode_id, uri FROM episodes WHERE status = 'ok'",
    output="data/manifest.parquet",
)
print(report.summary())
```

or on the command line:

```bash
hflow curate "SELECT episode_id, uri FROM episodes WHERE task = 'fold_napkin'" \
    --catalog data/catalog --output data/manifest.parquet
```

For a query stored in a file, pass `--sql-file` instead of the positional SQL
string:

```bash
hflow curate --sql-file query.sql \
    --catalog data/catalog --output data/manifest.parquet
```

Pass exactly one of the positional SQL string or `--sql-file`; passing both or
neither is an error.

The manifest is written **manifest-last**: to a temp file, renamed into place
only after the query completed, so a partial manifest is unreachable.

The same API accepts object-store locations when the optional backend is
installed (`uv sync --extra bucket`):

```python
app = hflow.App("pipeline", data_root="s3://robot-data/production")
report = hflow.curate(
    "s3://robot-data/production/catalog",
    "SELECT episode_id, uri FROM episodes WHERE status = 'ok'",
    output="s3://robot-data/manifests/training.parquet",
)
```

Provider credentials come from the standard AWS, GCP, or Azure environment.
Workers process local files in an etag-validated mirror (override its base with
`HFLOW_MIRROR_DIR`), while canonical episodes, artifacts, completion markers,
catalog rows, and manifests publish to the bucket. Catalog table files are
append-only and content-named, so a mirror only downloads rows it does not yet
have.

For SQL supplied by other users, pass `constrained=True` to
[`curate()` or `open_catalog_connection()`](../src/hflow/curation.py).
HFlow loads the catalog into memory, disables external access and automatic
extension loading, and locks the connection configuration. When writing a
manifest, only its private staging directory is available to the query.
The default connection allows unrestricted local exploration.

`curate()` also enforces the single-SELECT rule, including in report-only
mode (`output=None` or CLI `--dry-run`). A raw connection leaves statement
selection to the caller. See the [hosting trust model](./HOSTING.md#trust-model).

### The view surface

Use `hflow.open_catalog_connection(catalog_root)` to query the same
[views](../src/hflow/curation.py) as `curate()`.

| Relation | What each row represents |
|---|---|
| `episodes_raw` | One append, including earlier generations of a source. The episode row carries the URI, versions, metadata, quarantine state and time bounds. |
| `episodes_latest` | The newest append per source URI, falling back to episode ID when the URI is null. |
| `episodes` | The same current generation with [status](#worked-queries) and a column per numeric measurement key. Booleans appear as 0 or 1. |
| `check_runs` | One step invocation, including its version, outcome and any error. |
| `measurements` | One key and typed value per step result. |
| `observations` | One field of a timestamped observation. |
| `tags`, `intervals` | One tag or labeled time span. |
| `ingest_failures` | One failed attempt without an episode row. |

`check_runs_latest` selects the latest committed run per episode ID and
check name. `observations_latest`, `tags_latest` and `intervals_latest` keep
only evidence from those runs. `measurements_latest` also selects one value
per episode ID and key. When a check errors or drops a key, its older value
disappears and the corresponding wide column reads `NULL`. Join these views
to `episodes` by `episode_id` to restrict evidence to current generations.

### Timestamped observations

Episode measurements summarize a check. Observations retain the repeated
evidence behind that summary without creating thousands of wide-view columns:

```python
return hflow.CheckResult(
    measurements={"hand_count/agreement_fraction": agreement_fraction},
    observations=[
        hflow.Observation(
            observation_id=f"frame:{frame_index}",
            timestamp_ns=frame_timestamp_ns,
            values={
                "reference": reference_hand_count,
                "prediction": predicted_hand_count,
                "agreement": reference_hand_count == predicted_hand_count,
                "model": model_name,
            },
        )
    ],
)
```

The stored table is long-format: one row per observation value. Pivot only the
fields needed for a comparison:

```sql
SELECT * FROM (
    PIVOT observations_latest
    ON key IN ('reference', 'prediction', 'agreement', 'model')
    USING first(coalesce(CAST(value_double AS VARCHAR), value_text,
                         CAST(value_bool AS VARCHAR)))
    GROUP BY episode_id, check_name, check_version, observation_id, timestamp_ns
)
```

Use the raw `observations` table and pin `check_version` when comparing old and
new model or prompt configurations; `observations_latest` is the current result.
Observations are intended for sparse check output. Dense numeric telemetry
belongs in an episode channel (including an `@app.derive(...)` channel), not in
the catalog.

### Naming measurement keys

Because every numeric key becomes a column of the wide view, key names are a
queryable surface with no rename path: old rows keep the old name forever.
Use these conventions to keep the columns unambiguous.

**One key, one owner.** Every step of a run shares that run's fingerprint and
timestamp, so two steps recording the same key on one episode is a tie
`measurements_latest` resolves arbitrarily -- one value silently disappears,
and the survivor is attributed to whichever step the reader assumes. The runner
refuses this at the point it happens, naming both steps. Prefixing keys with
their topic avoids it by construction; where a quantity is genuinely
episode-scoped, prefix it with the check instead.

**Keys must be distinct under DuckDB's ASCII case-insensitive identifier
comparison.** `/Camera/score` and `/camera/score` cannot coexist as wide
columns, even when quoted in SQL. Only ASCII letters are folded: `/Ä/score`
and `/ä/score` remain distinct. Reusing the exact same key across episodes is
supported. HFlow preserves the original spelling and values; it never
lowercases, merges, or renames stored evidence.

Conflicting keys within a run are refused before recording. Separate appends
can each be valid on their own, so HFlow also validates the complete key set
when opening a catalog's wide view. Snapshot export opens the catalog through
the same validation before writing its tables.
Conflicts across episodes, appends, or older catalogs cause curation and
snapshot export to refuse with both original names. Any existing manifest or
snapshot destination stays intact. Rename one key at its producer so that the
names differ beyond ASCII letter case. This does not repair old evidence:
the append-only catalog retains the original keys.

For an already ambiguous catalog, inspect the long `measurements` table
directly with DuckDB instead of opening HFlow's wide views. Keys here are
string values, so equality distinguishes their exact spelling:

```sql
SELECT episode_id, run_fingerprint, check_name, key,
       value_double, value_bool, value_text
FROM read_parquet('data/catalog/measurements/*.parquet', union_by_name=true)
WHERE key IN ('/Camera/score', '/camera/score')
ORDER BY episode_id, key;
```

**Name keys `<topic>/<metric>_<unit>`.** The topic prefix is what keeps two
cameras (or two checks) from colliding, and it also keeps a key from clashing
with an episode column like `task` or `uri`. Two namespaces are not yours to
take, and both are refused at append time rather than resolved silently: an
episode column name, refused naming the check, the key, and the column it
shadows; and anything starting with `artifact/`, which is reserved for the URIs
the framework publishes -- a snapshot export treats every key under that prefix
as media, so a user key there would ship as media the pipeline never produced.
Keys containing `/` need double quotes in SQL:

```sql
SELECT episode_id,
       "/wrist_cam/compressed/black_frame_pct" AS black_pct,
       "/wrist_cam/compressed/decode_deficit_pct" AS decode_deficit_pct
FROM episodes WHERE black_pct < 5.0 AND decode_deficit_pct = 0.0
```

The built-in `camera_frame_stats` check keeps two deficits separate:
`frame_deficit_pct` measures missing messages against the expected rate, while
`decode_deficit_pct` measures messages present whose frames did not decode.

**Omit unavailable values.** The catalog refuses NaN and infinity at
append time, naming the check and key. Coverage still records that the
check ran when it omits a measurement.

**End the key with a known unit.** The [workspace server](../packages/hflow-server/src/hflow_server/_catalog.py)
infers units from the last underscore-delimited token. For example, use
`_dps` for degrees per second, since `_deg_per_s` ends in seconds. Reserve
`duration` in time measurements for episode length. The server can use
such measurements to reconstruct a missing timeline.

### Worked queries

For a training dataset, start with the [pipeline's default selection](../src/hflow/dataset.py).
Inspect the generated SQL before writing any files.

```bash
hflow dataset create clean --print-sql
hflow dataset create clean
```

The command writes an immutable selection at
`manifests/clean-<timestamp>.parquet` and matching JSON with the SQL,
version requirements, row count and coverage. Pass the Parquet file to
`hflow export snapshot --manifest`. Use `--sql` to replace the policy
while keeping the same output and provenance.

The default query selects current source generations matching the pipeline
and schema versions. It also checks **both** episode status and step
completion.

| `episodes.status` | Meaning, in precedence order |
|---|---|
| `quarantined` | A critical check rejected the episode and the quarantine remains in effect. |
| `unverified` | A critical check's latest run errored without a verdict. |
| `ok` | Neither condition applies. Some steps may still be missing or unfinished. |

Only `ok` qualifies. A critical rejection counts as a completed check,
but excludes the episode. Conversely, a noncritical error leaves status
unchanged but disqualifies the episode because the latest run of every
registered check and enrichment must have [settled](../src/hflow/steps.py)
at its current version. An earlier success cannot fill that gap.
Evidence-only checks count as `measured`, and replaced defaults as
`superseded`. A skipped step still has work to do.

Custom SQL applies only the filters you supply. For example, this query
uses the [quickstart's](../examples/quickstart.py) `black_pct` measurement
and excludes both rejected and unverified episodes. It omits the default
version and completion requirements.

```sql
SELECT episode_id, uri FROM episodes
WHERE task = 'fold_napkin'
  AND status = 'ok'
  AND black_pct < 1.0
```

Pinning a check version by hand (the mixed-version-corpus reality).
`check_version` is an opaque identifier declared by the pipeline, not an
ordered number, so pin exact values (or filter
`recorded_at`), never compare with `>=`:

```sql
SELECT episode_id, value_double AS max_velocity
FROM measurements
WHERE key = '/joint_states/max_abs_velocity'
  AND check_version = 'joint-motion-v2'   -- from the pipeline or check_runs
```

Tags: e.g. every episode a non-critical check failed (`failed:<check>` is
recorded automatically; quarantine tags live on the episode row instead):

```sql
SELECT episode_id, check_name, tag FROM tags_latest WHERE tag LIKE 'failed:%'
```

Intervals: total recording-gap time per episode from the built-in timestamp
check (`gap:<topic>` labels; `joint_discontinuity:<topic>` works the same):

```sql
SELECT episode_id, sum(end_ns - start_ns) / 1e9 AS gap_seconds
FROM intervals_latest WHERE label LIKE 'gap:%'
GROUP BY episode_id ORDER BY gap_seconds DESC
```

Find sources with identical recorded content even when their provenance
differs. Joining the latest digest to current episodes keeps repeated
appends and superseded generations out of the count.

```sql
SELECT evidence.value_text AS digest, count(*) AS copies, list(episode_id) AS episodes
FROM measurements_latest evidence JOIN episodes USING (episode_id)
WHERE evidence.key = 'content_digest'
GROUP BY digest HAVING count(*) > 1
```

### Cohort statistics

Per-episode checks record evidence; cohort math (z-score, percentile) is a query over the catalog.

```sql
SELECT episode_id,
       "/joint_states/message_rate_hz" AS rate_hz,
       (rate_hz - AVG(rate_hz) OVER ()) / STDDEV(rate_hz) OVER () AS rate_hz_z,
       PERCENT_RANK() OVER (ORDER BY rate_hz) AS rate_hz_pct
FROM episodes
WHERE task = 'fold_napkin'
```

Alias a topic-prefixed key once, as above, and the rest of the query stays
readable.

Cohort statistics are corpus-relative. The z-score depends on which rows the query runs over, including any WHERE clause applied before the window, so compute the window over the same filtered cohort you intend to cut. Also note that STDDEV over a single-row cohort is NULL, which is the correct answer: one episode has no cohort to compare against.

### Finding stale episodes to reprocess

The corpus is assumed permanently mixed-version, so "reprocess everything" is
never the plan; the plan is to find exactly which sources are behind and
re-ingest only those. `hflow.stale_episodes()` compares each source's **latest**
cataloged run against the versions you pass:

```python
stale = hflow.stale_episodes("data/catalog", pipeline_version=app.pipeline_version)
for episode in stale:
    await app.process(episode.source_uri)
```

or on the command line, where stdout is exactly the pipeable source-URI list:

```bash
hflow stale --catalog data/catalog --pipeline pipeline.py | xargs hflow ingest
```

`--pipeline` imports your pipeline file and compares against its current
`pipeline_version` plus the current episode format version; pass
`--pipeline-version <hash>` instead to compare against a known hash without
importing anything. Staleness follows the source recording, not the episode
id: reprocessing mints a new content-addressed `episode_id`, and a source
whose newest run already carries the current versions is not stale.

Add `--exit-code` to make the command exit 1 when any stale episode is found,
so a CI job or a pre-training checklist can fail on drift the way
`hflow doctor` already does:

```bash
hflow stale --catalog data/catalog --pipeline pipeline.py --exit-code
```

Without the flag the command exits 0 when the input is valid, so existing
pipes into `xargs hflow ingest` keep working. A blank `--pipeline-version`
value is invalid and exits 2.

### Coverage denominators

Every `CurationReport` carries (and `summary()` always prints) which checks
ran on what fraction of episodes:

```text
manifest: data/manifest.parquet (14 rows, from 20 cataloged episodes)
coverage (episodes each check ran on):
  camera_blackout: 20/20 (100%)
  joint_jumps: 20/20 (100%)
  vlm_labeling: 9/20 (45%)
```

Coverage counts episodes whose latest `check_runs_latest` status for that
step is `passed`, `failed` or `measured`. A failed verdict still counts
because the check ran. A skipped step or an error on replay leaves the
episode in the denominator only, so a step that errored or was skipped on every
episode reads `0/20 (0%)`. Defaults that the pipeline supersedes are not listed.

A critical failure skips later user checks, enrichments and media generation.
Automatic checks can still collect evidence such as duration and content
digests. HFlow runs checks without resource requirements first, then checks
with requirements. Within each group, user checks run in registration order
before automatic checks.

To keep a measurement on rejected episodes, schedule its check before the
gate. For example, a gate without resource requirements runs before a check
with `requires={"gpu"}` even if you register the GPU check first.

## Enrichment labels and artifacts

Enrichments (`@app.enrich`) record into the same tables, so their outputs
curate exactly like check evidence: `labels` become measurements (a text
caption is queryable via `value_text`), each artifact lands as a text
measurement `artifact/<name>` holding the file's URI, and tags flow to the
tags table:

```sql
SELECT episode_id, value_text AS caption
FROM measurements_latest WHERE key = 'caption'
```

## No lock-in: it's just Parquet

The views are conveniences. The files answer to anything:

```python
import duckdb

duckdb.execute(
    "SELECT key, avg(value_double) FROM read_parquet('data/catalog/measurements/*.parquet') "
    "WHERE value_double IS NOT NULL GROUP BY key"
).fetchall()
```

`pandas.read_parquet("data/catalog/episodes")` and polars equivalents work
the same way. The only reserved file is the `format_version` marker at the
catalog root (currently `1`); a breaking layout change bumps it, and readers
refuse loudly on mismatch.

When a person or another tool needs a selected snapshot rather than the
append-only catalog history, use
[`hflow export snapshot`](./how-to/export-dataset-snapshot.md). It writes
samples, latest typed measurements, artifact media index, step runs, tags, and
intervals as a portable directory of Parquet tables. Artifact URIs can be
preserved or copied into the directory; no viewer-specific package is
required.

## Troubleshooting

**`<location> is not a catalog root`.** Pass the catalog location created
beneath the data root, commonly `<data_root>/catalog`, rather than the data root
itself. A catalog root contains the `format_version` marker.

## Current limits

- The wide `episodes` view pivots **numeric** measurements only (booleans as
  0/1). Text-valued measurements stay in the long `measurements` table;
  query them there.
- A measurement key that collides with an episode column name (`task`,
  `uri`, `pipeline_version`, ...) or with the derived `status` column is
  **refused at append time**. Pivoted beside the real column, DuckDB would
  rename it to `task_1`, so `SELECT task` would silently return the metadata
  instead of the measurement. Follow the
  [naming rules](#naming-measurement-keys) and the collision cannot arise;
  appends written before this check keep their renamed ghost columns -- query
  such values in the long `measurements` table.
- The wide view binds its measurement columns to the keys present when the
  connection was opened. `hflow catalog ui` refreshes this surface after an
  initially empty catalog's first append, and `curate()` reopens per call.
  Bucket-backed UI sessions re-sync newly appended Parquet files on each poll
  so new rows for existing keys appear without a restart. If a later run
  introduces brand-new measurement keys into a long-lived UI or
  `open_catalog_connection()` session, restart that session to add those
  columns.

## See also

- [Architecture](./ARCHITECTURE.md): "Catalog and curation storage" for the
  rationale behind this design
- [Porting guide](./PORTING.md): how measurements get produced in the first
  place
- [How HFlow fits the robotics data stack](./INTEGRATIONS.md): the boundary
  between HFlow, Parquet, DuckDB, object storage, and training loaders
- [Frequently asked questions](./FAQ.md): direct answers about outputs,
  infrastructure, and project scope
