# HFlow runnable examples

Examples are executable documentation. Each one names its prerequisites, gives
one command to run, and says what successful output looks like.

Most examples use the root HFlow environment. An example with a substantial or
specialized dependency stack has its own `pyproject.toml` and tests and is a uv
workspace project. Run one from the repository root with:

```bash
uv sync --locked --project examples/path_to_example
uv run --project examples/path_to_example python examples/path_to_example/main.py
```

These projects share the repository lockfile and use the workspace copy of
HFlow, but their dependencies are not installed by a normal root `uv sync`.

## Build AI tiny-VLM autoresearch

**Use it for:** combining both public Build AI evaluation releases, deduplicating
identical image pixels, resolving contradictory teacher labels, and freezing
deduplication evidence and training/development/test manifests with HFlow, then running a bounded tiny-VLM
fine-tuning code search under a fixed CPU time allowance.

**Prerequisites:** the example's own uv environment and disk for approximately
12 GB of source Parquet plus retained images. `--download` fetches pinned public
data. Preparation needs no model; optional CPU training downloads public model
weights. A GPU, paid model API, and Gemini credentials are not required.

```bash
uv run --locked --project examples/build_ai_autoresearch \
  python examples/build_ai_autoresearch/prepare.py \
  data/build-ai-autoresearch/prepared --download
```

Writes deduplicated frames, conflict evidence, manifests, and provenance
receipts. The workflow also includes a baseline, LoRA training, agent-editable
training file, frozen selection, one-time confirmation, and model export. These are
frame-level splits, with recording
independence unavailable from the published files.

Commands, agent instructions, and evaluation limitations:
[Build AI autoresearch](./build_ai_autoresearch/README.md).

## Five-minute quickstart

**Use it for:** seeing the complete in-process lifecycle on a small multimodal
episode.

**Prerequisites:** the normal development environment from the repository root;
no Docker, scheduler, network service, or API key.

```bash
uv sync --locked
uv run python examples/quickstart.py
```

The example synthesizes `data/sample/episode_0001.mcap`, writes a canonical
episode under `data/test-runs/`, and prints the measurements from timestamp,
motion, and camera-health checks. Pass an existing MCAP path as the first
argument to process your own recording.

Code: [`quickstart.py`](./quickstart.py)

## Embedded video worker

Import local video clips and return input-ordered camera measurements as JSON
from a worker that cleans up its temporary workspace.

[Run HFlow inside a worker](../docs/how-to/run-embedded-workers.md) ·
[Source](./embedded_worker.py)

## Original source frame sampling

Extract bounded JPEG previews and JSON window records with source timestamps
and explicit keyframe fallback.

[Sample original video frames](../docs/how-to/sample-source-video.md) ·
[Source](./sample_source_video.py)

## Model scoring for source windows

Send sampled frames to an OpenAI-compatible vision endpoint and get one JSON
record per window. The example deletes each window's JPEGs after scoring.

[Score source windows with a model](../docs/how-to/score-source-windows-with-a-model.md) ·
[Source](./score_source_windows.py)

## Continuous camera motion

Stream frame-pair motion and optional shake measurements as JSON Lines with
bounded decoder and filter state.

[Stream camera motion](../docs/how-to/stream-camera-motion.md) ·
[Source](./camera_motion.py)

## Weighted measurement distributions

Summarize weighted measurements with histograms and percentiles. The example
prints a weighted mean of 18, median of 10, and 95th percentile of 90 as JSON.

[Summarize weighted measurements](../docs/how-to/summarize-measurements.md) ·
[Source](./measurement_distribution.py)

## Recommended real-episode evaluation

**Use it for:** seeing HFlow's default deterministic checks and hosted semantic
checks work together on real egocentric footage.

**Prerequisites:** the normal development environment, the `hf` CLI, network
access, and a hosted API URL in `HFLOW_HOSTED_BASE_URL`. Contact us to get
access to the hosted API.

```bash
mkdir -p data/episode-evaluation
downloaded_sample_mcap_path="$(
    hf download LightwheelAI/EgoDemo \
        'EgoStand/mcap/Thimble Removal/a8d29fea-3cf9-47f7-ad4b-4b1d0ecb7a71.mcap' \
        --repo-type dataset \
        --quiet
)"
cp "$downloaded_sample_mcap_path" data/episode-evaluation/sample.mcap

uv run python examples/evaluate_episode.py \
    data/episode-evaluation/sample.mcap \
    --hosted-base-url "$HFLOW_HOSTED_BASE_URL" \
    --camera /sensor/camera/head_left/video
```

The report includes the six automatic recording-integrity checks plus hosted
hand visibility and active manipulation. The sample's first left-camera frame
is a clear positive case, so the model evidence should report two visible hands
and active manipulation. Outputs land under `data/episode-evaluation/`.

Guide: [Evaluate your first egocentric episode](../docs/tutorials/evaluate-an-egocentric-episode.md)

Code: [`evaluate_episode.py`](./evaluate_episode.py)

## OpenAI vision check

**Use it for:** sampling an episode, making a contact sheet, and calling an
OpenAI vision model from an HFlow check.

**Prerequisites:** an OpenAI API key and the optional `openai` dependency. This
example sends image data to the configured endpoint and may incur API charges.

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="gpt-5.4-mini"
uv run --extra openai python examples/openai_vision/pipeline.py
```

The example synthesizes a small episode when no MCAP path is provided and runs
two contact-sheet checks through the Responses API: an activity description,
and a hand-visibility fraction answered as model evidence. Each check is one
API call;
`OPENAI_BASE_URL` can point the same client at another endpoint that
implements the Responses API.

Guide: [Call an OpenAI vision endpoint from a step](../docs/how-to/call-openai-vision.md)  
Code: [`openai_vision/pipeline.py`](./openai_vision/pipeline.py)

## Build AI single-frame vision checks

Measure hand count and active manipulation on an episode or replay published
Build AI inputs to compare models and prompts. A configured model provider may
charge for the two check calls per frame.

[Compare vision models on the Build AI evaluations](../docs/how-to/run-build-ai-evaluation.md) ·
[Pipeline](./build_ai_evaluation/pipeline.py) ·
[Evaluation adapter](./build_ai_evaluation/evaluate.py)

## EgoSuite projected-hand evaluation

Compare image-only model hand counts with reference labels projected from
synchronized 3D joints and head-camera calibration. The guide covers dataset
access, model calls, and how to interpret agreement.

[Evaluate VLM hand counts against EgoSuite joint labels](../docs/how-to/run-egosuite-hand-evaluation.md) ·
[Pipeline](./egosuite_evaluation/pipeline.py) ·
[Evaluation adapter](./egosuite_evaluation/evaluate.py)

## Egocentric factory corpus

**Use it for:** a complete corpus workflow on real data, covering Hugging Face
download, declared fault injection, local processing, Airflow scheduling,
inspection with Foxglove and DuckDB, and SQL curation.

**Prerequisites:** accepted Hugging Face dataset terms, the `hf` CLI
authenticated (`uv tool install -U huggingface_hub`, then
`hf auth login`), network access, and about 2.5 GB of disk (a ~1 GB pinned
download plus the generated corpus). Docker is needed only for the Airflow
path.

```bash
uv run python examples/egocentric/prepare.py
uv run python examples/egocentric/pipeline.py data/egocentric/landing/*.mcap
```

The preparation step writes 96 deterministic episodes, six with camera faults
declared in the tracked manifest (and editable there). The pipeline accepts
the 90 healthy episodes, quarantines the six faulty ones, and records
contact-sheet artifacts for the accepted set.

Guide and expected artifacts: [`egocentric/README.md`](./egocentric/README.md)

## Synthetic stress corpus

**Use it for:** a repeatable throughput measurement over a corpus large enough
to be worth timing, with no download.

**Prerequisites:** the normal development environment plus `ffmpeg` on `PATH`;
no Docker, network, or API key. Two hundred episodes take a few minutes and
about 1 GB of disk.

```bash
uv run python examples/stress/synthetic.py --episodes 200 --seed 42
```

The example plans a seeded corpus (2 to 10 s, one to three cameras at 10, 15,
or 30 Hz, with black segments and joint jumps injected at a fixed rate), writes
it to `./stress_corpus`, runs `App.process` over every episode, and prints the
per-episode wall time and the distribution of check statuses. The same
`--episodes` and `--seed` always plan the same corpus, so runs before and after
a change are comparable. Use `--generate-only` to build a corpus without
ingesting it, and `--ingest-only` to re-run against one you already have.

Code: [`stress/synthetic.py`](./stress/synthetic.py)

## LeRobot Dataset v3 import

**Use it for:** converting episodes from LeRobot Dataset v3 repositories
(Parquet + av1 MP4) into canonical MCAP episodes with H.264 video, ready for
`hflow doctor` and `App.process`.

The importer is metadata-driven: the repository's feature schema, frames per
second, episode boundaries, and video paths are read from `meta/info.json`
and the episode index, so no dataset-specific constants live in the adapter.

**Supported v3 subset:** video camera features (`dtype: video`) and
fixed-width float32 state and action vectors. Image-only features, language
tensors, depth maps, and arbitrary nested features are out of scope and fail
loud before any output is published.

**Prerequisites:** network access to Hugging Face and enough local disk for the
selected Parquet and video files. HFlow uses its managed FFmpeg build; no
LeRobot or PyTorch installation is required. The Hugging Face Hub SDK ships
with HFlow.

PushT (single camera, 2-dimensional vectors):

```bash
uv run hflow import lerobot \
  --repo lerobot/pusht --revision main \
  --output-dir ./data/lerobot_pusht \
  --camera observation.image \
  --episode-index 0
```

Multi-camera real dataset (two 640x480 cameras, six-dimensional state and
action, 30 fps, about 86 MB):

```bash
uv run hflow import lerobot \
  --repo lerobot/svla_so101_pickplace \
  --revision f641879e22172be7e8161d5e6c1503c2d2feb657 \
  --output-dir ./data/lerobot_svla \
  --camera observation.images.up \
  --camera observation.images.side \
  --episode-index 0
```

Repeat `--camera` for each selected camera; each becomes its own
`foxglove.CompressedVideo` channel. A comma-separated `--camera-key` remains
accepted by the compatibility wrapper. Omit `--episode-index` to import every
episode, or repeat it to import several.

Output: one canonical MCAP per episode at
`./data/<corpus>/landing/lerobot_episode_0001.mcap`, a
`prepared-manifest.json`, and a `_lerobot_cache/` holding downloaded sources
(re-run without redownloading). Every converted episode passes `hflow doctor`.

- Guide: [Import a LeRobot Dataset v3 repository](../docs/how-to/import-lerobot-v3.md)
- Public API: [`hflow.importers.lerobot`](../src/hflow/importers/lerobot.py)
- Compatibility wrapper: [`lerobot/prepare.py`](./lerobot/prepare.py)

### Exporting a curated selection back to LeRobot Dataset v3

`lerobot/export.py` turns an HFlow curation selection (a `hflow curate`
manifest parquet, or a SQL query over the catalog) into a loadable local
LeRobot Dataset v3 repository containing exactly the selected episodes.
Episode provenance stamped by the converter (`source_dataset`,
`source_revision`, `source_episode_index` in `episode/v1` metadata) is
resolved back to the source; the exporter copies the source video chunks
byte-for-byte (each source (chunk, file) keeping its identity in the
destination path) and slices the selected data rows from the source chunk
parquets, so cameras, Parquet column types, array shapes, and frame timing
match the source. Data files retain the source Arrow schema, including float32
widths and field and schema metadata; each written data file's schema is checked
against its source before publication. The feature registry retains the source
declaration (dtype, shape, names) for every written non-video feature, including
integer indexes and boolean flags, and omits declarations for unwritten columns.
Episode indexes are renumbered sequentially in selection order. The exporter
drives the public `hflow import lerobot` entry point to
materialize the source archive (meta, data chunks, video chunks) and copies
the video chunks byte-for-byte. A dataset-card draft (`README.md`) and
`export-provenance.json` record the source repository, source commit,
exporter version, selection SQL/manifest, and selected source episode
indexes.

Exporter v4 writes the official `codebase_version: v3.0`, task count, range-form
training split, and pandas-indexed `meta/tasks.parquet`. Task strings resolve
through the official loader, including sources with sparse task IDs or a JSONL
task registry. `meta/tasks.parquet` is positional, so source task IDs above
1,000,000 are refused. It retains the source schemas and complete feature
registry from v3. Regenerate earlier exports for official loader compatibility. This does not
change HFlow's canonical episode format or transform behavior version.

The opt-in compatibility test exports real tiny MP4s and reads metadata, camera
tensors, and a complete episode with LeRobot 0.4.4 (dataset format v3.0) using its
PyAV video backend. Keep its older Hub SDK requirements in a separate environment; `HFLOW_EXPORT_PYTHON`
selects the normal project interpreter that builds the export. System ffmpeg
5.1+ must be on `PATH` (or set `HFLOW_FFMPEG` and `HFLOW_FFPROBE`). From the
repository root after the normal development sync:

```bash
uv venv data/lerobot-loader --python 3.12
uv --no-config pip install --python data/lerobot-loader/bin/python \
  torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
uv --no-config pip install --python data/lerobot-loader/bin/python lerobot==0.4.4 pytest
HFLOW_LEROBOT_TESTS=1 HF_HUB_OFFLINE=1 \
  HFLOW_EXPORT_PYTHON="$PWD/.venv/bin/python" \
  data/lerobot-loader/bin/python -m pytest -q tests/test_lerobot_loader.py
```

The test requires no dataset download and stays skipped in default CI. LeRobot
and PyTorch are not project dependencies.

From a curation manifest:

```
uv run python examples/lerobot/export.py \
  --manifest ./manifest.parquet \
  --destination ./data/curated_lerobot \
  --camera-keys observation.images.up,observation.images.side
```

From a SQL query over the catalog:

```
uv run python examples/lerobot/export.py \
  --sql "SELECT episode_id, metadata_json FROM episodes_latest WHERE status = 'ok'" \
  --destination ./data/curated_lerobot \
  --camera-keys observation.images.up,observation.images.side
```

Failures abort before any output is published: mixed source repositories
or revisions, non-immutable revisions, missing provenance, missing source
episodes, duplicate selections, and a staged dataset that fails structural
validation never replace a
previously valid destination.
Publication is interruption-safe: the destination holds either the previous
export or the new one, and overlapping exports to one destination each stage
in their own directory. A file or symlink at the destination is refused.

Code: [`lerobot/export.py`](./lerobot/export.py)

### Reproducible real-camera LeRobot workflow

**Use it for:** the bounded end-to-end composition of the LeRobot adapter:
import a pinned real SO-100 corpus subset (two 640 x 480 cameras,
six-dimensional state and action), run the quality gates, curate from the
recorded evidence, and export both an HFlow snapshot and a loadable
LeRobot Dataset v3 selection -- twice from a clean checkout, with the same
selection. The pinned repository, revision, cameras, and episode subset
live in [`lerobot/source-manifest.json`](./lerobot/source-manifest.json);
edit that file to change the run, or pass `--source-manifest PATH` to run the
same steps on another corpus with a manifest of the same shape. The manifest's
`revision` must be a full commit SHA, not a branch or tag.

**Prerequisites:** the normal development environment, network access to
the Hugging Face Hub, and about 1 GB of free disk. The pinned corpus
(`lerobot/svla_so101_pickplace` at commit `f641879`) is about 86 MB. The
first run takes roughly 30-60 minutes: the export step materializes the
full pinned source archive through the public importer (`hflow import
lerobot` with no episode list converts every episode), while the import
step itself converts only the listed subset. Later runs reuse downloads,
skip already-converted episodes, and finish much faster. The Hugging Face Hub
SDK ships with HFlow; no LeRobot or PyTorch installation is required.

```bash
uv run python examples/lerobot/workflow.py
```

The workflow imports the pinned subset with every declared camera, runs
`hflow doctor` on the converted inputs (any non-conforming input aborts
the run), processes the episodes through an `hflow.App` with the
applicable default checks and the built-in contact-sheet enrichment, cuts
the selection with the documented curation policy (regenerated from the
camera list as [`lerobot/curation.sql`](./lerobot/curation.sql)), writes
an HFlow dataset snapshot with copied media, exports the selection as a
LeRobot Dataset v3 repository, verifies the export in a clean process, and
prints a summary: source episode count, processed count, status counts,
selected count, output paths, and the immutable source revision. All
downloads and generated artifacts stay under the gitignored data
directory. Re-running without source or configuration changes is safe and
reproduces the same selection; if no episode is rejected under the
documented policy, the run says so instead of manufacturing a failure.

Observable outputs (under `./data/lerobot_workflow`):
`prepared-manifest.json` (converter version, per-episode receipts, the
resolved immutable source revision), `catalog/` (append-only quality
evidence), `manifest.parquet` (the selection with coverage denominators),
`snapshot/` (standard Parquet tables plus the copied media under
`assets/`), and `v3/` (the exported LeRobot Dataset v3 repository).

Code: [`lerobot/workflow.py`](./lerobot/workflow.py) and
[`lerobot/verify.py`](./lerobot/verify.py)


## Example requirements

Keep examples small enough to read, but complete enough to execute from the
repository root. A new example must include:

- prerequisites and external side effects, including network calls or cost;
- an exact command that works in the locked uv environment;
- the observable files or terminal result produced on success; and
- a link from this catalog and from the relevant how-to guide.
