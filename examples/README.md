# HFlow runnable examples

Run examples from the repository root. The linked guides list commands,
prerequisites, external calls and expected outputs. Examples with a separate
`pyproject.toml` share the repository lockfile. Use the guide's `--project`
command to install their dependencies.

## Build AI tiny-VLM autoresearch

Deduplicate teacher-labelled images, record conflicting labels and freeze
frame-level splits before a bounded CPU training experiment. Preparing both
public releases downloads about 12 GB of Parquet plus retained images.
The optional training step downloads model weights.

[Prepare the releases and run the experiment](./build_ai_autoresearch/README.md) ·
[Preparation](./build_ai_autoresearch/prepare.py) ·
[Training](./build_ai_autoresearch/train.py)

## Five-minute quickstart

**Use it for:** seeing the complete in-process lifecycle on a small multimodal
episode.

Run from the repository root. On Linux, HFlow downloads its managed
FFmpeg build on first use unless you supply `HFLOW_FFMPEG` and
`HFLOW_FFPROBE`. On macOS, install both binaries on `PATH`.

```bash
uv sync --locked
uv run python examples/quickstart.py
```

[`quickstart.py`](./quickstart.py) synthesizes `data/sample/episode_0001.mcap`,
writes a canonical episode under `data/test-runs/` and prints timing, motion
and camera measurements. See [using your own recording](../README.md#install-and-try-it)
for topic and sampling requirements.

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

Run local quality checks and send a selected JPEG frame to the hosted
API to measure hand visibility and active manipulation. The tutorial
covers sample download, API access and how to read the report.

[Evaluate your first egocentric episode](../docs/tutorials/evaluate-an-egocentric-episode.md) ·
[Source](./evaluate_episode.py)

## OpenAI vision check

Send contact sheets to a Responses API endpoint to describe activity and
measure hand visibility. Requires an OpenAI-compatible client and credentials.
The endpoint receives image data and may charge for requests.

[Configure and run the checks](../docs/how-to/call-openai-vision.md) ·
[Source](./openai_vision/pipeline.py)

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

Download factory footage from Hugging Face, inject the faults declared in
the [manifest](./egocentric/manifest.json) and verify which episodes the
pipeline quarantines. Run locally or use Docker for Airflow.

[Prepare, process, inspect and curate the corpus](./egocentric/README.md) ·
[Preparation](./egocentric/prepare.py) · [Pipeline](./egocentric/pipeline.py)

## Synthetic stress corpus

Measure throughput on a seeded synthetic corpus. Two hundred episodes
use about 1 GB of disk. Linux downloads the managed FFmpeg build on first
use. To run offline, cache the build first or set `HFLOW_FFMPEG` and
`HFLOW_FFPROBE`. On macOS, install both binaries on `PATH`.

```bash
uv run python examples/stress/synthetic.py --episodes 200 --seed 42
```

The example plans a seeded corpus (2 to 10 s, one to three cameras at 10, 15,
or 30 Hz, with black segments and joint jumps injected at a fixed rate), writes
it to `./stress_corpus`, runs `App.process` over every episode, and prints the
per-episode wall time and the distribution of check statuses. Use the same `--episodes` and `--seed` to reproduce
the corpus. Choose a fresh `--data-root` for each cold ingest measurement
so cached results cannot affect the comparison. Use `--generate-only` to
build the corpus and `--ingest-only` to process an existing one.

Code: [`stress/synthetic.py`](./stress/synthetic.py)

## LeRobot Dataset v3 import

Convert selected episodes from a Hugging Face dataset into canonical
MCAP. The importer caches shared Parquet and video files, which may
contain more than the selected episodes. No LeRobot or PyTorch installation
is required.

[Import one episode](../docs/how-to/import-lerobot-v3.md#import-one-episode) ·
[Import multiple cameras](../docs/how-to/import-lerobot-v3.md#import-multiple-cameras) ·
[Supported features](../docs/how-to/import-lerobot-v3.md#supported-dataset-v3-subset) ·
[Source](../src/hflow/importers/lerobot.py)

### Exporting a curated selection back to LeRobot Dataset v3

[The exporter](./lerobot/export.py) needs `episode_id` and `metadata_json`
from episodes imported from one immutable repository revision. It fetches
the selected episodes' source files, copies entire shared video chunks
byte-for-byte and slices Parquet rows in selection order. The local output
includes a dataset card and `export-provenance.json`. Episode indexes are
renumbered sequentially. The positional task registry limits source task
IDs to 1,000,000.

For a catalog containing one such dataset, select accepted episodes and
supply their camera keys.

```bash
uv run hflow curate "SELECT episode_id, metadata_json FROM episodes WHERE status = 'ok' ORDER BY episode_id" \
  --output ./manifest.parquet
uv run python examples/lerobot/export.py \
  --manifest ./manifest.parquet \
  --destination ./data/curated_lerobot \
  --camera-keys observation.images.up,observation.images.side
```

Alternatively, pass `--sql "SELECT * FROM read_parquet('manifest.parquet')"`
in place of `--manifest ./manifest.parquet`. The exporter uses a fresh
DuckDB connection without HFlow's catalog views.

The exporter validates the staged dataset before replacing an earlier
export. Duplicate selections, missing provenance or missing episodes
abort publication. A file or symlink at the destination is refused.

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

### Reproducible real-camera LeRobot workflow

Run import, `hflow doctor`, quality checks, curation, snapshot export and
LeRobot export on the episodes in the [source manifest](./lerobot/source-manifest.json).
Use `--source-manifest PATH` for a different selection. Supply a full
commit SHA for the revision. The workflow regenerates the
[curation SQL](./lerobot/curation.sql) from the camera list.

The pinned example needs network access to the Hugging Face Hub and
about 1 GB of free disk. Import and export convert only selected episodes,
but shared chunks can include footage from other episodes.

```bash
uv run python examples/lerobot/workflow.py
```

The workflow verifies the export in a clean process and reports episode
counts, selection results, output paths and source revision. Re-running
with unchanged inputs and configuration reproduces the same selection.

Observable outputs (under `./data/lerobot_workflow`):
`prepared-manifest.json` (converter version, per-episode receipts, the
resolved immutable source revision), `catalog/` (append-only quality
evidence), `manifest.parquet` (the selection with coverage denominators),
`snapshot/` (standard Parquet tables plus the copied media under
`assets/`), and `v3/` (the exported LeRobot Dataset v3 repository).

Code: [`lerobot/workflow.py`](./lerobot/workflow.py) and
[`lerobot/verify.py`](./lerobot/verify.py)

## Example requirements

Follow the [contributor guide](../CONTRIBUTING.md#documentation-and-examples)
and link each new example here and from its how-to guide.
