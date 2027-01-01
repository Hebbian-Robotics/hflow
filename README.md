<p align="center">
  <a href="https://hebbianrobotics.com">
    <img src="https://raw.githubusercontent.com/Hebbian-Robotics/hflow/main/docs/assets/hebbian-logo-on-black.svg" alt="Hebbian Robotics" width="128">
  </a>
  <br>
  <strong>Hebbian Robotics (YC S26)</strong>
</p>

<h1 align="center">HFlow</h1>

<p align="center"><strong>Open source SDK for scalable multimodal data pipelines in robotics and physical AI</strong></p>

<p align="center">
  <a href="https://www.ycombinator.com/companies/hebbian-robotics">
    <img src="https://img.shields.io/badge/Y%20Combinator%20-S26-F26522?style=flat-square&logo=ycombinator&logoColor=white" alt="Y Combinator S26">
  </a>
  <a href="https://github.com/Hebbian-Robotics/hflow/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square" alt="Apache 2.0 license">
  </a>
  <a href="https://discord.gg/26w9uAkyM">
    <img src="https://img.shields.io/badge/Discord-join%20us-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Join the Discord community">
  </a>
</p>

<p align="center">
  <a href="https://namespace.so/github-actions?utm_source=oss&amp;utm_campaign=hflow">
    <img src="https://namespace.so/oss/badge.svg" alt="CI powered by Namespace, HFlow's CI sponsor">
  </a>
</p>

Hebbian Robotics (YC S26) is building HFlow, an open source SDK for scalable
multimodal data pipelines in robotics and physical AI. It makes data tooling and
practices typically developed inside large robotics teams accessible to teams of
any size.

We believe processing data is a major bottleneck in robotics. A corpus can combine
video, state, actions, timestamps, and metadata from many recording systems. Teams
often feel the problem first in quality control: determining whether cameras froze,
streams drifted out of sync, required topics disappeared, or duplicate recordings
entered the corpus. As the corpus grows, fragmented scripts make it difficult to
know what ran, audit the results, or reproduce a dataset.

Teams can start with HFlow's built-in checks, write new transformations, checks,
labels, and enrichments, or connect processing code they already use. HFlow handles
the orchestration, storage, versioning, and curation around those steps.

HFlow stamps each processed episode with its provenance, renders the pipeline
as a graph, and records metadata and quality evidence in a queryable catalog.
You can trace how outputs were produced, monitor every stage, and
investigate a corpus without loading the underlying recordings.

MCAP is HFlow's v1 input and output boundary because it efficiently stores
and serves synchronized video, state, action, and other time-series streams.
That format requirement does not define where the data comes from: human-worn
cameras, teleoperated robots, autonomous policies, and other collection systems
can all feed the pipeline once their data is represented as a supported MCAP
episode.

> **Status: pre-v1, with the core lifecycle working end to end.** HFlow is ready to try locally. See [the architecture](https://github.com/Hebbian-Robotics/hflow/blob/main/docs/ARCHITECTURE.md) and [open issues](https://github.com/Hebbian-Robotics/hflow/issues) for current details and remaining work.

**Help grow the open robotics community.** [Star the repository](https://github.com/Hebbian-Robotics/hflow), share it with your network, or [contribute](https://github.com/Hebbian-Robotics/hflow/blob/main/CONTRIBUTING.md). Our goal is an open source community where anyone can participate in building the future of robotics. No robot hardware is required to contribute.

| | HFlow's boundary |
| --- | --- |
| **Input** | Supported MCAP episodes directly, or import [local video](./docs/how-to/run-embedded-workers.md#import-a-video-before-processing) and [LeRobot Dataset v3](./docs/how-to/import-lerobot-v3.md) |
| **Processing** | Your Python transforms, checks, labels, and enrichments |
| **Execution** | In-process for development; generated Airflow 3 DAGs for scheduled runs |
| **Durable output** | Canonical MCAP episodes, provenance, artifacts, and a Parquet catalog |
| **Curation** | DuckDB SQL that writes a version-pinned manifest |

## What you get

Human and robot data move through a four-stage lifecycle:

```
collection --> ingestion ---------------> curation ------> delivery
(landing       (transform -> QC gate ->  (SQL over        (curated MCAP +
 bucket)        enrich, as an             episode          manifest; convert
                Airflow DAG)              catalog)         for training)
```

<p align="center">
  <img src="https://raw.githubusercontent.com/Hebbian-Robotics/hflow/main/docs/assets/hflow-readme.gif" alt="HFlow pipeline demo" width="960">
</p>

- **Your processing code stays yours.** Transformations, quality checks, labels, and enrichments are plain Python functions in your own environment. Existing code plugs in through small adapters instead of being rewritten for a proprietary framework.
- **Episodes are MCAP**, the container that ROS 2 records natively and [Foxglove](https://foxglove.dev/)/[Rerun](https://rerun.io/) open directly, with in-band H.264 video. Choose a GOP length to suit your read pattern. The default chunk layout separates cameras, bulky sensors and smaller signals so an indexed state read can skip video.
- **Processed episodes carry their provenance.** The file itself records the schema, pipeline, and tool versions that produced it, plus its source URI when available. Catalog records connect measurements and outcomes to step versions, making it easier to trace a bad result back to its origin.
- **The pipeline is visible as a graph.** HFlow renders Airflow DAGs so you can see how stages connect and monitor task status, logs, retries, and reruns.
- **Quality checks produce reusable evidence.** Accessors extract the inputs existing processing code expects (numpy arrays, MP4 paths, JPEG frames), and results land as queryable measurements rather than hardcoded verdicts. Different datasets can apply different thresholds without processing the media again.
- **Query the corpus without loading the recordings.** Metadata, quality measurements, tags, version stamps, and artifact locations live in the Parquet catalog. [DuckDB](https://duckdb.org/) can answer corpus-wide questions and build manifests without opening the underlying MCAP files.

Open DuckDB's browser over the catalog at any time, including before the first
run starts:

```bash
hflow catalog ui
```

## Hosting and scale

Run one workspace with Docker Compose or deploy the generated DAG bundle
to an Airflow 3 environment you operate. Each workspace is single-tenant.
Operators manage authentication, permissions and isolation. The
[hosting guide](https://github.com/Hebbian-Robotics/hflow/blob/main/docs/HOSTING.md)
covers storage, credentials and remote operation.

## Community

- **Community Discord:** [join us](https://discord.gg/26w9uAkyM) for questions, feedback, and contribution discussion.
- **Code of conduct:** review our [community standards](./CODE_OF_CONDUCT.md) and report concerns privately.

For reproducible bugs and scoped feature requests, use
[GitHub issues](https://github.com/Hebbian-Robotics/hflow/issues).

## Install and try it

Install the SDK from PyPI with [uv](https://docs.astral.sh/uv/):

```bash
uv add hflow
```

To run the repository's bundled quickstart:

```bash
git clone https://github.com/Hebbian-Robotics/hflow.git
cd hflow
uv sync --locked
uv run python examples/quickstart.py
```

The quickstart synthesizes a small multimodal episode with camera and state
streams when no input file is given, runs the pipeline in-process, and writes
its outputs under the gitignored `data/` directory. It needs no Docker or
Airflow. To use your own recording, choose an MCAP with at least two
numeric `/joint_states` samples and a camera topic containing `wrist_cam`.
The velocity check assumes 100 Hz. Adjust the
[quickstart checks](./examples/quickstart.py) to match your topics and rate.

```bash
uv run python examples/quickstart.py path/to/episode.mcap
```

For the recommended first run on real egocentric footage, follow
[Evaluate your first egocentric episode](./docs/tutorials/evaluate-an-egocentric-episode.md).
It runs HFlow's local deterministic quality baseline and two hosted semantic
checks together. Contact us to get access to the hosted API.

Use `uv run hflow --help` to explore the CLI. To schedule the same pipeline,
continue with the [runtime guide](./docs/RUNTIME.md).

## What it looks like

The [quickstart pipeline](./examples/quickstart.py) wraps a NumPy joint
velocity calculation and uses a critical camera check to quarantine episodes
with too many black frames. After running the quickstart, try this from the
repository root in `uv run python` to record the sample in the catalog.

```python
import asyncio
from examples.quickstart import app

report = asyncio.run(app.test("data/sample/episode_0001.mcap", record=True))
print(report.check("camera_blackout").status)
```

See [how to adapt your existing checks](./docs/PORTING.md) for examples
using arrays, video, frames and metadata.

Every check, enrichment, and derived channel declares a version. HFlow stores
that value exactly as written: keep it for behavior-preserving refactors, and
bump it when old and new results should no longer be treated as comparable.

You can apply a stricter threshold during [curation](./docs/CATALOG.md#query-from-python-or-the-cli)
without decoding the video again. This writes a manifest of accepted episodes
with fewer than 20% black frames and reports check coverage. Lower the
threshold to 1% to see the synthetic episode drop out of the selection.

```bash
uv run hflow curate "SELECT episode_id, uri, pipeline_version FROM episodes WHERE status = 'ok' AND black_pct < 20.0"
```

## Requirements

- Python ≥ 3.12
- Docker (for the pipeline runtime; `app.test()` needs none), or bring your own Airflow deployment (Astronomer, MWAA, Cloud Composer, self-managed)
- The first `hflow up` downloads ~2 GB of container images and builds the task venv (one-time; `app.test()` needs none of this)
- Native `s3://`, `gs://`, and Azure data roots use the optional bucket backend (`uv add 'hflow[bucket]'` in your project)
- On Linux x86_64/aarch64, the first video operation downloads a checksum-verified, pinned ffmpeg/ffprobe build into the user cache. Set `HFLOW_FFMPEG` and `HFLOW_FFPROBE` to use binaries you manage instead.
- Windows is supported via WSL2 (Airflow does not run natively on Windows)

## Documentation

- [Documentation home](https://github.com/Hebbian-Robotics/hflow/blob/main/docs/README.md): start by task, then choose a tutorial, how-to guide, reference, or explanation
- [Frequently asked questions](https://github.com/Hebbian-Robotics/hflow/blob/main/docs/FAQ.md): formats, infrastructure, scale, project scope, and current release status
- [How HFlow fits the robotics data stack](https://github.com/Hebbian-Robotics/hflow/blob/main/docs/INTEGRATIONS.md): MCAP, Airflow, Foxglove, Rerun, DuckDB, object storage, and training formats
- [Runnable examples](https://github.com/Hebbian-Robotics/hflow/blob/main/examples/README.md): exact commands, prerequisites, expected output, and links to the relevant guides
- [Architecture](https://github.com/Hebbian-Robotics/hflow/blob/main/docs/ARCHITECTURE.md): pipeline stages, storage, reader behavior and deployment limits
- [Call OpenAI vision from a step](https://github.com/Hebbian-Robotics/hflow/blob/main/docs/how-to/call-openai-vision.md): a focused guide linked to a complete executable pipeline
- [Contributing](https://github.com/Hebbian-Robotics/hflow/blob/main/CONTRIBUTING.md): development setup, validation commands, test gates, and pull-request expectations
- [Security policy](https://github.com/Hebbian-Robotics/hflow/blob/main/SECURITY.md): supported versions and private vulnerability reporting

## References

- [MCAP specification](https://mcap.dev/spec) and [Python libraries](https://mcap.dev/docs/python/) (Foxglove)
- [foxglove.CompressedVideo schema](https://docs.foxglove.dev/docs/sdk/schemas/compressed-video): in-band H.264/H.265/VP9/AV1 video in MCAP
- [Apache Airflow](https://airflow.apache.org/)
- [DuckDB](https://duckdb.org/)
- [Foxglove](https://foxglove.dev/) and [Rerun](https://rerun.io/)
- [FFmpeg](https://ffmpeg.org/)
- [Pareto](https://github.com/Hebbian-Robotics/pareto), Hebbian Robotics' robotics data curation platform.

## Contributing

Thank you to all our contributors for making HFlow awesome! See [CONTRIBUTING.md](https://github.com/Hebbian-Robotics/hflow/blob/main/CONTRIBUTING.md) to join our community.

<a href="https://github.com/Hebbian-Robotics/hflow/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=Hebbian-Robotics/hflow&max=48&columns=12" alt="HFlow contributors" />
</a>

## License

[Apache-2.0](https://github.com/Hebbian-Robotics/hflow/blob/main/LICENSE).
The license covers the code, not the names: see the
[trademark policy](https://github.com/Hebbian-Robotics/hflow/blob/main/TRADEMARKS.md).
