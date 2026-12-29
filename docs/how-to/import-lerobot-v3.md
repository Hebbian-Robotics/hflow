# Import a LeRobot Dataset v3 repository

Use HFlow's built-in importer to turn selected LeRobot Dataset v3 episodes
into canonical MCAP files that `hflow doctor`, `App.process`, Foxglove, and
Rerun can consume. The importer is part of the normal `hflow` installation;
it includes the Hugging Face Hub SDK and does not install or import LeRobot
or PyTorch.

## Import one episode

Choose a local output directory and name at least one video feature:

```bash
uv run hflow import lerobot \
  --repo lerobot/pusht \
  --revision main \
  --camera observation.image \
  --episode-index 0 \
  --output-dir ./data/lerobot_pusht
```

The command resolves the requested revision to an immutable Hugging Face
commit before downloading data. It writes:

```text
data/lerobot_pusht/
├── _lerobot_cache/                 # downloaded metadata, Parquet, and video
├── landing/
│   └── lerobot_episode_0001.mcap   # canonical episode
└── prepared-manifest.json          # source commit, import summary, per-episode receipts
```

Source files retain their repository paths under `_lerobot_cache/<commit>/`.
The Hub SDK tracks downloaded files in `.cache/huggingface/` within that
revision directory and reuses them on subsequent imports.

Dataset v3 packs many episodes into each data and video file, so importing one
episode still downloads every file that holds part of it, other episodes
included. For `lerobot/droid_100`, a single-episode import fetched about 443 MB.
Later imports of episodes stored in the same files reuse the cache.

The SDK manages download retries, timeouts, and Xet transfers. Its auxiliary
Xet cache follows `HF_XET_CACHE` (default: `$HF_HOME/xet`), independently of the
workspace source cache. See the
[Hub environment variables](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables)
for configuration.
Matching landing episodes are also reused when their recorded identity matches
this import: resolved Hugging Face commit, source episode index, selected
camera keys, converter version, and the importer's canonical GOP setting.
A mid-batch failure leaves completed `landing/*.mcap` files in place without
`prepared-manifest.json`; retrying the same import finishes the remaining
episodes, keeps earlier bytes unchanged, and publishes the manifest only when
every selected episode is present. Partial, unreadable, or identity-mismatched
landing files are never treated as completed work. `episodes_converted` counts
episodes converted on that run; reused episodes still appear under `episodes`.

An HFlow release that changes the converter version reconverts every selected
episode on the first import after the upgrade, including valid ones. Later
imports reuse the new files. Version `lerobot-converter-v11` does this because
v9 and v10 could label an episode with the wrong task when the output path
contained a `key=value` directory such as `tasks=pour`. v9 could also do so when
the first frame's `task_index` was fractional.

Run `uv run hflow doctor ./data/lerobot_pusht/landing/*.mcap` to print the
canonical-format report.

Object-store data roots work the same way when the optional bucket backend is
installed (`uv sync --extra bucket`) and provider credentials are available:

```bash
uv run hflow import lerobot \
  --repo lerobot/pusht \
  --revision main \
  --camera observation.image \
  --episode-index 0 \
  --output-dir gs://robot-data/production
```

Durable outputs land as `landing/*.mcap` and `prepared-manifest.json` under
that prefix. The manifest (schema version 3) carries a `episodes` receipt
list: every delivered episode's published URI, its `content_id` (the sha256
content address of the canonical bytes, the same value the catalog uses for
dedupe), and its `size_bytes`. Check a delivery without re-running the import:

```bash
uv run hflow verify lerobot-import ./data/lerobot_pusht
# or, from Python:
# hflow.verify_lerobot_import("./data/lerobot_pusht")
```

Verification resolves each episode as `landing/<basename>` under the data root
you pass in (the same layout the importer writes). The receipt `uri` is
publish-time provenance kept on findings; it is not opened as a lookup path,
so a copied delivery is checked in place even when the original publish path
still exists elsewhere.

Hugging Face downloads stay in the
local mirror under
`_lerobot_cache/` (`HFLOW_MIRROR_DIR`, or `$XDG_CACHE_HOME/hflow/mirrors`) and
are never uploaded into the bucket. The success manifest is published only
after every selected episode object has been written.

For a gated or private repository, authenticate with `uv run hf auth login`
or export a read token as `HF_TOKEN`. The SDK also recognizes the legacy
`HUGGING_FACE_HUB_TOKEN` variable. Saved login credentials can be used even
when no token environment variable is set; `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`
disables implicit token use. Tokens are never recorded in episodes or manifests.

## Import multiple cameras

Repeat `--camera` for each Dataset v3 video feature:

```bash
uv run hflow import lerobot \
  --repo lerobot/svla_so101_pickplace \
  --revision f641879e22172be7e8161d5e6c1503c2d2feb657 \
  --camera observation.images.up \
  --camera observation.images.side \
  --episode-index 0 \
  --output-dir ./data/lerobot_svla
```

Omit `--episode-index` to import every episode, or repeat it to import several
(`--episode-index 0 --episode-index 3`). Each selected camera becomes
one `foxglove.CompressedVideo` channel; state and action become ROS 2 CDR
channels named `/observation.state` and `/action`.

## Supported Dataset v3 subset

| Feature | Support |
|---|---|
| RGB video features with `dtype: video` | Supported; select them with `--camera` |
| One-dimensional fixed-width `float32` observation state | Supported |
| One-dimensional fixed-width `float32` action | Supported |
| Image-only features | Not supported |
| Video depth maps | Refused before publication; the RGB H.264 path cannot preserve their values |
| Language tensors, image depth maps, or arbitrary nested features | Not supported |

The importer reads `meta/info.json`, the episode index, Parquet feature
columns, frame rate, episode boundaries, and video-path templates. Episode
metadata split across several `meta/episodes` shards is read in full, so
every episode keeps its own video window. It refuses an unsupported or
missing required feature before publishing an episode.

The source `episode_index` values across all `meta/episodes` shards must be
exactly `0` through `N-1`, each appearing once, where `N` is the number of
episode rows. Shards may appear in any order. A duplicate or a gap fails the
whole import before any episode or `prepared-manifest.json` is published, and
the error names the expected and observed index. Existing outputs in the
output directory are left as they were.

Depth video features are detected through LeRobot's current
`info.is_depth_map` marker and its legacy `info["video.is_depth_map"]` and
`video_info["video.is_depth_map"]` spellings. Selecting one fails before an
episode or prepared manifest is published. Converting it through the RGB path
would discard the depth quantization and physical-unit semantics.

Every output records the source repository, resolved commit, source episode
index, task, embodiment, importer version, and FFmpeg build. Video is encoded
without B-frames so every source frame survives HFlow's Annex B-to-MP4 access
path. The task is the first entry of the episode's `tasks` in `meta/episodes`.
When no `meta/episodes` shard has a `tasks` column, as in `lerobot/libero`, the
episode's first frame carries a `task_index`, and the task is that entry of
`meta/tasks.parquet`. That `task_index` must be a whole number: `1.0` reads as
`1`, while `1.5` fails the import with an error naming the episode and the value.
Without either column, or when the table lacks that ID, the task is empty.

## Call the Python API

The installed package exports the same operation:

```python
from pathlib import Path

import hflow

episodes = hflow.import_lerobot_dataset(
    dataset_repo="lerobot/pusht",
    revision="main",
    camera_keys=("observation.image",),
    episode_index=0,
    output_dir=Path("./data/lerobot_pusht"),
)
```

The return value is the list of published episode URIs under
`landing/` -- absolute path strings for a local data root, or `s3://` /
`gs://` / `az://` object URIs for a bucket root.

This command imports source data into HFlow. It does not upload data, train a
policy, or directly export a curated HFlow manifest back to LeRobot Dataset v3.
To export a curated selection back into a loadable LeRobot Dataset v3 repository,
see the [LeRobot export example](../../examples/README.md#exporting-a-curated-selection-back-to-lerobot-dataset-v3)
([`examples/lerobot/export.py`](../../examples/lerobot/export.py)).
