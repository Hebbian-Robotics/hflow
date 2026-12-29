"""Import LeRobot Dataset v3 repositories as canonical MCAP episodes.

The converter reads repository metadata (feature schema, fps, episode
boundaries, video paths) instead of encoding dataset-specific assumptions.
Every selected RGB camera is converted into its own foxglove.CompressedVideo
channel; numeric state and action schemas are derived from the declared
dtype and shape, failing loud before conversion when a feature is
unsupported.

The public :func:`import_lerobot_dataset` API and ``hflow import lerobot``
command are the supported entry points. The importer does not install or
import LeRobot itself: it reads Dataset v3 metadata and Parquet files through
HFlow's dependencies, downloads selected source media through the Hugging
Face Hub SDK, and uses HFlow's managed FFmpeg build.
"""

import json
import logging
import math
import re
import struct
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain
from pathlib import Path, PurePosixPath
from typing import Any, TypedDict

from httpx2 import HTTPError
from huggingface_hub import HfApi, RepoFile, hf_hub_download
from huggingface_hub.errors import RemoteEntryNotFoundError
from mcap.reader import make_reader
from mcap.writer import Writer as McapWriter

from hflow._sql_quoting import quote_sql_string
from hflow.catalog import content_episode_id
from hflow.ffmpeg import ffmpeg_path, ffmpeg_version, ffprobe_path
from hflow.format import METADATA_RECORD_EPISODE, METADATA_RECORD_PROVENANCE
from hflow.reader import open_reader
from hflow.storage import LocalStorageRoot, StorageRoot, parse_storage_root
from hflow.transform import TransformConfig, write_canonical_episode
from hflow.video import split_annex_b_stream

logger = logging.getLogger(__name__)

DEFAULT_REPO = "lerobot/pusht"
DEFAULT_REVISION = "main"
DEFAULT_OUTPUT_DIR = Path("./data/lerobot_pusht")
DEFAULT_CAMERA_KEY = "observation.image"

# "v5": episode metadata is read from every meta/episodes shard, not only the
# first, and shards are cached under their own chunk directory (#293).
# Multi-shard corpora previously published episodes with the wrong video
# window or the wrong source episode, so their outputs must not share an
# identity with the corrected ones.
# "v6": episode/v1 records camera_keys and gop_seconds so a resumable import
# can prove a landing file belongs to this exact selection (#303). Those
# fields change the canonical bytes that content_episode_id hashes, so v5
# and v6 outputs must not share a converter identity.
# "v8": a fractional source fps is no longer floored, so every message log
# time on a corpus declaring one (29.97, say) moves. A v7 file of such a
# corpus carries the stretched time axis, and resume would otherwise accept
# it as completed work.
# "v9": an episode cut from a shared chunk video is extracted frame-exactly
# (accurate input seek, encoder frame cap, presentation timestamps rebased
# to the window start) instead of a stream-copied slice, so windowed
# outputs have different canonical bytes and must not share a v8 identity.
# "v10": a first-frame task_index that is not a whole number is refused. v9
# truncated it, so a v9 file can carry the label of a task its source frame
# never named, and resume would otherwise accept it as completed work.
# "v11": a key=value directory in the output path no longer replaces a source
# column of that name. A v10 file imported below tasks=pour can carry "pour"
# as its task, and resume would otherwise accept it as completed work.
CONVERTER_VERSION = "lerobot-converter-v11"
# Canonical transform knobs that affect published bytes for this importer.
IMPORT_GOP_SECONDS = 1.0
# The v3 per-episode aggregate of the collector's frame-level next.success
# label. Optional: a corpus that declares no outcome feature has no such column.
_OUTCOME_AGGREGATE_COLUMN = "stats/next.success/max"
_SUCCESS_DERIVATION = f"max({_OUTCOME_AGGREGATE_COLUMN.removesuffix('/max')})"
PRESENTATION_TIMESTAMP_EPSILON_S = 0.050

# Timestamp handling
NANOSECONDS_PER_SECOND = 1_000_000_000
EPISODE_START_TIME_NS = 1_755_000_000_000_000_000


@dataclass(frozen=True)
class _VideoWindow:
    """One camera's slice of a chunk video for one episode."""

    chunk_index: str
    file_index: str
    from_timestamp: float
    to_timestamp: float


@dataclass(frozen=True)
class _EpisodeRow:
    """One episode as the ``meta/episodes`` shards describe it."""

    episode_index: int
    # None when the episode shards have no ``tasks`` column; the conversion then
    # reads it from the frames' ``task_index`` and ``meta/tasks.parquet``.
    task: str | None
    length: int
    data_chunk: str
    data_file: str
    data_from: int
    data_to: int
    video_windows: Mapping[str, _VideoWindow] = field(default_factory=dict)
    # MAX of the episode's collector-labeled next.success frames. None when
    # the source declares no such outcome feature, which carries no label
    # either way and must not be read as a failure.
    success_outcome: bool | None = None


class _PublishedEpisode(TypedDict):
    """One delivered episode as the manifest receipt describes it.

    ``uri`` is the published object URI (a bucket root has no local paths),
    ``content_id`` is ``content_episode_id`` over the canonical file taken
    while it is still on local disk, and ``size_bytes`` is that same file's
    size. Together they carry everything a delivery-verification reader of
    the manifest needs without a second schema bump.
    """

    uri: str
    content_id: str
    size_bytes: int


@dataclass(frozen=True)
class DatasetSource:
    repo_id: str
    revision: str
    license: str


class _DatasetRepositoryInformation(TypedDict):
    sha: str
    license: str


@dataclass(frozen=True)
class _NumericFeature:
    """A declared float32 feature, still unchecked for a supported shape.

    Shape validation stays deferred to :func:`_derive_numeric_schema` because
    only selected features are required to be convertible: a corpus may ship
    a float32 feature HFlow never reads, and refusing the whole import for it
    would reject datasets that convert correctly today.
    """

    name: str
    dtype: str
    shape: tuple[object, ...]

    @property
    def declared_shape(self) -> list[object]:
        """The shape as the source document spelled it, for error messages."""
        return list(self.shape)


@dataclass(frozen=True)
class _DatasetInformation:
    """The supported fields of ``meta/info.json``, validated once.

    The raw document stays on disk in the cache; nothing downstream of the
    parser reads it, so an unknown upstream field is ignored rather than
    carried around untyped.
    """

    fps: int | float
    data_path: str
    video_path: str
    robot_type: str
    video_feature_names: tuple[str, ...]
    numeric_features: Mapping[str, _NumericFeature]
    depth_map_feature_names: frozenset[str]


@dataclass(frozen=True)
class _SourceArchive:
    """The downloaded corpus metadata every conversion step reads."""

    dataset_information: _DatasetInformation
    episodes: tuple[_EpisodeRow, ...]
    video_keys: tuple[str, ...]
    cache_dir: Path
    dataset: DatasetSource
    #: ``meta/tasks.parquet`` of this source, read at most once and only if an
    #: episode needs it.
    task_registry: "_TaskRegistry" = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "task_registry",
            _TaskRegistry(self.dataset.repo_id, self.dataset.revision, self.cache_dir),
        )

    @property
    def fps(self) -> int | float:
        return self.dataset_information.fps

    @property
    def data_path(self) -> str:
        return self.dataset_information.data_path

    @property
    def video_path(self) -> str:
        return self.dataset_information.video_path


def _landing_relative_key(episode_index: int) -> str:
    return f"landing/lerobot_episode_{episode_index + 1:04d}.mcap"


def _encode_camera_keys(camera_keys: Sequence[str]) -> str:
    return json.dumps(list(camera_keys), separators=(",", ":"))


def _decode_camera_keys(encoded: str) -> tuple[str, ...] | None:
    try:
        decoded = json.loads(encoded)
    except json.JSONDecodeError:
        return None
    if not isinstance(decoded, list) or not all(isinstance(key, str) for key in decoded):
        return None
    return tuple(decoded)


def _episode_identity_matches(
    local_episode_path: Path,
    *,
    dataset_source: DatasetSource,
    episode_index: int,
    camera_keys: tuple[str, ...],
) -> bool:
    """True when a published landing file belongs to this exact import.

    Identity over the metadata records, then a CRC-validated full message
    pass: a reused episode must be whole, not merely labeled. Metadata-only
    reads never touch chunk payloads, so without this pass a payload-damaged
    file would match identity and be stamped with a fresh receipt.
    """
    from mcap.exceptions import McapError

    reader = None
    try:
        reader = open_reader(local_episode_path)
        metadata_records = reader.metadata()
    except (OSError, McapError, ValueError):
        # Damaged, truncated, or non-MCAP landing files are not completed work.
        # Broader exceptions (bugs in the reader) must still surface.
        return False
    finally:
        if reader is not None:
            reader.close()

    episode_metadata = metadata_records.get(METADATA_RECORD_EPISODE, {})
    # write_canonical_episode preserves source episode/v1 and stamps
    # provenance/v1 with the transform's gop_seconds; source-provenance/v1
    # is copied through from the importer.
    provenance_metadata = metadata_records.get(METADATA_RECORD_PROVENANCE, {})
    source_provenance = metadata_records.get("source-provenance/v1", {})
    recorded_camera_keys = _decode_camera_keys(episode_metadata.get("camera_keys", ""))
    if recorded_camera_keys is None:
        return False
    expected_gop = f"{IMPORT_GOP_SECONDS:g}"
    if not (
        episode_metadata.get("source_dataset") == dataset_source.repo_id
        and episode_metadata.get("source_revision") == dataset_source.revision
        and episode_metadata.get("source_episode_index") == str(episode_index)
        and episode_metadata.get("converter_version") == CONVERTER_VERSION
        and source_provenance.get("converter_version") == CONVERTER_VERSION
        and recorded_camera_keys == camera_keys
        and episode_metadata.get("gop_seconds") == expected_gop
        and provenance_metadata.get("gop_seconds") == expected_gop
    ):
        return False
    # Metadata matching is not integrity: the metadata records live outside
    # the chunks, so payload damage never reaches them. Reuse must hold the
    # file to the same standard hflow doctor applies to any canonical file.
    try:
        with local_episode_path.open("rb") as stream:
            validated_reader = make_reader(stream, validate_crcs=True)
            for _ in validated_reader.iter_messages(log_time_order=False):
                pass
    except (OSError, McapError, ValueError) as error:
        # Reached only when identity already matched, so this is our own prior
        # output found damaged, not a stranger's file. Re-conversion repairs it
        # silently otherwise, which would hide bit rot in a landing tree for as
        # long as the imports keep succeeding.
        logger.warning(
            "re-converting landing episode %s: identity matches but the payload "
            "failed CRC validation (%s)",
            local_episode_path,
            error,
        )
        return False
    return True


def _try_reuse_completed_episode(
    storage: StorageRoot,
    *,
    dataset_source: DatasetSource,
    episode_index: int,
    camera_keys: tuple[str, ...],
) -> _PublishedEpisode | None:
    """Reuse a matching landing episode, or None when it must be converted."""
    relative_key = _landing_relative_key(episode_index)
    if not storage.exists(relative_key):
        return None
    try:
        # Avoid fetching an empty remote object only to reject it as invalid MCAP.
        if storage.file_size(relative_key) < 1:
            return None
        local_episode_path = storage.fetch(relative_key)
    except (OSError, FileNotFoundError, ValueError):
        return None
    if not _episode_identity_matches(
        local_episode_path,
        dataset_source=dataset_source,
        episode_index=episode_index,
        camera_keys=camera_keys,
    ):
        return None
    return {
        "uri": storage.uri_for(relative_key),
        "content_id": content_episode_id(local_episode_path),
        "size_bytes": local_episode_path.stat().st_size,
    }


def _encode_cdr_float32_array(values: list[float] | tuple[float, ...]) -> bytes:
    """Encode a float32[N] array as ROS 2 CDR (XCDR1 little-endian).

    CDR encapsulation header (00 01 00 00) followed by the packed floats;
    byte-compatible with hflow's mcap_ros2 decoder.
    """
    encapsulation = b"\x00\x01\x00\x00"
    payload = struct.pack(f"<{len(values)}f", *(float(value) for value in values))
    return encapsulation + payload


#: The dataset publisher controls both the camera file name and its bytes.
#: Playlist and script demuxers (HLS, concat, ...) open further inputs named
#: inside those bytes, including other local files, so a protocol whitelist
#: alone cannot keep FFmpeg on the downloaded object. FFmpeg refuses any other
#: probed demuxer before it reads the header.
_DATASET_VIDEO_DEMUXER = "mov,mp4,m4a,3gp,3g2,mj2"


def _dataset_video_input_arguments(video_path: Path) -> list[str]:
    """FFmpeg/ffprobe input options that open only the downloaded MP4 file."""
    return [
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        _DATASET_VIDEO_DEMUXER,
        "-i",
        f"file:{video_path.resolve(strict=True)}",
    ]


def _transcode_mp4_to_h264(
    mp4_path: Path,
    gop_seconds: float,
    frames_per_second: float,
    frame_count: int | None = None,
    seek_seconds: float | None = None,
) -> list[bytes]:
    """Transcode an mp4 to H.264 access units split on AUD markers.

    With ``seek_seconds`` the source is cut from that timestamp with an
    accurate input seek (decode from the preceding keyframe, output
    starting at the seek point); with ``frame_count`` the encoder output is
    capped at exactly that many frames. Together they extract an episode
    window frame-exactly from a shared chunk video. A stream-copied slice
    cannot: a cut at a non-keyframe boundary drops the pre-window frames
    the seek decoded but the muxer cannot timestamp, and a window end that
    lands exactly on a frame boundary drags the next episode's first frame
    in (the source's end timestamps are exclusive). Callers transcoding a
    whole file leave both unset: the frame-count guard downstream still
    verifies the encoder output against the parquet, and an over-long video
    must not be silently truncated here.
    """
    keyframe_interval = max(1, round(gop_seconds * frames_per_second))
    ffmpeg_command = [
        str(ffmpeg_path()),
        "-y",
    ]
    if seek_seconds is not None:
        ffmpeg_command += ["-ss", f"{seek_seconds:.6f}"]
    ffmpeg_command += [
        *_dataset_video_input_arguments(mp4_path),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "23",
        "-g",
        str(keyframe_interval),
        "-keyint_min",
        str(keyframe_interval),
        "-sc_threshold",
        "0",
        "-x264-params",
        # bframes=0: B-frame streams lose their reorder-buffer tail through
        # the raw Annex B -> MP4 remux, undercounting decoded_frame_count (#250).
        "aud=1:bframes=0",
    ]
    if frame_count is not None:
        ffmpeg_command += ["-frames:v", str(frame_count)]
    ffmpeg_command += [
        "-f",
        "h264",
        "pipe:1",
    ]
    completed_process = subprocess.run(
        ffmpeg_command, stdin=subprocess.DEVNULL, capture_output=True, timeout=600
    )
    if completed_process.returncode != 0:
        raise RuntimeError(
            "ffmpeg transcode failed: " + completed_process.stderr.decode(errors="ignore")
        )
    return [unit.data for unit in split_annex_b_stream(completed_process.stdout)]


def _get_video_pts_times(mp4_path: Path) -> list[float]:
    completed_process = subprocess.run(
        [
            str(ffprobe_path()),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "csv=p=0",
            *_dataset_video_input_arguments(mp4_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if completed_process.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {completed_process.stderr}")
    times: list[float] = []
    for line in completed_process.stdout.splitlines():
        line = line.strip()
        if line and line != "N/A":
            times.append(float(line))
    # ffprobe lists packets in decode order, so a source with B-frames reports
    # non-monotonic presentation times. Frames (and the parquet rows they are
    # checked against) are in presentation order.
    times.sort()
    return times


def _relative_video_pts_times(
    mp4_path: Path,
    start_seconds: float,
    end_seconds: float,
    frame_count: int,
    frames_per_second: float,
) -> list[float]:
    """Packet times of an episode window, rebased to the window start.

    The window anchors on the left: the first ``frame_count`` packets no
    earlier than half a frame period before ``start_seconds`` are the episode's
    frames. Container timestamps are quantized while the metadata window is
    exact, so a wider lower-bound tolerance can admit the previous episode's
    last frame. The data row count is the window's true extent on both edges,
    and the per-frame timestamp check downstream still validates the alignment.
    """
    frame_period = 1.0 / frames_per_second
    times = _get_video_pts_times(mp4_path)
    windowed = [time for time in times if time >= start_seconds - frame_period / 2]
    if len(windowed) < frame_count:
        raise ValueError(
            f"video has {len(windowed)} packets at or after the window start "
            f"but the episode has {frame_count} data rows: {mp4_path}"
        )
    return [time - start_seconds for time in windowed[:frame_count]]


def _hf_repo_info(repo_id: str, revision: str) -> _DatasetRepositoryInformation:
    """Resolve the immutable source identity through the Hub SDK."""
    try:
        repository_information = HfApi().dataset_info(
            repo_id, revision=revision, timeout=60, expand=["sha", "cardData"]
        )
    except (HTTPError, ValueError, TypeError, KeyError) as error:
        raise ValueError(f"Hugging Face repository {repo_id}@{revision}: {error}") from error
    resolved_revision = repository_information.sha
    if not isinstance(resolved_revision, str) or not re.fullmatch(
        r"[0-9a-f]{7,64}", resolved_revision
    ):
        raise ValueError(f"Hugging Face returned a malformed commit sha for {repo_id}@{revision}")
    card_data = repository_information.card_data
    license_name = card_data.get("license") if card_data is not None else None
    return {"sha": resolved_revision, "license": str(license_name or "unknown")}


def _hf_episode_metadata_files(repo_id: str, revision: str) -> list[str]:
    """Enumerate episode metadata shards through the Hub's paginated tree API."""
    filenames: set[str] = set()
    try:
        try:
            repository_tree = iter(
                HfApi().list_repo_tree(
                    repo_id,
                    path_in_repo="meta/episodes",
                    recursive=True,
                    revision=revision,
                    repo_type="dataset",
                )
            )
            first_entry = next(repository_tree)
        except StopIteration:
            return []
        except RemoteEntryNotFoundError:
            return []
        for entry in chain((first_entry,), repository_tree):
            if not isinstance(entry, RepoFile):
                continue
            if not isinstance(entry.path, str) or not entry.path:
                raise ValueError(
                    f"Hugging Face listed an invalid filename for {repo_id}@{revision}"
                )
            if entry.path.endswith(".parquet"):
                filenames.add(entry.path)
    except (HTTPError, ValueError, TypeError, KeyError) as error:
        raise ValueError(f"Hugging Face files for {repo_id}@{revision}: {error}") from error
    return sorted(filenames)


def _fetch_info_json(repo_id: str, revision: str, cache_dir: Path) -> dict:
    try:
        metadata_path = _download_file(repo_id, revision, "meta/info.json", cache_dir)
    except RemoteEntryNotFoundError as error:
        raise RuntimeError("meta/info.json not found; not a LeRobot v3 repository") from error
    try:
        dataset_information = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"LeRobot meta/info.json for {repo_id}@{revision} is not valid JSON: {error}"
        ) from error
    if not isinstance(dataset_information, dict):
        raise ValueError("LeRobot meta/info.json is not a JSON object")
    return dataset_information


def _download_file(repo_id: str, revision: str, filename: str, cache_dir: Path) -> Path:
    relative_path = PurePosixPath(filename)
    if (
        relative_path.is_absolute()
        or ".." in relative_path.parts
        or "\\" in filename
        or not relative_path.parts
        or relative_path.as_posix() != filename
        or not (cache_dir / filename).resolve().is_relative_to(cache_dir.resolve())
    ):
        raise ValueError(f"Hugging Face file {filename!r} must stay inside the source cache")
    try:
        return Path(
            hf_hub_download(
                repo_id,
                filename,
                repo_type="dataset",
                revision=revision,
                local_dir=cache_dir,
                library_name="hflow",
            )
        )
    except RemoteEntryNotFoundError:
        raise
    except HTTPError as error:
        raise RuntimeError(
            f"Hugging Face download {repo_id}@{revision}/{filename}: {error}"
        ) from error


def _source_parquet_relation(source_files: Sequence[Path]) -> str:
    """A ``read_parquet`` call returning only the columns stored in ``source_files``.

    By default DuckDB turns a ``key=value`` directory above a file into a column
    that replaces a stored one of that name. The source cache sits under the
    caller's output directory, so a ``task=pour`` directory there would replace
    the labels in ``meta/tasks.parquet``.
    """
    quoted_files = ", ".join(quote_sql_string(str(source_file)) for source_file in source_files)
    return f"read_parquet([{quoted_files}], union_by_name=true, hive_partitioning=false)"


class _TaskRegistry:
    """The task texts of one import's ``meta/tasks.parquet``, read once on first use.

    LeRobot v3 writes that table from a pandas frame indexed by task text, so the
    text is a ``task`` column or the saved index ``__index_level_0__``. An absent
    table, or one without those columns, names no task, so lookups return "".
    Other download failures propagate.
    """

    def __init__(self, repo_id: str, revision: str, cache_dir: Path) -> None:
        self._repo_id = repo_id
        self._revision = revision
        self._cache_dir = cache_dir
        self._tasks: dict[int, str] | None = None

    def task(self, task_index: int) -> str:
        if self._tasks is None:
            self._tasks = self._read()
        return self._tasks.get(task_index, "")

    def _read(self) -> dict[int, str]:
        try:
            tasks_path = _download_file(
                self._repo_id, self._revision, "meta/tasks.parquet", self._cache_dir
            )
        except RemoteEntryNotFoundError:
            return {}
        import duckdb

        tasks_relation = _source_parquet_relation([tasks_path])
        connection = duckdb.connect()
        try:
            tasks_columns = [
                column_description[0]
                for column_description in connection.execute(
                    f"SELECT * FROM {tasks_relation} LIMIT 0"
                ).description
            ]
            text_column = next(
                (name for name in ("task", "__index_level_0__") if name in tasks_columns), None
            )
            if text_column is None or "task_index" not in tasks_columns:
                return {}
            # Only IDs equal to a whole number can match an episode's integer
            # task_index, the same rows ``"task_index" = <id>`` would compare equal.
            task_rows = connection.execute(
                f'SELECT TRY_CAST("task_index" AS BIGINT), "{text_column}" '
                f"FROM {tasks_relation} "
                'WHERE TRY_CAST("task_index" AS DOUBLE) = TRY_CAST("task_index" AS BIGINT)'
            ).fetchall()
        finally:
            connection.close()
        tasks: dict[int, str] = {}
        for task_index, task_text in task_rows:
            # The first row for an ID wins, as a single-row lookup by ID would read it.
            tasks.setdefault(int(task_index), "" if task_text is None else str(task_text))
        return tasks


#: The fields ``_convert_single_episode`` supplies to each template's ``format`` call.
#: They differ, and validating against the union would accept a ``data_path``
#: naming ``camera_key`` that then fails at the data call site. The values are
#: representative rather than real: the format spec is checked against the type
#: the call site passes, so ``{chunk_index:03d}`` has to see an int.
_DATA_PATH_FORMAT_FIELDS: dict[str, object] = {"chunk_index": 0, "file_index": 0}
_VIDEO_PATH_FORMAT_FIELDS: dict[str, object] = {
    "chunk_index": 0,
    "file_index": 0,
    "video_key": "camera",
    "camera_key": "camera",
}


def _validate_path_template(
    template: str, field_name: str, format_fields: dict[str, object]
) -> None:
    """Refuse a path template the converter could not format.

    ``_parse_dataset_information`` is the one place the external document is
    read, but these two templates used to reach ``str.format`` five hundred
    lines later, after the episode metadata had already been downloaded. The
    failure arrived as a bare ``KeyError`` naming neither the file nor the
    field. Formatting once here moves it to the boundary and gives it the same
    shape as every other refusal.

    What this proves is that the template formats, not that it names a
    sensible path. ``{chunk_index.bit_length}`` formats fine and yields a
    directory named after a bound method; that becomes a 404 at download time
    rather than something to catch here.
    """
    try:
        template.format(**format_fields)
    except KeyError as error:
        raise ValueError(
            f"LeRobot meta/info.json has an invalid {field_name} template "
            f"{template!r}: unknown field {error.args[0]!r}"
        ) from error
    except IndexError as error:
        raise ValueError(
            f"LeRobot meta/info.json has an invalid {field_name} template "
            f"{template!r}: positional fields are not supported, name the field instead"
        ) from error
    except (ValueError, TypeError) as error:
        # TypeError belongs here for the same reason as the rest: subscripting
        # a field, ``{chunk_index[0]}``, raises it from str.format and would
        # otherwise leave the boundary as a bare "'int' object is not
        # subscriptable" naming neither the file nor the field.
        raise ValueError(
            f"LeRobot meta/info.json has an invalid {field_name} template {template!r}: {error}"
        ) from error


def _parse_dataset_information(dataset_information: dict) -> _DatasetInformation:
    """Turn a raw ``meta/info.json`` document into immutable internal values.

    Every supported field is validated here, once, so that nothing after this
    boundary inspects the external document again. Unknown upstream fields are
    ignored: LeRobot adds them, and refusing one would fail imports that
    convert correctly.

    The two path templates are checked by formatting them, each against the
    fields its own call site supplies, so a template the converter could not
    use is refused before any download.
    """
    storage_format = dataset_information.get("storage_format")
    if storage_format is not None and storage_format != "parquet":
        raise ValueError(
            f"LeRobot meta/info.json has unsupported storage_format={storage_format!r}; "
            "only the default 'parquet' format is supported"
        )

    frames_per_second = dataset_information.get("fps")
    if (
        isinstance(frames_per_second, bool)
        or not isinstance(frames_per_second, int | float)
        or not math.isfinite(frames_per_second)
        or frames_per_second <= 0
    ):
        raise ValueError(
            f"LeRobot meta/info.json has invalid fps={frames_per_second!r}; "
            "FPS must be finite and positive"
        )
    data_path_template = dataset_information.get("data_path")
    if not isinstance(data_path_template, str) or not data_path_template.strip():
        raise ValueError("LeRobot meta/info.json must define a non-empty data_path template")
    _validate_path_template(data_path_template, "data_path", _DATA_PATH_FORMAT_FIELDS)
    video_path_template = dataset_information.get(
        "video_path", "videos/{camera_key}/{chunk_index:06d}/{file_index:06d}.mp4"
    )
    if not isinstance(video_path_template, str) or not video_path_template.strip():
        raise ValueError("LeRobot meta/info.json must define a non-empty video_path template")
    _validate_path_template(video_path_template, "video_path", _VIDEO_PATH_FORMAT_FIELDS)

    dataset_features = dataset_information.get("features")
    if not isinstance(dataset_features, dict):
        raise ValueError("LeRobot meta/info.json must define a features object")

    video_feature_names: list[str] = []
    numeric_features: dict[str, _NumericFeature] = {}
    depth_map_feature_names: set[str] = set()
    for feature_name, feature_specification in dataset_features.items():
        if not isinstance(feature_specification, dict):
            continue
        declared_dtype = feature_specification.get("dtype")
        if declared_dtype == "video":
            video_feature_names.append(str(feature_name))
        if _is_depth_map_feature(feature_specification):
            depth_map_feature_names.add(str(feature_name))
        if declared_dtype == "float32":
            declared_shape = feature_specification.get("shape") or []
            numeric_features[str(feature_name)] = _NumericFeature(
                name=str(feature_name),
                dtype=declared_dtype,
                shape=tuple(declared_shape) if isinstance(declared_shape, list | tuple) else (),
            )

    return _DatasetInformation(
        fps=frames_per_second,
        data_path=data_path_template,
        video_path=video_path_template,
        robot_type=str(dataset_information.get("robot_type") or "unknown"),
        video_feature_names=tuple(sorted(video_feature_names)),
        numeric_features=numeric_features,
        depth_map_feature_names=frozenset(depth_map_feature_names),
    )


def _require_source_episode_index(
    observed: object, expected_episode_index: int, row_count: int
) -> None:
    """Require one raw source ``episode_index`` to equal its position, before any cast.

    Rows arrive sorted by ``episode_index`` across every metadata shard, so
    a contiguous corpus has the raw ``episode_index`` equal to its position
    for every row. Comparing the raw value (not an ``int()`` cast) keeps a
    fractional ID such as ``0.5`` from being truncated to ``0``. A duplicate
    or a gap breaks that at its first occurrence. Positions are what
    selection and the MCAP ``source_episode_index`` use, so a mismatch would
    publish an episode under an ID the dataset does not contain.
    """
    if observed != expected_episode_index:
        raise ValueError(
            "LeRobot meta/episodes source episode_index values must be exactly "
            f"0..{row_count - 1}, each appearing once across all shards: "
            f"expected episode_index {expected_episode_index}, "
            f"observed {observed}"
        )


def _ensure_source_archive(dataset_source: DatasetSource, cache_dir: Path) -> _SourceArchive:
    """Download metadata and index episode data and video windows."""
    import duckdb

    parsed_information = _parse_dataset_information(
        _fetch_info_json(dataset_source.repo_id, dataset_source.revision, cache_dir)
    )

    episode_metadata_files = [
        _download_file(dataset_source.repo_id, dataset_source.revision, filename, cache_dir)
        for filename in _hf_episode_metadata_files(dataset_source.repo_id, dataset_source.revision)
    ]

    if not episode_metadata_files:
        raise RuntimeError("no meta/episodes parquet files found")

    # Index of per-episode data windows across chunks. Every shard is one
    # relation: v3 splits episode metadata by size, so an episode and its
    # video window can sit in any file, not only the first (#293).
    episode_metadata_relation = _source_parquet_relation(episode_metadata_files)
    connection = duckdb.connect()
    try:
        # Column discovery first: the outcome aggregate is optional in v3
        # (not every corpus declares a collector-labeled next.success), and
        # naming a missing column would fail the read. A corpus without one
        # is normal, not malformed.
        episodes_columns = [
            column_description[0]
            for column_description in connection.execute(
                f"SELECT * FROM {episode_metadata_relation} LIMIT 1"
            ).description
        ]
        has_outcome_aggregate = _OUTCOME_AGGREGATE_COLUMN in episodes_columns
        # ``tasks`` is optional too: some v3 corpora (lerobot/libero) keep task
        # text only in meta/tasks.parquet, referenced by each frame's task_index.
        # Matched without case, as DuckDB resolves the identifier.
        tasks_column_name = next(
            (column for column in episodes_columns if column.lower() == "tasks"), None
        )
        has_tasks_column = tasks_column_name is not None
        tasks_selector = f'"{tasks_column_name}"' if has_tasks_column else "NULL AS tasks"
        outcome_aggregate_selector = (
            f', "{_OUTCOME_AGGREGATE_COLUMN}"' if has_outcome_aggregate else ""
        )

        episode_rows: list[_EpisodeRow] = []
        parquet_episode_rows = connection.execute(
            f"""
            SELECT "episode_index", {tasks_selector}, "length",
                   "data/chunk_index", "data/file_index",
                   "dataset_from_index", "dataset_to_index"
                   {outcome_aggregate_selector}
            FROM {episode_metadata_relation}
            ORDER BY "episode_index"
            """
        ).fetchall()
        for parquet_episode_row in parquet_episode_rows:
            _require_source_episode_index(
                parquet_episode_row[0], len(episode_rows), len(parquet_episode_rows)
            )
            tasks = parquet_episode_row[1]
            task: str | None = (
                ((str(tasks[0]) if tasks else "") if isinstance(tasks, list) else str(tasks or ""))
                if has_tasks_column
                else None
            )
            success_outcome: bool | None = None
            if has_outcome_aggregate:
                # Episode outcome = MAX over the episode's collector-labeled
                # next.success frames: any success frame makes the episode a
                # success. An empty aggregate carries no label either way.
                outcome_frames = parquet_episode_row[7]
                if outcome_frames is not None and len(outcome_frames) > 0:
                    success_outcome = any(bool(value) for value in outcome_frames)
            episode_rows.append(
                _EpisodeRow(
                    episode_index=int(parquet_episode_row[0]),
                    task=task,
                    length=int(parquet_episode_row[2]),
                    data_chunk=str(parquet_episode_row[3]).split("/")[-1],
                    data_file=str(parquet_episode_row[4]).split("/")[-1],
                    data_from=int(parquet_episode_row[5]),
                    data_to=int(parquet_episode_row[6]),
                    success_outcome=success_outcome,
                )
            )

        # Video window columns: videos/<camera>/{chunk_index,file_index,from_timestamp,to_timestamp}
        flattened_column_names = [
            column_description[0]
            for column_description in connection.execute(
                f"SELECT * FROM {episode_metadata_relation} LIMIT 1"
            ).description
        ]
        video_keys = sorted(
            {
                column_name.split("/")[1]
                for column_name in flattened_column_names
                if column_name.startswith("videos/") and column_name.endswith("/from_timestamp")
            }
        )

        # Gather video windows per episode+camera
        video_windows_by_episode: dict[int, dict[str, _VideoWindow]] = {}
        video_window_selectors: list[str] = []
        for camera_key in video_keys:
            video_window_selectors += [
                f'"videos/{camera_key}/chunk_index" as "vc_{camera_key}",',
                f'"videos/{camera_key}/file_index" as "vf_{camera_key}",',
                f'"videos/{camera_key}/from_timestamp" as "vfrom_{camera_key}",',
                f'"videos/{camera_key}/to_timestamp" as "vto_{camera_key}",',
            ]
        video_window_select_sql = "episode_index, " + " ".join(video_window_selectors).rstrip(",")
        video_window_rows = connection.execute(
            f"SELECT {video_window_select_sql} FROM {episode_metadata_relation}"
        ).fetchall()
        video_window_column_names = [
            column_description[0] for column_description in connection.description
        ]
        for video_window_row in video_window_rows:
            video_window_by_column = dict(
                zip(video_window_column_names, video_window_row, strict=True)
            )
            episode_index = int(video_window_by_column["episode_index"])
            video_windows_by_episode[episode_index] = {}
            for camera_key in video_keys:
                video_chunk_index = video_window_by_column.get(f"vc_{camera_key}")
                video_file_index = video_window_by_column.get(f"vf_{camera_key}")
                video_windows_by_episode[episode_index][camera_key] = _VideoWindow(
                    chunk_index=(
                        "" if video_chunk_index is None else str(video_chunk_index).split("/")[-1]
                    ),
                    file_index=(
                        "" if video_file_index is None else str(video_file_index).split("/")[-1]
                    ),
                    from_timestamp=float(video_window_by_column.get(f"vfrom_{camera_key}") or 0.0),
                    to_timestamp=float(video_window_by_column.get(f"vto_{camera_key}") or 0.0),
                )
        episode_rows = [
            replace(
                episode_row,
                video_windows=dict(video_windows_by_episode.get(episode_row.episode_index, {})),
            )
            for episode_row in episode_rows
        ]
    finally:
        connection.close()

    # The parquet columns are the authority on which cameras this corpus
    # actually stores; the declared video features are the fallback for a
    # corpus whose episode metadata carries no video window columns.
    if not video_keys:
        video_keys = list(parsed_information.video_feature_names)

    return _SourceArchive(
        dataset_information=parsed_information,
        episodes=tuple(episode_rows),
        video_keys=tuple(video_keys),
        cache_dir=cache_dir,
        dataset=dataset_source,
    )


@dataclass
class _NumericSchema:
    name: str
    dim: int


def _is_depth_map_feature(feature_specification: object) -> bool:
    """Whether LeRobot marks this feature as depth, by its own definition.

    Deliberately truthy rather than ``is True``, matching LeRobot's own
    ``is_depth_map()`` in ``lerobot/configs/video.py``, which returns
    ``bool(info.get("is_depth_map") or ...)``. Anything LeRobot calls depth
    must be refused here; a stricter test would let a corpus carrying
    ``"is_depth_map": "true"`` or ``1`` through the RGB path, which is the
    outcome the refusal exists to prevent.

    Canonically ``feature["info"]["is_depth_map"]``, with the legacy
    ``video.is_depth_map`` spelling in either ``info`` or a separate
    ``video_info`` dict.
    """
    if not isinstance(feature_specification, dict):
        return False
    feature_information = feature_specification.get("info")
    legacy_video_information = feature_specification.get("video_info")
    return bool(
        (
            isinstance(feature_information, dict)
            and (
                feature_information.get("is_depth_map")
                or feature_information.get("video.is_depth_map")
            )
        )
        or (
            isinstance(legacy_video_information, dict)
            and legacy_video_information.get("video.is_depth_map")
        )
    )


def _derive_numeric_schema(numeric_feature: _NumericFeature) -> _NumericSchema:
    feature_name = numeric_feature.name
    declared_dtype = numeric_feature.dtype
    declared_shape = numeric_feature.declared_shape
    if declared_dtype != "float32":
        raise ValueError(
            f"unsupported feature {feature_name}: "
            f"dtype={declared_dtype}, shape={declared_shape} "
            "(only float32 fixed-width numeric vectors are supported)"
        )
    if (
        len(declared_shape) != 1
        or isinstance(declared_shape[0], bool)
        or not isinstance(declared_shape[0], int)
        or declared_shape[0] < 1
    ):
        raise ValueError(
            f"unsupported feature {feature_name}: "
            f"dtype={declared_dtype}, shape={declared_shape} "
            "(only 1-D fixed-width numeric vectors are supported)"
        )
    return _NumericSchema(name=feature_name, dim=int(declared_shape[0]))


def import_lerobot_dataset(
    dataset_repo: str = DEFAULT_REPO,
    revision: str = DEFAULT_REVISION,
    output_dir: Path | str | StorageRoot = DEFAULT_OUTPUT_DIR,
    episode_index: int | Sequence[int] | None = None,
    camera_keys: str | Sequence[str] = (DEFAULT_CAMERA_KEY,),
) -> list[str]:
    """Import selected LeRobot Dataset v3 episodes as canonical MCAP.

    ``dataset_repo`` is a Hugging Face dataset repository. ``revision`` may
    name a branch, tag, or commit; the importer resolves it to an immutable
    commit before downloading data and records that commit in episode
    metadata and the prepared manifest. ``camera_keys`` accepts a sequence of
    camera features; a comma-separated string is accepted for compatibility.
    ``episode_index`` selects one zero-based episode or a sequence of them;
    when it is omitted, every episode is imported.

    ``output_dir`` is any HFlow data root: a local directory or an object-store
    prefix (``s3://``, ``gs://``, ``az://``). Hugging Face downloads and MCAP
    construction use local staging under the root's workspace. Durable outputs
    are published as ``landing/*.mcap`` plus ``prepared-manifest.json`` after
    every selected episode succeeds. Matching episodes already published under
    ``landing/`` are reused when their recorded identity matches this import
    (resolved commit, source episode, camera keys, converter version, and the
    importer's canonical GOP setting), so a mid-batch failure can resume
    without rewriting completed work. ``episodes_converted`` in the manifest
    counts episodes converted on this run, not ones reused. The source cache
    (``_lerobot_cache``) stays in the workspace -- the local directory itself,
    or the bucket mirror under ``HFLOW_MIRROR_DIR`` -- and is never uploaded
    into a bucket root.

    Dataset v3 RGB video features and one-dimensional, fixed-width float32
    state and action vectors are supported. Depth-marked videos and other
    unsupported feature layouts fail before any episode is published. The
    returned values are the published episode
    URIs (absolute path strings for local roots; ``s3://`` / ``gs://`` /
    ``az://`` object URIs for buckets).
    """
    storage = parse_storage_root(output_dir)
    if (
        isinstance(storage, LocalStorageRoot)
        and storage.path.exists()
        and not storage.path.is_dir()
    ):
        raise NotADirectoryError(f"output_dir is not a directory: {storage.path}")

    normalized_dataset_repo = dataset_repo.strip()
    normalized_revision = revision.strip()
    if not normalized_dataset_repo:
        raise ValueError("dataset_repo must not be empty")
    if not normalized_revision:
        raise ValueError("revision must not be empty")
    requested_episode_indexes: tuple[int, ...] | None = None
    if episode_index is not None:
        if isinstance(episode_index, int):
            requested_episode_indexes = (episode_index,)
        elif isinstance(episode_index, Sequence) and not isinstance(episode_index, str):
            requested_episode_indexes = tuple(episode_index)
        else:
            raise ValueError("episode_index must be zero or greater")
        if not requested_episode_indexes:
            raise ValueError("episode_index must name at least one episode")
        for requested_index in requested_episode_indexes:
            if (
                isinstance(requested_index, bool)
                or not isinstance(requested_index, int)
                or requested_index < 0
            ):
                raise ValueError("episode_index must be zero or greater")
        if len(set(requested_episode_indexes)) != len(requested_episode_indexes):
            raise ValueError("episode_index must not contain duplicates")

    camera_key_arguments = (camera_keys,) if isinstance(camera_keys, str) else camera_keys
    resolved_camera_keys = tuple(
        camera_key.strip()
        for camera_key_argument in camera_key_arguments
        for camera_key in camera_key_argument.split(",")
        if camera_key.strip()
    )
    if not resolved_camera_keys:
        raise ValueError("camera_keys must name at least one video feature")
    if len(set(resolved_camera_keys)) != len(resolved_camera_keys):
        raise ValueError("camera_keys must not contain duplicates")

    repository_information = _hf_repo_info(normalized_dataset_repo, normalized_revision)
    cache_directory = storage.workspace / "_lerobot_cache" / repository_information["sha"]
    source_archive = _ensure_source_archive(
        DatasetSource(
            repo_id=normalized_dataset_repo,
            revision=repository_information["sha"],
            license=repository_information["license"],
        ),
        cache_directory,
    )

    dataset_information = source_archive.dataset_information
    if not source_archive.video_keys:
        # -- an image-only dataset used to be refused by camera key, naming the default the user
        # -- never passed; the missing capability is the video features, not that key --
        raise ValueError(
            f"dataset '{normalized_dataset_repo}' has no video features: image-only LeRobot "
            "datasets are not supported (camera keys are the dataset's video features)"
        )
    for camera_key in resolved_camera_keys:
        if camera_key not in source_archive.video_keys:
            raise ValueError(
                f"camera key '{camera_key}' not found in dataset. "
                f"Available: {list(source_archive.video_keys)}"
            )

    for camera_key in resolved_camera_keys:
        if camera_key in dataset_information.depth_map_feature_names:
            raise ValueError(
                f"LeRobot feature '{camera_key}' is a depth-map video; HFlow's RGB H.264 "
                "conversion cannot preserve depth values"
            )

    # Numeric schemas derived from metadata (fail before any conversion)
    numeric_schemas = {
        feature_name: _derive_numeric_schema(numeric_feature)
        for feature_name, numeric_feature in dataset_information.numeric_features.items()
        if feature_name in ("observation.state", "action")
        or feature_name.startswith("observation.")
    }
    missing_required_features = {"observation.state", "action"} - numeric_schemas.keys()
    if missing_required_features:
        raise ValueError(
            "LeRobot dataset is missing supported required features: "
            + ", ".join(sorted(missing_required_features))
        )

    episode_rows = source_archive.episodes
    for requested_index in requested_episode_indexes or ():
        if requested_index >= len(episode_rows):
            raise ValueError(
                f"episode_index {requested_index} is out of range for "
                f"{len(episode_rows)} episode(s)"
            )
    selected_episode_indexes = (
        list(requested_episode_indexes)
        if requested_episode_indexes is not None
        else list(range(len(episode_rows)))
    )
    published_episodes: list[_PublishedEpisode] = []
    episodes_converted = 0

    dataset_source = source_archive.dataset
    for selected_episode_index in selected_episode_indexes:
        reused_episode = _try_reuse_completed_episode(
            storage,
            dataset_source=dataset_source,
            episode_index=selected_episode_index,
            camera_keys=resolved_camera_keys,
        )
        if reused_episode is not None:
            logger.info(
                "reusing verified completed LeRobot episode %s (content_id %s)",
                reused_episode["uri"],
                reused_episode["content_id"],
            )
            published_episodes.append(reused_episode)
            continue
        published_episodes.append(
            _convert_single_episode(
                source_archive=source_archive,
                dataset_source=dataset_source,
                storage=storage,
                episode_index=selected_episode_index,
                camera_keys=resolved_camera_keys,
                numeric_schemas=numeric_schemas,
                frames_per_second=source_archive.fps,
            )
        )
        episodes_converted += 1

    manifest_contents = json.dumps(
        {
            "schema_version": 3,
            "dataset": {
                "repo_id": dataset_source.repo_id,
                "revision": dataset_source.revision,
                "license": dataset_source.license,
            },
            "camera_keys": list(resolved_camera_keys),
            "episodes_converted": episodes_converted,
            "episodes": list(published_episodes),
            "converter_version": CONVERTER_VERSION,
        },
        indent=2,
    )
    # Manifest-last: only publish after every selected episode object succeeded.
    with tempfile.TemporaryDirectory(prefix="lerobot-import-manifest-") as temporary_directory:
        temporary_manifest_path = Path(temporary_directory) / "prepared-manifest.json"
        temporary_manifest_path.write_text(manifest_contents + "\n", encoding="utf-8")
        published_manifest_uri = storage.publish(temporary_manifest_path, "prepared-manifest.json")
    logger.info("wrote LeRobot import manifest %s", published_manifest_uri)
    return [episode["uri"] for episode in published_episodes]


def _parse_frame_task_index(frame_task_index: Any, episode_index: int) -> int:
    """Read a frame's ``task_index`` as an integer ID, refusing a value that is not one.

    ``int()`` alone would truncate 1.5 to 1 and label the episode with another task.
    """
    try:
        task_index = int(frame_task_index)
    except (TypeError, ValueError, OverflowError):
        task_index = None
    if task_index is None or (
        not isinstance(frame_task_index, str) and task_index != frame_task_index
    ):
        raise ValueError(
            f"episode {episode_index}: the first frame's task_index must be a whole number, "
            f"got {frame_task_index!r}"
        )
    return task_index


def _convert_single_episode(
    source_archive: _SourceArchive,
    dataset_source: DatasetSource,
    storage: StorageRoot,
    episode_index: int,
    camera_keys: tuple[str, ...],
    numeric_schemas: dict[str, _NumericSchema],
    frames_per_second: int | float,
) -> _PublishedEpisode:
    """Convert a single episode to canonical MCAP and publish it.

    Returns the published episode's manifest receipt: the published object
    URI, the content id of the canonical bytes, and the byte size.
    """
    import duckdb

    episode_row = source_archive.episodes[episode_index]
    if episode_row.length is None or episode_row.length < 1:
        raise ValueError(f"episode {episode_index} has no frames")

    cache_directory = source_archive.cache_dir

    # Locate the data parquet for this episode
    data_chunk_index = episode_row.data_chunk
    data_file_index = episode_row.data_file
    data_relative_path = source_archive.data_path.format(
        chunk_index=int(data_chunk_index), file_index=int(data_file_index)
    )
    local_data_path = _download_file(
        dataset_source.repo_id, dataset_source.revision, data_relative_path, cache_directory
    )

    # Episode video windows per camera (v3 flat columns: videos/<cam>/from_timestamp etc.)
    video_time_window_by_camera: dict[str, tuple[float, float]] = {}
    video_metadata_by_camera: dict[str, _VideoWindow] = {}
    for camera_key in camera_keys:
        video_window = episode_row.video_windows.get(camera_key)
        if video_window is not None:
            video_time_window_by_camera[camera_key] = (
                video_window.from_timestamp,
                video_window.to_timestamp,
            )
            video_metadata_by_camera[camera_key] = video_window

    # Query the data window
    connection = duckdb.connect()
    try:
        # data window query uses `index` (row position in chunk file), not frame_index
        data_relation = _source_parquet_relation([local_data_path])
        index_column_name = (
            "index"
            if "index"
            in [
                column_description[0]
                for column_description in connection.execute(
                    f"SELECT * FROM {data_relation} LIMIT 0"
                ).description
            ]
            else "frame_index"
        )
        data_start_index = int(episode_row.data_from)
        data_end_index = int(episode_row.data_to)
        episode_data_rows = connection.execute(
            f"SELECT * FROM {data_relation} "
            f"WHERE {index_column_name} >= {data_start_index} "
            f"AND {index_column_name} < {data_end_index} "
            f"ORDER BY {index_column_name}"
        ).fetchall()
        column_names = [column_description[0] for column_description in connection.description]
        if not episode_data_rows:
            raise ValueError(
                f"no data rows for episode {episode_index} window "
                f"{data_start_index}-{data_end_index}"
            )
    finally:
        connection.close()

    episode_task = episode_row.task
    if episode_task is None:
        # No tasks column in meta/episodes: the first frame's task_index names it.
        episode_task = ""
        if "task_index" in column_names:
            first_task_index = episode_data_rows[0][column_names.index("task_index")]
            if first_task_index is not None:
                episode_task = source_archive.task_registry.task(
                    _parse_frame_task_index(first_task_index, episode_index)
                )

    # Build feature arrays from the window
    def _feature_rows(feature_name: str) -> list | None:
        if feature_name not in column_names:
            return None
        feature_column_index = column_names.index(feature_name)
        return [episode_data_row[feature_column_index] for episode_data_row in episode_data_rows]

    state_rows = _feature_rows("observation.state")
    action_rows = _feature_rows("action")
    timestamp_rows = _feature_rows("timestamp")
    if state_rows is None or action_rows is None or timestamp_rows is None:
        raise RuntimeError("required features observation.state/action/timestamp missing")

    frame_count = len(state_rows)

    # Per-camera video: download chunk video, slice to episode window, transcode
    video_data_by_camera: dict[str, tuple[list[bytes], list[float]]] = {}
    for camera_key in camera_keys:
        camera_video_metadata = video_metadata_by_camera.get(camera_key)
        video_time_window = video_time_window_by_camera.get(camera_key)
        video_start_seconds = video_time_window[0] if video_time_window is not None else 0.0
        video_end_seconds = video_time_window[1] if video_time_window is not None else 0.0

        video_chunk_index = (
            camera_video_metadata.chunk_index
            if camera_video_metadata is not None
            else (data_chunk_index or "0")
        )
        video_chunk_index = video_chunk_index.split("/")[-1]
        video_file_index = (
            camera_video_metadata.file_index
            if camera_video_metadata is not None
            else (data_file_index or "0")
        )
        video_file_index = video_file_index.split("/")[-1]
        video_relative_path = source_archive.video_path.format(
            chunk_index=int(video_chunk_index or 0),
            file_index=int(video_file_index or 0),
            video_key=camera_key,
            camera_key=camera_key,
        )
        local_video_path = _download_file(
            dataset_source.repo_id, dataset_source.revision, video_relative_path, cache_directory
        )

        if video_start_seconds > 0.0 or video_end_seconds > 0.0:
            access_units = _transcode_mp4_to_h264(
                local_video_path,
                IMPORT_GOP_SECONDS,
                float(frames_per_second),
                frame_count=frame_count,
                seek_seconds=video_start_seconds,
            )
            try:
                presentation_timestamps = _relative_video_pts_times(
                    local_video_path,
                    video_start_seconds,
                    video_end_seconds,
                    frame_count,
                    float(frames_per_second),
                )
            except ValueError as error:
                if "packets at or after the window start" not in str(error):
                    raise
                raise ValueError(
                    f"episode {episode_index}: camera {camera_key} video window "
                    f"{video_start_seconds:.1f}-{video_end_seconds:.1f}s: {error}"
                ) from error
        else:
            access_units = _transcode_mp4_to_h264(
                local_video_path, IMPORT_GOP_SECONDS, float(frames_per_second)
            )
            presentation_timestamps = _get_video_pts_times(local_video_path)

        if len(access_units) != frame_count:
            raise ValueError(
                f"camera {camera_key}: frame count mismatch: {frame_count} "
                f"parquet vs {len(access_units)} video access units"
            )
        if len(presentation_timestamps) != frame_count:
            raise ValueError(
                f"camera {camera_key}: PTS count mismatch: {frame_count} "
                f"vs {len(presentation_timestamps)}"
            )
        for frame_index in range(frame_count):
            if (
                abs(timestamp_rows[frame_index] - presentation_timestamps[frame_index])
                > PRESENTATION_TIMESTAMP_EPSILON_S
            ):
                raise ValueError(
                    f"camera {camera_key} timestamp disagreement at frame {frame_index}: "
                    f"parquet={timestamp_rows[frame_index]:.6f}s "
                    f"video_pts={presentation_timestamps[frame_index]:.6f}s"
                )

        video_data_by_camera[camera_key] = (access_units, presentation_timestamps)

    # Write MCAP into local staging, then publish the complete file.
    landing_relative_key = _landing_relative_key(episode_index)
    output_file_name = Path(landing_relative_key).name

    from hebbian_mcap import COMPRESSED_VIDEO_SCHEMA, encode_compressed_video

    state_schema_name = "lerobot_msgs/msg/State"
    action_schema_name = "lerobot_msgs/msg/Action"
    state_schema_text = f"float32[{numeric_schemas['observation.state'].dim}] position"
    action_schema_text = f"float32[{numeric_schemas['action'].dim}] action"
    state_schema_data = state_schema_text.encode("utf-8")
    action_schema_data = action_schema_text.encode("utf-8")

    source_uri = f"hf://datasets/{dataset_source.repo_id}@{dataset_source.revision}"
    with tempfile.TemporaryDirectory(prefix="lerobot-source-episode-") as temporary_directory:
        temporary_root = Path(temporary_directory)
        source_episode_path = temporary_root / output_file_name
        with source_episode_path.open("wb") as source_stream:
            mcap_writer = McapWriter(source_stream)
            mcap_writer.start(profile="", library="hflow LeRobot source adapter")

            video_schema_id = mcap_writer.register_schema(
                "foxglove.CompressedVideo", "protobuf", COMPRESSED_VIDEO_SCHEMA
            )
            state_schema_id = mcap_writer.register_schema(
                state_schema_name, "ros2msg", state_schema_data
            )
            action_schema_id = mcap_writer.register_schema(
                action_schema_name, "ros2msg", action_schema_data
            )

            video_channel_ids: dict[str, int] = {}
            for camera_key in camera_keys:
                video_channel_ids[camera_key] = mcap_writer.register_channel(
                    topic=f"/{camera_key}",
                    message_encoding="protobuf",
                    schema_id=video_schema_id,
                )
            state_channel_id = mcap_writer.register_channel(
                topic="/observation.state", message_encoding="cdr", schema_id=state_schema_id
            )
            action_channel_id = mcap_writer.register_channel(
                topic="/action", message_encoding="cdr", schema_id=action_schema_id
            )

            for frame_index in range(frame_count):
                # Divided at the source rate, not a truncated one. meta/info.json
                # is allowed a fractional fps, and 29.97 floored to 29 stretches
                # the time axis by about a second every thirty.
                log_time_ns = EPISODE_START_TIME_NS + round(
                    frame_index * NANOSECONDS_PER_SECOND / frames_per_second
                )
                for camera_key in camera_keys:
                    access_units, _presentation_timestamps = video_data_by_camera[camera_key]
                    mcap_writer.add_message(
                        channel_id=video_channel_ids[camera_key],
                        log_time=log_time_ns,
                        data=encode_compressed_video(
                            log_time_ns, camera_key, access_units[frame_index], "h264"
                        ),
                        publish_time=log_time_ns,
                        sequence=frame_index,
                    )
                mcap_writer.add_message(
                    channel_id=state_channel_id,
                    log_time=log_time_ns,
                    data=_encode_cdr_float32_array(state_rows[frame_index]),
                    publish_time=log_time_ns,
                    sequence=frame_index,
                )
                mcap_writer.add_message(
                    channel_id=action_channel_id,
                    log_time=log_time_ns,
                    data=_encode_cdr_float32_array(action_rows[frame_index]),
                    publish_time=log_time_ns,
                    sequence=frame_index,
                )

            episode_record: dict[str, str] = {
                "task": episode_task,
                "operator": "lerobot_converter",
                "embodiment": source_archive.dataset_information.robot_type,
                "source_dataset": dataset_source.repo_id,
                "source_revision": dataset_source.revision,
                "source_episode_index": str(episode_index),
                "converter_version": CONVERTER_VERSION,
                "camera_keys": _encode_camera_keys(camera_keys),
                "gop_seconds": f"{IMPORT_GOP_SECONDS:g}",
            }
            # success is the collector's label, never ours: when the source
            # declares the outcome feature, report MAX over the episode's
            # frames and name the derivation so the methodology travels with
            # the data; when it does not, the key is omitted rather than
            # invented (FORMAT.md: every episode/v1 key is optional and the
            # record is copied/merged from the source recording).
            success_outcome = episode_row.success_outcome
            if success_outcome is not None:
                episode_record["success"] = "true" if success_outcome else "false"
                episode_record["success_derivation"] = _SUCCESS_DERIVATION
            mcap_writer.add_metadata(
                name="episode/v1",
                data=episode_record,
            )
            mcap_writer.add_metadata(
                name="source-provenance/v1",
                data={
                    "converter_version": CONVERTER_VERSION,
                    "ffmpeg_version": ffmpeg_version(),
                    "source_uri": source_uri,
                },
            )
            mcap_writer.finish()

        canonical_episode_path = temporary_root / f"canonical-{output_file_name}"
        write_canonical_episode(
            source_episode_path,
            canonical_episode_path,
            TransformConfig(gop_seconds=IMPORT_GOP_SECONDS),
            source_uri=source_uri,
        )
        # Hash and size the canonical file while it is still on local disk,
        # before storage.publish: for a bucket root, reading the content id
        # back from the published object means downloading our own upload.
        episode_content_id = content_episode_id(canonical_episode_path)
        episode_size_bytes = canonical_episode_path.stat().st_size
        published_uri = storage.publish(canonical_episode_path, landing_relative_key)

    logger.info(
        "wrote canonical LeRobot episode %s (%.2f MB)",
        published_uri,
        episode_size_bytes / 1_000_000,
    )
    return {
        "uri": published_uri,
        "content_id": episode_content_id,
        "size_bytes": episode_size_bytes,
    }


__all__ = ["import_lerobot_dataset"]
