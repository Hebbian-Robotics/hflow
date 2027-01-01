"""LeRobot Dataset v3 import and publication contracts."""

import hashlib
import json
import logging
import shutil
import struct
import subprocess
import threading
from collections.abc import Sequence
from contextlib import closing
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit

import pytest
from lerobot_test_helpers import (
    TWO_CAMERA_KEYS,
    CorpusEpisodeRow,
    split_episode_metadata_into_shards,
    stub_hub_download,
    stub_hub_repo_info,
    stub_single_shard_hub_corpus,
    two_camera_v3_info,
    write_v3_corpus,
    write_v3_data_parquet,
)
from media_test_helpers import decoded_frame_count, render_lavfi

import hflow.importers.lerobot as prep
from hflow.cli import main as cli_main
from hflow.ffmpeg import ffmpeg_path, ffprobe_path
from hflow.importers.lerobot_verify import verify_lerobot_import
from hflow.reader import open_reader
from hflow.storage import BucketStorageRoot, LocalStorageRoot, StorageRoot
from hflow.verification import VerificationStatus
from hflow.video import split_annex_b_stream


def _source_archive(
    dataset_source: prep.DatasetSource,
    cache_dir: Path,
    *,
    info: dict,
    episodes: Sequence[prep._EpisodeRow] = (),
    video_keys: Sequence[str] = (),
) -> prep._SourceArchive:
    """A source archive whose metadata went through the real info.json parser.

    Building the fakes this way keeps them honest: a test corpus that the
    parser would refuse cannot reach the conversion code under test.
    """
    return prep._SourceArchive(
        dataset_information=prep._parse_dataset_information(info),
        episodes=tuple(episodes),
        video_keys=tuple(video_keys),
        cache_dir=cache_dir,
        dataset=dataset_source,
    )


def _single_camera_episode_row(
    episode_index: int,
    *,
    camera_key: str,
    length: int = 1,
    data_from: int = 0,
    from_timestamp: float = 0.0,
    to_timestamp: float = 0.0,
) -> prep._EpisodeRow:
    """An episode in data chunk and file ``000`` with one camera's video window."""
    return prep._EpisodeRow(
        episode_index=episode_index,
        task=f"task-{episode_index}",
        length=length,
        data_chunk="000",
        data_file="000",
        data_from=data_from,
        data_to=data_from + length,
        video_windows={
            camera_key: prep._VideoWindow(
                chunk_index="000",
                file_index="000",
                from_timestamp=from_timestamp,
                to_timestamp=to_timestamp,
            )
        },
    )


def _build_fake_corpus(corpus_root: Path) -> dict:
    """Synthetic v3 metadata: 4 episodes, 2 cameras, 6-dim state/action."""
    info = two_camera_v3_info()
    write_v3_corpus(
        corpus_root,
        info=info,
        episode_rows=[
            CorpusEpisodeRow(
                episode_index=episode_index,
                length=60 + episode_index * 5,
                dataset_from_index=episode_index * 200,
                video_to_timestamp=2.0 + episode_index * 0.2,
                tasks=(f"task-{episode_index}",),
                data_chunk_index="chunk-000",
                data_file_index="file-000",
                video_chunk_index="chunk-000",
                video_file_index="file-000",
            )
            for episode_index in range(4)
        ],
        timestamps_as_double=True,
    )
    return {"info": info, "cache_dir": corpus_root}


@pytest.mark.parametrize(
    ("dtype", "shape", "message"),
    [
        ("float64", [6], "missing supported required features: action"),
        ("float32", [2, 3], "unsupported feature action"),
        ("float32", [], "unsupported feature action"),
        ("float32", [True], "unsupported feature action"),
        ("float32", [False], "unsupported feature action"),
    ],
)
def test_import_rejects_unsupported_action_vectors_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: str, shape: list[object], message: str
) -> None:
    info = two_camera_v3_info()
    info["features"]["action"] = {"dtype": dtype, "shape": shape}
    _serve_episode_metadata(tmp_path, monkeypatch, info)
    output_dir = tmp_path / "out"
    with pytest.raises(ValueError, match=message):
        prep.import_lerobot_dataset(
            dataset_repo="fake/repo", output_dir=output_dir, camera_keys=TWO_CAMERA_KEYS[0]
        )

    assert not (output_dir / "landing").exists()
    assert not (output_dir / "prepared-manifest.json").exists()


@pytest.mark.parametrize(
    "second_shard_path",
    [
        # Distinct basenames in one chunk directory: how lerobot/droid_1.0.1
        # ships its seven metadata shards.
        "meta/episodes/chunk-000/file-001.parquet",
        # The same basename in the next chunk directory, which a cache keyed
        # by basename alone would collapse onto the first shard.
        "meta/episodes/chunk-001/file-000.parquet",
    ],
)
def test_index_discovery_reads_every_metadata_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second_shard_path: str
) -> None:
    """Episodes and video windows come from every ``meta/episodes`` shard (#293).

    The corpus is split the way Dataset v3 shards it: a different pair of
    episodes in each file and a distinct video window per episode.
    """
    corpus = _build_fake_corpus(tmp_path)
    shard_paths = ("meta/episodes/chunk-000/file-000.parquet", second_shard_path)
    split_episode_metadata_into_shards(
        tmp_path, dict(zip(shard_paths, ((0, 1), (2, 3)), strict=True))
    )

    stub_hub_repo_info(monkeypatch)
    monkeypatch.setattr(prep, "_fetch_info_json", lambda repo, rev, cache: corpus["info"])
    monkeypatch.setattr(
        prep,
        "_hf_episode_metadata_files",
        lambda repo, rev: list(shard_paths),
    )

    def supply_metadata_file(filename: str, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(tmp_path / filename, destination)

    stub_hub_download(monkeypatch, supply_metadata_file)

    ds = prep.DatasetSource(repo_id="fake/repo", revision="abc", license="apache-2.0")
    cache_dir = tmp_path / "cache"
    found = prep._ensure_source_archive(ds, cache_dir)
    assert found.fps == 30
    assert (found.episodes[0].data_from, found.episodes[0].data_to) == (0, 60)
    assert [episode.episode_index for episode in found.episodes] == [0, 1, 2, 3]
    assert set(found.video_keys) == {"observation.images.up", "observation.images.side"}
    for episode in found.episodes:
        episode_index = episode.episode_index
        assert episode.length == 60 + episode_index * 5
        for camera_key in found.video_keys:
            window = episode.video_windows[camera_key]
            assert window.chunk_index == "chunk-000"
            assert window.to_timestamp == pytest.approx(2.0 + episode_index * 0.2)


def _serve_episode_metadata(root: Path, monkeypatch: pytest.MonkeyPatch, info: dict) -> None:
    write_v3_corpus(
        root,
        info=info,
        episode_rows=[
            CorpusEpisodeRow(
                episode_index=index,
                length=32,
                dataset_from_index=32 * index,
                video_file_index=index,
                video_to_timestamp=0.0,
                tasks=(f"task-{index}",),
            )
            for index in range(2)
        ],
        camera_keys=TWO_CAMERA_KEYS[:1],
        timestamps_as_double=True,
    )
    stub_hub_repo_info(monkeypatch, resolved_sha="abc1234")
    stub_single_shard_hub_corpus(monkeypatch, root, info)


@pytest.fixture(scope="module")
def camera_files(
    tmp_path_factory: pytest.TempPathFactory, ffmpeg_with_fps_mode: None
) -> tuple[Path, Path]:
    directory = tmp_path_factory.mktemp("lerobot-videos")

    def render_camera(color: str) -> Path:
        return render_lavfi(
            directory / f"{color}.mp4",
            f"color={color}:size=32x32:rate=2997/100",
            output_arguments=("-frames:v", "32", "-c:v", "libx264"),
        )

    return render_camera("black"), render_camera("white")


@pytest.fixture
def video_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, camera_files: tuple[Path, Path]
) -> Path:
    root = tmp_path / "corpus"
    info = two_camera_v3_info(camera_frame_shape=(32, 32, 3))
    info.update(fps=29.97, storage_format="parquet")
    _serve_episode_metadata(root, monkeypatch, info)
    for index, source_file in enumerate(camera_files):
        destination = root / "videos" / TWO_CAMERA_KEYS[0] / "chunk-000" / f"file-{index:03d}.mp4"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source_file, destination)

    def supply_file(filename: str, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(root / filename, destination)

    stub_hub_download(monkeypatch, supply_file)
    return root


def _import_video_corpus(
    output: Path | StorageRoot, indexes: int | Sequence[int] | None = None
) -> list[str]:
    return prep.import_lerobot_dataset(
        dataset_repo="fake/repo",
        output_dir=output,
        episode_index=indexes,
        camera_keys=TWO_CAMERA_KEYS[0],
    )


@pytest.mark.usefixtures("video_corpus")
def test_import_preserves_requested_order_camera_selection_and_fractional_rate(
    tmp_path: Path,
) -> None:
    output = tmp_path / "out"
    second, first = _import_video_corpus(output, [1, 0])
    assert Path(second).name == "lerobot_episode_0002.mcap"
    assert Path(first).name == "lerobot_episode_0001.mcap"
    assert (
        max(_decoded_gray_frame_stdin(_episode_video_access_units(Path(first), TWO_CAMERA_KEYS[0])))
        < 10
    )
    second_units = _episode_video_access_units(Path(second), TWO_CAMERA_KEYS[0])
    assert min(_decoded_gray_frame_stdin(second_units)) > 245
    pictures = split_annex_b_stream(b"".join(second_units))
    assert [index for index, picture in enumerate(pictures) if picture.is_keyframe] == [0, 30]

    with closing(open_reader(first)) as reader:
        assert reader.topics()["/observation.state"].schema_data == b"float32[6] position"
        assert reader.topics()["/action"].schema_data == b"float32[6] action"
        actions = next(reader.iter_batches(topics=["/action"]))
        assert actions.data[0] == b"\x00\x01\x00\x00" + struct.pack("<6f", *([0.5] * 6))
        assert actions.log_times[0] == prep.EPISODE_START_TIME_NS
        assert actions.log_times[1] - actions.log_times[0] == 33_366_700

    with pytest.raises(ValueError, match="episode_index 2 is out of range for 2 episode"):
        _import_video_corpus(output, [0, 2])


def test_camera_selection_validates_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus = _build_fake_corpus(tmp_path)
    stub_hub_repo_info(monkeypatch)
    stub_single_shard_hub_corpus(monkeypatch, tmp_path, corpus["info"])

    with pytest.raises(ValueError, match="not found"):
        prep.import_lerobot_dataset(
            dataset_repo="fake/repo",
            revision="abc",
            output_dir=tmp_path / "out",
            camera_keys="observation.nope",
        )


def test_import_namespaces_source_cache_by_resolved_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sha_a = "a1b2c3d4e5f60718293a4b5c6d7e8f9001020304"
    sha_b = "f0e1d2c3b4a5968778695a4b3c2d1e0f00112233"
    resolved_shas = {
        "branch-a": sha_a,
        "branch-b": sha_b,
        "tag-a": sha_a,
    }
    info = two_camera_v3_info()
    _serve_episode_metadata(tmp_path / "repository", monkeypatch, info)
    monkeypatch.setattr(
        prep,
        "_hf_repo_info",
        lambda repo, revision: {"sha": resolved_shas[revision], "license": "apache-2.0"},
    )

    for revision in ("branch-a", "branch-b", "tag-a"):
        with pytest.raises(ValueError, match=r"camera key .* not found"):
            prep.import_lerobot_dataset(
                dataset_repo="fake/repo",
                revision=revision,
                output_dir=tmp_path,
                camera_keys="absent",
            )
        metadata = (
            tmp_path
            / "_lerobot_cache"
            / resolved_shas[revision]
            / "meta/episodes/chunk-000/file-000.parquet"
        )
        assert metadata.is_file()
    assert sorted(path.name for path in (tmp_path / "_lerobot_cache").iterdir()) == [
        sha_a,
        sha_b,
    ]


@pytest.mark.parametrize("resolved_sha", ["../../evil", "/tmp/probe-328-absolute"])
def test_hf_repo_info_rejects_malformed_commit_sha(
    resolved_sha: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        prep,
        "HfApi",
        lambda: SimpleNamespace(
            dataset_info=lambda *_args, **_kwargs: SimpleNamespace(sha=resolved_sha)
        ),
    )

    with pytest.raises(ValueError, match="malformed commit sha"):
        prep._hf_repo_info("fake/repo", "main")


def test_import_refuses_invalid_arguments_before_network(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="dataset_repo must not be empty"):
        prep.import_lerobot_dataset(dataset_repo="", output_dir=tmp_path)
    with pytest.raises(ValueError, match="revision must not be empty"):
        prep.import_lerobot_dataset(dataset_repo="lerobot/pusht", revision=" ", output_dir=tmp_path)
    with pytest.raises(ValueError, match="episode_index must be zero or greater"):
        prep.import_lerobot_dataset(
            dataset_repo="lerobot/pusht", episode_index=-1, output_dir=tmp_path
        )
    with pytest.raises(ValueError, match="episode_index must be zero or greater"):
        prep.import_lerobot_dataset(
            dataset_repo="lerobot/pusht", episode_index=[0, -1], output_dir=tmp_path
        )
    for not_an_index in (1.5, "0"):
        with pytest.raises(ValueError, match="episode_index must be zero or greater"):
            prep.import_lerobot_dataset(
                dataset_repo="lerobot/pusht",
                episode_index=not_an_index,  # ty: ignore[invalid-argument-type]
                output_dir=tmp_path,
            )
    with pytest.raises(ValueError, match="episode_index must not contain duplicates"):
        prep.import_lerobot_dataset(
            dataset_repo="lerobot/pusht", episode_index=[3, 3], output_dir=tmp_path
        )
    with pytest.raises(ValueError, match="episode_index must name at least one"):
        prep.import_lerobot_dataset(
            dataset_repo="lerobot/pusht", episode_index=[], output_dir=tmp_path
        )
    with pytest.raises(ValueError, match="camera_keys must name at least one"):
        prep.import_lerobot_dataset(
            dataset_repo="lerobot/pusht", camera_keys=(), output_dir=tmp_path
        )
    with pytest.raises(ValueError, match="camera_keys must not contain duplicates"):
        prep.import_lerobot_dataset(
            dataset_repo="lerobot/pusht",
            camera_keys=("observation.image", "observation.image"),
            output_dir=tmp_path,
        )


def test_cli_routes_lerobot_import_refusals_without_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = cli_main(["import", "lerobot", "--repo", "", "--output-dir", str(tmp_path)])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ""
    assert captured.err == "import lerobot: dataset_repo must not be empty\n"


@pytest.mark.usefixtures("ffmpeg_with_fps_mode")
def test_converter_output_remuxes_without_tail_loss(tmp_path: Path) -> None:
    """B-frame output loses its reorder-buffer tail during Annex B remux."""
    source = tmp_path / "source.mp4"
    subprocess.run(
        [
            str(ffmpeg_path()),
            "-hide_banner",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30:duration=3,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-g",
            "30",
            "-keyint_min",
            "30",
            "-sc_threshold",
            "0",
            str(source),
        ],
        capture_output=True,
        check=True,
    )

    from hflow.video import write_access_units_to_mp4

    units = prep._transcode_mp4_to_h264(source, gop_seconds=1.0, frames_per_second=30.0)
    muxed = write_access_units_to_mp4(units, fps=30.0, output=tmp_path / "remux.mp4")

    assert decoded_frame_count(muxed) == 90
    assert len(units) == 90
    for unit in units:
        assert unit.startswith((b"\x00\x00\x00\x01\x09", b"\x00\x00\x01\x09"))


def _decoded_gray_frame_stdin(access_units: "list[bytes]") -> bytes:
    """Decode the first frame of an Annex B H.264 stream fed on stdin."""
    completed = subprocess.run(
        [
            str(ffmpeg_path()),
            "-v",
            "error",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-frames:v",
            "1",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        input=b"".join(access_units),
        capture_output=True,
        check=True,
    )
    return completed.stdout


def _source_gray_frame(video: Path, index: int) -> bytes:
    """Decode one frame of the source video by its absolute frame index."""
    completed = subprocess.run(
        [
            str(ffmpeg_path()),
            "-v",
            "error",
            "-i",
            str(video),
            "-vf",
            f"select=eq(n\\,{index})",
            "-frames:v",
            "1",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    return completed.stdout


def _mean_absolute_difference(left: bytes, right: bytes) -> float:
    assert left
    assert len(left) == len(right)
    return sum(abs(a - b) for a, b in zip(left, right, strict=True)) / len(left)


def _episode_video_access_units(mcap: Path, camera_key: str) -> "list[bytes]":
    """The episode's stored H.264 access units, in log order."""
    from foxglove_schemas_protobuf.CompressedVideo_pb2 import CompressedVideo

    reader = open_reader(mcap)
    units: list[bytes] = []
    try:
        for batch in reader.iter_batches(topics=[f"/{camera_key}"]):
            for message in batch.data:
                video_message = CompressedVideo()
                video_message.ParseFromString(message)
                units.append(video_message.data)
    finally:
        reader.close()
    return units


@pytest.mark.usefixtures("ffmpeg_with_fps_mode")
def test_video_pts_times_are_in_presentation_order_for_b_frame_sources(tmp_path: Path) -> None:
    """A source encoded with B-frames (libx264's default, and what an H.264
    LeRobot dataset carries) stores packets in decode order. The packet times
    are matched index-by-index against the parquet rows, so they must come
    back in presentation order or frame 1 is compared with a later frame.
    """
    source = tmp_path / "source.mp4"
    subprocess.run(
        [
            str(ffmpeg_path()),
            "-hide_banner",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30:duration=2,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-bf",
            "3",
            str(source),
        ],
        capture_output=True,
        check=True,
    )
    decode_order = subprocess.run(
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
            str(source),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    decode_order_times = [float(time) for time in decode_order]
    assert decode_order_times != sorted(decode_order_times), "source has no B-frames"

    times = prep._get_video_pts_times(source)
    assert times == pytest.approx([index / 30 for index in range(60)], abs=1e-3)

    rebased = prep._relative_video_pts_times(times, 1.0, 15, 30.0)
    assert rebased == pytest.approx([index / 30 for index in range(15)], abs=1e-3)


@pytest.mark.usefixtures("ffmpeg_with_fps_mode")
def test_converter_slices_exactly_the_declared_frame_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A window end landing exactly on a frame boundary must not pull the
    next episode's first frame into the slice.

    Source end timestamps are exclusive ([from, to) like the data rows), but
    an end that lands exactly on the frame grid rounds UP to the next frame's
    timestamp when ffmpeg receives it, so the -to cut includes one frame too
    many and the converter refuses the episode. The slice is cut by the
    declared frame count instead, so the parquet and the video cannot
    disagree by one. The first episode of the pinned svla corpus reproduces
    this on real recordings (length 226 vs 227 access units).
    """
    source = tmp_path / "source.mp4"
    subprocess.run(
        [
            str(ffmpeg_path()),
            "-hide_banner",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30:duration=3,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-bf",
            "0",
            "-g",
            "30",
            "-keyint_min",
            "30",
            "-sc_threshold",
            "0",
            str(source),
        ],
        capture_output=True,
        check=True,
    )
    monkeypatch.setattr(prep, "ffmpeg_version", lambda: "test-ffmpeg")

    camera_key = "observation.images.up"
    corpus = _build_fake_corpus(tmp_path)

    # Two episodes sharing one 90-frame video. Episode 0 declares 62 frames
    # and its window ends at 62/30 s -- exactly the boundary where a
    # timestamp cut includes frame 62 (the first frame of episode 1).
    boundary = 62 / 30.0

    data_path = tmp_path / "data" / "chunk-000" / "file-000.parquet"
    write_v3_data_parquet(
        data_path, episode_lengths=[62, 28], frames_per_second=30, timestamps_as_double=True
    )

    dataset_source = prep.DatasetSource(repo_id="fake/repo", revision="abc", license="apache-2.0")
    source_archive = prep._SourceArchive(
        dataset_information=prep._parse_dataset_information(corpus["info"]),
        episodes=(
            _single_camera_episode_row(
                0, camera_key=camera_key, length=62, data_from=0, to_timestamp=boundary
            ),
            _single_camera_episode_row(
                1,
                camera_key=camera_key,
                length=28,
                data_from=62,
                from_timestamp=boundary,
                to_timestamp=3.0,
            ),
        ),
        video_keys=(camera_key,),
        cache_dir=corpus["cache_dir"],
        dataset=dataset_source,
    )

    def fake_download(filename: str, destination_path: Path, **_kwargs: object) -> None:
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        if filename.startswith("videos/"):
            shutil.copy(source, destination_path)
            return
        shutil.copy(data_path, destination_path)

    stub_hub_download(monkeypatch, fake_download)

    storage = LocalStorageRoot(tmp_path / "output")
    landed_by_index: dict[int, Path] = {}
    for index in (0, 1):
        receipt = prep._convert_single_episode(
            source_archive=source_archive,
            storage=storage,
            episode_index=index,
            camera_keys=(camera_key,),
            vector_dimensions={"observation.state": 6, "action": 6},
        )
        assert Path(receipt["uri"]).name == f"lerobot_episode_{index + 1:04d}.mcap"
        landed_path = Path(receipt["uri"])
        landed_by_index[index] = landed_path
        assert receipt["content_id"] == prep.content_episode_id(landed_path)
        assert receipt["size_bytes"] == landed_path.stat().st_size

    # The canonical landing records the source episode it was converted from.
    with closing(open_reader(landed_by_index[0])) as reader:
        episode_metadata = reader.metadata()
    for index, expected_count in enumerate((62, 28)):
        assert (
            len(_episode_video_access_units(landed_by_index[index], camera_key)) == expected_count
        )
    assert episode_metadata["episode/v1"]["source_episode_index"] == "0"

    # The two episodes share one source video, so counts and receipts alone
    # cannot tell their windows apart: a dropped input seek gives episode 1
    # episode 0's frames with a correct count (silent wrong footage). Pin each
    # episode's first decoded frame to its own window's source frame instead.
    episode_openers = {
        index: _decoded_gray_frame_stdin(_episode_video_access_units(path, camera_key))
        for index, path in landed_by_index.items()
    }
    source_frame_0 = _source_gray_frame(source, 0)
    source_frame_62 = _source_gray_frame(source, 62)

    for index, window_start_frame in ((0, 0), (1, 62)):
        opener = episode_openers[index]
        own = source_frame_0 if window_start_frame == 0 else source_frame_62
        other = source_frame_62 if window_start_frame == 0 else source_frame_0
        assert _mean_absolute_difference(opener, own) < _mean_absolute_difference(opener, other), (
            f"episode {index} does not open on source frame {window_start_frame}"
        )
    assert _mean_absolute_difference(episode_openers[0], episode_openers[1]) > 5.0, (
        "the two episodes' opening frames are not distinguishable"
    )


@pytest.mark.usefixtures("ffmpeg_with_fps_mode")
@pytest.mark.parametrize("video_file_suffix", [".mkv", ".mp4"])
@pytest.mark.parametrize("windowed", [False, True])
def test_import_refuses_a_non_mp4_camera_file_without_publishing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    video_file_suffix: str,
    windowed: bool,
) -> None:
    """A decodable camera video in another container is refused, not converted.

    LeRobot stores camera video as MP4, and the importer opens dataset media
    only through the MP4 demuxer: other demuxers include playlists and scripts
    that open further files named inside the publisher's bytes. The fixture is
    a benign Matroska video that would otherwise convert cleanly, served under
    an ``.mkv`` name and under the default ``.mp4`` template, because the
    refusal follows the bytes rather than the name. ``windowed`` covers the
    seeking command as well as the whole-file one.
    """
    monkeypatch.setattr(prep, "ffmpeg_version", lambda: "test-ffmpeg")

    frames_per_second = 10
    frame_count = 3
    camera_key = "observation.images.up"
    matroska_video = tmp_path / "camera.mkv"
    subprocess.run(
        [
            str(ffmpeg_path()),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=32x32:rate={frames_per_second},format=yuv420p",
            "-frames:v",
            str(frame_count),
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-f",
            "matroska",
            str(matroska_video),
        ],
        capture_output=True,
        check=True,
    )

    corpus_root = tmp_path / "corpus"
    info = two_camera_v3_info(frames_per_second=frames_per_second, camera_frame_shape=(32, 32, 3))
    info["video_path"] = info["video_path"].removesuffix(".mp4") + video_file_suffix
    write_v3_corpus(
        corpus_root,
        info=info,
        episode_rows=[
            CorpusEpisodeRow(
                episode_index=0,
                length=frame_count,
                dataset_from_index=0,
                video_to_timestamp=frame_count / frames_per_second if windowed else 0.0,
                tasks=("push",),
            )
        ],
        timestamps_as_double=True,
    )
    stub_hub_repo_info(monkeypatch, resolved_sha="abc")
    stub_single_shard_hub_corpus(monkeypatch, corpus_root, info)

    def supply_corpus_file(filename: str, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if filename.startswith("videos/"):
            shutil.copy(matroska_video, destination)
        elif filename.startswith("meta/episodes/"):
            shutil.copy(corpus_root / filename, destination)
        else:
            shutil.copy(corpus_root / "data" / "chunk-000" / "file-000.parquet", destination)

    stub_hub_download(monkeypatch, supply_corpus_file)
    output_dir = tmp_path / "out"

    with pytest.raises(RuntimeError, match="ffmpeg transcode failed"):
        prep.import_lerobot_dataset(
            dataset_repo="fake/repo",
            revision="main",
            output_dir=output_dir,
            episode_index=0,
            camera_keys=(camera_key,),
        )

    assert not (output_dir / "landing").exists()
    assert not (output_dir / "prepared-manifest.json").exists()


def test_window_times_are_count_anchored_not_boundary_filtered() -> None:
    def float32_time(frame_index: int) -> float:
        return struct.unpack("f", struct.pack("f", frame_index / 30))[0]

    # The next episode's first timestamp rounds down into the current window.
    packets = [float32_time(index) for index in range(299, 536)]
    assert prep._relative_video_pts_times(packets, 10.0, 230, 30.0) == [
        float32_time(index) - 10.0 for index in range(300, 530)
    ]

    for previous_offset in (-0.066666, -0.066667):
        packets = [10.0 + previous_offset, *(10.0 + index / 15 for index in range(5))]
        assert prep._relative_video_pts_times(packets, 10.0, 4, 15.0) == [
            time - 10.0 for time in packets[1:5]
        ]

    packets = [-0.066666, -0.0, 1 / 15, 2 / 15, 3 / 15]
    assert prep._relative_video_pts_times(packets, 0.0, 4, 15.0) == packets[1:]


def test_short_video_window_error_identifies_episode_and_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A truncated camera window identifies the episode and metadata bounds."""
    camera_key = "observation.images.up"
    info = two_camera_v3_info(frames_per_second=50)
    dataset_source = prep.DatasetSource(repo_id="fake/repo", revision="abc", license="apache-2.0")
    source_archive = _source_archive(
        dataset_source,
        tmp_path,
        info=info,
        episodes=tuple(
            _single_camera_episode_row(
                index,
                camera_key=camera_key,
                length=2,
                data_from=0,
                from_timestamp=370.0 if index == 37 else 0.0,
                to_timestamp=380.0 if index == 37 else 0.04,
            )
            for index in range(38)
        ),
        video_keys=(camera_key,),
    )
    data_path = tmp_path / "data" / "chunk-000" / "file-000.parquet"
    write_v3_data_parquet(
        data_path, episode_lengths=[2], frames_per_second=50, timestamps_as_double=True
    )
    monkeypatch.setattr(
        prep,
        "_download_file",
        lambda _repo, _rev, filename, _cache: (
            data_path if filename.startswith("data/") else tmp_path / "truncated.mp4"
        ),
    )
    monkeypatch.setattr(prep, "_transcode_mp4_to_h264", lambda *_args, **_kwargs: [b"frame"] * 2)
    monkeypatch.setattr(prep, "_get_video_pts_times", lambda _path: [370.0])

    with pytest.raises(
        ValueError,
        match=r"episode 37: camera observation\.images\.up video window 370\.0-380\.0s: video has 1 packets",
    ):
        prep._convert_single_episode(
            source_archive=source_archive,
            storage=LocalStorageRoot(tmp_path / "output"),
            episode_index=37,
            camera_keys=(camera_key,),
            vector_dimensions={"observation.state": 6, "action": 6},
        )


@pytest.mark.parametrize(
    "bad_fps",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        None,
        "30",
        0,
        -30,
    ],
    ids=[
        "nan",
        "positive-infinity",
        "negative-infinity",
        "boolean",
        "missing",
        "nonnumeric",
        "zero",
        "negative",
    ],
)
def test_info_json_refuses_non_finite_or_non_positive_fps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_fps: object
) -> None:
    """Invalid fps metadata must be refused before any episode discovery runs."""
    info = two_camera_v3_info()
    if bad_fps is None:
        info.pop("fps")
    else:
        info["fps"] = bad_fps
    _assert_metadata_rejected_before_discovery(tmp_path, monkeypatch, info, "fps", bad_fps)


@pytest.mark.parametrize("storage_format", ["lance", "parquet2"])
def test_info_json_refuses_unsupported_storage_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage_format: str
) -> None:
    info = two_camera_v3_info()
    info["storage_format"] = storage_format
    _assert_metadata_rejected_before_discovery(
        tmp_path, monkeypatch, info, "storage_format", storage_format
    )


def _assert_metadata_rejected_before_discovery(
    output: Path, monkeypatch: pytest.MonkeyPatch, info: dict, field: str, invalid_value: object
) -> None:
    stub_hub_repo_info(monkeypatch, resolved_sha="abc1234")
    monkeypatch.setattr(prep, "_fetch_info_json", lambda repo, rev, cache: info)

    def fail_discovery(repo: str, rev: str) -> list[str]:
        pytest.fail("invalid metadata should not incur an episode listing")

    monkeypatch.setattr(prep, "_hf_episode_metadata_files", fail_discovery)
    with pytest.raises(ValueError, match=field) as error:
        prep.import_lerobot_dataset(dataset_repo="fake/repo", output_dir=output)
    assert repr(invalid_value) in str(error.value)
    assert not (output / "landing").exists()
    assert not (output / "prepared-manifest.json").exists()


@pytest.mark.parametrize(
    "depth_metadata",
    [
        {"info": {"is_depth_map": True}},
        {"info": {"video.is_depth_map": True}},
        {"video_info": {"video.is_depth_map": True}},
        # LeRobot's own is_depth_map() is truthy, not an identity test, so a
        # corpus marked with a string or an int is depth to LeRobot and must
        # not be RGB to us. An `is True` check here would send exactly these
        # down the H.264 path.
        {"info": {"is_depth_map": "true"}},
        {"info": {"is_depth_map": 1}},
        {"info": {"video.is_depth_map": "yes"}},
        {"video_info": {"video.is_depth_map": 1}},
    ],
)
def test_import_refuses_a_depth_video_before_publishing_dataset_output(
    depth_metadata: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "out"

    info = two_camera_v3_info()
    info["features"][TWO_CAMERA_KEYS[0]].update(depth_metadata)
    _serve_episode_metadata(tmp_path / "corpus", monkeypatch, info)
    with pytest.raises(
        ValueError, match=r"observation\.images\.up.*depth-map video.*cannot preserve depth values"
    ):
        _import_video_corpus(output_dir, 0)

    assert not (output_dir / "landing").exists()
    assert not (output_dir / "prepared-manifest.json").exists()


@pytest.mark.usefixtures("video_corpus")
def test_import_returns_verifiable_local_delivery_and_keeps_cache_beside_landing(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "out"
    landed_episode = output_dir / "landing" / "lerobot_episode_0001.mcap"
    assert _import_video_corpus(output_dir, 0) == [str(landed_episode.resolve())]
    manifest = json.loads((output_dir / "prepared-manifest.json").read_text())
    assert manifest == {
        "schema_version": 3,
        "dataset": {"repo_id": "fake/repo", "revision": "abc1234", "license": "apache-2.0"},
        "camera_keys": [TWO_CAMERA_KEYS[0]],
        "episodes_converted": 1,
        "episodes": [
            {
                "uri": str(landed_episode.resolve()),
                "content_id": prep.content_episode_id(landed_episode),
                "size_bytes": landed_episode.stat().st_size,
            }
        ],
        "converter_version": prep.CONVERTER_VERSION,
    }
    assert (output_dir / "_lerobot_cache" / "abc1234").is_dir()
    assert verify_lerobot_import(output_dir).status is VerificationStatus.OK


@pytest.mark.usefixtures("video_corpus")
def test_import_publishes_into_a_bucket_data_root_without_uploading_cache(
    bucket_over_tmp: tuple[BucketStorageRoot, Path],
) -> None:
    data_root, remote_dir = bucket_over_tmp
    assert _import_video_corpus(data_root, 0) == [
        f"{data_root.url}/landing/lerobot_episode_0001.mcap"
    ]
    assert (remote_dir / "landing" / "lerobot_episode_0001.mcap").is_file()
    assert data_root.list_names() == ["landing/lerobot_episode_0001.mcap", "prepared-manifest.json"]
    assert (data_root.mirror / "_lerobot_cache" / "abc1234").is_dir()


@pytest.mark.usefixtures("video_corpus")
def test_import_skips_bucket_manifest_when_an_episode_publish_fails(
    bucket_over_tmp: tuple[BucketStorageRoot, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root, remote_dir = bucket_over_tmp
    publish = data_root.publish

    def fail_second_publish(local_file: Path, relative: str) -> str:
        if relative == "landing/lerobot_episode_0002.mcap":
            raise RuntimeError("forced publish failure")
        return publish(local_file, relative)

    monkeypatch.setattr(data_root, "publish", fail_second_publish)
    with pytest.raises(RuntimeError, match="forced publish failure"):
        _import_video_corpus(data_root)
    assert (remote_dir / "landing" / "lerobot_episode_0001.mcap").is_file()
    assert "prepared-manifest.json" not in data_root.list_names()


def _write_identity_matching_landing_mcap(
    destination: Path,
    *,
    dataset_source: prep.DatasetSource,
    episode_index: int,
    camera_keys: tuple[str, ...],
    marker: str,
    episode_record_overrides: dict[str, str] | None = None,
    source_provenance_overrides: dict[str, str] | None = None,
    provenance_overrides: dict[str, str] | None = None,
) -> None:
    """Write a landing MCAP whose metadata satisfies import resume identity.

    The three override hooks exist so a caller can break exactly one identity
    field and leave the rest matching, which is what separates the individual
    comparisons in ``_episode_identity_matches`` from each other.
    """
    from mcap.writer import CompressionType, Writer

    from hflow.format import METADATA_RECORD_EPISODE, METADATA_RECORD_PROVENANCE

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as stream:
        # Uncompressed chunks: the payload-corruption test flips bytes inside
        # the chunk records region, which is only addressable in place when
        # the records are plaintext.
        writer = Writer(stream, compression=CompressionType.NONE)
        writer.start(profile="", library="test-lerobot-resume")
        schema_id = writer.register_schema(
            name="test.Pointer", encoding="ros2msg", data=b"int32 x\n"
        )
        channel_id = writer.register_channel(
            topic="/pointer", message_encoding="ros2msg", schema_id=schema_id
        )
        writer.add_message(channel_id, log_time=10**9, data=b"\x01\x00\x00\x00", publish_time=10**9)
        writer.add_metadata(
            METADATA_RECORD_EPISODE,
            {
                "task": f"task-{episode_index}",
                "operator": "lerobot_converter",
                "success": "true",
                "embodiment": "unknown",
                "source_dataset": dataset_source.repo_id,
                "source_revision": dataset_source.revision,
                "source_episode_index": str(episode_index),
                "converter_version": prep.CONVERTER_VERSION,
                "camera_keys": prep._encode_camera_keys(camera_keys),
                "gop_seconds": f"{prep.IMPORT_GOP_SECONDS:g}",
                **(episode_record_overrides or {}),
            },
        )
        writer.add_metadata(
            "source-provenance/v1",
            {
                "converter_version": prep.CONVERTER_VERSION,
                "ffmpeg_version": "test-ffmpeg",
                "source_uri": (f"hf://datasets/{dataset_source.repo_id}@{dataset_source.revision}"),
                **(source_provenance_overrides or {}),
            },
        )
        writer.add_metadata(
            METADATA_RECORD_PROVENANCE,
            {
                "schema_version": "1",
                "pipeline_version": "test",
                "ffmpeg_version": "test-ffmpeg",
                "gop_preset": "custom",
                "gop_seconds": f"{prep.IMPORT_GOP_SECONDS:g}",
                "marker": marker,
                **(provenance_overrides or {}),
            },
        )
        writer.finish()


_MATCHING_CAMERA_KEYS = (prep.DEFAULT_CAMERA_KEY,)
_MATCHING_SOURCE = prep.DatasetSource("fake/repo", "abc", "apache-2.0")


@pytest.mark.parametrize(
    ("episode_record_overrides", "source_provenance_overrides", "provenance_overrides"),
    [
        pytest.param({"source_dataset": "other/repo"}, None, None, id="source-dataset"),
        pytest.param({"source_revision": "deadbeef"}, None, None, id="source-revision"),
        pytest.param({"source_episode_index": "7"}, None, None, id="source-episode-index"),
        pytest.param(
            {"camera_keys": prep._encode_camera_keys(("observation.images.other",))},
            None,
            None,
            id="camera-selection",
        ),
        pytest.param({"camera_keys": "not-json"}, None, None, id="unparseable-camera-keys"),
        pytest.param({"camera_keys": '{"a": 1}'}, None, None, id="camera-keys-not-a-list"),
        pytest.param({"camera_keys": "[1, 2]"}, None, None, id="camera-keys-not-strings"),
        pytest.param(
            {"converter_version": "lerobot-converter-v5"}, None, None, id="episode-converter"
        ),
        pytest.param(
            None, {"converter_version": "lerobot-converter-v5"}, None, id="provenance-converter"
        ),
        pytest.param({"gop_seconds": "2"}, None, None, id="episode-gop"),
        pytest.param(None, None, {"gop_seconds": "2"}, id="transform-gop"),
    ],
)
def test_reuse_refuses_a_landing_episode_differing_in_one_identity_field(
    tmp_path: Path,
    episode_record_overrides: dict[str, str] | None,
    source_provenance_overrides: dict[str, str] | None,
    provenance_overrides: dict[str, str] | None,
) -> None:
    """Each identity comparison, on its own.

    The import-level mismatch test differs in two fields at once, so any one
    comparison still catches it and the other five carry no weight. Reuse is
    the direction where trusting too much is dangerous: a landing file from
    another revision or another camera selection served as completed work is
    wrong data delivered silently, so each field earns its own case.
    """
    data_root = LocalStorageRoot(tmp_path / "out")
    landing = tmp_path / "out" / "landing" / "lerobot_episode_0001.mcap"
    _write_identity_matching_landing_mcap(
        landing,
        dataset_source=_MATCHING_SOURCE,
        episode_index=0,
        camera_keys=_MATCHING_CAMERA_KEYS,
        marker="one-field-off",
        episode_record_overrides=episode_record_overrides,
        source_provenance_overrides=source_provenance_overrides,
        provenance_overrides=provenance_overrides,
    )

    assert (
        prep._try_reuse_completed_episode(
            data_root,
            dataset_source=_MATCHING_SOURCE,
            episode_index=0,
            camera_keys=_MATCHING_CAMERA_KEYS,
        )
        is None
    )


def test_reuse_accepts_the_landing_episode_the_overrides_are_measured_against(
    tmp_path: Path,
) -> None:
    """The control: without an override the same fixture is reused.

    Without this, every case above could pass because the fixture never
    matches at all rather than because the one changed field was compared.
    """
    data_root = LocalStorageRoot(tmp_path / "out")
    landing = tmp_path / "out" / "landing" / "lerobot_episode_0001.mcap"
    _write_identity_matching_landing_mcap(
        landing,
        dataset_source=_MATCHING_SOURCE,
        episode_index=0,
        camera_keys=_MATCHING_CAMERA_KEYS,
        marker="all-fields-matching",
    )

    reused = prep._try_reuse_completed_episode(
        data_root,
        dataset_source=_MATCHING_SOURCE,
        episode_index=0,
        camera_keys=_MATCHING_CAMERA_KEYS,
    )

    assert reused is not None
    assert reused["uri"] == data_root.uri_for("landing/lerobot_episode_0001.mcap")
    assert reused["content_id"] == prep.content_episode_id(landing)
    assert reused["size_bytes"] == landing.stat().st_size


def test_reuse_refuses_an_empty_landing_episode(tmp_path: Path) -> None:
    """A zero-byte landing file is an interrupted publish, not completed work.

    Removing both ``< 1`` size checks leaves this passing: an empty file is
    not a readable MCAP, so the reader refusal already covers it. The size
    check before ``storage.fetch`` still earns its place by not downloading a
    zero-byte object to learn that, but it is not what this test holds.
    """
    data_root = LocalStorageRoot(tmp_path / "out")
    landing = tmp_path / "out" / "landing" / "lerobot_episode_0001.mcap"
    landing.parent.mkdir(parents=True, exist_ok=True)
    landing.write_bytes(b"")

    assert (
        prep._try_reuse_completed_episode(
            data_root,
            dataset_source=_MATCHING_SOURCE,
            episode_index=0,
            camera_keys=_MATCHING_CAMERA_KEYS,
        )
        is None
    )


def test_import_resumes_after_mid_batch_failure_without_rewriting_completed_episode(
    tmp_path: Path, video_corpus: Path
) -> None:
    output = tmp_path / "out"
    missing_video = video_corpus / "videos" / TWO_CAMERA_KEYS[0] / "chunk-000/file-001.mp4"
    saved = missing_video.rename(video_corpus / "held.mp4")
    with pytest.raises(FileNotFoundError, match=r"file-001\.mp4"):
        _import_video_corpus(output)

    first_episode = output / "landing/lerobot_episode_0001.mcap"
    first_stat = first_episode.stat()
    assert not (output / "prepared-manifest.json").exists()
    saved.rename(missing_video)
    expected_uris = [
        str((output / "landing" / f"lerobot_episode_{number:04d}.mcap").resolve())
        for number in (1, 2)
    ]
    for expected_conversions in (1, 0):
        assert _import_video_corpus(output) == expected_uris
        assert first_episode.stat().st_ino == first_stat.st_ino
        assert first_episode.stat().st_mtime_ns == first_stat.st_mtime_ns
        manifest = json.loads((output / "prepared-manifest.json").read_text())
        assert manifest["episodes_converted"] == expected_conversions
        assert [entry["uri"] for entry in manifest["episodes"]] == expected_uris
        assert verify_lerobot_import(output).ok


@pytest.mark.usefixtures("video_corpus")
def test_import_replaces_a_landing_episode_from_another_dataset(tmp_path: Path) -> None:
    output = tmp_path / "out"
    landing = output / "landing/lerobot_episode_0001.mcap"
    _write_identity_matching_landing_mcap(
        landing,
        dataset_source=prep.DatasetSource("other/repo", "abc1234", "apache-2.0"),
        episode_index=0,
        camera_keys=TWO_CAMERA_KEYS[:1],
        marker="wrong-identity",
    )
    assert _import_video_corpus(output, 0) == [str(landing.resolve())]
    with closing(open_reader(landing)) as reader:
        assert reader.metadata()["episode/v1"]["source_dataset"] == "fake/repo"
    assert json.loads((output / "prepared-manifest.json").read_text())["episodes_converted"] == 1


def _build_success_label_corpus(
    root: Path,
    outcome_mode: str,
    task_source: str = "episodes-column",
    frame_task_index: int | float = 1,
) -> dict:
    """One two-frame episode.

    outcome_mode: 'transition', 'all-false', 'empty-aggregate', or 'none'.
    task_source: 'episodes-column' (meta/episodes has ``tasks``),
    'episodes-column-capitalized' (``Tasks``), 'tasks-table' (no ``tasks``
    column; frames carry ``task_index`` into meta/tasks.parquet, as
    lerobot/libero is published, with the text as the saved pandas index),
    'tasks-table-named-column' (the text in a ``task`` column),
    'task-index-without-table' (frames carry ``task_index`` but the repository
    has no meta/tasks.parquet), or 'absent' (no task anywhere).
    """
    has_outcome = outcome_mode != "none"
    info = {
        "fps": 30,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "action": {"dtype": "float32", "shape": [1]},
            "observation.state": {"dtype": "float32", "shape": [1]},
            "observation.images.up": {"dtype": "video", "shape": [480, 640, 3]},
            "timestamp": {"dtype": "float32", "shape": [1]},
        },
        "robot_type": "so101",
    }
    if has_outcome:
        info["features"]["next.success"] = {"dtype": "bool", "shape": [1]}
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))

    import duckdb

    conn = duckdb.connect()
    ep_cols = [
        "episode_index",
        "length",
        "data/chunk_index",
        "data/file_index",
        "dataset_from_index",
        "dataset_to_index",
        "videos/observation.images.up/chunk_index",
        "videos/observation.images.up/file_index",
        "videos/observation.images.up/from_timestamp",
        "videos/observation.images.up/to_timestamp",
    ]
    row: list[object] = [0, 2, "000", "000", 0, 2, "000", "000", 0.0, 0.0]
    if task_source in ("episodes-column", "episodes-column-capitalized"):
        ep_cols.append("Tasks" if task_source == "episodes-column-capitalized" else "tasks")
        row.append(["push the block"])
    if has_outcome:
        if outcome_mode == "transition":
            stats_min, stats_max = [False], [True]
        elif outcome_mode == "empty-aggregate":
            # The column exists but carries no value for this episode, which
            # is a declared feature with nothing recorded rather than a label.
            stats_min, stats_max = [], []
        else:
            stats_min, stats_max = [False], [False]
        ep_cols += ["stats/next.success/min", "stats/next.success/max"]
        row += [stats_min, stats_max]
    ep_path = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    ep_path.parent.mkdir(parents=True, exist_ok=True)
    vals = (
        "("
        + ",".join(
            "[" + ",".join(str(bool(item)) for item in value) + "]"
            if isinstance(value, list) and value and all(isinstance(item, bool) for item in value)
            else "[" + ",".join(f"'{item}'" for item in value) + "]"
            if isinstance(value, list)
            else f"'{value}'"
            if isinstance(value, str)
            else str(value)
            for value in row
        )
        + ")"
    )
    conn.execute(
        f"COPY (SELECT * FROM (VALUES {vals}) AS t({','.join(chr(34) + c + chr(34) for c in ep_cols)})) "
        f"TO '{str(ep_path).replace(chr(39), chr(39) * 2)}' (FORMAT parquet)"
    )

    frame_outcomes = [False, True] if outcome_mode == "transition" else [False, False]
    data_cols = 'index, episode_index, frame_index, timestamp, "observation.state", action'
    data_rows = [
        f"({index}, 0, {frame_index}, 0.0, [0.0], [0.5]"
        for index, frame_index in enumerate(range(2))
    ]
    if has_outcome:
        data_cols += ', "next.success"'
        data_rows = [
            data_row + f", {str(frame_outcomes[frame_index]).lower()})"
            for frame_index, data_row in enumerate(data_rows)
        ]
    else:
        data_rows = [data_row + ")" for data_row in data_rows]
    if task_source in (
        "tasks-table",
        "tasks-table-named-column",
        "tasks-table-mixed-frames",
        "task-index-without-table",
    ):
        data_cols += ", task_index"
        if task_source == "tasks-table-mixed-frames":
            frame_task_indices = [1, 0]
            data_rows = [
                data_row[:-1] + f", {frame_task_indices[frame_index]})"
                for frame_index, data_row in enumerate(data_rows)
            ]
        else:
            task_index_type = "DOUBLE" if isinstance(frame_task_index, float) else "BIGINT"
            data_rows = [
                data_row[:-1] + f", {frame_task_index}::{task_index_type})"
                for data_row in data_rows
            ]
    if task_source in ("tasks-table", "tasks-table-named-column", "tasks-table-mixed-frames"):
        # LeRobot v3 saves meta/tasks.parquet from a pandas frame indexed by the
        # task text, so the text column is usually the saved index.
        text_column = "task" if task_source == "tasks-table-named-column" else "__index_level_0__"
        conn.execute(
            "COPY (SELECT * FROM (VALUES (0, 'push the block'), (1, 'stack the cups')) "
            f'AS t(task_index, "{text_column}")) '
            f"TO '{str(root / 'meta' / 'tasks.parquet').replace(chr(39), chr(39) * 2)}' "
            "(FORMAT parquet)"
        )
    data_path = root / "data" / "chunk-000" / "file-000.parquet"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    conn.execute(
        f"COPY (SELECT * FROM (VALUES {','.join(data_rows)}) AS t({data_cols})) "
        f"TO '{str(data_path).replace(chr(39), chr(39) * 2)}' (FORMAT parquet)"
    )
    conn.close()
    return {"info": info}


def _import_success_label_corpus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome_mode: str,
    task_source: str = "episodes-column",
    frame_task_index: int | float = 1,
) -> Path:
    root = tmp_path / "corpus"
    corpus = _build_success_label_corpus(root, outcome_mode, task_source, frame_task_index)
    output_dir = tmp_path / "out"

    stub_hub_repo_info(monkeypatch, resolved_sha="abc1234")
    stub_single_shard_hub_corpus(monkeypatch, root, corpus["info"])

    def fake_transcode(mp4_path: Path, gop: float, fps: float) -> list[bytes]:
        return [
            b"\x00\x00\x00\x01\x09\x10\x00\x00\x00\x01\x67\x42\x00"
            b"\x00\x00\x00\x01\x68\x88\x80\x00\x00\x00\x01\x65\x88"
        ] * 2

    monkeypatch.setattr(prep, "_transcode_mp4_to_h264", fake_transcode)
    monkeypatch.setattr(prep, "_get_video_pts_times", lambda path: [0, 0])
    monkeypatch.setattr(prep, "ffmpeg_version", lambda: "test-ffmpeg")

    prep.import_lerobot_dataset(
        dataset_repo="fake/repo",
        output_dir=output_dir,
        camera_keys=("observation.images.up",),
    )
    return output_dir


@pytest.mark.parametrize(
    ("outcome_mode", "expected_success"),
    [
        pytest.param("transition", "true", id="false-then-true-is-success"),
        pytest.param("all-false", "false", id="all-false-is-reported-verbatim"),
        pytest.param("empty-aggregate", None, id="empty-aggregate-omits-the-label"),
    ],
)
def test_success_label_derives_from_the_outcome_aggregate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome_mode: str,
    expected_success: str | None,
) -> None:
    """The derivation is stamped next to the label so the methodology travels."""
    from hflow.episode import Episode

    output_dir = _import_success_label_corpus(tmp_path, monkeypatch, outcome_mode)
    landing = sorted((output_dir / "landing").glob("*.mcap"))
    with Episode(landing[0]) as episode:
        record = episode.metadata_records["episode/v1"]
    if expected_success is None:
        assert "success" not in record
        assert "success_derivation" not in record
    else:
        assert record["success"] == expected_success
        assert record["success_derivation"] == "max(stats/next.success)"


def test_success_label_omitted_when_source_has_no_outcome_feature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A corpus without the outcome feature is normal, not malformed: the key
    is omitted (never substituted), the import succeeds, and the catalog
    promotion renders the omitted key as SQL NULL."""
    import duckdb

    from hflow.catalog import Catalog
    from hflow.episode import Episode
    from hflow.transform import stamps_from_provenance

    output_dir = _import_success_label_corpus(tmp_path, monkeypatch, "none")
    landing = sorted((output_dir / "landing").glob("*.mcap"))
    with Episode(landing[0]) as episode:
        record = episode.metadata_records["episode/v1"]
        assert "success" not in record
        assert "success_derivation" not in record

        catalog_root = tmp_path / "catalog"
        catalog = Catalog(catalog_root)
        catalog.append_episode(
            canonical_path=landing[0],
            stamps=stamps_from_provenance(episode.metadata),
            episode_metadata=dict(episode.metadata),
            check_rows=[],
        )

    with duckdb.connect(database=":memory:") as connection:
        rows = connection.execute(
            f"SELECT success FROM read_parquet('{catalog_root / 'episodes' / '*.parquet'}')"
        ).fetchall()
    assert len(rows) == 1
    assert rows[0][0] is None


@pytest.mark.parametrize(
    ("task_source", "expected_task"),
    [
        pytest.param("episodes-column", "push the block", id="episodes-column"),
        pytest.param(
            "episodes-column-capitalized", "push the block", id="episodes-column-any-case"
        ),
        # lerobot/libero has no tasks column in meta/episodes: the importer
        # failed on the missing column instead of reading the frames' task_index.
        pytest.param("tasks-table", "stack the cups", id="task-index-into-tasks-table"),
        pytest.param(
            "tasks-table-named-column", "stack the cups", id="tasks-table-with-a-task-column"
        ),
        pytest.param("tasks-table-mixed-frames", "stack the cups", id="first-frame-task-wins"),
        pytest.param("task-index-without-table", "", id="task-index-without-a-tasks-table"),
        pytest.param("absent", "", id="no-task-anywhere-imports-with-an-empty-task"),
    ],
)
def test_task_label_comes_from_the_tasks_column_or_the_tasks_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task_source: str, expected_task: str
) -> None:
    from hflow.episode import Episode

    output_dir = _import_success_label_corpus(
        tmp_path, monkeypatch, "none", task_source=task_source
    )
    landing = sorted((output_dir / "landing").glob("*.mcap"))
    with Episode(landing[0]) as episode:
        assert episode.metadata_records["episode/v1"]["task"] == expected_task


@pytest.mark.parametrize(
    ("directory_name", "task_source", "expected_task"),
    [
        pytest.param("tasks=pour", "episodes-column", "push the block", id="episodes-column"),
        pytest.param("task=pour", "tasks-table", "stack the cups", id="tasks-table-index"),
        pytest.param(
            "task=pour", "tasks-table-named-column", "stack the cups", id="tasks-table-column"
        ),
        # The frames name task 1. Task 0 is "push the block".
        pytest.param("task_index=0", "tasks-table", "stack the cups", id="frame-task-index"),
    ],
)
def test_import_under_a_key_value_directory_keeps_the_source_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    directory_name: str,
    task_source: str,
    expected_task: str,
) -> None:
    """DuckDB would read the directory as a partition column that replaces the source's own."""
    from hflow.episode import Episode

    output_dir = _import_success_label_corpus(
        tmp_path / directory_name, monkeypatch, "none", task_source=task_source
    )
    (landing,) = (output_dir / "landing").glob("*.mcap")
    with Episode(landing) as episode:
        assert episode.metadata_records["episode/v1"]["task"] == expected_task


@pytest.mark.parametrize(
    ("task_id_type", "tasks_table_rows", "expected_tasks"),
    [
        pytest.param(
            "INTEGER",
            [(3, "stack the cups"), (7, "push the block")],
            ["push the block", "stack the cups", "push the block", ""],
            id="one-tasks-table-for-every-episode",
        ),
        # Truncating or rounding a fractional ID would give task 7 or 12 the wrong label.
        pytest.param(
            "DOUBLE",
            [
                (7.5, "wrong task"),
                (7.0, "push the block"),
                (3.0, "stack the cups"),
                (12.5, "another task"),
            ],
            ["push the block", "stack the cups", "push the block", ""],
            id="fractional-ids-match-no-episode",
        ),
        pytest.param(
            "VARCHAR",
            [("7.0", "push the block"), ("3.0", "stack the cups")],
            ["push the block", "stack the cups", "push the block", ""],
            id="whole-number-ids-stored-as-text",
        ),
        pytest.param(None, [], ["", "", "", ""], id="no-tasks-table"),
    ],
)
def test_episodes_without_a_tasks_column_label_each_episode_by_its_task_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task_id_type: str | None,
    tasks_table_rows: list[tuple[int | float | str, str]],
    expected_tasks: list[str],
) -> None:
    """Several episodes share one task table: sparse IDs, a repeated ID, and an ID it lacks."""
    import duckdb

    from hflow.episode import Episode

    corpus_root = tmp_path / "corpus"
    info = two_camera_v3_info()
    write_v3_corpus(
        corpus_root,
        info=info,
        episode_rows=[
            CorpusEpisodeRow(
                episode_index=episode_index,
                length=2,
                dataset_from_index=2 * episode_index,
                video_to_timestamp=0.0,
                tasks=(),
            )
            for episode_index in range(4)
        ],
    )
    episodes_path = corpus_root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    data_path = corpus_root / "data" / "chunk-000" / "file-000.parquet"
    task_index_by_episode = (
        "CASE episode_index WHEN 0 THEN 7 WHEN 1 THEN 3 WHEN 2 THEN 7 ELSE 12 END"
    )
    connection = duckdb.connect()
    try:
        for path, select in (
            (episodes_path, "SELECT * EXCLUDE (tasks)"),
            (data_path, f"SELECT *, {task_index_by_episode} AS task_index"),
        ):
            quoted_path = str(path).replace("'", "''")
            connection.execute(
                f"COPY ({select} FROM read_parquet('{quoted_path}')) "
                f"TO '{quoted_path}.rewritten' (FORMAT parquet)"
            )
            Path(f"{path}.rewritten").replace(path)
        if task_id_type is not None:
            tasks_path = str(corpus_root / "meta" / "tasks.parquet").replace("'", "''")
            connection.execute(
                f'CREATE TABLE tasks (task_index {task_id_type}, "__index_level_0__" VARCHAR)'
            )
            connection.executemany("INSERT INTO tasks VALUES (?, ?)", tasks_table_rows)
            connection.execute(f"COPY tasks TO '{tasks_path}' (FORMAT parquet)")
    finally:
        connection.close()
    stub_hub_repo_info(monkeypatch, resolved_sha="abc1234")
    stub_single_shard_hub_corpus(monkeypatch, corpus_root, info)
    monkeypatch.setattr(
        prep,
        "_transcode_mp4_to_h264",
        lambda _path, _gop, _fps: (
            [
                b"\x00\x00\x00\x01\x09\x10\x00\x00\x00\x01\x67\x42\x00"
                b"\x00\x00\x00\x01\x68\x88\x80\x00\x00\x00\x01\x65\x88"
            ]
            * 2
        ),
    )
    monkeypatch.setattr(prep, "_get_video_pts_times", lambda _path: [0, 0])
    monkeypatch.setattr(prep, "ffmpeg_version", lambda: "test-ffmpeg")
    output_dir = tmp_path / "out"

    prep.import_lerobot_dataset(
        dataset_repo="fake/repo", output_dir=output_dir, camera_keys=(TWO_CAMERA_KEYS[0],)
    )

    published_tasks = []
    for episode_path in sorted((output_dir / "landing").glob("*.mcap")):
        with Episode(episode_path) as episode:
            published_tasks.append(episode.metadata_records["episode/v1"]["task"])
    assert published_tasks == expected_tasks


def _write_older_landing_episode(data_root: Path, converter_version: str, task: str) -> Path:
    """Seed an episode published for the success-label corpus: same selection, older stamp."""
    landing = data_root / "landing" / "lerobot_episode_0001.mcap"
    _write_identity_matching_landing_mcap(
        landing,
        dataset_source=prep.DatasetSource("fake/repo", "abc1234", "unknown"),
        episode_index=0,
        camera_keys=("observation.images.up",),
        marker=converter_version,
        episode_record_overrides={"converter_version": converter_version, "task": task},
        source_provenance_overrides={"converter_version": converter_version},
    )
    return landing


@pytest.mark.parametrize(
    "has_v9_episode",
    [pytest.param(False, id="fresh-import"), pytest.param(True, id="resume-from-v9")],
)
def test_import_refuses_a_fractional_frame_task_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_v9_episode: bool
) -> None:
    """ID 1.5 names no task, so the label of ID 1 must not be published or kept as finished work."""
    data_root = tmp_path / "out"
    v9_bytes = None
    if has_v9_episode:
        v9_bytes = _write_older_landing_episode(
            data_root, "lerobot-converter-v9", "stack the cups"
        ).read_bytes()

    with pytest.raises(ValueError, match=r"episode 0: .*task_index.* 1\.5"):
        _import_success_label_corpus(
            tmp_path, monkeypatch, "none", task_source="tasks-table", frame_task_index=1.5
        )

    landing_bytes = [path.read_bytes() for path in (data_root / "landing").glob("*.mcap")]
    assert landing_bytes == ([] if v9_bytes is None else [v9_bytes])
    assert not (data_root / "prepared-manifest.json").exists()


@pytest.mark.parametrize(
    ("older_version", "older_task", "directory_name", "task_source", "expected_task"),
    [
        pytest.param(
            "lerobot-converter-v9",
            "stack the cups",
            "plain",
            "tasks-table",
            "stack the cups",
            id="v9",
        ),
        # v10 took the label from the directory.
        pytest.param(
            "lerobot-converter-v10",
            "pour",
            "tasks=pour",
            "episodes-column",
            "push the block",
            id="v10-mislabeled-by-its-directory",
        ),
    ],
)
def test_import_replaces_an_older_episode_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    older_version: str,
    older_task: str,
    directory_name: str,
    task_source: str,
    expected_task: str,
) -> None:
    from hflow.episode import Episode

    import_root = tmp_path / directory_name
    landing = _write_older_landing_episode(import_root / "out", older_version, older_task)

    def import_and_count_conversions() -> int:
        output_dir = _import_success_label_corpus(
            import_root, monkeypatch, "none", task_source=task_source, frame_task_index=1.0
        )
        manifest = json.loads((output_dir / "prepared-manifest.json").read_text())
        return manifest["episodes_converted"]

    assert import_and_count_conversions() == 1
    with Episode(landing) as episode:
        assert episode.metadata_records["episode/v1"]["task"] == expected_task
        for record_name in ("episode/v1", "source-provenance/v1"):
            record = episode.metadata_records[record_name]
            assert record["converter_version"] == "lerobot-converter-v11"
    converted_bytes = landing.read_bytes()

    assert import_and_count_conversions() == 0
    assert landing.read_bytes() == converted_bytes


def test_reuse_refuses_a_landing_episode_with_damaged_payload(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Payload damage that leaves the MCAP structure and metadata intact is
    still damaged work: the reuse path CRC-validates before stamping the
    receipt, and refuses rather than laundering the bytes (#426)."""
    from reuse_test_helpers import flip_chunk_payload_bytes

    data_root = LocalStorageRoot(tmp_path / "out")
    landing = tmp_path / "out" / "landing" / "lerobot_episode_0001.mcap"
    _write_identity_matching_landing_mcap(
        landing,
        dataset_source=_MATCHING_SOURCE,
        episode_index=0,
        camera_keys=_MATCHING_CAMERA_KEYS,
        marker="payload-damaged",
    )
    receipt_before = prep._try_reuse_completed_episode(
        data_root,
        dataset_source=_MATCHING_SOURCE,
        episode_index=0,
        camera_keys=_MATCHING_CAMERA_KEYS,
    )
    assert receipt_before is not None
    intact_content_id = receipt_before["content_id"]

    flip_chunk_payload_bytes(landing)

    with caplog.at_level(logging.WARNING, logger="hflow.importers.lerobot"):
        assert (
            prep._try_reuse_completed_episode(
                data_root,
                dataset_source=_MATCHING_SOURCE,
                episode_index=0,
                camera_keys=_MATCHING_CAMERA_KEYS,
            )
            is None
        )
    # Silent re-conversion would repair the damage and hide it. The operator
    # gets told which file failed, so bit rot in a landing tree is visible
    # rather than absorbed by the next successful import.
    warning_messages = [record.getMessage() for record in caplog.records]
    assert any("failed CRC validation" in message for message in warning_messages), warning_messages
    assert any(str(landing) in message for message in warning_messages), warning_messages
    # The damaged bytes must not be laundered: the damaged file's hash
    # differs from the receipt the intact file earned.
    from reuse_test_helpers import content_id_differs_from_delivery_receipt

    assert content_id_differs_from_delivery_receipt(landing, intact_content_id)


def test_hub_source_metadata_paginates_pinned_tree_and_reuses_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_root = tmp_path / "repository"
    _build_fake_corpus(source_root)
    first_shard = source_root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    second_shard = source_root / "meta" / "episodes" / "chunk-001" / "file-000.parquet"
    split_episode_metadata_into_shards(
        source_root,
        {
            "meta/episodes/chunk-000/file-000.parquet": (0, 1),
            "meta/episodes/chunk-001/file-000.parquet": (2, 3),
        },
    )

    resolved_revision = "a" * 40
    downloaded_filenames: list[str] = []

    class HubHandler(BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:
            self.respond(include_body=False)

        def do_GET(self) -> None:
            self.respond(include_body=True)

        def log_message(self, format: str, *args: object) -> None:
            pass

        def respond(self, *, include_body: bool) -> None:
            request_url = urlsplit(self.path)
            request_path = unquote(request_url.path)
            metadata_tree_path = f"/api/datasets/fake/repo/tree/{resolved_revision}/meta/episodes"
            if request_path == metadata_tree_path:
                second_page = "cursor=second" in request_url.query
                if second_page:
                    entries = [
                        {
                            "type": "file",
                            "path": "meta/episodes/chunk-000/file-000.parquet",
                            "size": first_shard.stat().st_size,
                            "oid": "1" * 40,
                        },
                        {
                            "type": "file",
                            "path": "meta/episodes/chunk-001/file-000.parquet",
                            "size": second_shard.stat().st_size,
                            "oid": "2" * 40,
                        },
                    ]
                else:
                    entries = [
                        {
                            "type": "file",
                            "path": "meta/episodes/chunk-001/file-000.parquet",
                            "size": second_shard.stat().st_size,
                            "oid": "2" * 40,
                        },
                        {
                            "type": "directory",
                            "path": "meta/episodes/chunk-001",
                            "oid": "3" * 40,
                        },
                        {
                            "type": "file",
                            "path": "meta/episodes/README.txt",
                            "size": 0,
                            "oid": "4" * 40,
                        },
                    ]
                payload = json.dumps(entries).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                if not second_page:
                    self.send_header(
                        "Link",
                        f'<http://{self.headers["Host"]}{metadata_tree_path}?cursor=second>; rel="next"',
                    )
                self.end_headers()
                if include_body:
                    self.wfile.write(payload)
                return
            if request_path in {
                "/api/datasets/fake/repo/revision/main",
                f"/api/datasets/fake/repo/revision/{resolved_revision}",
            }:
                payload = json.dumps(
                    {
                        "id": "fake/repo",
                        "sha": resolved_revision,
                        "cardData": {"license": "apache-2.0"},
                        "siblings": [],
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if include_body:
                    self.wfile.write(payload)
                return
            pinned_prefix = f"/datasets/fake/repo/resolve/{resolved_revision}/"
            if not request_path.startswith(pinned_prefix):
                self.send_error(404)
                return
            filename = request_path.removeprefix(pinned_prefix)
            source_file = source_root / filename
            if not source_file.is_file():
                self.send_error(404)
                return
            payload = source_file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Repo-Commit", resolved_revision)
            self.send_header("ETag", hashlib.sha256(payload).hexdigest())
            self.end_headers()
            if include_body:
                downloaded_filenames.append(filename)
                self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), HubHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    endpoint = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(prep, "HfApi", partial(prep.HfApi, endpoint=endpoint, token=False))
    monkeypatch.setattr(
        prep, "hf_hub_download", partial(prep.hf_hub_download, endpoint=endpoint, token=False)
    )
    try:
        repository_info = prep._hf_repo_info("fake/repo", "main")
        source = prep.DatasetSource(
            repo_id="fake/repo", revision=repository_info["sha"], license=repository_info["license"]
        )
        cache_directory = tmp_path / "output" / "_lerobot_cache" / source.revision
        archive = prep._ensure_source_archive(source, cache_directory)
        repeated_archive = prep._ensure_source_archive(source, cache_directory)
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join()

    assert source.revision == resolved_revision
    assert source.license == "apache-2.0"
    assert [episode.length for episode in archive.episodes] == [60, 65, 70, 75]
    assert repeated_archive == archive
    assert downloaded_filenames == [
        "meta/info.json",
        "meta/episodes/chunk-000/file-000.parquet",
        "meta/episodes/chunk-001/file-000.parquet",
    ]
    assert not (cache_directory / "videos").exists()
    assert json.loads((cache_directory / "meta/info.json").read_text())["fps"] == 30


@pytest.mark.parametrize("invalid_payload", [b"\xff\xfe", b"{broken"])
def test_import_refuses_invalid_downloaded_metadata_without_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid_payload: bytes
) -> None:
    metadata_file = tmp_path / "downloaded-info.json"
    metadata_file.write_bytes(invalid_payload)
    monkeypatch.setattr(prep, "_hf_repo_info", lambda *_args: {"sha": "a" * 40, "license": "mit"})
    monkeypatch.setattr(prep, "hf_hub_download", lambda *_args, **_kwargs: str(metadata_file))
    output = tmp_path / "output"
    with pytest.raises(ValueError, match=r"meta/info\.json"):
        prep.import_lerobot_dataset(output_dir=output)
    assert not (output / "landing").exists()
    assert not (output / "prepared-manifest.json").exists()


@pytest.mark.parametrize(
    "filename",
    [
        "../outside",
        "/absolute",
        "data/../../outside",
        "meta/episodes/../../outside.parquet",
        "data\\outside",
    ],
)
def test_source_download_refuses_paths_outside_its_cache(tmp_path: Path, filename: str) -> None:
    with pytest.raises(ValueError, match="inside the source cache"):
        prep._download_file("fake/repo", "a" * 40, filename, tmp_path / "cache")


def test_source_download_refuses_symlink_outside_its_cache(tmp_path: Path) -> None:
    cache_directory = tmp_path / "cache"
    cache_directory.mkdir()
    outside_directory = tmp_path / "outside"
    outside_directory.mkdir()
    (cache_directory / "data").symlink_to(outside_directory, target_is_directory=True)
    with pytest.raises(ValueError, match="inside the source cache"):
        prep._download_file("fake/repo", "a" * 40, "data/file.parquet", cache_directory)
    assert list(outside_directory.iterdir()) == []


@pytest.mark.parametrize(
    ("source_episode_indexes", "expected_episode_index", "observed_episode_index"),
    [
        pytest.param((0, 0), 1, 0, id="duplicate-episode-index"),
        pytest.param((7,), 0, 7, id="gap-before-first-episode"),
        pytest.param((0.5,), 0, 0.5, id="fractional-episode-index"),
    ],
)
def test_import_refuses_noncontiguous_source_episode_indexes_without_publishing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_episode_indexes: tuple[int, ...],
    expected_episode_index: int,
    observed_episode_index: int,
) -> None:
    corpus_root = tmp_path / "corpus"
    info = two_camera_v3_info()
    write_v3_corpus(
        corpus_root,
        info=info,
        episode_rows=[
            CorpusEpisodeRow(
                episode_index=source_episode_index,
                length=1,
                dataset_from_index=position,
                video_to_timestamp=0.1,
                tasks=("push the block",),
            )
            for position, source_episode_index in enumerate(source_episode_indexes)
        ],
    )
    output_dir = tmp_path / "out"
    landing_directory = output_dir / "landing"
    landing_directory.mkdir(parents=True)
    existing_episode_path = landing_directory / "lerobot_episode_0001.mcap"
    existing_episode_path.write_bytes(b"previously published episode")
    existing_manifest_path = output_dir / "prepared-manifest.json"
    existing_manifest_path.write_text('{"previous": true}\n')

    stub_hub_repo_info(monkeypatch, resolved_sha="abc1234")
    stub_single_shard_hub_corpus(monkeypatch, corpus_root, info)

    with pytest.raises(
        ValueError,
        match=(
            r"exactly 0\.\."
            + str(len(source_episode_indexes) - 1)
            + rf", each appearing once.*expected episode_index {expected_episode_index}, "
            + rf"observed {observed_episode_index}$"
        ),
    ):
        prep.import_lerobot_dataset(
            dataset_repo="fake/repo",
            revision="main",
            output_dir=output_dir,
            camera_keys=TWO_CAMERA_KEYS[:1],
        )

    assert sorted(path.name for path in landing_directory.iterdir()) == [
        "lerobot_episode_0001.mcap"
    ]
    assert existing_episode_path.read_bytes() == b"previously published episode"
    assert existing_manifest_path.read_text() == '{"previous": true}\n'


def test_import_refuses_fractional_source_episode_index_in_fresh_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus_root = tmp_path / "corpus"
    info = two_camera_v3_info()
    write_v3_corpus(
        corpus_root,
        info=info,
        episode_rows=[
            CorpusEpisodeRow(
                episode_index=0.5,  # ty: ignore[invalid-argument-type]
                length=1,
                dataset_from_index=0,
                video_to_timestamp=0.1,
                tasks=("push the block",),
            )
        ],
    )
    output_dir = tmp_path / "out"

    stub_hub_repo_info(monkeypatch, resolved_sha="abc1234")
    stub_single_shard_hub_corpus(monkeypatch, corpus_root, info)

    with pytest.raises(
        ValueError,
        match=r"exactly 0\.\.0, each appearing once.*expected episode_index 0, observed 0\.5$",
    ):
        prep.import_lerobot_dataset(
            dataset_repo="fake/repo",
            revision="main",
            output_dir=output_dir,
            camera_keys=TWO_CAMERA_KEYS[:1],
        )

    assert not (output_dir / "landing" / "lerobot_episode_0001.mcap").exists()
    assert not (output_dir / "prepared-manifest.json").exists()
