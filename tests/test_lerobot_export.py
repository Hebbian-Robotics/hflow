"""Export selected episodes from an offline LeRobot v3 corpus."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import duckdb
import huggingface_hub
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from lerobot_test_helpers import (
    TWO_CAMERA_KEYS,
    CorpusEpisodeRow,
    two_camera_v3_info,
    write_v3_corpus,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hflow
import hflow.ffmpeg
from examples.lerobot import export

CAMS = TWO_CAMERA_KEYS
LENGTHS = [60, 65, 70, 75]  # episode lengths: 60 + i*5
OFFSETS = [0, 60, 125, 195]  # cumulative data offsets


def _fake_corpus(corpus_root: Path, *, chunk1_eps: tuple[int, ...] = ()) -> dict:
    """Synthetic v3 source: 4 episodes, 2 cameras, 6-dim state/action.

    Episodes named in ``chunk1_eps`` reference video chunk 1 (files present
    with distinguishable bytes), so a selection can span two source chunks.
    """
    info = two_camera_v3_info()
    write_v3_corpus(
        corpus_root,
        info=info,
        episode_rows=[
            CorpusEpisodeRow(
                episode_index=episode_index,
                length=LENGTHS[episode_index],
                dataset_from_index=OFFSETS[episode_index],
                video_to_timestamp=2.0 + episode_index * 0.2,
                tasks=(f"task-{episode_index}",),
                video_chunk_index=1 if episode_index in chunk1_eps else 0,
            )
            for episode_index in range(4)
        ],
    )

    # Source video chunks retain their repository paths in the SDK cache.
    for chunk in (0, 1) if chunk1_eps else (0,):
        for cam in CAMS:
            vdir = corpus_root / "videos" / cam / f"chunk-{chunk:03d}"
            vdir.mkdir(parents=True, exist_ok=True)
            marker = "" if chunk == 0 else "CHUNK-ONE-"
            (vdir / "file-000.mp4").write_bytes(f"fake-mp4-{marker}{cam}".encode())

    return {"info": info, "cache_dir": corpus_root}


def _install_fake_import(corpus: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_remote_file(_repository: str, filename: str, **_options: object) -> str:
        raise FileNotFoundError(filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", missing_remote_file)

    def _fake_import(
        dataset_repo: str,
        revision: str,
        output_dir: Path,
        episode_index: object = None,
        camera_keys: tuple[str, ...] = (),
    ) -> list[Path]:
        if dataset_repo not in {"lerobot/fake", str(tmp_path)} or revision != "a" * 40:
            raise FileNotFoundError(f"{dataset_repo}@{revision}")
        cache = Path(output_dir) / "_lerobot_cache" / str(revision)
        if not cache.exists():
            shutil.copytree(tmp_path / "meta", cache / "meta")
            shutil.copytree(tmp_path / "data", cache / "data")
            for camera in camera_keys:
                shutil.copytree(tmp_path / "videos" / camera, cache / "videos" / camera)
        failed_indexes = corpus.get("_fail_import_indexes", set())
        if episode_index is None and failed_indexes:
            raise ValueError(f"synthetic conversion failure for episode {min(failed_indexes)}")
        if episode_index in failed_indexes:
            raise ValueError(f"synthetic conversion failure for episode {episode_index}")
        return []

    monkeypatch.setattr(hflow, "import_lerobot_dataset", _fake_import)


@pytest.fixture()
def fake_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    corpus = _fake_corpus(tmp_path)
    _install_fake_import(corpus, tmp_path, monkeypatch)
    return corpus


@pytest.fixture()
def multi_chunk_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    corpus = _fake_corpus(tmp_path, chunk1_eps=(2,))
    _install_fake_import(corpus, tmp_path, monkeypatch)
    return corpus


def _fake_manifest(tmp_path: Path, rows: list[dict]) -> Path:

    mpath = tmp_path / "manifest.parquet"
    table = pa.Table.from_pylist(rows)
    if "episode_id" not in table.column_names:
        table = table.append_column("episode_id", pa.array([f"ep_{i}" for i in range(len(rows))]))
    pq.write_table(table, mpath)
    return mpath


def _provenance_meta(ep: int, task: str = "task-0") -> str:
    return json.dumps(
        {
            "source_dataset": "lerobot/fake",
            "source_revision": "a" * 40,
            "source_episode_index": ep,
            "task": task,
            "embodiment": "so101",
        }
    )


@pytest.mark.parametrize("explicit_video_path", [True, False])
def test_export_noncontiguous_selection(
    fake_corpus: dict, tmp_path: Path, explicit_video_path: bool
) -> None:
    """Outcome: exactly episodes 0 and 2, in selection order, loadable layout."""
    if not explicit_video_path:
        source_root = Path(fake_corpus["cache_dir"])
        for camera_key in CAMS:
            video_directory = source_root / "videos" / camera_key
            default_video_path = video_directory / "000000" / "000000.mp4"
            default_video_path.parent.mkdir(parents=True)
            (video_directory / "chunk-000" / "file-000.mp4").rename(default_video_path)
        del fake_corpus["info"]["video_path"]
        (source_root / "meta" / "info.json").write_text(json.dumps(fake_corpus["info"]))
    manifest = _fake_manifest(
        tmp_path,
        [
            {"metadata_json": _provenance_meta(0)},
            {"metadata_json": _provenance_meta(2, task="task-2")},
        ],
    )
    # Episode 1 stands in for a corrupt source episode outside this selection.
    # Export must not invoke conversion for it.
    fake_corpus["_fail_import_indexes"] = {1}
    dest = tmp_path / "out"
    export.export(dest, manifest=manifest, camera_keys=CAMS)

    info = json.loads((dest / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 2
    assert info["codebase_version"] == "v3.0"
    assert info["total_tasks"] == 2
    assert info["total_frames"] == 60 + 70  # episodes 0 and 2
    assert info["splits"]["train"] == "0:2"
    assert "observation.images.up" in info["features"]
    assert "observation.images.side" in info["features"]
    assert info["features"]["action"]["dtype"] == "float32"

    episodes = pq.read_table(dest / "meta/episodes/chunk-000/file-000.parquet")
    assert episodes["episode_index"].to_pylist() == [0, 1]
    assert episodes["length"].to_pylist() == [60, 70]
    assert episodes["data/chunk_index"].to_pylist() == [0, 0]
    assert episodes["data/file_index"].to_pylist() == [0, 1]
    assert episodes["dataset_from_index"].to_pylist() == [0, 60]
    assert episodes["dataset_to_index"].to_pylist() == [60, 130]
    assert episodes["tasks"].to_pylist() == [["task-0"], ["task-2"]]
    assert episodes["videos/observation.images.up/chunk_index"].to_pylist() == [0, 0]
    for file_index, (start, length) in enumerate(((0, 60), (60, 70))):
        relative_path = info["data_path"].format(chunk_index=0, file_index=file_index)
        frames = pq.read_table(dest / relative_path)
        assert frames["frame_index"].to_pylist() == list(range(length))
        assert frames["index"].to_pylist() == list(range(start, start + length))

    for cam in ("observation.images.up", "observation.images.side"):
        v = dest / "videos" / cam / "chunk-000" / "file-000.mp4"
        assert v.exists()
        assert v.read_bytes() == f"fake-mp4-{cam}".encode()

    assert (dest / "README.md").exists()
    prov = json.loads((dest / "export-provenance.json").read_text())
    assert prov["source_episode_indexes"] == [0, 2]
    assert prov["source_commit"] == "a" * 40
    assert prov["exporter_version"] == "lerobot-export-v4"


def _provenance_json(**overrides: object) -> str:
    return json.dumps({**json.loads(_provenance_meta(0)), **overrides})


def test_export_registry_matches_written_features(fake_corpus: dict, tmp_path: Path) -> None:
    """All written non-video features retain their exact source declarations."""

    source_path = Path(fake_corpus["cache_dir"]) / "data/chunk-000/file-000.parquet"
    source = pq.read_table(source_path)
    for name in ("index", "episode_index", "frame_index"):
        source = source.set_column(
            source.schema.get_field_index(name), name, source[name].cast(pa.int64())
        )
    source = source.append_column("task_index", pa.array([0] * source.num_rows, pa.int64()))
    source = source.append_column(
        "next.done", pa.array([i % 2 == 0 for i in range(source.num_rows)], pa.bool_())
    )
    pq.write_table(source, source_path)
    features = fake_corpus["info"]["features"]
    for name in ("index", "episode_index", "frame_index", "task_index", "next.done"):
        features[name] = {
            "dtype": "bool" if name == "next.done" else "int64",
            "shape": [1],
            "names": [name],
        }
    features["unwritten.float"] = {"dtype": "float32", "shape": [1], "names": None}
    features["unwritten.integer"] = {"dtype": "int64", "shape": [1], "names": None}
    (tmp_path / "meta/info.json").write_text(json.dumps(fake_corpus["info"]))
    manifest = _fake_manifest(
        tmp_path,
        [{"metadata_json": _provenance_meta(0)}, {"metadata_json": _provenance_meta(2)}],
    )
    destination = tmp_path / "out"

    export.export(destination, manifest=manifest, camera_keys=CAMS[:1])

    registry = json.loads((destination / "meta/info.json").read_text())["features"]
    assert {key for key, value in registry.items() if value["dtype"] == "video"} == {CAMS[0]}
    data_features = {key: value for key, value in registry.items() if value["dtype"] != "video"}
    for exported_file in sorted((destination / "data").rglob("*.parquet")):
        exported = pq.read_table(exported_file)
        assert data_features == {name: features[name] for name in exported.column_names}
        assert set(registry) == set(exported.column_names) | {CAMS[0]}
        for name in ("index", "episode_index", "frame_index", "task_index"):
            assert exported.schema.field(name).type == pa.int64()
        assert exported.schema.field("next.done").type == pa.bool_()
        assert exported["task_index"].to_pylist() == [0] * exported.num_rows


@pytest.mark.parametrize(
    ("mismatch", "differing_field"),
    [
        ("type", "index"),
        ("nullability", "index"),
        ("field_metadata", "index"),
        ("schema_metadata", "schema metadata"),
        ("missing_field", "action"),
        ("extra_field", "extra"),
        ("field_order", "index"),
    ],
)
def test_export_refuses_written_schema_mismatch(
    fake_corpus: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mismatch: str,
    differing_field: str,
) -> None:
    """A changed schema in the second data file aborts publication with a useful error."""

    manifest = _fake_manifest(
        tmp_path,
        [{"metadata_json": _provenance_meta(0)}, {"metadata_json": _provenance_meta(2)}],
    )
    write_table = pq.write_table

    def write_changed_schema(table: pa.Table, where: Path) -> None:
        if where.parent.name == "chunk-000" and where.name == "file-001.parquet":
            first_field = table.schema.field(0)
            match mismatch:
                case "type":
                    table = table.set_column(
                        0, first_field.name, table.column(0).cast(pa.float64())
                    )
                case "nullability":
                    table = table.cast(table.schema.set(0, first_field.with_nullable(False)))
                case "field_metadata":
                    table = table.cast(
                        table.schema.set(0, first_field.with_metadata({b"changed": b"true"}))
                    )
                case "schema_metadata":
                    table = table.replace_schema_metadata({b"changed": b"true"})
                case "missing_field":
                    table = table.drop_columns(["action"])
                case "extra_field":
                    table = table.append_column("extra", pa.array([0] * table.num_rows))
                case "field_order":
                    table = table.select(list(reversed(table.column_names)))
        write_table(table, where)

    monkeypatch.setattr(pq, "write_table", write_changed_schema)
    destination = tmp_path / "out"
    destination.mkdir()
    (destination / "sentinel.txt").write_text("previous export")
    with pytest.raises(ValueError, match="schema differs from source") as error:
        export.export(destination, manifest=manifest, camera_keys=CAMS)
    message = str(error.value)
    assert "data/chunk-000/file-001.parquet" in message
    assert "schema differs from source" in message
    assert differing_field in message
    assert (destination / "sentinel.txt").read_text() == "previous export"
    assert sorted(path.name for path in destination.iterdir()) == ["sentinel.txt"]


def test_export_preserves_source_data_schema(fake_corpus: dict, tmp_path: Path) -> None:
    """Renumbered rows retain source float widths, array shapes, and metadata."""

    source_path = Path(fake_corpus["cache_dir"]) / "data/chunk-000/file-000.parquet"
    source_schema = pa.schema(
        [
            pa.field("index", pa.int64()),
            pa.field("episode_index", pa.int64()),
            pa.field("frame_index", pa.int64()),
            pa.field("timestamp", pa.float32()),
            pa.field(
                "observation.state",
                pa.list_(pa.float32(), 6),
                metadata={b"source": b"synthetic state feature"},
            ),
            pa.field("action", pa.list_(pa.float32(), 6)),
        ],
        metadata={b"source": b"synthetic LeRobot float32 features"},
    )
    source = pq.read_table(source_path).cast(source_schema)
    pq.write_table(source, source_path)
    manifest = _fake_manifest(
        tmp_path,
        [
            {
                "metadata_json": _provenance_json(
                    source_dataset=str(tmp_path), source_episode_index=2, task="task-2"
                )
            }
        ],
    )
    destination = tmp_path / "out"

    export.export(destination, manifest=manifest, camera_keys=CAMS)

    exported = pq.read_table(destination / "data/chunk-000/file-000.parquet")
    assert exported.schema.equals(pq.read_schema(source_path), check_metadata=True)
    assert exported["episode_index"].to_pylist() == [0] * LENGTHS[2]
    assert exported["index"].to_pylist() == list(range(LENGTHS[2]))
    for feature in ("timestamp", "observation.state", "action"):
        assert exported[feature] == source[feature].slice(OFFSETS[2], LENGTHS[2])


@pytest.mark.parametrize(
    ("manifest_rows", "expected_message"),
    [
        pytest.param(
            [
                {"metadata_json": _provenance_meta(0)},
                {
                    "metadata_json": _provenance_json(
                        source_dataset="lerobot/other",
                        source_revision="b" * 40,
                        source_episode_index=1,
                        task="task-1",
                    )
                },
            ],
            "mixes source repositories",
            id="mixed-repositories",
        ),
        pytest.param(
            [{"metadata_json": _provenance_json(source_revision="main")}],
            "not an immutable commit sha",
            id="nonimmutable-revision",
        ),
        pytest.param(
            [{"metadata_json": None}], "lacks LeRobot provenance", id="missing-provenance"
        ),
        pytest.param(
            [{"metadata_json": _provenance_meta(9)}],
            "source episodes not present",
            id="missing-source-episode",
        ),
        pytest.param(
            [{"metadata_json": _provenance_meta(0)}, {"metadata_json": _provenance_meta(0)}],
            "duplicate source episode indexes",
            id="duplicate-episode",
        ),
    ],
)
def test_export_refuses_an_unexportable_manifest(
    fake_corpus: dict, tmp_path: Path, manifest_rows: list[dict], expected_message: str
) -> None:
    manifest = _fake_manifest(tmp_path, manifest_rows)
    dest = tmp_path / "out"
    with pytest.raises(ValueError, match=expected_message):
        export.export(dest, manifest=manifest, camera_keys=CAMS)
    assert not dest.exists()


def test_export_missing_index_column_fails(fake_corpus: dict, tmp_path: Path) -> None:
    """A source data parquet without an 'index' column is refused by message."""

    src = Path(fake_corpus["cache_dir"]) / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(src).drop_columns(["index"])
    pq.write_table(table, src)

    manifest = _fake_manifest(tmp_path, [{"metadata_json": _provenance_meta(0)}])
    dest = tmp_path / "out"
    with pytest.raises(ValueError, match=r"has no 'index' column"):
        export.export(dest, manifest=manifest, camera_keys=CAMS)
    assert not dest.exists()


def test_export_sql_selection(fake_corpus: dict, tmp_path: Path) -> None:
    """SQL selection path: same outcome via a duckdb query string."""
    dest = tmp_path / "out"
    catalog = tmp_path / "catalog.parquet"

    table = pa.Table.from_pylist(
        [
            {"episode_id": "ep_0", "metadata_json": _provenance_meta(0)},
            {"episode_id": "ep_3", "metadata_json": _provenance_meta(3, task="task-3")},
        ]
    )
    pq.write_table(table, catalog)
    export.export(
        dest,
        sql=f"SELECT episode_id, metadata_json FROM read_parquet('{catalog}')",
        camera_keys=CAMS,
    )
    info = json.loads((dest / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 2
    assert info["total_frames"] == 60 + 75  # episodes 0 and 3


def test_export_refuses_selected_broken_episode_without_replacing_destination(
    fake_corpus: dict, tmp_path: Path
) -> None:
    """A selected episode failure leaves the previously published export intact."""
    fake_corpus["_fail_import_indexes"] = {1}
    manifest = _fake_manifest(
        tmp_path, [{"metadata_json": _provenance_meta(0)}, {"metadata_json": _provenance_meta(1)}]
    )
    dest = tmp_path / "out"
    dest.mkdir()
    marker = dest / "existing.txt"
    marker.write_text("previous export")

    with pytest.raises(ValueError, match="synthetic conversion failure for episode 1"):
        export.export(dest, manifest=manifest, camera_keys=CAMS)

    assert marker.read_text() == "previous export"
    assert sorted(path.name for path in dest.iterdir()) == ["existing.txt"]


def _exported_dataset(fake_corpus: dict, tmp_path: Path) -> Path:
    """Export a valid single-episode dataset for the corruption tests."""
    manifest = _fake_manifest(tmp_path, [{"metadata_json": _provenance_meta(0)}])
    dest = tmp_path / "out"
    export.export(dest, manifest=manifest, camera_keys=CAMS)
    return dest


def _dataset_files(dataset: Path) -> dict[Path, bytes]:
    return {
        path.relative_to(dataset): path.read_bytes()
        for path in dataset.rglob("*")
        if path.is_file()
    }


def _publication_residue(destination: Path) -> list[str]:
    """Hidden siblings an export leaves next to ``destination``."""
    return sorted(
        path.name
        for path in destination.parent.iterdir()
        if path.name.startswith(f".{destination.name}.")
    )


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, OSError])
@pytest.mark.parametrize("moved_path", ["previous", "replacement"])
@pytest.mark.parametrize("after_move", [False, True])
def test_export_keeps_a_complete_dataset_when_publication_is_interrupted(
    fake_corpus: dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
    moved_path: str,
    after_move: bool,
) -> None:
    """An interrupted replacement leaves one complete export, and a rerun succeeds.

    ``moved_path`` picks the move that is interrupted: the previous export
    leaving ``dest``, or the replacement arriving there. ``after_move`` lets
    that move finish first, as when a signal lands just after the rename.
    """
    dest = _exported_dataset(fake_corpus, tmp_path)
    previous_files = _dataset_files(dest)
    manifest = _fake_manifest(tmp_path, [{"metadata_json": _provenance_meta(2, task="task-2")}])
    real_rename, real_replace = Path.rename, Path.replace
    interrupted = False

    def interrupt_first_matching_move(move: Callable[[Path, Path], Path]) -> Callable[..., Path]:
        def move_or_interrupt(path: Path, target: Path) -> Path:
            nonlocal interrupted
            moving_previous = moved_path == "previous" and Path(path) == dest
            moving_replacement = moved_path == "replacement" and Path(target) == dest
            if interrupted or not (moving_previous or moving_replacement):
                return move(path, target)
            interrupted = True
            if after_move:
                move(path, target)
            raise error_type("interrupted while publishing")

        return move_or_interrupt

    monkeypatch.setattr(Path, "rename", interrupt_first_matching_move(real_rename))
    monkeypatch.setattr(Path, "replace", interrupt_first_matching_move(real_replace))
    with pytest.raises(error_type, match="interrupted while publishing"):
        export.export(dest, manifest=manifest, camera_keys=CAMS)
    monkeypatch.setattr(Path, "rename", real_rename)
    monkeypatch.setattr(Path, "replace", real_replace)

    assert interrupted
    if moved_path == "replacement" and after_move:
        export._validate_v3(dest)
        assert json.loads((dest / "meta" / "info.json").read_text())["total_frames"] == LENGTHS[2]
    else:
        assert _dataset_files(dest) == previous_files
    assert _publication_residue(dest) == []

    export.export(dest, manifest=manifest, camera_keys=CAMS)
    assert json.loads((dest / "meta" / "info.json").read_text())["total_frames"] == LENGTHS[2]


def test_export_refuses_a_destination_that_is_not_a_directory(
    fake_corpus: dict, tmp_path: Path
) -> None:
    """A file at the destination path is reported, not replaced."""
    dest = tmp_path / "out"
    dest.write_text("not an export")
    manifest = _fake_manifest(tmp_path, [{"metadata_json": _provenance_meta(0)}])

    with pytest.raises(ValueError, match="export destination is not a directory"):
        export.export(dest, manifest=manifest, camera_keys=CAMS)

    assert dest.read_text() == "not an export"
    assert _publication_residue(dest) == []


def test_overlapping_exports_to_one_destination_publish_a_complete_dataset(
    fake_corpus: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second export finishing mid-publication cannot delete the first one's staging."""
    dest = tmp_path / "out"
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    first_manifest = _fake_manifest(
        tmp_path / "first", [{"metadata_json": _provenance_meta(2, task="task-2")}]
    )
    second_manifest = _fake_manifest(tmp_path / "second", [{"metadata_json": _provenance_meta(0)}])
    real_copytree = shutil.copytree
    overlapping_export_ran = False

    def copy_then_finish_overlapping_export(
        source: Path, target: Path, *args: Any, **kwargs: Any
    ) -> Path:
        nonlocal overlapping_export_ran
        copied = real_copytree(source, target, *args, **kwargs)
        if str(target).startswith(str(tmp_path / f".{dest.name}.")) and not overlapping_export_ran:
            overlapping_export_ran = True
            export.export(dest, manifest=second_manifest, camera_keys=CAMS)
        return copied

    monkeypatch.setattr(shutil, "copytree", copy_then_finish_overlapping_export)
    export.export(dest, manifest=first_manifest, camera_keys=CAMS)

    assert overlapping_export_ran
    export._validate_v3(dest)
    assert json.loads((dest / "meta" / "info.json").read_text())["total_frames"] == LENGTHS[2]
    assert _publication_residue(dest) == []


def test_export_keeps_the_previous_export_when_restoring_it_fails(
    fake_corpus: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the replacement and the restore both fail, the old export is kept and named."""
    dest = _exported_dataset(fake_corpus, tmp_path)
    previous_files = _dataset_files(dest)
    manifest = _fake_manifest(tmp_path, [{"metadata_json": _provenance_meta(2, task="task-2")}])
    real_replace = Path.replace

    def fail_moves_into_destination(path: Path, target: Path) -> Path:
        if Path(target) == dest:
            raise OSError("disk went away")
        return real_replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_moves_into_destination)
    with pytest.raises(OSError, match="disk went away") as raised:
        export.export(dest, manifest=manifest, camera_keys=CAMS)
    monkeypatch.setattr(Path, "replace", real_replace)

    assert not dest.exists()
    [note] = raised.value.__notes__
    kept = Path(note.removeprefix("the previous export is kept at "))
    assert kept.parent.name in _publication_residue(dest)
    assert _dataset_files(kept) == previous_files


def test_overlapping_export_publishing_between_the_moves_is_replaced(
    fake_corpus: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An export that lands after this one moved the old export aside does not fail it."""
    dest = _exported_dataset(fake_corpus, tmp_path)
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    first_manifest = _fake_manifest(
        tmp_path / "first", [{"metadata_json": _provenance_meta(2, task="task-2")}]
    )
    second_manifest = _fake_manifest(tmp_path / "second", [{"metadata_json": _provenance_meta(1)}])
    real_replace = Path.replace
    overlapping_export_ran = False

    def move_then_finish_overlapping_export(path: Path, target: Path) -> Path:
        nonlocal overlapping_export_ran
        moved = real_replace(path, target)
        if Path(path) == dest and not overlapping_export_ran:
            overlapping_export_ran = True
            export.export(dest, manifest=second_manifest, camera_keys=CAMS)
            assert (
                json.loads((dest / "meta" / "info.json").read_text())["total_frames"] == LENGTHS[1]
            )
        return moved

    monkeypatch.setattr(Path, "replace", move_then_finish_overlapping_export)
    export.export(dest, manifest=first_manifest, camera_keys=CAMS)

    assert overlapping_export_ran
    export._validate_v3(dest)
    assert json.loads((dest / "meta" / "info.json").read_text())["total_frames"] == LENGTHS[2]
    assert _publication_residue(dest) == []


def test_export_refuses_a_file_created_at_the_destination_during_the_copy(
    fake_corpus: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file that appears while the dataset copies is put back and reported."""
    dest = tmp_path / "out"
    manifest = _fake_manifest(tmp_path, [{"metadata_json": _provenance_meta(0)}])
    real_copytree = shutil.copytree

    def copy_then_create_destination_file(
        source: Path, target: Path, *args: Any, **kwargs: Any
    ) -> Path:
        copied = real_copytree(source, target, *args, **kwargs)
        if str(target).startswith(str(tmp_path / f".{dest.name}.")):
            dest.write_text("created during the copy")
        return copied

    monkeypatch.setattr(shutil, "copytree", copy_then_create_destination_file)
    with pytest.raises(ValueError, match="export destination is not a directory"):
        export.export(dest, manifest=manifest, camera_keys=CAMS)

    assert dest.read_text() == "created during the copy"
    assert _publication_residue(dest) == []


def test_export_provenance_digests_match_bytes(fake_corpus: dict, tmp_path: Path) -> None:
    dest = _exported_dataset(fake_corpus, tmp_path)
    prov = json.loads((dest / "export-provenance.json").read_text())

    up = dest / "videos" / "observation.images.up" / "chunk-000" / "file-000.mp4"
    side = dest / "videos" / "observation.images.side" / "chunk-000" / "file-000.mp4"
    data = dest / "data" / "chunk-000" / "file-000.parquet"
    assert set(prov["video_sha256"]) == {
        "observation.images.up",
        "observation.images.side",
    }
    assert prov["video_sha256"]["observation.images.up"] == {
        "videos/observation.images.up/chunk-000/file-000.mp4": hashlib.sha256(
            up.read_bytes()
        ).hexdigest()
    }
    assert prov["video_sha256"]["observation.images.side"] == {
        "videos/observation.images.side/chunk-000/file-000.mp4": hashlib.sha256(
            side.read_bytes()
        ).hexdigest()
    }
    assert prov["data_parquet_sha256"] == {
        "data/chunk-000/file-000.parquet": hashlib.sha256(data.read_bytes()).hexdigest()
    }


def test_export_multi_chunk_videos(multi_chunk_corpus: dict, tmp_path: Path) -> None:
    """A selection spanning two source video chunks ships both byte-exact.

    Regression for the review finding that every camera landed in
    chunk-000/file-000.mp4 and the second source chunk never reached the
    output: distinct source (chunk, file) identities must land in distinct
    destination files, and each episode row must reference the file its
    frames actually come from.
    """
    manifest = _fake_manifest(
        tmp_path,
        [
            {"metadata_json": _provenance_meta(0)},
            {"metadata_json": _provenance_meta(1)},
            {"metadata_json": _provenance_meta(2, task="task-2")},
        ],
    )
    dest = tmp_path / "out"
    export.export(dest, manifest=manifest, camera_keys=CAMS)

    up0 = dest / "videos" / "observation.images.up" / "chunk-000" / "file-000.mp4"
    up1 = dest / "videos" / "observation.images.up" / "chunk-001" / "file-000.mp4"
    side1 = dest / "videos" / "observation.images.side" / "chunk-001" / "file-000.mp4"
    assert up0.read_bytes() == b"fake-mp4-observation.images.up"
    assert up1.read_bytes() == b"fake-mp4-CHUNK-ONE-observation.images.up"
    assert side1.read_bytes() == b"fake-mp4-CHUNK-ONE-observation.images.side"
    assert not (dest / "videos" / "observation.images.up" / "chunk-000" / "file-001.mp4").exists()

    conn = duckdb.connect()
    rows = conn.execute(
        'SELECT episode_index, "videos/observation.images.up/chunk_index" FROM read_parquet(\''
        + str(dest / "meta/episodes/chunk-000/file-000.parquet").replace("'", "''")
        + "')"
    ).fetchall()
    conn.close()
    assert rows == [(0, 0), (1, 0), (2, 1)]

    info = json.loads((dest / "meta" / "info.json").read_text())
    assert info["total_videos"] == 4  # up/side x chunk0/chunk1, deduplicated

    prov = json.loads((dest / "export-provenance.json").read_text())
    up_digests = prov["video_sha256"]["observation.images.up"]
    assert (
        up_digests["videos/observation.images.up/chunk-000/file-000.mp4"]
        != up_digests["videos/observation.images.up/chunk-001/file-000.mp4"]
    )
    assert set(prov["video_sha256"]["observation.images.side"]) == {
        "videos/observation.images.side/chunk-000/file-000.mp4",
        "videos/observation.images.side/chunk-001/file-000.mp4",
    }


@pytest.mark.parametrize("previous_export", [False, True])
def test_export_refuses_a_missing_staged_video(
    fake_corpus: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous_export: bool
) -> None:
    original_write = Path.write_text

    def write_inconsistent_video_path(path: Path, data: str, *args: Any, **kwargs: Any) -> int:
        if path.name == "info.json":
            metadata = json.loads(data)
            metadata["video_path"] = "missing/{video_key}.mp4"
            data = json.dumps(metadata)
        return original_write(path, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_inconsistent_video_path)
    destination = tmp_path / "out"
    if previous_export:
        destination.mkdir()
        (destination / "sentinel.txt").write_text("keep")
    manifest = _fake_manifest(tmp_path, [{"metadata_json": _provenance_meta(0)}])
    with pytest.raises(ValueError, match="references missing video"):
        export.export(destination, manifest=manifest, camera_keys=CAMS)
    if previous_export:
        assert _dataset_files(destination) == {Path("sentinel.txt"): b"keep"}
    else:
        assert not destination.exists()


def test_validate_v3_rejects_non_integer_data_refs(fake_corpus: dict, tmp_path: Path) -> None:
    """Index fields must be values data_path can format: 'chunk-000' => refusal.

    Regression for the review finding that the exported data refs were
    written as 'chunk-000' strings: the loader formats these with :03d, so a
    non-integer reference makes the dataset unloadable and must be refused.
    """

    dest = _exported_dataset(fake_corpus, tmp_path)
    ep_pq = dest / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(str(ep_pq))
    idx = table.schema.get_field_index("data/chunk_index")
    table = table.set_column(idx, "data/chunk_index", pa.array(["chunk-000"], pa.string()))
    pq.write_table(table, str(ep_pq))
    with pytest.raises(ValueError, match="cannot format references"):
        export._validate_v3(dest)


def test_validate_v3_rejects_incoherent_info(fake_corpus: dict, tmp_path: Path) -> None:
    """info.json coherence is a hard validation: wrong code => refusal."""
    dest = _exported_dataset(fake_corpus, tmp_path)
    meta = dest / "meta" / "info.json"
    info = json.loads(meta.read_text())
    info["code"] = "LeRobotDataset/v2"
    meta.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="not LeRobotDataset/v3"):
        export._validate_v3(dest)


def test_validate_v3_rejects_window_length_mismatch(fake_corpus: dict, tmp_path: Path) -> None:
    """Per-episode window must equal length: corrupt length => refusal."""

    dest = _exported_dataset(fake_corpus, tmp_path)
    ep_pq = dest / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(str(ep_pq))
    lengths = table.column("length").to_pylist()
    lengths[0] = int(lengths[0]) + 1
    table = table.set_column(
        table.schema.get_field_index("length"), "length", pa.array(lengths, pa.int64())
    )
    pq.write_table(table, str(ep_pq))
    with pytest.raises(ValueError, match="!= length"):
        export._validate_v3(dest)


def test_export_refuses_frame_referencing_unpublished_task(
    fake_corpus: dict, tmp_path: Path
) -> None:
    """#529: frame task_index referencing an unpublished task must be refused.

    When an episode's data frames carry a task_index referencing a task that the
    single-task output does not publish, export must fail loudly before writing
    destination files, naming episode, frame, and index.
    """

    # Add task_index column to source data: frame 0 has task_index=0, frame 1 has task_index=1
    src_pq = Path(fake_corpus["cache_dir"]) / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(str(src_pq))
    task_indices = [0] * table.num_rows
    task_indices[1] = 1  # frame 1 points to task 1 (unpublished in single-task episode)
    table = table.append_column("task_index", pa.array(task_indices, pa.int64()))
    pq.write_table(table, str(src_pq))

    manifest = _fake_manifest(
        tmp_path,
        [{"metadata_json": _provenance_meta(0, task="pick cup")}],
    )
    dest = tmp_path / "out_refuse"
    with pytest.raises(
        ValueError,
        match=r"source episode 0 frame 1: task_index 1 references an unpublished task",
    ):
        export.export(dest, manifest=manifest, camera_keys=CAMS)
    assert not dest.exists()


def test_validate_v3_rejects_corrupted_task_index(fake_corpus: dict, tmp_path: Path) -> None:
    """_validate_v3 refuses staged datasets where task_index resolves out-of-bounds."""

    dest = _exported_dataset(fake_corpus, tmp_path)
    data_pq = dest / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(str(data_pq))
    corrupted_indices = [0] * table.num_rows
    corrupted_indices[3] = 99  # unpublished task index
    table = table.append_column("task_index", pa.array(corrupted_indices, pa.int64()))
    pq.write_table(table, str(data_pq))

    with pytest.raises(
        ValueError,
        match=r"episode 0 frame 3: task_index 99 references an unpublished task",
    ):
        export._validate_v3(dest)


def test_export_multitask_episode_preserves_task_indices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#632: multi-task episodes with task_index >= 1 must export cleanly."""

    corpus_root = tmp_path / "corpus_multitask"
    info = two_camera_v3_info()
    write_v3_corpus(
        corpus_root,
        info=info,
        episode_rows=[
            CorpusEpisodeRow(
                episode_index=0,
                length=60,
                dataset_from_index=0,
                video_to_timestamp=2.0,
                tasks=("pick cup", "place cup"),
            )
        ],
    )
    for cam in CAMS:
        vdir = corpus_root / "videos" / cam / "chunk-000"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "file-000.mp4").write_bytes(f"fake-mp4-{cam}".encode())

    # Write task_index containing both 0 and 1
    src_pq = corpus_root / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(str(src_pq))
    task_indices = [0 if i < 30 else 1 for i in range(table.num_rows)]
    table = table.append_column("task_index", pa.array(task_indices, pa.int64()))
    pq.write_table(table, str(src_pq))

    corpus = {"info": info, "cache_dir": corpus_root}
    _install_fake_import(corpus, corpus_root, monkeypatch)

    manifest = _fake_manifest(
        tmp_path,
        [{"metadata_json": _provenance_meta(0, task="pick cup")}],
    )
    dest = tmp_path / "out_multitask"
    export.export(dest, manifest=manifest, camera_keys=CAMS)

    # Check exported data parquet preserves task_indices
    out_pq = dest / "data" / "chunk-000" / "file-000.parquet"
    out_table = pq.read_table(str(out_pq))
    assert "task_index" in out_table.column_names
    assert out_table.column("task_index").to_pylist() == task_indices

    # Check exported episode parquet has both tasks
    conn = duckdb.connect()
    ep_rows = conn.execute(
        f"SELECT tasks FROM read_parquet('{dest}/meta/episodes/chunk-000/file-000.parquet')"
    ).fetchall()
    conn.close()
    assert ep_rows[0][0] == ["pick cup", "place cup"]


def test_export_multitask_refuses_out_of_bounds_task_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#632: multi-task episodes with task_index exceeding published tasks must fail before write."""

    corpus_root = tmp_path / "corpus_multitask_oob"
    info = two_camera_v3_info()
    write_v3_corpus(
        corpus_root,
        info=info,
        episode_rows=[
            CorpusEpisodeRow(
                episode_index=0,
                length=60,
                dataset_from_index=0,
                video_to_timestamp=2.0,
                tasks=("pick cup", "place cup"),
            )
        ],
    )
    for cam in CAMS:
        vdir = corpus_root / "videos" / cam / "chunk-000"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "file-000.mp4").write_bytes(f"fake-mp4-{cam}".encode())

    # Frame 10 carries task_index=2 (unpublished since only 2 tasks exist: 0, 1)
    src_pq = corpus_root / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(str(src_pq))
    task_indices = [0] * table.num_rows
    task_indices[10] = 2
    table = table.append_column("task_index", pa.array(task_indices, pa.int64()))
    pq.write_table(table, str(src_pq))

    corpus = {"info": info, "cache_dir": corpus_root}
    _install_fake_import(corpus, corpus_root, monkeypatch)

    manifest = _fake_manifest(
        tmp_path,
        [{"metadata_json": _provenance_meta(0, task="pick cup")}],
    )
    dest = tmp_path / "out_multitask_oob"
    with pytest.raises(
        ValueError,
        match=r"source episode 0 frame 10: task_index 2 references an unpublished task",
    ):
        export.export(dest, manifest=manifest, camera_keys=CAMS)
    assert not dest.exists()


def test_export_uses_downloaded_task_registry(
    fake_corpus: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote_file = tmp_path / "remote_tasks.parquet"
    pq.write_table(pa.table({"task_index": [0, 1], "task": ["task_a", "task_b"]}), remote_file)

    def download_registry(_repository: str, filename: str, **_options: object) -> str:
        if filename != "meta/tasks.parquet":
            raise FileNotFoundError(filename)
        return str(remote_file)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download_registry)
    destination = _exported_dataset(fake_corpus, tmp_path)
    tasks = pq.read_table(destination / "meta/tasks.parquet")
    assert tasks["task"].to_pylist() == ["task_a", "task_b"]


def test_registry_download_failure_prevents_publication(
    fake_corpus: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable_registry(*args: object, **kwargs: object) -> str:
        raise RuntimeError("network failure downloading task registry")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", unavailable_registry)
    with pytest.raises(RuntimeError, match="network failure downloading task registry"):
        _exported_dataset(fake_corpus, tmp_path)
    assert not (tmp_path / "out").exists()


def test_export_refuses_frame_task_index_missing_from_sparse_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-validation refuses frames with task_index missing from source task registry.

    If source task registry has indices 0 and 10, a frame with task_index 1 must be
    refused even though 1 < len(registry).
    """

    corpus_root = tmp_path / "corpus_sparse_reg_refuse"
    info = two_camera_v3_info()
    write_v3_corpus(
        corpus_root,
        info=info,
        episode_rows=[
            CorpusEpisodeRow(
                episode_index=0,
                length=60,
                dataset_from_index=0,
                video_to_timestamp=2.0,
                tasks=("task-0", "task-10"),
            )
        ],
    )
    for cam in CAMS:
        vdir = corpus_root / "videos" / cam / "chunk-000"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "file-000.mp4").write_bytes(f"fake-mp4-{cam}".encode())

    # Write source tasks.parquet with sparse indices [0, 10]
    tasks_table = pa.Table.from_arrays(
        [pa.array([0, 10], type=pa.int64()), pa.array(["task-0", "task-10"], type=pa.string())],
        names=["task_index", "task"],
    )
    pq.write_table(tasks_table, corpus_root / "meta" / "tasks.parquet")

    # Frame 5 carries task_index=1 (missing from registry [0, 10])
    src_pq = corpus_root / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(str(src_pq))
    task_indices = [0] * table.num_rows
    task_indices[5] = 1
    table = table.append_column("task_index", pa.array(task_indices, pa.int64()))
    pq.write_table(table, str(src_pq))

    _install_fake_import({}, corpus_root, monkeypatch)

    manifest = _fake_manifest(
        tmp_path,
        [{"metadata_json": _provenance_meta(0, task="task-0")}],
    )
    dest = tmp_path / "out_sparse_refuse"
    with pytest.raises(
        ValueError,
        match=r"source episode 0 frame 5: task_index 1 references an unpublished task",
    ):
        export.export(dest, manifest=manifest, camera_keys=CAMS)
    assert not dest.exists()


def test_export_refuses_task_ids_too_sparse_for_the_task_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A registry whose largest ID would need an enormous positional table is refused.

    meta/tasks.parquet holds one row per ID up to the largest, so two tasks with IDs
    0 and MAX_TASK_ID + 1 must fail before anything is built or written.
    """

    far_id = export.MAX_TASK_ID + 1
    corpus_root = tmp_path / "corpus_far_task_id"
    write_v3_corpus(
        corpus_root,
        info=two_camera_v3_info(),
        episode_rows=[
            CorpusEpisodeRow(
                episode_index=0,
                length=60,
                dataset_from_index=0,
                video_to_timestamp=2.0,
                tasks=("task-0", "task-far"),
            )
        ],
    )
    for cam in CAMS:
        vdir = corpus_root / "videos" / cam / "chunk-000"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "file-000.mp4").write_bytes(f"fake-mp4-{cam}".encode())
    tasks_table = pa.Table.from_arrays(
        [pa.array([0, far_id], type=pa.int64()), pa.array(["task-0", "task-far"])],
        names=["task_index", "task"],
    )
    pq.write_table(tasks_table, corpus_root / "meta" / "tasks.parquet")

    _install_fake_import({}, corpus_root, monkeypatch)
    manifest = _fake_manifest(tmp_path, [{"metadata_json": _provenance_meta(0, task="task-0")}])
    dest = tmp_path / "out_far_task_id"
    with pytest.raises(ValueError, match=rf"source task_index {far_id} is above"):
        export.export(dest, manifest=manifest, camera_keys=CAMS)
    assert not dest.exists()


def test_validate_v3_refuses_frame_task_index_missing_from_sparse_registry(
    tmp_path: Path,
) -> None:
    """_validate_v3 refuses frames when task_index is missing from destination registry."""

    dataset_dir = tmp_path / "dataset_sparse_validate"
    dataset_dir.mkdir()
    meta_dir = dataset_dir / "meta"
    meta_dir.mkdir()
    (meta_dir / "info.json").write_text(
        json.dumps(
            {
                "code": "LeRobotDataset/v3",
                "codebase_version": "v3.0",
                "total_episodes": 1,
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            }
        )
    )

    # Registry with indices [0, 10]
    tasks_table = pa.Table.from_arrays(
        [pa.array([0, 10], type=pa.int64()), pa.array(["task-0", "task-10"], type=pa.string())],
        names=["task_index", "task"],
    )
    pq.write_table(tasks_table, meta_dir / "tasks.parquet")

    # Episode metadata
    ep_dir = meta_dir / "episodes" / "chunk-000"
    ep_dir.mkdir(parents=True)
    ep_table = pa.Table.from_pydict(
        {
            "episode_index": [0],
            "length": [10],
            "dataset_from_index": [0],
            "dataset_to_index": [10],
            "data/chunk_index": [0],
            "data/file_index": [0],
            "tasks": [["task-0", "task-10"]],
        }
    )
    pq.write_table(ep_table, ep_dir / "file-000.parquet")

    # Data file where frame 5 has task_index 1 (not in [0, 10])
    data_dir = dataset_dir / "data" / "chunk-000"
    data_dir.mkdir(parents=True)
    data_table = pa.Table.from_pydict(
        {
            "index": list(range(10)),
            "task_index": [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
        }
    )
    pq.write_table(data_table, data_dir / "file-000.parquet")

    with pytest.raises(
        ValueError,
        match=r"episode 0 frame 5: task_index 1 references an unpublished task",
    ):
        export._validate_v3(dataset_dir)


def test_export_sparse_registry_preserves_valid_indices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-task dataset with sparse registry indices [0, 10] exports cleanly."""

    corpus_root = tmp_path / "corpus_sparse_valid"
    info = two_camera_v3_info()
    write_v3_corpus(
        corpus_root,
        info=info,
        episode_rows=[
            CorpusEpisodeRow(
                episode_index=0,
                length=60,
                dataset_from_index=0,
                video_to_timestamp=2.0,
                tasks=("task-0", "task-10"),
            )
        ],
    )
    for cam in CAMS:
        vdir = corpus_root / "videos" / cam / "chunk-000"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "file-000.mp4").write_bytes(f"fake-mp4-{cam}".encode())

    # Write source tasks.parquet with sparse indices [0, 10]
    tasks_table = pa.Table.from_arrays(
        [pa.array([0, 10], type=pa.int64()), pa.array(["task-0", "task-10"], type=pa.string())],
        names=["task_index", "task"],
    )
    pq.write_table(tasks_table, corpus_root / "meta" / "tasks.parquet")

    # Frames have task_index 0 and 10
    src_pq = corpus_root / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(str(src_pq))
    task_indices = [0 if i < 30 else 10 for i in range(table.num_rows)]
    table = table.append_column("task_index", pa.array(task_indices, pa.int64()))
    pq.write_table(table, str(src_pq))

    _install_fake_import({}, corpus_root, monkeypatch)

    manifest = _fake_manifest(
        tmp_path,
        [{"metadata_json": _provenance_meta(0, task="task-0")}],
    )
    dest = tmp_path / "out_sparse_valid"
    export.export(dest, manifest=manifest, camera_keys=CAMS)

    assert dest.exists()
    dest_tasks = dest / "meta" / "tasks.parquet"
    assert dest_tasks.exists()
    t_table = pq.read_table(str(dest_tasks))
    assert t_table.column("task_index").drop_null().to_pylist() == [0, 10]
    assert t_table.column("task").drop_null().to_pylist() == ["task-0", "task-10"]
    assert (
        pq.read_table(dest / "data/chunk-000/file-000.parquet")["task_index"].to_pylist()
        == task_indices
    )


def _export_real_video_fixture(tmp_path: Path, task_ids: tuple[int, int]) -> Path:
    """Build in HFlow's interpreter; the optional loader test uses its own environment."""
    import subprocess

    with pytest.MonkeyPatch.context() as monkeypatch:
        source_root = tmp_path / "source"
        info = two_camera_v3_info(camera_frame_shape=(48, 64, 3))
        for name in ("index", "episode_index", "frame_index", "task_index"):
            info["features"][name] = {"dtype": "int64", "shape": [1], "names": None}
        write_v3_corpus(
            source_root,
            info=info,
            episode_rows=[
                CorpusEpisodeRow(0, 3, 0, 3 / info["fps"], ("task-0",)),
                CorpusEpisodeRow(1, 4, 3, 7 / info["fps"], ("task-1",)),
            ],
        )
        source_path = source_root / "data/chunk-000/file-000.parquet"
        table = pq.read_table(source_path)
        for name in (
            "index",
            "episode_index",
            "frame_index",
            "timestamp",
            "observation.state",
            "action",
        ):
            dtype = (
                pa.int64() if name in ("index", "episode_index", "frame_index") else pa.float32()
            )
            if name in ("observation.state", "action"):
                dtype = pa.list_(dtype, 6)
            table = table.set_column(
                table.schema.get_field_index(name), name, table[name].cast(dtype)
            )
        table = table.append_column(
            "task_index", pa.array([task_ids[0]] * 3 + [task_ids[1]] * 4, pa.int64())
        )
        pq.write_table(
            pa.table({"task_index": list(task_ids), "task": ["task-0", "task-1"]}),
            source_root / "meta/tasks.parquet",
        )
        pq.write_table(table, source_path)
        episode_path = source_root / "meta/episodes/chunk-000/file-000.parquet"
        episodes = pq.read_table(episode_path).to_pylist()
        for episode_row in episodes:
            for camera in CAMS:
                for bound in ("from_timestamp", "to_timestamp"):
                    key = f"videos/{camera}/{bound}"
                    episode_row[key] = float(episode_row[key])
        for camera in CAMS:
            episodes[1][f"videos/{camera}/from_timestamp"] = 3 / info["fps"]
            video = source_root / f"videos/{camera}/chunk-000/file-000.mp4"
            video.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    hflow.ffmpeg.ffmpeg_path(),
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    f"testsrc2=size=64x48:rate={info['fps']}",
                    "-frames:v",
                    "7",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-threads",
                    "1",
                    str(video),
                ],
                check=True,
            )
        pq.write_table(pa.Table.from_pylist(episodes), episode_path)
        corpus = {"cache_dir": source_root, "info": info}
        _install_fake_import(corpus, source_root, monkeypatch)
        manifest = _fake_manifest(
            tmp_path,
            [
                {"metadata_json": _provenance_meta(1, "task-1")},
                {"metadata_json": _provenance_meta(0)},
            ],
        )
        destination = tmp_path / "exported"
        export.export(destination, manifest=manifest, camera_keys=CAMS)
        return destination


@pytest.mark.parametrize("registry", ["synthesized", "jsonl", "indexed_parquet", "sparse"])
def test_export_loader_task_registry(fake_corpus: dict, tmp_path: Path, registry: str) -> None:
    """Task strings are a pandas index, and frame IDs retain their positional meaning."""

    task_ids = {"sparse": [0, 10], "jsonl": [1, 5], "indexed_parquet": [2, 3]}.get(registry, [0, 1])
    source_path = tmp_path / "data/chunk-000/file-000.parquet"
    source = pq.read_table(source_path)
    frame_tasks = [
        task_ids[1] if index == 2 else task_ids[0] for index in source["episode_index"].to_pylist()
    ]
    pq.write_table(source.append_column("task_index", pa.array(frame_tasks)), source_path)
    names = ["task-0", "task-2"]
    if registry == "jsonl":
        (tmp_path / "meta/tasks.jsonl").write_text(
            "\n".join(
                json.dumps({"task_index": i, "task": t})
                for i, t in zip(task_ids, names, strict=True)
            )
        )
    elif registry == "indexed_parquet":
        # The official writer uses an unnamed pandas string index.
        table = pa.table({"task_index": task_ids, "__index_level_0__": names})
        table = table.replace_schema_metadata(
            {b"pandas": json.dumps({"index_columns": ["__index_level_0__"]}).encode()}
        )
        pq.write_table(table, tmp_path / "meta/tasks.parquet")
    elif registry == "sparse":
        pq.write_table(
            pa.table({"task_index": task_ids, "task": names}), tmp_path / "meta/tasks.parquet"
        )
    manifest = _fake_manifest(
        tmp_path,
        [{"metadata_json": _provenance_meta(0)}, {"metadata_json": _provenance_meta(2, "task-2")}],
    )
    destination = tmp_path / "exported"
    export.export(destination, manifest=manifest, camera_keys=CAMS)
    tasks = pq.read_table(destination / "meta/tasks.parquet")
    pandas_metadata = json.loads((tasks.schema.metadata or {})[b"pandas"])
    index_column = pandas_metadata["index_columns"][0]
    for task_id, task in zip(task_ids, names, strict=True):
        assert tasks[index_column][task_id].as_py() == task
        assert tasks["task_index"][task_id].as_py() == task_id
    for file_index, task_id in enumerate(task_ids):
        data = pq.read_table(destination / f"data/chunk-000/file-{file_index:03d}.parquet")
        assert data["task_index"].to_pylist() == [task_id] * data.num_rows
    assert json.loads((destination / "meta/info.json").read_text())["total_tasks"] == 2


@pytest.mark.parametrize("codebase_version", [None, "v2.1"])
def test_validate_v3_requires_official_version(
    fake_corpus: dict, tmp_path: Path, codebase_version: str | None
) -> None:
    destination = _exported_dataset(fake_corpus, tmp_path)
    path = destination / "meta/info.json"
    info = json.loads(path.read_text())
    if codebase_version is None:
        info.pop("codebase_version", None)
    else:
        info["codebase_version"] = codebase_version
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match=r"codebase_version must be v3\.0"):
        export._validate_v3(destination)
