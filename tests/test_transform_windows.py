"""Dataset-selected windows on ordinary MCAP sessions."""

import json
from pathlib import Path

import pytest
from hebbian_mcap import COMPRESSED_VIDEO_SCHEMA, encode_compressed_video
from mcap.reader import make_reader
from mcap.writer import Writer
from mcap_test_helpers import KEYFRAME_WITHOUT_AUD, NON_KEYFRAME_WITHOUT_AUD

from hflow import (
    Episode,
    EpisodeSelection,
    McapSource,
    write_canonical_episode,
    write_canonical_episodes,
)
from hflow.transform import SourceNotConforming


def _recording(path: Path) -> None:
    with path.open("wb") as stream:
        writer = Writer(stream)
        writer.start()
        samples = writer.register_channel("/sense", "json", 0)
        actions = writer.register_channel("/actuator", "json", 0)
        events = writer.register_channel("/events", "json", 0)
        schema = writer.register_schema(
            "foxglove.CompressedVideo", "protobuf", COMPRESSED_VIDEO_SCHEMA
        )
        camera = writer.register_channel("/optics", "protobuf", schema)

        def add(channel: int, time: int, **fields: object) -> None:
            writer.add_message(channel, time, json.dumps(fields).encode(), time)

        add(events, 1700, job="first")
        add(events, 2900, job="second")
        for time in (1000, 1500, 2000, 3000, 3001):
            add(samples, time, position=[time])
        for time, position in ((1000, 0.1), (1500, 0.2), (3000, 0.4), (3001, 0.5)):
            add(actions, time, position=[position])
        for start in (1000, 4000):
            for time, payload in (
                (start, KEYFRAME_WITHOUT_AUD),
                (start + 1000, NON_KEYFRAME_WITHOUT_AUD),
            ):
                writer.add_message(
                    camera, time, encode_compressed_video(time, "front", payload, "h264"), time
                )
        writer.finish()


def test_window_spans_jobs_and_prerolls_only_video(tmp_path: Path) -> None:
    source = tmp_path / "capture.mcap"
    output = tmp_path / "episode.mcap"
    _recording(source)
    write_canonical_episode(
        source,
        output,
        start_ns=1500,
        end_ns=3001,
        topics={"/optics": "/camera", "/actuator": "/action", "/events": "/events"},
    )
    with Episode(output) as episode:
        assert set(episode.topics) == {"/camera", "/action", "/events"}
        assert episode.channel("/camera").timestamps.tolist() == [1000, 2000]
        assert episode.channel("/events").timestamps.tolist() == [1700, 2900]
        assert episode.channel("/action").timestamps.tolist() == [1500, 3000]
        assert episode.channel("/action").to_numpy().tolist() == [[0.2], [0.4]]
        assert episode.metadata["source_start_ns"] == "1500"
        assert episode.metadata["source_end_ns"] == "3001"


def test_dataset_can_split_encoder_restarts_without_events(tmp_path: Path) -> None:
    source = tmp_path / "capture.mcap"
    output = tmp_path / "episode.mcap"
    _recording(source)
    write_canonical_episode(source, output, topics=["/optics"], camera_restarts={"/optics": [4000]})
    with Episode(output) as episode:
        assert episode.cameras == ["/optics/segments/0000", "/optics/segments/0001"]
        assert [episode.channel(topic).timestamps.tolist() for topic in episode.cameras] == [
            [1000, 2000],
            [4000, 5000],
        ]


def test_restart_cannot_borrow_keyframe_from_previous_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "capture.mcap"
    _recording(source)
    output = tmp_path / "episode.mcap"
    output.write_bytes(b"previous")
    # Ordinary messages spill before the camera's missing keyframe is detected.
    monkeypatch.setattr("hflow.transform._PAYLOAD_MEMORY_LIMIT_BYTES", 1)
    with pytest.raises(SourceNotConforming, match="no keyframe"):
        write_canonical_episode(source, output, start_ns=1800, camera_restarts={"/optics": [1500]})
    assert output.read_bytes() == b"previous"
    assert set(tmp_path.iterdir()) == {source, output}


def test_window_without_video_frames_does_not_pull_in_earlier_gop(tmp_path: Path) -> None:
    source = tmp_path / "capture.mcap"
    output = tmp_path / "episode.mcap"
    _recording(source)
    write_canonical_episode(source, output, start_ns=2900, end_ns=4000)
    with Episode(output) as episode:
        assert not episode.cameras
        assert episode.channel("/events").timestamps.tolist() == [2900]


def test_invalid_selections_fail_before_writing(tmp_path: Path) -> None:
    source = tmp_path / "capture.mcap"
    output = tmp_path / "episode.mcap"
    _recording(source)
    with pytest.raises(ValueError, match="end_ns"):
        write_canonical_episode(source, output, start_ns=100, end_ns=100)
    with pytest.raises(ValueError, match="unknown topics"):
        write_canonical_episode(source, output, topics=["/missing"])
    with pytest.raises(ValueError, match="multiple channels"):
        write_canonical_episode(source, output, topics={"/sense": "/same", "/events": "/same"})
    with pytest.raises(ValueError, match="no source messages"):
        write_canonical_episode(source, output, start_ns=6000)
    assert not output.exists()


def test_parallel_sources_align_before_window_and_preserve_device_values(tmp_path: Path) -> None:
    robot, sensor = tmp_path / "robot.mcap", tmp_path / "sensor.mcap"
    _recording(robot)
    _recording(sensor)
    output = tmp_path / "out.mcap"
    write_canonical_episode(
        sources=[
            McapSource(robot, topics={"/actuator": "/action"}, source_uri="rig/controls.mcap"),
            McapSource(sensor, offset_ns=-500, topics={"/sense": "/obs"}),
        ],
        output=output,
        start_ns=1000,
        end_ns=2501,
    )
    with Episode(output) as episode:
        assert episode.channel("/action").timestamps.tolist() == [1000, 1500]
        assert episode.channel("/obs").timestamps.tolist() == [1000, 1500, 2500]
        assert episode.channel("/obs").to_numpy().tolist() == [[1500], [2000], [3000]]
        sources = json.loads(episode.metadata["sources"])
        assert sources[1]["offset_ns"] == -500
        assert sources[0]["uri"] == "rig/controls.mcap"
        assert sources[1]["uri"] is None
        assert tmp_path.as_uri() not in episode.metadata["sources"]


def test_sequential_sources_keep_gap_and_independent_video(tmp_path: Path) -> None:
    early, late = tmp_path / "early.mcap", tmp_path / "late.mcap"
    _recording(early)
    _recording(late)
    output = tmp_path / "joined.mcap"
    write_canonical_episode(
        sources=[McapSource(late, offset_ns=10000), McapSource(early)], output=output
    )
    with Episode(output) as episode:
        assert episode.channel("/events").timestamps.tolist() == [1700, 2900, 11700, 12900]
        assert episode.cameras == ["/optics/sources/0000", "/optics/sources/0001"]
        assert [episode.channel(topic).timestamps.tolist() for topic in episode.cameras] == [
            [11000, 12000, 14000, 15000],
            [1000, 2000, 4000, 5000],
        ]


def test_multi_input_refuses_ambiguous_overlaps_and_underflow(tmp_path: Path) -> None:
    source = tmp_path / "session.mcap"
    _recording(source)
    output = tmp_path / "out.mcap"
    with pytest.raises(SourceNotConforming, match="overlapping sources"):
        write_canonical_episode(
            sources=[McapSource(source), McapSource(source, offset_ns=10)], output=output
        )
    with pytest.raises(SourceNotConforming, match="aligned timestamp"):
        write_canonical_episode(sources=[McapSource(source, offset_ns=-2000)], output=output)
    assert not output.exists()


def test_source_specific_recording_metadata_stays_with_its_source(tmp_path: Path) -> None:
    sources = []
    for index in (1, 2):
        path = tmp_path / f"{index}.mcap"
        with path.open("wb") as stream:
            writer = Writer(stream)
            writer.start()
            channel = writer.register_channel("/events", "json", 0)
            writer.add_message(channel, 100, b"{}", 90)
            writer.add_metadata("device", {"id": str(index)})
            writer.add_metadata("common", {"unit": "seconds"})
            writer.add_attachment(
                create_time=90, log_time=100, name=str(index), media_type="text/plain", data=b"file"
            )
            writer.finish()
        sources.append(McapSource(path, offset_ns=index * 1000))
    output = tmp_path / "out.mcap"
    write_canonical_episode(sources=sources, output=output)

    with output.open("rb") as stream:
        reader = make_reader(stream)
        assert [(m.log_time, m.publish_time) for _, _, m in reader.iter_messages()] == [
            (1100, 1090),
            (2100, 2090),
        ]
        assert [(a.log_time, a.create_time) for a in reader.iter_attachments()] == [
            (1100, 1090),
            (2100, 2090),
        ]
        metadata = {entry.name: entry.metadata for entry in reader.iter_metadata()}
        assert "device" not in metadata
        assert metadata["common"] == {"unit": "seconds"}
        assert [
            entry["metadata"]["device"]["id"]
            for entry in json.loads(metadata["provenance/v1"]["sources"])
        ] == ["1", "2"]


def test_single_source_shorthand_has_identical_canonical_bytes(tmp_path: Path) -> None:
    source = tmp_path / "session.mcap"
    _recording(source)
    topics = {"/optics": "/camera", "/actuator": "/action"}
    restarts = {"/optics": [4000]}
    for index, (start, end) in enumerate([(1500, 3001), (3001, 6000)]):
        shorthand = tmp_path / f"single-{index}.mcap"
        explicit = tmp_path / f"list-{index}.mcap"
        write_canonical_episode(
            source,
            shorthand,
            topics=topics,
            camera_restarts=restarts,
            start_ns=start,
            end_ns=end,
            source_uri="session.mcap",
        )
        write_canonical_episode(
            sources=[McapSource(source, topics=topics, camera_restarts=restarts)],
            output=explicit,
            start_ns=start,
            end_ns=end,
            source_uri="session.mcap",
        )
        assert shorthand.read_bytes() == explicit.read_bytes()
    assert (tmp_path / "single-0.mcap").read_bytes() != (tmp_path / "single-1.mcap").read_bytes()


def test_batch_overlapping_windows_match_independent_episodes(tmp_path: Path) -> None:
    first, second = tmp_path / "first.mcap", tmp_path / "second.mcap"
    _recording(first)
    _recording(second)
    sources = [
        McapSource(first, topics=["/optics"]),
        McapSource(second, topics=["/sense"], offset_ns=100),
    ]
    selections = [
        EpisodeSelection(tmp_path / "late.mcap", 1500, 5001),
        EpisodeSelection(tmp_path / "early.mcap", 1000, 3000),
    ]
    stamps = write_canonical_episodes(sources, selections)
    assert len(stamps) == len(selections)
    for index, selection in enumerate(selections):
        output = tmp_path / f"one-{index}.mcap"
        assert stamps[index] == write_canonical_episode(
            sources=sources, output=output, start_ns=selection.start_ns, end_ns=selection.end_ns
        )
        assert output.read_bytes() == Path(selection.output).read_bytes()
    with Episode(selections[1].output) as episode:
        assert episode.channel("/sense").timestamps.tolist() == [1100, 1600, 2100]
        assert episode.channel("/optics").timestamps.tolist() == [1000, 2000]


def test_batch_checks_destinations_before_writing_and_preserves_completed_files(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.mcap"
    _recording(source)
    inputs = [McapSource(source)]
    good = EpisodeSelection(tmp_path / "good.mcap")
    bad = EpisodeSelection(tmp_path / "bad.mcap", start_ns=6000)
    with pytest.raises(ValueError, match="duplicate episode output"):
        write_canonical_episodes(inputs, [good, good])
    with pytest.raises(ValueError, match="overwrite an input"):
        write_canonical_episodes(inputs, [good, EpisodeSelection(source)])
    assert not Path(good.output).exists()
    with pytest.raises(SourceNotConforming, match="no source messages"):
        write_canonical_episodes(inputs, [good, bad])
    assert not Path(bad.output).exists()
    with Episode(good.output) as episode:
        assert episode.channel("/events").timestamps.tolist() == [1700, 2900]


def test_simultaneous_camera_streams_keep_separate_decoder_contexts(tmp_path: Path) -> None:
    source = tmp_path / "rig.mcap"
    _recording(source)
    output = tmp_path / "out.mcap"
    write_canonical_episode(
        sources=[
            McapSource(source, topics=["/optics"]),
            McapSource(source, topics=["/optics"], offset_ns=100),
        ],
        output=output,
        start_ns=1500,
        end_ns=3000,
    )
    with Episode(output) as episode:
        assert episode.channel("/optics/sources/0000").timestamps.tolist() == [1000, 2000]
        assert episode.channel("/optics/sources/0001").timestamps.tolist() == [1100, 2100]


def test_batch_rejects_existing_hard_link_aliases_before_publication(tmp_path: Path) -> None:
    source = tmp_path / "input.mcap"
    _recording(source)
    first, second = tmp_path / "first.mcap", tmp_path / "second.mcap"
    first.write_bytes(b"existing")
    second.hardlink_to(first)
    with pytest.raises(ValueError, match="duplicate episode output"):
        write_canonical_episodes(
            [McapSource(source)], [EpisodeSelection(first), EpisodeSelection(second)]
        )
    assert first.read_bytes() == second.read_bytes() == b"existing"


def test_spilling_preserves_canonical_bytes_and_merge_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "input.mcap"
    with source.open("wb") as stream:
        writer = Writer(stream)
        writer.start()
        samples = writer.register_channel("/sense", "raw", 0)
        actions = writer.register_channel("/actuator", "raw", 0)
        writer.add_message(samples, 1000, b"first", 900)
        writer.add_message(samples, 1000, b"second", 800)
        writer.add_message(samples, 2000, b"", 1900)
        writer.add_message(actions, 1000, b"action", 950)
        writer.add_message(actions, 1500, b"next", 1400)
        writer.finish()
    sources = [
        McapSource(source, topics={"/sense": "/z"}),
        McapSource(source, topics={"/actuator": "/a"}),
    ]
    normal = tmp_path / "normal.mcap"
    spilled = tmp_path / "spilled.mcap"
    write_canonical_episode(sources=sources, output=normal)
    monkeypatch.setattr("hflow.transform._PAYLOAD_MEMORY_LIMIT_BYTES", 5)
    write_canonical_episode(sources=sources, output=spilled)
    assert spilled.read_bytes() == normal.read_bytes()
    with spilled.open("rb") as stream:
        messages = [
            (message.log_time, channel.topic, message.publish_time, message.data)
            for _, channel, message in make_reader(stream).iter_messages(log_time_order=False)
        ]
    assert messages == [
        (1000, "/a", 950, b"action"),
        (1000, "/z", 900, b"first"),
        (1000, "/z", 800, b"second"),
        (1500, "/a", 1400, b"next"),
        (2000, "/z", 1900, b""),
    ]
