"""Multiple channels per topic are represented by channel id, not published.

MCAP legally allows several channels to share a topic (e.g. a json status
channel and a ros2msg one both on ``/status``). The reader's ``channels()``
accessor and Episode addressing by channel id still represent both. The
transform refuses that source: topic-keyed reads, which the default checks
use, cannot.
"""

import json
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from mcap.stream_reader import CRCValidationError
from mcap.writer import Writer as StockWriter
from reuse_test_helpers import corrupt_first_chunk_crc, corrupt_zstd_chunk_payload
from zstandard import ZstdError

from hflow.episode import Episode
from hflow.format import METADATA_RECORD_EPISODE
from hflow.ingest_ledger import IngestFailureKind, classify_ingest_failure
from hflow.reader import open_reader
from hflow.transform import SourceNotConforming, write_canonical_episode

SHARED_TOPIC = "/status"
BOOL_SCHEMA_NAME = "std_msgs/msg/Bool"
BOOL_SCHEMA_TEXT = b"bool data"
# Little-endian XCDR1 encapsulation header, then the single bool byte.
CDR_ENCAPSULATION_HEADER = b"\x00\x01\x00\x00"

JSON_PAYLOADS = [json.dumps({"ok": True, "index": index}).encode() for index in range(3)]
CDR_PAYLOADS = [CDR_ENCAPSULATION_HEADER + bytes([index % 2]) for index in range(4)]


@pytest.fixture(scope="module")
def dual_channel_source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One topic, two channels: json (schema-less) and ros2msg (CDR)."""
    path = tmp_path_factory.mktemp("multichannel") / "dual.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start(profile="", library="test")
        json_channel_id = writer.register_channel(
            topic=SHARED_TOPIC, message_encoding="json", schema_id=0
        )
        bool_schema_id = writer.register_schema(
            name=BOOL_SCHEMA_NAME, encoding="ros2msg", data=BOOL_SCHEMA_TEXT
        )
        cdr_channel_id = writer.register_channel(
            topic=SHARED_TOPIC, message_encoding="cdr", schema_id=bool_schema_id
        )
        for index, payload in enumerate(JSON_PAYLOADS):
            writer.add_message(
                json_channel_id, log_time=index * 10**9, data=payload, publish_time=index * 10**9
            )
        for index, payload in enumerate(CDR_PAYLOADS):
            log_time = index * 10**9 + 500_000_000  # interleave with the json stream
            writer.add_message(
                cdr_channel_id, log_time=log_time, data=payload, publish_time=log_time
            )
        writer.add_metadata(METADATA_RECORD_EPISODE, {"task": "multichannel-demo"})
        writer.finish()
    return path


def test_reader_channels_exposes_both_and_topics_refuses(dual_channel_source: Path) -> None:
    reader = open_reader(dual_channel_source)
    try:
        infos = reader.channels()
        assert len(infos) == 2
        assert all(channel_id == info.channel_id for channel_id, info in infos.items())
        assert {info.topic for info in infos.values()} == {SHARED_TOPIC}
        by_encoding = {info.message_encoding: info for info in infos.values()}
        assert set(by_encoding) == {"json", "cdr"}
        assert by_encoding["json"].has_schema is False
        assert by_encoding["json"].message_count == len(JSON_PAYLOADS)
        assert by_encoding["cdr"].schema_name == BOOL_SCHEMA_NAME
        assert by_encoding["cdr"].schema_data == BOOL_SCHEMA_TEXT
        assert by_encoding["cdr"].message_count == len(CDR_PAYLOADS)
        with pytest.raises(ValueError, match=f"multiple channels for topic '{SHARED_TOPIC}'"):
            reader.topics()
    finally:
        reader.close()


def test_reader_batches_are_per_channel_and_filterable(dual_channel_source: Path) -> None:
    reader = open_reader(dual_channel_source)
    try:
        infos = reader.channels()
        by_encoding = {info.message_encoding: info for info in infos.values()}

        batches = list(reader.iter_batches())
        assert {batch.channel_id for batch in batches} == set(infos)
        for batch in batches:
            assert batch.topic == SHARED_TOPIC
        data_by_channel_id: dict[int, list[bytes]] = {}
        for batch in batches:
            data_by_channel_id.setdefault(batch.channel_id, []).extend(batch.data)
        assert data_by_channel_id[by_encoding["json"].channel_id] == JSON_PAYLOADS
        assert data_by_channel_id[by_encoding["cdr"].channel_id] == CDR_PAYLOADS

        cdr_only = list(reader.iter_batches(channel_ids=[by_encoding["cdr"].channel_id]))
        assert {batch.channel_id for batch in cdr_only} == {by_encoding["cdr"].channel_id}
        assert [payload for batch in cdr_only for payload in batch.data] == CDR_PAYLOADS
    finally:
        reader.close()


def test_episode_addresses_channels_by_id(dual_channel_source: Path) -> None:
    with Episode(dual_channel_source) as episode:
        assert len(episode.channels) == 2
        by_encoding = {info.message_encoding: info for info in episode.channels.values()}

        with pytest.raises(ValueError, match=r"has 2 channels \(ids"):
            episode.channel(SHARED_TOPIC)

        json_channel = episode.channel(by_encoding["json"].channel_id)
        assert json_channel.channel_id == by_encoding["json"].channel_id
        assert json_channel.topic == SHARED_TOPIC
        assert json_channel.messages == [json.loads(payload) for payload in JSON_PAYLOADS]

        cdr_channel = episode.channel(by_encoding["cdr"].channel_id)
        assert cdr_channel.raw == CDR_PAYLOADS
        assert [message.data for message in cdr_channel.messages] == [
            bool(payload[-1]) for payload in CDR_PAYLOADS
        ]


def _write_two_topic_mcap(
    path: Path, *, indexed: bool = True, statistics: bool = True
) -> tuple[int, int]:
    """Write the camera first so its chunk can be damaged independently."""
    with path.open("wb") as stream:
        writer = StockWriter(
            stream,
            chunk_size=1,
            use_chunking=indexed,
            use_statistics=statistics,
            use_summary_offsets=indexed,
            repeat_channels=indexed,
            repeat_schemas=indexed,
        )
        writer.start()
        camera = writer.register_channel("/camera", "json", 0)
        target = writer.register_channel("/target", "json", 0)
        writer.add_message(camera, log_time=1, data=b"42", publish_time=1)
        writer.add_message(target, log_time=11, data=b"1", publish_time=7)
        writer.add_message(target, log_time=10, data=b"0", publish_time=9)
        writer.add_message(target, log_time=11, data=b"2", publish_time=6)
        writer.finish()
    return target, camera


def test_channel_selection_skips_an_unrelated_damaged_chunk(tmp_path: Path) -> None:
    path = tmp_path / "damaged-camera.mcap"
    target_id, camera_id = _write_two_topic_mcap(path)
    corrupt_zstd_chunk_payload(path)

    with Episode(path) as episode:
        target = episode.channel("/target")
        assert target.raw == [b"0", b"1", b"2"]
        assert target.timestamps.tolist() == [10, 11, 11]
        assert target.publish_times.tolist() == [9, 7, 6]

        batches = episode.iter_decoded_batches(channel_ids=[target_id, 9999])
        assert [message for batch in batches for message in batch.messages] == [0, 1, 2]
        with pytest.raises((ValueError, ZstdError), match=r"(?i)zstd|frame|decompress"):
            episode.channel(camera_id)


def test_empty_or_disjoint_filters_leave_damaged_chunks_unread(tmp_path: Path) -> None:
    path = tmp_path / "empty-selection.mcap"
    _, camera_id = _write_two_topic_mcap(path)
    corrupt_zstd_chunk_payload(path)

    with closing(open_reader(path)) as reader:
        assert list(reader.iter_batches(channel_ids=[])) == []
        assert list(reader.iter_batches(topics=[])) == []
        assert list(reader.iter_batches(channel_ids=[9999])) == []
        assert list(reader.iter_batches(topics=["/target"], channel_ids=[camera_id])) == []


@pytest.mark.parametrize("statistics", [False, True])
def test_channel_selection_without_repeated_channels(tmp_path: Path, statistics: bool) -> None:
    path = tmp_path / "unindexed.mcap"
    target_id, _ = _write_two_topic_mcap(path, indexed=False, statistics=statistics)

    with closing(open_reader(path)) as reader:
        if statistics:
            assert reader.channels() == {}
        else:
            with pytest.raises(ValueError, match="no MCAP summary section"):
                reader.channels()
        batches = list(reader.iter_batches(channel_ids=[target_id]))
        assert [(batch.topic, batch.channel_id, batch.data) for batch in batches] == [
            ("/target", target_id, [b"0", b"1", b"2"])
        ]
        assert list(reader.iter_batches(channel_ids=[9999])) == []


def test_chunk_crc_validation_is_opt_in(tmp_path: Path) -> None:
    path = tmp_path / "bad-crc.mcap"
    _, camera_id = _write_two_topic_mcap(path)
    corrupt_first_chunk_crc(path)

    with closing(open_reader(path)) as reader:
        assert [batch.data for batch in reader.iter_batches(channel_ids=[camera_id])] == [[b"42"]]
    with (
        closing(open_reader(path, validate_crcs=True)) as reader,
        pytest.raises(CRCValidationError),
    ):
        list(reader.iter_batches(channel_ids=[camera_id]))


def test_batch_windows_include_start_and_exclude_end(tmp_path: Path) -> None:
    path = tmp_path / "bounds.mcap"
    _write_two_topic_mcap(path)
    with closing(open_reader(path)) as reader:
        assert [batch.data for batch in reader.iter_batches(start_ns=10, end_ns=11)] == [[b"0"]]
        assert list(reader.iter_batches(start_ns=11, end_ns=11)) == []
        wide = reader.iter_batches(topics=["/target"], start_ns=-1, end_ns=2**64)
        assert [batch.data for batch in wide] == [[b"0", b"1", b"2"]]


@pytest.mark.parametrize(
    ("messages", "size", "expected"),
    [
        (-1, 100, [[b"0"], [b"1"], [b"2"]]),
        (100, -1, [[b"0"], [b"1"], [b"2"]]),
        (100, 2, [[b"0", b"1"], [b"2"]]),
    ],
)
def test_batch_limits_flush_after_adding_the_message(
    tmp_path: Path, messages: int, size: int, expected: list[list[bytes]]
) -> None:
    path = tmp_path / "limits.mcap"
    _write_two_topic_mcap(path)
    with closing(open_reader(path)) as reader:
        batches = reader.iter_batches(
            topics=["/target"], batch_max_messages=messages, batch_max_bytes=size
        )
        assert [batch.data for batch in batches] == expected


@pytest.mark.parametrize(("log_time", "publish_time"), [(2**63, 1), (1, 2**63)])
def test_timestamps_outside_signed_nanoseconds_never_wrap(
    tmp_path: Path, log_time: int, publish_time: int
) -> None:
    path = tmp_path / "overflow.mcap"
    with path.open("wb") as stream:
        writer = StockWriter(stream)
        writer.start()
        channel_id = writer.register_channel("/target", "json", 0)
        writer.add_message(channel_id, log_time, b"0", publish_time)
        writer.finish()
    with closing(open_reader(path)) as reader, pytest.raises(OverflowError):
        list(reader.iter_batches())


def test_episode_streams_several_decoded_channels_in_bounded_batches(
    dual_channel_source: Path,
) -> None:
    with Episode(dual_channel_source) as episode:
        decoded_batches = list(episode.iter_decoded_batches(batch_max_messages=2))
        channel_info_by_encoding = {
            channel_info.message_encoding: channel_info
            for channel_info in episode.channels.values()
        }

    decoded_messages_by_channel_id: dict[int, list[Any]] = {}
    log_times_by_channel_id: dict[int, list[int]] = {}
    for decoded_batch in decoded_batches:
        assert len(decoded_batch) <= 2
        decoded_messages_by_channel_id.setdefault(decoded_batch.channel_id, []).extend(
            decoded_batch.messages
        )
        log_times_by_channel_id.setdefault(decoded_batch.channel_id, []).extend(
            decoded_batch.log_times.tolist()
        )

    json_channel_id = channel_info_by_encoding["json"].channel_id
    cdr_channel_id = channel_info_by_encoding["cdr"].channel_id
    assert decoded_messages_by_channel_id[json_channel_id] == [
        json.loads(payload) for payload in JSON_PAYLOADS
    ]
    assert [message.data for message in decoded_messages_by_channel_id[cdr_channel_id]] == [
        bool(payload[-1]) for payload in CDR_PAYLOADS
    ]
    assert log_times_by_channel_id[json_channel_id] == [0, 10**9, 2 * 10**9]
    assert log_times_by_channel_id[cdr_channel_id] == [
        500_000_000,
        1_500_000_000,
        2_500_000_000,
        3_500_000_000,
    ]


def test_episode_unknown_keys_raise_helpfully(dual_channel_source: Path) -> None:
    with Episode(dual_channel_source) as episode:
        with pytest.raises(KeyError, match="not in episode"):
            episode.channel("/nonexistent")
        with pytest.raises(KeyError, match="channel id 9999 not in episode"):
            episode.channel(9999)


def test_transform_refuses_multiple_channels_on_one_topic(
    dual_channel_source: Path, tmp_path: Path
) -> None:
    """Two channels on one topic used to be published, then crash the default
    checks as an infrastructure failure. The transform now refuses before
    writing, and ingest classifies that as the source (#597)."""
    output = tmp_path / "dual.canonical.mcap"
    with pytest.raises(
        SourceNotConforming, match=f"multiple channels for topic '{SHARED_TOPIC}'"
    ) as raised:
        write_canonical_episode(dual_channel_source, output)

    message = str(raised.value)
    assert "channel ids" in message
    assert "topic-keyed reads cannot represent them" in message
    assert classify_ingest_failure(raised.value) == IngestFailureKind.SOURCE_UNSUPPORTED
    assert not output.exists()
