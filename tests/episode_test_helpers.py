"""Synthetic episodes and channel fixtures for reader and pipeline tests."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from foxglove_schemas_protobuf.LaserScan_pb2 import LaserScan

from hflow.episode import ChannelData
from hflow.reader import TopicInfo
from hflow.testing import SyntheticEpisodeSpec, synthesize_episode
from hflow.transform import TransformConfig, write_canonical_episode


def synthesize_canonical_episode(
    directory: Path,
    spec: SyntheticEpisodeSpec,
    *,
    config: TransformConfig | None = None,
    stem: str = "episode",
) -> Path:
    """Synthesize ``spec`` as ``<stem>.mcap`` in ``directory`` and canonicalize it.

    Returns the canonical path, ``<stem>.canonical.mcap`` beside the source.
    ``config=None`` means the default :class:`TransformConfig`.
    """
    source = synthesize_episode(directory / f"{stem}.mcap", spec)
    canonical = directory / f"{stem}.canonical.mcap"
    write_canonical_episode(source, canonical, config)
    return canonical


def json_channel(
    topic: str,
    messages: list[dict[str, object]],
    *,
    log_times: list[int] | None = None,
    decoder: Callable[[bytes], object] | None = None,
) -> ChannelData:
    raw_payloads = [json.dumps(message).encode() for message in messages]
    info = TopicInfo(
        topic=topic,
        channel_id=1,
        schema_name="test_schema",
        schema_encoding="jsonschema",
        message_encoding="json",
        message_count=len(raw_payloads),
        schema_data=b"{}",
    )
    times = np.asarray(log_times if log_times is not None else range(len(messages)), dtype=np.int64)
    return ChannelData(
        topic=topic,
        channel_id=1,
        info=info,
        log_times=times,
        publish_times=times.copy(),
        raw=raw_payloads,
        decoder=decoder or (lambda payload: json.loads(payload.decode())),
    )


def laser_scan_channel(topic: str, messages: list[LaserScan]) -> ChannelData:
    from foxglove_schemas_protobuf.LaserScan_pb2 import LaserScan

    raw_payloads = [message.SerializeToString() for message in messages]
    info = TopicInfo(
        topic=topic,
        channel_id=1,
        schema_name="foxglove.LaserScan",
        schema_encoding="protobuf",
        message_encoding="protobuf",
        message_count=len(raw_payloads),
        schema_data=b"",
    )
    times = np.arange(len(messages), dtype=np.int64)
    return ChannelData(
        topic=topic,
        channel_id=1,
        info=info,
        log_times=times,
        publish_times=times.copy(),
        raw=raw_payloads,
        decoder=LaserScan.FromString,
    )
