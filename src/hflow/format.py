"""Wire identifiers and layout defaults for the convention in docs/FORMAT.md.

Breaking changes to a record require a new version suffix.
"""

from enum import StrEnum

EPISODE_FORMAT_VERSION = "1"
METADATA_RECORD_EPISODE = "episode/v1"
METADATA_RECORD_PROVENANCE = "provenance/v1"
DERIVED_SCHEMA_NAME = "derived/v1"
CATALOG_FORMAT_VERSION = "1"

# Keep release numbers out of content-addressed episode bytes.
CANONICAL_LIBRARY_IDENTIFIER = "hflow"

# Bump when grid or selection semantics change for derived channels.
RESAMPLE_POLICY_VERSION: str = "2"

EPISODE_KEY_ROBOT_SOFTWARE_VERSION = "robot_software_version"
PROVENANCE_KEY_SCHEMA_VERSION = "schema_version"
PROVENANCE_KEY_PIPELINE_VERSION = "pipeline_version"
PROVENANCE_KEY_RESAMPLE_POLICY_VERSION = "resample_policy_version"
PROVENANCE_KEY_DERIVED_PREFIX = "derived/"
PROVENANCE_KEY_TOPIC_GROUP_PREFIX = "group/"
PROVENANCE_KEY_CHUNK_TARGET_PREFIX = "chunk-target/"
# Pass-through video has its own cadence independent of the configured encoder.
PROVENANCE_KEY_OBSERVED_KEYFRAME_INTERVAL_PREFIX = "keyframe-interval/"
FFMPEG_VERSION_NOT_USED = "not-used"

NANOSECONDS_PER_SECOND = 1_000_000_000

DEFAULT_CAMERA_GROUP = "cameras"
DEFAULT_STATE_GROUP = "state"
DEFAULT_BULK_GROUP = "bulk"
BULK_MESSAGE_BYTES = 16_384

CANONICAL_VIDEO_SCHEMA_NAME = "foxglove.CompressedVideo"
PASSTHROUGH_VIDEO_SCHEMA_NAMES = frozenset(
    {CANONICAL_VIDEO_SCHEMA_NAME, "foxglove_msgs/msg/CompressedVideo"}
)
TRANSCODABLE_IMAGE_SCHEMAS = frozenset(
    {"sensor_msgs/msg/CompressedImage", "foxglove.CompressedImage"}
)
RAW_IMAGE_SCHEMAS = frozenset({"sensor_msgs/msg/Image", "foxglove.RawImage"})
CAMERA_SCHEMA_NAMES = (
    PASSTHROUGH_VIDEO_SCHEMA_NAMES | TRANSCODABLE_IMAGE_SCHEMAS | RAW_IMAGE_SCHEMAS
)


class GopPreset(StrEnum):
    """Short sparse windows for VLA training, long contiguous sequences for world models."""

    VLA = "vla"
    WORLD_MODEL = "world_model"


GOP_SECONDS: dict[GopPreset, float] = {
    GopPreset.VLA: 1.0,
    GopPreset.WORLD_MODEL: 6.0,
}

# Chunk sizing uses the expected read duration independently of the
# encoder's keyframe interval. The layout benchmark measures 1 s windows.
READ_WINDOW_SECONDS: dict[GopPreset, float] = {
    GopPreset.VLA: 1.0,
    GopPreset.WORLD_MODEL: 6.0,
}

DEFAULT_CHUNK_SIZE_BYTES = 800_000
MINIMUM_DERIVED_CHUNK_SIZE_BYTES = DEFAULT_CHUNK_SIZE_BYTES
MAXIMUM_DERIVED_CHUNK_SIZE_BYTES = 8_000_000


def derived_chunk_size_bytes(group_bytes_per_second: float, read_window_seconds: float) -> int:
    """The chunk target for a group written at ``group_bytes_per_second``.

    A read covering ``W`` seconds of a group written at rate ``R`` with chunk
    target ``C`` costs about ``1 + R*W/C`` fetches (the chunks its payload
    fills, plus the partial chunk it starts inside) and about ``C + R*W``
    bytes. Neither is minimized alone: fetches fall forever as ``C`` grows,
    bytes fall forever as ``C`` shrinks. Writing ``x = C/(R*W)``, their product
    is ``R*W*(2 + x + 1/x)``, which is minimized exactly at ``x = 1``. So the
    balance point is ``C = R*W``: two fetches per group per window, for twice
    the bytes the window actually needs.

    The target is in UNCOMPRESSED bytes, because that is what the writer
    accumulates before it compresses. The quantity a reader ultimately pays is
    compressed, so a group that compresses well fetches proportionally less
    than this predicts; the ratio is the same for every candidate target, so
    it moves the absolute numbers and not the choice between them.
    """
    balanced_target = group_bytes_per_second * read_window_seconds
    return int(
        min(
            MAXIMUM_DERIVED_CHUNK_SIZE_BYTES,
            max(MINIMUM_DERIVED_CHUNK_SIZE_BYTES, balanced_target),
        )
    )
