"""Numeric views of independently recorded ROS 2 telemetry."""

from pathlib import Path

import numpy as np
from mcap_ros2.writer import Writer

from hflow import Episode

_SEPARATOR = "\n" + "=" * 80 + "\nMSG: "
_COMMON_TYPES = (
    "std_msgs/Header\nbuiltin_interfaces/Time stamp\nstring frame_id",
    "builtin_interfaces/Time\nint32 sec\nuint32 nanosec",
    "geometry_msgs/Quaternion\nfloat64 x\nfloat64 y\nfloat64 z\nfloat64 w",
    "geometry_msgs/Vector3\nfloat64 x\nfloat64 y\nfloat64 z",
)
_IMU = _SEPARATOR.join(
    (
        """std_msgs/Header header
geometry_msgs/Quaternion orientation
float64[9] orientation_covariance
geometry_msgs/Vector3 angular_velocity
float64[9] angular_velocity_covariance
geometry_msgs/Vector3 linear_acceleration
float64[9] linear_acceleration_covariance""",
        *_COMMON_TYPES,
    )
)
_ODOMETRY = _SEPARATOR.join(
    (
        """std_msgs/Header header
string child_frame_id
geometry_msgs/PoseWithCovariance pose
geometry_msgs/TwistWithCovariance twist""",
        *_COMMON_TYPES,
        "geometry_msgs/PoseWithCovariance\ngeometry_msgs/Pose pose\nfloat64[36] covariance",
        "geometry_msgs/Pose\ngeometry_msgs/Point position\ngeometry_msgs/Quaternion orientation",
        "geometry_msgs/Point\nfloat64 x\nfloat64 y\nfloat64 z",
        "geometry_msgs/TwistWithCovariance\ngeometry_msgs/Twist twist\nfloat64[36] covariance",
        "geometry_msgs/Twist\ngeometry_msgs/Vector3 linear\ngeometry_msgs/Vector3 angular",
    )
)


def test_imu_numeric_views_follow_exposed_raw_and_decoded_messages(tmp_path: Path) -> None:
    path = tmp_path / "imu.mcap"
    covariance = np.arange(18, dtype=np.float64).reshape(2, 9)
    with path.open("wb") as stream, Writer(stream) as writer:
        schema = writer.register_msgdef("sensor_msgs/msg/Imu", _IMU)
        for index, acceleration in enumerate([0.5, -1.25]):
            writer.write_message(
                "/imu",
                schema,
                {
                    "linear_acceleration": {"x": acceleration},
                    "orientation_covariance": covariance[index].tolist(),
                },
                log_time=index,
            )

    with Episode(path) as episode:
        channel = episode.channel("/imu")
    np.testing.assert_array_equal(channel.to_numpy("linear_acceleration.x"), [0.5, -1.25])
    np.testing.assert_array_equal(channel.to_numpy("orientation_covariance"), covariance)
    table = channel.to_arrow()
    assert table.column_names == [
        "log_time_ns",
        "orientation_covariance",
        "angular_velocity_covariance",
        "linear_acceleration_covariance",
    ]
    assert table["orientation_covariance"].to_pylist() == covariance.tolist()

    # Numeric reads leave object decoding lazy until a caller accesses messages.
    channel.raw[0] = channel.raw[1]
    assert channel.messages[0].linear_acceleration.x == -1.25
    channel.messages[1].linear_acceleration.x = 4.5
    np.testing.assert_array_equal(channel.to_numpy("linear_acceleration.x"), [-1.25, 4.5])


def test_odometry_numpy_paths_do_not_flatten_arrow_columns(tmp_path: Path) -> None:
    path = tmp_path / "odometry.mcap"
    covariance = list(range(36))
    with path.open("wb") as stream, Writer(stream) as writer:
        schema = writer.register_msgdef("nav_msgs/msg/Odometry", _ODOMETRY)
        writer.write_message(
            "/odom",
            schema,
            {
                "child_frame_id": "base_link",
                "pose": {"pose": {"position": {"x": 2.75}}, "covariance": covariance},
            },
            log_time=10,
        )

    with Episode(path) as episode:
        channel = episode.channel("/odom")
        snapshot = channel.to_arrow()
        assert snapshot.to_pydict() == {
            "log_time_ns": [10],
            "child_frame_id": ["base_link"],
        }
        np.testing.assert_array_equal(channel.to_numpy("pose.pose.position.x"), [2.75])
        np.testing.assert_array_equal(channel.to_numpy("pose.covariance"), [covariance])
        assert channel.to_arrow().equals(snapshot)
        channel.messages[0].child_frame_id = "edited"
        assert channel.to_arrow()["child_frame_id"].to_pylist() == ["edited"]
        assert snapshot["child_frame_id"].to_pylist() == ["base_link"]


def test_nonstandard_imu_respects_nested_field_order(tmp_path: Path) -> None:
    path = tmp_path / "reordered.mcap"
    reordered = _IMU.replace("float64 x\nfloat64 y", "float64 y\nfloat64 x")
    with path.open("wb") as stream, Writer(stream) as writer:
        schema = writer.register_msgdef("sensor_msgs/msg/Imu", reordered)
        writer.write_message(
            "/imu", schema, {"linear_acceleration": {"x": 2.5, "y": -8.0}}, log_time=10
        )

    with Episode(path) as episode:
        np.testing.assert_array_equal(
            episode.channel("/imu").to_numpy("linear_acceleration.x"), [2.5]
        )
