from pathlib import Path

from hebbian_mcap import GroupedMcapWriter

from hflow.episode import Episode


def test_episode_attachments_round_trip(tmp_path: Path) -> None:
    mcap_path = tmp_path / "test_attachments.mcap"
    attachment_name = "calibration.txt"
    attachment_data = b"calibration data"
    media_type = "text/plain"

    with GroupedMcapWriter(mcap_path) as writer:
        writer.add_attachment(
            attachment_name,
            media_type,
            attachment_data,
        )

    with Episode(mcap_path) as episode:
        (attachment,) = episode.attachments

    assert attachment.name == attachment_name
    assert attachment.data == attachment_data
    assert attachment.media_type == media_type
