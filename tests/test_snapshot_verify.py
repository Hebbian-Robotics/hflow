"""Verify portable snapshots and distinguish delivery damage from malformed receipts."""

import copy
import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

import pytest
from catalog_test_helpers import append_snapshot_episode

import hflow
from hflow.catalog import Catalog
from hflow.cli import main as cli_main
from hflow.snapshot import verify_dataset_snapshot


def _export_two_episode_snapshot(tmp_path: Path, media_mode: str) -> tuple[Path, dict]:
    catalog = Catalog(tmp_path / "catalog")
    selected_episode_id, _ = append_snapshot_episode(
        catalog, tmp_path, name="fold-shirt", score=0.75, with_media=(media_mode == "copy")
    )
    append_snapshot_episode(catalog, tmp_path, name="pour-water", score=0.25, with_media=False)
    manifest = tmp_path / "manifest.parquet"
    hflow.curate(
        catalog.location,
        f"SELECT episode_id FROM episodes WHERE episode_id = '{selected_episode_id}'",
        output=manifest,
    )
    output_directory = tmp_path / "dataset-snapshot"
    hflow.export_dataset_snapshot(
        catalog.location, output_directory, manifest=manifest, media_mode=media_mode
    )
    marker = json.loads((output_directory / "format.json").read_text())
    return output_directory, marker


ExportedSnapshotCopier = Callable[[Path, str], tuple[Path, dict]]


@pytest.fixture(scope="module")
def exported_snapshot_templates(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, tuple[Path, dict]]:
    """One real export per media mode, built once and never handed out.

    Tests damage their delivery, so each one gets a copy (see
    ``exported_snapshot``). Tests about which root verify reads, and the
    read-only test that also watches the catalog, export fresh instead: a
    surviving template would mask a read outside the handed root.
    """
    return {
        media_mode: _export_two_episode_snapshot(
            tmp_path_factory.mktemp(f"snapshot-template-{media_mode}"), media_mode
        )
        for media_mode in ("references", "copy")
    }


@pytest.fixture
def exported_snapshot(
    exported_snapshot_templates: dict[str, tuple[Path, dict]],
) -> ExportedSnapshotCopier:
    """Copy the module's export for ``media_mode`` under ``destination_root``."""

    def copy_exported_snapshot(destination_root: Path, media_mode: str) -> tuple[Path, dict]:
        template_directory, marker = exported_snapshot_templates[media_mode]
        output_directory = destination_root / "dataset-snapshot"
        shutil.copytree(template_directory, output_directory)
        return output_directory, copy.deepcopy(marker)

    return copy_exported_snapshot


def _flip_middle_byte(path: Path) -> None:
    """Same length, different content: a damage only the hash can see."""
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))


def _edit_marker[EditResult](
    output_directory: Path, edit: Callable[[dict[str, Any]], EditResult]
) -> EditResult:
    """Apply ``edit`` to format.json in place and rewrite it as hflow does."""
    marker_path = output_directory / "format.json"
    marker = json.loads(marker_path.read_text())
    edit_result = edit(marker)
    marker_path.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")
    return edit_result


def _rewrite_format_without_integrity(output_directory: Path) -> None:
    marker_path = output_directory / "format.json"
    marker = json.loads(marker_path.read_text())
    marker.pop("integrity", None)
    marker_path.write_text(json.dumps(marker, indent=2))


def test_missing_file_reports_missing_alone(
    tmp_path: Path, exported_snapshot: ExportedSnapshotCopier
) -> None:
    output_directory, marker = exported_snapshot(tmp_path, "references")
    missing_file = marker["integrity"]["tables"]["measurements"]["path"]
    (output_directory / missing_file).unlink()
    report = verify_dataset_snapshot(output_directory)
    assert not report.ok
    assert [(finding.uri, finding.reason) for finding in report.findings] == [
        (missing_file, "missing")
    ]


def test_removed_receipt_entry_and_file_raise_inventory_mismatch(
    tmp_path: Path, exported_snapshot: ExportedSnapshotCopier
) -> None:
    def strip_measurements(output_directory: Path) -> None:
        entry = _edit_marker(
            output_directory, lambda marker: marker["integrity"]["tables"].pop("measurements")
        )
        (output_directory / entry["path"]).unlink()

    output_directory, _ = exported_snapshot(tmp_path, "references")
    strip_measurements(output_directory)

    with pytest.raises(ValueError, match="content_id"):
        verify_dataset_snapshot(output_directory)

    assert cli_main(["verify", "snapshot", str(output_directory)]) == 2


@pytest.mark.parametrize(
    ("replacement", "label"),
    [(None, "absent"), ("", "empty"), (0, "not-a-string"), ([], "wrong-type")],
    ids=["absent", "empty", "not-a-string", "wrong-type"],
)
def test_receipt_without_a_usable_content_id_is_refused(
    tmp_path: Path, exported_snapshot: ExportedSnapshotCopier, replacement: object, label: str
) -> None:
    output_directory, _ = exported_snapshot(tmp_path, "references")

    def replace_content_id(marker: dict[str, Any]) -> None:
        if replacement is None:
            marker["integrity"].pop("content_id")
        else:
            marker["integrity"]["content_id"] = replacement

    _edit_marker(output_directory, replace_content_id)

    with pytest.raises(ValueError, match="no usable content_id"):
        verify_dataset_snapshot(output_directory)

    assert cli_main(["verify", "snapshot", str(output_directory)]) == 2, label


@pytest.mark.parametrize(
    ("field", "replacement", "match"),
    [
        ("tables", None, r"integrity\.tables must be a JSON object"),
        ("tables", [], r"integrity\.tables must be a JSON object"),
        ("assets", None, r"integrity\.assets must be a JSON array"),
        ("assets", {}, r"integrity\.assets must be a JSON array"),
    ],
    ids=["tables-null", "tables-array", "assets-null", "assets-object"],
)
def test_null_or_wrong_type_integrity_containers_are_refused_at_the_boundary(
    tmp_path: Path,
    exported_snapshot: ExportedSnapshotCopier,
    field: str,
    replacement: object,
    match: str,
) -> None:
    output_directory, _ = exported_snapshot(tmp_path, "references")
    _edit_marker(
        output_directory, lambda marker: marker["integrity"].__setitem__(field, replacement)
    )

    with pytest.raises(ValueError, match=match):
        verify_dataset_snapshot(output_directory)

    assert cli_main(["verify", "snapshot", str(output_directory)]) == 2


@pytest.mark.parametrize(
    "replacement",
    [None, [], "not-a-receipt", 1],
    ids=["null", "array", "string", "number"],
)
def test_present_non_object_integrity_is_refused_not_reported_as_pre_401(
    tmp_path: Path, exported_snapshot: ExportedSnapshotCopier, replacement: object
) -> None:
    output_directory, _ = exported_snapshot(tmp_path, "references")
    _edit_marker(output_directory, lambda marker: marker.__setitem__("integrity", replacement))

    with pytest.raises(ValueError, match="integrity must be a JSON object"):
        verify_dataset_snapshot(output_directory)

    assert cli_main(["verify", "snapshot", str(output_directory)]) == 2


@pytest.mark.parametrize(
    "replacement",
    [None, [], "not-a-marker", 1],
    ids=["null", "array", "string", "number"],
)
def test_non_object_format_marker_is_refused_without_a_traceback(
    tmp_path: Path,
    exported_snapshot: ExportedSnapshotCopier,
    replacement: object,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A valid JSON value still needs to be an object before field access."""
    output_directory, _ = exported_snapshot(tmp_path, "references")
    (output_directory / "format.json").write_text(json.dumps(replacement))

    with pytest.raises(ValueError, match=r"format\.json must be a JSON object"):
        verify_dataset_snapshot(output_directory)

    assert cli_main(["verify", "snapshot", str(output_directory)]) == 2
    captured = capsys.readouterr()
    assert "verify snapshot: format.json must be a JSON object" in captured.err
    assert "Traceback" not in captured.err


def test_truncated_file_reports_size_mismatch_and_skips_the_hash(
    tmp_path: Path, exported_snapshot: ExportedSnapshotCopier, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Size is the cheap pre-filter: a truncated file is reported by size
    alone without spending the hash read."""
    output_directory, marker = exported_snapshot(tmp_path, "references")
    truncated_uri = marker["integrity"]["tables"]["measurements"]["path"]
    table_path = output_directory / truncated_uri
    original = table_path.read_bytes()
    table_path.write_bytes(original[: len(original) // 2])

    open_file = Path.open

    def open_unless_truncated(path: Path, *args: Any, **kwargs: Any) -> IO[Any]:
        if path == table_path:
            raise PermissionError("truncated table should be identified by size alone")
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_unless_truncated)
    report = verify_dataset_snapshot(output_directory)

    assert not report.ok
    assert [(finding.uri, finding.reason) for finding in report.findings] == [
        (truncated_uri, "size-mismatch")
    ]


def test_copied_asset_damage_is_reported(
    tmp_path: Path, exported_snapshot: ExportedSnapshotCopier
) -> None:
    """Copy mode stores media inside the snapshot; the receipt covers it."""
    output_directory, marker = exported_snapshot(tmp_path, "copy")
    assert marker["integrity"]["assets"], "fixture must include copied assets"
    asset_uri = marker["integrity"]["assets"][0]["path"]
    asset_path = output_directory / asset_uri
    _flip_middle_byte(asset_path)

    report = verify_dataset_snapshot(output_directory)

    assert not report.ok
    damaged = [f for f in report.findings if f.uri == asset_uri]
    assert damaged
    assert damaged[0].reason == "content-id-mismatch"


def test_pre_401_format_json_is_unverifiable_not_corrupt(
    tmp_path: Path, exported_snapshot: ExportedSnapshotCopier
) -> None:
    """A valid v1 snapshot without an integrity receipt is unverifiable, not
    corrupt: the finding says no_receipt and nothing raises."""
    output_directory, _ = exported_snapshot(tmp_path, "references")
    _rewrite_format_without_integrity(output_directory)

    report = verify_dataset_snapshot(output_directory)

    assert not report.ok
    assert [f.reason for f in report.findings] == ["no-receipt"]


def test_foreign_marker_is_refused_at_the_boundary(tmp_path: Path) -> None:
    """#472: a directory the exporter would refuse cannot be certified. A
    marker with an integrity-shaped key but no format identity never reaches
    the receipt logic; verify raises and the CLI maps to exit 2."""
    foreign = tmp_path / "some-other-tools-output"
    foreign.mkdir()
    payload = b"not-a-hflow-snapshot-at-all"
    (foreign / "data.parquet").write_bytes(payload)
    (foreign / "format.json").write_text(
        json.dumps(
            {
                "producer": "not-hflow",
                "integrity": {
                    "tables": {
                        "data": {
                            "path": "data.parquet",
                            "size_bytes": len(payload),
                            "sha256": hashlib.sha256(payload).hexdigest(),
                        }
                    }
                },
            }
        )
    )

    with pytest.raises(ValueError, match="not a 'hflow-dataset-snapshot'"):
        verify_dataset_snapshot(foreign)

    assert cli_main(["verify", "snapshot", str(foreign)]) == 2


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        pytest.param("format_version", "2", "format_version '2'", id="future-version"),
        pytest.param("format_version", 1, "JSON number 1 is refused", id="numeric-version"),
        pytest.param(
            "format",
            "someone-elses-dataset-snapshot",
            "someone-elses-dataset-snapshot",
            id="foreign-format-name",
        ),
    ],
)
def test_a_marker_that_is_not_our_format_version_1_is_refused(
    tmp_path: Path, exported_snapshot: ExportedSnapshotCopier, field: str, value: object, match: str
) -> None:
    output_directory, _ = exported_snapshot(tmp_path, "references")
    _edit_marker(output_directory, lambda marker: marker.__setitem__(field, value))

    with pytest.raises(ValueError, match=match):
        verify_dataset_snapshot(output_directory)
    assert cli_main(["verify", "snapshot", str(output_directory)]) == 2


def test_extra_files_under_assets_are_ignored(
    tmp_path: Path, exported_snapshot: ExportedSnapshotCopier
) -> None:
    """Files the receipt does not name produce no finding and no warning:
    unlisted extras are outside the receipt's contract."""
    output_directory, _ = exported_snapshot(tmp_path, "copy")
    (output_directory / "assets" / "unlisted-extra.bin").write_bytes(b"extra bytes")

    report = verify_dataset_snapshot(output_directory)

    assert report.ok
    assert report.findings == []


def test_partial_transfer_reports_every_mismatch_in_one_report(
    tmp_path: Path, exported_snapshot: ExportedSnapshotCopier
) -> None:
    """A partial transfer usually damages more than one file: the report
    carries every mismatch in one list instead of raising on the first."""
    output_directory, marker = exported_snapshot(tmp_path, "references")
    samples_path = output_directory / marker["integrity"]["tables"]["samples"]["path"]
    _flip_middle_byte(samples_path)
    (output_directory / marker["integrity"]["tables"]["tags"]["path"]).unlink()

    report = verify_dataset_snapshot(output_directory)

    assert not report.ok
    reasons = sorted(f.reason for f in report.findings)
    assert reasons == ["content-id-mismatch", "missing"]


def test_verify_snapshot_cli_exit_codes(
    tmp_path: Path, exported_snapshot: ExportedSnapshotCopier
) -> None:
    """0 clean, 1 damaged, 3 unverifiable, 2 unreadable -- through the CLI."""
    output_directory, _ = exported_snapshot(tmp_path, "references")
    argv = ["verify", "snapshot", str(output_directory)]
    assert cli_main(argv) == 0

    marker_path = output_directory / "format.json"
    marker = json.loads(marker_path.read_text())
    table_path = output_directory / marker["integrity"]["tables"]["samples"]["path"]
    _flip_middle_byte(table_path)
    assert cli_main(argv) == 1

    _rewrite_format_without_integrity(output_directory)
    assert cli_main(argv) == 3

    marker_path.write_bytes(b"")
    assert cli_main(argv) == 2

    marker_path.write_bytes(b"\x00\xff\xfe\x01garbage")
    assert cli_main(argv) == 2

    missing_root = str(tmp_path / "does-not-exist")
    assert cli_main(["verify", "snapshot", missing_root]) == 2


def test_verify_is_read_only_against_the_delivery(tmp_path: Path) -> None:
    """verify must not rewrite format.json, the manifest, the table files,
    or the catalog. A re-read after a verify run must return byte-identical
    contents and unchanged mtimes."""
    output_directory, _ = _export_two_episode_snapshot(tmp_path, "references")
    catalog_path = tmp_path / "catalog"

    def snapshot_everything() -> dict[Path, tuple[bytes, float]]:
        snapshot: dict[Path, tuple[bytes, float]] = {}
        for path in [*output_directory.rglob("*"), *catalog_path.rglob("*")]:
            if path.is_file():
                stat = path.stat()
                snapshot[path] = (path.read_bytes(), stat.st_mtime)
        return snapshot

    before = snapshot_everything()
    report = verify_dataset_snapshot(output_directory)
    after = snapshot_everything()

    assert report.ok
    assert before == after, "verify rewrote at least one file under the delivery or catalog"


def test_verification_reads_only_the_delivered_copy(tmp_path: Path) -> None:
    original, marker = _export_two_episode_snapshot(tmp_path, "references")
    delivery = tmp_path / "delivery"
    shutil.copytree(original, delivery)
    table_uri = marker["integrity"]["tables"]["samples"]["path"]
    _flip_middle_byte(delivery / table_uri)
    assert verify_dataset_snapshot(original).ok
    assert not verify_dataset_snapshot(delivery).ok

    shutil.rmtree(original)
    damaged = verify_dataset_snapshot(delivery)
    assert not damaged.ok
    assert [(finding.uri, finding.reason) for finding in damaged.findings] == [
        (table_uri, "content-id-mismatch")
    ]
    assert damaged.findings[0].detail

    _flip_middle_byte(delivery / table_uri)
    restored = verify_dataset_snapshot(delivery)
    assert restored.ok
    assert restored.findings == []


_KNOWN_RECEIPT_ENTRIES: list[dict[str, str | int]] = [
    {
        "path": "samples.parquet",
        "size_bytes": 164981,
        "sha256": "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90",
    },
    {
        "path": "measurements.parquet",
        "size_bytes": 5223,
        "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    },
    {
        "path": "assets/wrist_cam/frame_0000000001.jpg",
        "size_bytes": 20481,
        "sha256": "4444444444444444444444444444444444444444444444444444444444444444",
    },
]

# The digest over these exact entries, serialized the way the exporter has
# always done it (sorted by path, keys sorted, compact separators). If this
# value changes, every snapshot ever exported fails verification.
_GOLDEN_INVENTORY_CONTENT_ID = "b4cd6b846051175bbf1c57e5f5fcd5edee479b5cf2afd8294335c071561217bf"


def test_v1_inventory_accepts_extra_metadata_without_changing_its_digest(tmp_path: Path) -> None:
    samples, measurements, asset = _KNOWN_RECEIPT_ENTRIES
    marker = {
        "format": "hflow-dataset-snapshot",
        "format_version": "1",
        "integrity": {
            "tables": {
                "samples": {**samples, "note": "additional metadata"},
                "measurements": measurements,
            },
            "assets": [asset],
            "content_id": _GOLDEN_INVENTORY_CONTENT_ID,
        },
    }
    (tmp_path / "format.json").write_text(json.dumps(marker))
    report = verify_dataset_snapshot(tmp_path)
    assert {(finding.uri, finding.reason) for finding in report.findings} == {
        (entry["path"], "missing") for entry in _KNOWN_RECEIPT_ENTRIES
    }


def test_receipt_entry_with_numeric_sha256_is_refused_at_the_boundary(
    tmp_path: Path, exported_snapshot: ExportedSnapshotCopier
) -> None:
    directory, marker = exported_snapshot(tmp_path, "references")
    marker["integrity"]["tables"]["samples"]["sha256"] = 123
    (directory / "format.json").write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="sha256"):
        verify_dataset_snapshot(directory)


def _hand_built_snapshot_with_receipt_path(
    snap: Path, *, receipt_path: str, payload: bytes = b"secret-bytes"
) -> None:
    """Minimal identity+integrity marker whose single receipt uses ``receipt_path``.

    ``content_id`` matches that one-entry inventory so the deleted-member gate
    is not the thing that fires; the path containment check is.
    """
    from hflow.snapshot import (
        DATASET_SNAPSHOT_FORMAT_NAME,
        DATASET_SNAPSHOT_FORMAT_VERSION,
        FileIntegrityRecord,
        _inventory_content_id,
    )

    digest = hashlib.sha256(payload).hexdigest()
    record = FileIntegrityRecord(path=receipt_path, size_bytes=len(payload), sha256=digest)
    marker = {
        "format": DATASET_SNAPSHOT_FORMAT_NAME,
        "format_version": DATASET_SNAPSHOT_FORMAT_VERSION,
        "media_mode": "references",
        "media_uri_base": None,
        "tables": ["samples.parquet"],
        "integrity": {
            "tables": {
                "samples": {
                    "path": record.path,
                    "size_bytes": record.size_bytes,
                    "sha256": record.sha256,
                }
            },
            "assets": [],
            "content_id": _inventory_content_id([record]),
        },
    }
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "format.json").write_text(json.dumps(marker, indent=2) + "\n")


def test_receipt_path_escaping_the_handed_directory_is_refused(tmp_path: Path) -> None:
    snap = tmp_path / "snap"
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.bin"
    secret.write_bytes(b"secret-bytes")

    (snap / "tables").mkdir(parents=True)
    for escape_path in (
        "../outside/secret.bin",
        "tables/../../outside/secret.bin",
        str(secret.resolve()),
    ):
        _hand_built_snapshot_with_receipt_path(snap, receipt_path=escape_path)
        with pytest.raises(ValueError, match="must stay under the handed snapshot directory"):
            verify_dataset_snapshot(snap)
        assert cli_main(["verify", "snapshot", str(snap)]) == 2


def test_receipted_symlink_resolving_outside_snapshot_is_refused(tmp_path: Path) -> None:
    snapshot, marker = _export_two_episode_snapshot(tmp_path, "references")
    relative_path = marker["integrity"]["tables"]["samples"]["path"]
    table_path = snapshot / relative_path
    outside_path = snapshot.parent / "external-samples.parquet"
    shutil.move(table_path, outside_path)
    table_path.symlink_to(outside_path)

    with pytest.raises(ValueError, match="must resolve under the handed snapshot directory"):
        verify_dataset_snapshot(snapshot)
    assert cli_main(["verify", "snapshot", str(snapshot)]) == 2
