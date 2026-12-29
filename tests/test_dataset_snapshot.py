import json
from pathlib import Path

import duckdb
import pytest
from catalog_test_helpers import SNAPSHOT_EPISODE_STAMPS, append_snapshot_episode

import hflow
import hflow.snapshot as snapshot_module
from hflow.catalog import Catalog, CheckRunRow
from hflow.cli import main as cli_main


def test_case_collisions_refuse_snapshot_without_replacing_existing_output(tmp_path: Path) -> None:
    catalog = Catalog(tmp_path / "catalog")
    append_snapshot_episode(
        catalog, tmp_path, name="first", score=0.1, with_media=False, score_key="/Camera/score"
    )
    destination = tmp_path / "snapshot"
    hflow.export_dataset_snapshot(catalog.root, destination)
    original = {
        path.relative_to(destination): path.read_bytes()
        for path in destination.rglob("*")
        if path.is_file()
    }
    append_snapshot_episode(
        catalog, tmp_path, name="second", score=0.9, with_media=False, score_key="/camera/score"
    )

    with pytest.raises(ValueError, match=r"'/Camera/score'.*'/camera/score'.*collide"):
        hflow.export_dataset_snapshot(catalog.root, destination, overwrite=True)

    assert {
        path.relative_to(destination): path.read_bytes()
        for path in destination.rglob("*")
        if path.is_file()
    } == original
    assert not list(tmp_path.glob(".snapshot.staging-*"))
    assert not list(tmp_path.glob(".snapshot.previous-*"))


def _append_media_priority_episode(
    catalog: Catalog,
    working_directory: Path,
    *,
    name: str,
    include_contact_sheet: bool,
) -> str:
    canonical_episode = working_directory / f"{name}.canonical.mcap"
    canonical_episode.write_bytes(f"canonical bytes for {name}".encode())

    artifact_paths = {
        "artifact/a-image.png": working_directory / f"{name}-a-image.png",
        "artifact/z-image.jpg": working_directory / f"{name}-z-image.jpg",
        "artifact/clip.mp4": working_directory / f"{name}-clip.mp4",
        "artifact/sound.wav": working_directory / f"{name}-sound.wav",
        "artifact/data.bin": working_directory / f"{name}-data.bin",
    }
    for artifact_path in artifact_paths.values():
        artifact_path.write_bytes(f"media bytes for {artifact_path.name}".encode())

    check_rows = [
        CheckRunRow(
            check_name="media/artifacts",
            check_version="media-artifacts-v1",
            critical=False,
            status=hflow.CheckStatus.MEASURED,
            duration_s=0.1,
            measurements={
                artifact_name: str(artifact_path.resolve())
                for artifact_name, artifact_path in artifact_paths.items()
            },
        )
    ]
    if include_contact_sheet:
        contact_sheet_path = working_directory / f"{name}-contact-sheet.jpg"
        contact_sheet_path.write_bytes(b"contact sheet bytes")
        check_rows.append(
            CheckRunRow(
                check_name="media/contact_sheet",
                check_version="contact-sheet-v1",
                critical=False,
                status=hflow.CheckStatus.MEASURED,
                duration_s=0.1,
                measurements={"artifact/contact-sheet.jpg": str(contact_sheet_path.resolve())},
            )
        )

    append_result = catalog.append_episode(
        canonical_path=canonical_episode,
        stamps=SNAPSHOT_EPISODE_STAMPS,
        episode_metadata={"task": name},
        check_rows=check_rows,
    )
    return append_result.episode_id


def test_dataset_snapshot_is_tool_neutral_and_selected_by_manifest(tmp_path: Path) -> None:
    catalog = Catalog(tmp_path / "catalog")
    selected_episode_id, preview_file = append_snapshot_episode(
        catalog,
        tmp_path,
        name="fold-shirt",
        score=0.75,
        with_media=True,
    )
    assert preview_file is not None
    append_snapshot_episode(
        catalog,
        tmp_path,
        name="pour-water",
        score=0.25,
        with_media=False,
    )
    manifest = tmp_path / "manifest.parquet"
    hflow.curate(
        catalog.location,
        f"SELECT episode_id FROM episodes WHERE episode_id = '{selected_episode_id}'",
        output=manifest,
    )

    output_directory = tmp_path / "dataset-snapshot"
    report = hflow.export_dataset_snapshot(
        catalog.location,
        output_directory,
        manifest=manifest,
    )

    assert report.episode_count == 1
    assert report.observation_count == 2
    assert report.media_count == 1
    assert report.copied_media_count == 0
    assert {path.name for path in output_directory.iterdir() if path.is_file()} == {
        "format.json",
        "samples.parquet",
        "measurements.parquet",
        "observations.parquet",
        "media.parquet",
        "check_runs.parquet",
        "tags.parquet",
        "intervals.parquet",
    }
    format_marker = json.loads((output_directory / "format.json").read_text())
    assert format_marker["format"] == "hflow-dataset-snapshot"
    assert format_marker["format_version"] == "1"
    assert format_marker["media_mode"] == "references"
    assert format_marker["tables"] == {
        "samples": "samples.parquet",
        "measurements": "measurements.parquet",
        "observations": "observations.parquet",
        "media": "media.parquet",
        "check_runs": "check_runs.parquet",
        "tags": "tags.parquet",
        "intervals": "intervals.parquet",
    }
    integrity = format_marker["integrity"]
    assert integrity["assets"] == []
    assert set(integrity["tables"]) == set(format_marker["tables"])
    for table_name, file_name in format_marker["tables"].items():
        assert integrity["tables"][table_name]["path"] == file_name
    assert len(integrity["content_id"]) == 64
    # The receipts' sizes, hashes, and inventory digest are checked through the
    # public verifier, the same comparison a recipient of the delivery runs.
    assert hflow.verify_dataset_snapshot(output_directory).ok

    sample_row = duckdb.execute(
        """
        SELECT episode_id, task, status, "quality/score", media_uri,
               media_kind, media_mime_type, media_role, media_artifact_name
        FROM read_parquet(?)
        """,
        [str(output_directory / "samples.parquet")],
    ).fetchone()
    assert sample_row == (
        selected_episode_id,
        "fold-shirt",
        "ok",
        0.75,
        str(preview_file.resolve()),
        "image",
        "image/jpeg",
        "contact_sheet",
        "/wrist_cam/compressed",
    )
    measurement_rows = duckdb.execute(
        "SELECT key, value_double, value_text FROM read_parquet(?) ORDER BY key",
        [str(output_directory / "measurements.parquet")],
    ).fetchall()
    assert measurement_rows == [
        ("artifact//wrist_cam/compressed", None, str(preview_file.resolve())),
        ("caption", None, "sample fold-shirt"),
        ("quality/score", 0.75, None),
    ]
    assert duckdb.execute(
        """
        SELECT observation_id, timestamp_ns, key, value_double, value_bool
        FROM read_parquet(?) ORDER BY key
        """,
        [str(output_directory / "observations.parquet")],
    ).fetchall() == [
        ("frame:1", 10, "reviewed", None, True),
        ("frame:1", 10, "score", 0.75, None),
    ]
    media_row = duckdb.execute(
        "SELECT artifact_name, role, media_kind, mime_type, uri FROM read_parquet(?)",
        [str(output_directory / "media.parquet")],
    ).fetchone()
    assert media_row == (
        "/wrist_cam/compressed",
        "contact_sheet",
        "image",
        "image/jpeg",
        str(preview_file.resolve()),
    )
    assert duckdb.execute(
        "SELECT tag FROM read_parquet(?)",
        [str(output_directory / "tags.parquet")],
    ).fetchall() == [("needs-inspection",)]
    assert duckdb.execute(
        "SELECT label, start_ns, end_ns FROM read_parquet(?)",
        [str(output_directory / "intervals.parquet")],
    ).fetchall() == [("inspect", 10, 20)]


@pytest.mark.parametrize("use_catalog_symlink", [False, True])
def test_cli_snapshot_copy_mode_materializes_media_and_refuses_implicit_overwrite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], use_catalog_symlink: bool
) -> None:
    catalog = Catalog(tmp_path / "catalog")
    selected_episode_id, preview_file = append_snapshot_episode(
        catalog,
        tmp_path,
        name="stack-blocks",
        score=1.0,
        with_media=True,
    )
    assert preview_file is not None
    output_directory = tmp_path / "portable-snapshot"
    catalog_path = catalog.root
    if use_catalog_symlink:
        alias_directory = tmp_path / "aliases"
        alias_directory.mkdir()
        catalog_path = alias_directory / "catalog"
        catalog_path.symlink_to(catalog.root, target_is_directory=True)

    exit_code = cli_main(
        [
            "export",
            "snapshot",
            "--catalog",
            str(catalog_path),
            "--output",
            str(output_directory),
            "--media",
            "copy",
        ]
    )

    assert exit_code == 0
    assert "1 episodes" in capsys.readouterr().out
    media_row = duckdb.execute(
        "SELECT uri FROM read_parquet(?)",
        [str(output_directory / "media.parquet")],
    ).fetchone()
    assert media_row is not None
    media_uri = str(media_row[0])
    assert not Path(media_uri).is_absolute()
    copied_media = output_directory / media_uri
    assert copied_media.is_file()
    assert copied_media.read_bytes() == preview_file.read_bytes()
    assert selected_episode_id in copied_media.parts
    assert duckdb.execute(
        "SELECT media_uri FROM read_parquet(?)",
        [str(output_directory / "samples.parquet")],
    ).fetchone() == (media_uri,)

    repeated_exit_code = cli_main(
        [
            "export",
            "snapshot",
            "--catalog",
            str(catalog.location),
            "--output",
            str(output_directory),
        ]
    )
    assert repeated_exit_code == 2
    assert "already exists" in capsys.readouterr().err

    overwrite_exit_code = cli_main(
        [
            "export",
            "snapshot",
            "--catalog",
            str(catalog.location),
            "--output",
            str(output_directory),
            "--overwrite",
        ]
    )
    assert overwrite_exit_code == 0
    assert json.loads((output_directory / "format.json").read_text())["media_mode"] == "references"
    assert not copied_media.exists()


def test_dataset_snapshot_reads_the_named_manifest_when_its_name_is_also_a_glob(
    tmp_path: Path,
) -> None:
    """DuckDB expands ``train[1].parquet``, and it names ``train1.parquet``."""
    catalog = Catalog(tmp_path / "catalog")
    for manifest_name in ("train1.parquet", "train[1].parquet"):
        episode_id, _preview_file = append_snapshot_episode(
            catalog, tmp_path, name=manifest_name, score=0.5, with_media=False
        )
        hflow.curate(
            catalog.location,
            f"SELECT episode_id FROM episodes WHERE episode_id = '{episode_id}'",
            output=tmp_path / manifest_name,
        )

    hflow.export_dataset_snapshot(
        catalog.location, tmp_path / "snapshot", manifest=tmp_path / "train[1].parquet"
    )

    samples = tmp_path / "snapshot" / "samples.parquet"
    assert duckdb.execute("SELECT task FROM read_parquet(?)", [str(samples)]).fetchall() == [
        ("train[1].parquet",)
    ]


def test_dataset_snapshot_keeps_stored_episode_id_when_manifest_sits_in_hive_directory(
    tmp_path: Path,
) -> None:
    """DuckDB reads ``episode_id=<id>/`` as a Hive partition, so the stored ID must win."""
    catalog = Catalog(tmp_path / "catalog")
    pour_id, stack_id = [
        append_snapshot_episode(catalog, tmp_path, name=task, score=0.5, with_media=False)[0]
        for task in ("pour", "stack")
    ]
    manifest = tmp_path / f"episode_id={stack_id}" / "selection.parquet"
    manifest.parent.mkdir()
    hflow.curate(
        catalog.location,
        f"SELECT episode_id FROM episodes WHERE episode_id = '{pour_id}'",
        output=manifest,
    )

    hflow.export_dataset_snapshot(catalog.location, tmp_path / "snapshot", manifest=manifest)

    samples = tmp_path / "snapshot" / "samples.parquet"
    assert duckdb.execute("SELECT task FROM read_parquet(?)", [str(samples)]).fetchall() == [
        ("pour",)
    ]


def test_dataset_snapshot_rejects_manifest_episode_ids_absent_from_catalog(tmp_path: Path) -> None:
    catalog = Catalog(tmp_path / "catalog")
    manifest = tmp_path / "manifest.parquet"
    duckdb.execute("CREATE TABLE selected (episode_id VARCHAR)")
    duckdb.execute("INSERT INTO selected VALUES ('missing-episode')")
    duckdb.execute(f"COPY selected TO '{manifest}' (FORMAT PARQUET)")

    with pytest.raises(ValueError, match="missing-episode"):
        hflow.export_dataset_snapshot(
            catalog.location,
            tmp_path / "dataset-snapshot",
            manifest=manifest,
        )

    assert not (tmp_path / "dataset-snapshot").exists()


def test_dataset_snapshot_rejects_a_manifest_with_a_null_episode_id(tmp_path: Path) -> None:
    catalog = Catalog(tmp_path / "catalog")
    manifest = tmp_path / "manifest.parquet"
    connection = duckdb.connect()
    connection.execute("CREATE TABLE selected_with_a_null (episode_id VARCHAR)")
    connection.execute("INSERT INTO selected_with_a_null VALUES (NULL)")
    connection.execute(f"COPY selected_with_a_null TO '{manifest}' (FORMAT PARQUET)")

    with pytest.raises(ValueError, match=r"manifest\.parquet contains a null episode_id"):
        hflow.export_dataset_snapshot(
            catalog.location,
            tmp_path / "dataset-snapshot",
            manifest=manifest,
        )

    assert not (tmp_path / "dataset-snapshot").exists()


def test_dataset_snapshot_overwrite_refuses_unmarked_directory_without_removing_it(
    tmp_path: Path,
) -> None:
    catalog = Catalog(tmp_path / "catalog")
    output_directory = tmp_path / "unrelated-directory"
    output_directory.mkdir()
    sentinel_file = output_directory / "keep-me.txt"
    sentinel_file.write_text("unrelated user data")

    with pytest.raises(ValueError, match=r"regular format\.json"):
        hflow.export_dataset_snapshot(
            catalog.location,
            output_directory,
            overwrite=True,
        )

    assert sentinel_file.read_text() == "unrelated user data"


@pytest.mark.parametrize("overwrite", [False, True])
def test_dataset_snapshot_refuses_a_symlinked_destination(tmp_path: Path, overwrite: bool) -> None:
    """A symlinked destination is refused before overwrite is consulted.

    ``Path.is_dir()`` follows symlinks, so every check after this one sees an
    ordinary directory. Were the refusal to move below the overwrite branch,
    an overwriting export would rename the link aside and put a real
    directory in its place instead of exporting into what it pointed at.
    """
    catalog = Catalog(tmp_path / "catalog")
    linked_directory = tmp_path / "linked-directory"
    linked_directory.mkdir()
    sentinel_file = linked_directory / "keep-me.txt"
    sentinel_file.write_text("unrelated user data")
    output_directory = tmp_path / "dataset-snapshot-link"
    output_directory.symlink_to(linked_directory)

    with pytest.raises(ValueError, match="dataset-snapshot-link must not be a symlink"):
        hflow.export_dataset_snapshot(
            catalog.location,
            output_directory,
            overwrite=overwrite,
        )

    assert output_directory.is_symlink()
    assert sentinel_file.read_text() == "unrelated user data"


def test_dataset_snapshot_overwrite_refuses_a_symlinked_format_marker(tmp_path: Path) -> None:
    """The marker has to be a regular file, not a link to a valid one elsewhere.

    ``Path.is_file()`` follows symlinks, so without the symlink half of that
    check a planted link would vouch for a directory that is not a snapshot,
    and the export would replace it.
    """
    catalog = Catalog(tmp_path / "catalog")
    output_directory = tmp_path / "dataset-snapshot"
    hflow.export_dataset_snapshot(catalog.location, output_directory)
    format_marker = output_directory / "format.json"
    relocated_marker = tmp_path / "relocated-format.json"
    format_marker.replace(relocated_marker)
    format_marker.symlink_to(relocated_marker)

    with pytest.raises(ValueError, match=r"regular format\.json"):
        hflow.export_dataset_snapshot(
            catalog.location,
            output_directory,
            overwrite=True,
        )

    assert format_marker.is_symlink()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("format", "someone-elses-dataset-snapshot"),
        ("format_version", "2"),
        ("format_version", 1),
    ],
    ids=["foreign-format-name", "future-version", "version-as-a-json-number"],
)
def test_dataset_snapshot_overwrite_refuses_a_marker_without_our_format_identity(
    tmp_path: Path, field: str, value: object
) -> None:
    """Overwrite is destructive, so identity is what makes it safe.

    This guard shares its predicate with the verifier's #472 gate, and it had
    no test of its own: disabling it left the whole suite green while the
    verifier's tests kept passing. A shared predicate needs a case on both
    sides or it can be loosened from one and noticed by neither.

    The directory keeps its contents, which is the part that matters: a
    refused overwrite must not have deleted anything first.
    """
    catalog = Catalog(tmp_path / "catalog")
    output_directory = tmp_path / "dataset-snapshot"
    hflow.export_dataset_snapshot(catalog.location, output_directory)
    format_marker = output_directory / "format.json"
    marker = json.loads(format_marker.read_text())
    marker[field] = value
    format_marker.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")
    sentinel = output_directory / "samples.parquet"
    sentinel_bytes = sentinel.read_bytes()

    with pytest.raises(ValueError, match="does not identify supported"):
        hflow.export_dataset_snapshot(catalog.location, output_directory, overwrite=True)

    assert sentinel.read_bytes() == sentinel_bytes
    assert json.loads(format_marker.read_text())[field] == value


def test_dataset_snapshot_excludes_check_runs_without_a_committed_episode(tmp_path: Path) -> None:
    catalog = Catalog(tmp_path / "catalog")
    canonical_episode = tmp_path / "committed.canonical.mcap"
    canonical_episode.write_bytes(b"committed canonical bytes")
    append_result = catalog.append_episode(
        canonical_path=canonical_episode,
        stamps=SNAPSHOT_EPISODE_STAMPS,
        episode_metadata={"task": "committed"},
        check_rows=[
            CheckRunRow(
                check_name="quality",
                check_version="committed-v1",
                critical=False,
                status=hflow.CheckStatus.MEASURED,
                duration_s=0.1,
            )
        ],
    )

    orphan_check_runs_file = catalog.table_dir("check_runs") / "orphan-check-run.parquet"
    orphan_connection = duckdb.connect()
    try:
        orphan_connection.execute(
            """
            CREATE TABLE orphan_check_run AS SELECT
                ?::VARCHAR AS episode_id,
                'orphan-run'::VARCHAR AS run_fingerprint,
                'quality'::VARCHAR AS check_name,
                'uncommitted-v2'::VARCHAR AS check_version,
                false::BOOLEAN AS critical,
                'failed'::VARCHAR AS status,
                0.2::DOUBLE AS duration_s,
                'orphaned before episode commit'::VARCHAR AS error,
                '2999-01-01T00:00:00Z'::TIMESTAMPTZ AS recorded_at
            """,
            [append_result.episode_id],
        )
        orphan_connection.execute(
            f"COPY orphan_check_run TO '{orphan_check_runs_file}' (FORMAT PARQUET)"
        )
    finally:
        orphan_connection.close()

    output_directory = tmp_path / "dataset-snapshot"
    hflow.export_dataset_snapshot(catalog.location, output_directory)

    exported_check_runs = duckdb.execute(
        """
        SELECT run_fingerprint, check_version, status
        FROM read_parquet(?)
        WHERE episode_id = ? AND check_name = 'quality'
        """,
        [str(output_directory / "check_runs.parquet"), append_result.episode_id],
    ).fetchall()
    assert exported_check_runs == [
        (append_result.run_fingerprint, "committed-v1", hflow.CheckStatus.MEASURED.value)
    ]


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit, OSError])
@pytest.mark.parametrize("rename_phase", ["backup", "activation"])
@pytest.mark.parametrize("after_rename", [False, True])
def test_snapshot_overwrite_keeps_a_valid_delivery_when_activation_is_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
    rename_phase: str,
    after_rename: bool,
) -> None:
    catalog = Catalog(tmp_path / "catalog")
    append_snapshot_episode(catalog, tmp_path, name="original", score=0.1, with_media=True)
    destination = tmp_path / "snapshot"
    hflow.export_dataset_snapshot(
        catalog.root, destination, media_mode=hflow.SnapshotMediaMode.COPY
    )
    original_files = {
        path.relative_to(destination): path.read_bytes()
        for path in destination.rglob("*")
        if path.is_file()
    }
    append_snapshot_episode(catalog, tmp_path, name="added", score=0.9, with_media=False)
    real_replace = Path.replace
    interrupted = False

    def interrupt_rename(path: Path, target: Path) -> Path:
        nonlocal interrupted
        is_target_rename = (
            path == destination
            if rename_phase == "backup"
            else path.name.startswith(".snapshot.staging-")
        )
        if is_target_rename and not interrupted:
            interrupted = True
            if after_rename:
                real_replace(path, target)
            raise error_type("interrupted snapshot activation")
        return real_replace(path, target)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "replace", interrupt_rename)
        with pytest.raises(error_type, match="interrupted snapshot activation"):
            hflow.export_dataset_snapshot(
                catalog.root,
                destination,
                media_mode=hflow.SnapshotMediaMode.COPY,
                overwrite=True,
            )

    assert interrupted
    assert hflow.verify_dataset_snapshot(destination).ok
    backups = list(tmp_path.glob(".snapshot.previous-*"))
    activated = rename_phase == "activation" and after_rename
    if activated:
        assert len(backups) == 1
        previous = backups[0]
        assert duckdb.read_parquet(str(destination / "samples.parquet")).count("*").fetchall() == [
            (2,)
        ]
    else:
        assert not backups
        previous = destination
    assert {
        path.relative_to(previous): path.read_bytes()
        for path in previous.rglob("*")
        if path.is_file()
    } == original_files
    assert not list(tmp_path.glob(".snapshot.staging-*"))
    # An interrupted overwrite must not prevent the next normal export.
    report = hflow.export_dataset_snapshot(
        catalog.root, destination, media_mode=hflow.SnapshotMediaMode.COPY, overwrite=True
    )
    assert report.episode_count == 2
    assert hflow.verify_dataset_snapshot(destination).ok


def test_dataset_snapshot_reports_retained_backup_when_cleanup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = Catalog(tmp_path / "catalog")
    append_snapshot_episode(
        catalog,
        tmp_path,
        name="cleanup-outcome",
        score=1.0,
        with_media=False,
    )
    output_directory = tmp_path / "dataset-snapshot"
    hflow.export_dataset_snapshot(catalog.location, output_directory)
    previous_generation_file = output_directory / "previous-generation.txt"
    previous_generation_file.write_text("old snapshot")

    real_remove_tree = snapshot_module.shutil.rmtree

    def refuse_previous_snapshot_cleanup(directory: Path | str) -> None:
        if ".previous-" in Path(directory).name:
            raise OSError("simulated cleanup failure")
        real_remove_tree(directory)

    monkeypatch.setattr(snapshot_module.shutil, "rmtree", refuse_previous_snapshot_cleanup)

    report = hflow.export_dataset_snapshot(
        catalog.location,
        output_directory,
        media_mode=hflow.SnapshotMediaMode.COPY,
        overwrite=True,
    )

    assert json.loads((output_directory / "format.json").read_text())["media_mode"] == "copy"
    assert not previous_generation_file.exists()
    assert report.retained_backup is not None
    assert report.retained_backup.directory.is_dir()
    assert (report.retained_backup.directory / previous_generation_file.name).read_text() == (
        "old snapshot"
    )
    assert report.retained_backup.cleanup_error == "simulated cleanup failure"
    assert "previous snapshot backup retained" in report.summary()


def test_dataset_snapshot_selects_primary_media_by_typed_precedence(tmp_path: Path) -> None:
    catalog = Catalog(tmp_path / "catalog")
    episode_with_contact_sheet = _append_media_priority_episode(
        catalog,
        tmp_path,
        name="with-contact-sheet",
        include_contact_sheet=True,
    )
    episode_without_contact_sheet = _append_media_priority_episode(
        catalog,
        tmp_path,
        name="without-contact-sheet",
        include_contact_sheet=False,
    )
    output_directory = tmp_path / "dataset-snapshot"

    report = hflow.export_dataset_snapshot(catalog.location, output_directory)

    assert report.media_count == 11
    primary_media_rows = duckdb.execute(
        """
        SELECT episode_id, media_artifact_name, media_kind, media_role
        FROM read_parquet(?)
        ORDER BY episode_id
        """,
        [str(output_directory / "samples.parquet")],
    ).fetchall()
    assert primary_media_rows == sorted(
        [
            (episode_with_contact_sheet, "contact-sheet.jpg", "image", "contact_sheet"),
            (episode_without_contact_sheet, "a-image.png", "image", "artifact"),
        ]
    )
    media_contract_rows = duckdb.execute(
        """
        SELECT artifact_name, media_kind
        FROM read_parquet(?)
        WHERE episode_id = ?
        ORDER BY artifact_name
        """,
        [str(output_directory / "media.parquet"), episode_without_contact_sheet],
    ).fetchall()
    assert media_contract_rows == [
        ("a-image.png", "image"),
        ("clip.mp4", "video"),
        ("data.bin", "other"),
        ("sound.wav", "audio"),
        ("z-image.jpg", "image"),
    ]


def test_exporting_without_a_manifest_takes_one_row_per_source(tmp_path: Path) -> None:
    """The default export is the corpus, not the corpus plus its history.

    Without ``--manifest`` the export selects every episode ``episodes_latest``
    holds, so a reprocessed recording used to arrive as two sample rows
    pointing at one file, the older of which no longer hashed the bytes at
    its own address.
    """
    catalog = Catalog(tmp_path / "catalog")
    for content, score in ((b"first canonical bytes", 1.0), (b"reprocessed bytes", 2.0)):
        canonical_episode = tmp_path / f"fold-{score}.canonical.mcap"
        canonical_episode.write_bytes(content)
        catalog.append_episode(
            canonical_path=canonical_episode,
            stamps=SNAPSHOT_EPISODE_STAMPS,
            episode_metadata={"task": "fold_napkin"},
            check_rows=[
                CheckRunRow(
                    check_name="quality",
                    check_version="quality-v1",
                    critical=False,
                    status=hflow.CheckStatus.MEASURED,
                    duration_s=0.1,
                    measurements={"quality/score": score},
                )
            ],
            source_uri="episodes-in/fold.mcap",
            uri="/data/episodes/fold.canonical.mcap",
        )

    report = hflow.export_dataset_snapshot(catalog.location, tmp_path / "dataset-snapshot")

    assert report.episode_count == 1
    sample_rows = duckdb.execute(
        'SELECT task, "quality/score" FROM read_parquet(?)',
        [str(tmp_path / "dataset-snapshot" / "samples.parquet")],
    ).fetchall()
    assert sample_rows == [("fold_napkin", 2.0)]


def test_snapshot_samples_report_unverified_for_a_crashed_critical_check(
    tmp_path: Path,
) -> None:
    """#164: the exported samples render the same status rule as the views.

    The snapshot builds its own query over its own check-runs view, so a
    revert of that half would leave crashed-critical episodes spelled 'ok' in
    every exported dataset with nothing red.
    """
    working_directory = tmp_path / "work"
    working_directory.mkdir()
    catalog = Catalog(tmp_path / "catalog")
    canonical_episode = working_directory / "crashed.canonical.mcap"
    canonical_episode.write_bytes(b"canonical bytes for a crashed critical check")
    append_result = catalog.append_episode(
        canonical_path=canonical_episode,
        stamps=SNAPSHOT_EPISODE_STAMPS,
        episode_metadata={"task": "fold-shirt", "operator": "robot-01"},
        check_rows=[
            CheckRunRow(
                check_name="camera_blackout",
                check_version="blackout-v1",
                critical=True,
                status=hflow.CheckStatus.ERROR,
                duration_s=0.1,
                error="ffmpeg exited 1",
            )
        ],
    )

    output_directory = tmp_path / "snapshot"
    hflow.export_dataset_snapshot(catalog.location, output_directory)

    sample_row = duckdb.execute(
        "SELECT episode_id, status FROM read_parquet(?)",
        [str(output_directory / "samples.parquet")],
    ).fetchone()
    assert sample_row == (append_result.episode_id, "unverified")


def test_dataset_snapshot_copy_mode_records_asset_integrity(tmp_path: Path) -> None:
    catalog = Catalog(tmp_path / "catalog")
    append_snapshot_episode(
        catalog,
        tmp_path,
        name="copy-integrity",
        score=0.5,
        with_media=True,
    )
    output_directory = tmp_path / "dataset-snapshot"

    report = hflow.export_dataset_snapshot(
        catalog.location,
        output_directory,
        media_mode=hflow.SnapshotMediaMode.COPY,
    )

    assert report.copied_media_count == 1
    format_marker = json.loads((output_directory / "format.json").read_text())
    assert format_marker["format_version"] == "1"
    assert format_marker["media_mode"] == "copy"
    assert format_marker["tables"]["media"] == "media.parquet"
    integrity = format_marker["integrity"]
    assert len(integrity["assets"]) == 1
    asset_receipt = integrity["assets"][0]
    asset_path = output_directory / asset_receipt["path"]
    assert asset_path.is_file()
    assert asset_receipt["path"].startswith("assets/")
    assert len(integrity["content_id"]) == 64
    # The asset receipt joins the inventory the verifier re-derives.
    assert hflow.verify_dataset_snapshot(output_directory).ok


def test_dataset_snapshot_overwrite_still_accepts_integrity_enriched_v1_marker(
    tmp_path: Path,
) -> None:
    catalog = Catalog(tmp_path / "catalog")
    append_snapshot_episode(
        catalog,
        tmp_path,
        name="overwrite-v1",
        score=0.2,
        with_media=False,
    )
    output_directory = tmp_path / "dataset-snapshot"
    hflow.export_dataset_snapshot(catalog.location, output_directory)
    first_marker = json.loads((output_directory / "format.json").read_text())
    assert "integrity" in first_marker
    assert "content_id" in first_marker["integrity"]
    assert first_marker["format_version"] == "1"
    assert first_marker["tables"]["samples"] == "samples.parquet"

    report = hflow.export_dataset_snapshot(
        catalog.location,
        output_directory,
        overwrite=True,
    )
    assert report.retained_backup is None
    second_marker = json.loads((output_directory / "format.json").read_text())
    assert second_marker["format_version"] == "1"
    assert "integrity" in second_marker
    assert "content_id" in second_marker["integrity"]
    assert second_marker["tables"] == first_marker["tables"]
    assert set(second_marker["integrity"]["tables"]) == set(first_marker["tables"])
