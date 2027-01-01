"""Bucket tests use actual object storage operations over local temporary directories."""

import asyncio
import errno
import logging
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from mcap.exceptions import InvalidMagic

import hflow
from hflow.storage import (
    BucketStorageRoot,
    LocalStorageRoot,
    fetch_uri,
    is_bucket_url,
    parse_storage_root,
)
from hflow.testing import SyntheticEpisodeSpec, synthesize_episode

pytest.importorskip("obstore", reason="bucket tests need the hflow[bucket] extra")


class TestParseStorageRoot:
    def test_path_and_plain_string_are_local(self) -> None:
        assert parse_storage_root(Path("/tmp/x")) == LocalStorageRoot(Path("/tmp/x"))
        assert parse_storage_root("./data") == LocalStorageRoot(Path("./data"))
        assert parse_storage_root(".") == LocalStorageRoot(Path())

    def test_existing_roots_pass_through(self) -> None:
        local_root = LocalStorageRoot(Path("/tmp/x"))
        assert parse_storage_root(local_root) is local_root
        bucket_root = BucketStorageRoot("gs://bucket/prefix")
        assert parse_storage_root(bucket_root) is bucket_root

    def test_bucket_url_normalizes_trailing_slash(self) -> None:
        root = parse_storage_root("gs://bucket/prefix/")
        assert isinstance(root, BucketStorageRoot)
        assert root.url == "gs://bucket/prefix"
        assert str(root) == "gs://bucket/prefix"

    def test_file_url_is_local(self) -> None:
        assert parse_storage_root("file:///tmp/x") == LocalStorageRoot(Path("/tmp/x"))

    def test_relative_file_url_is_refused(self) -> None:
        with pytest.raises(ValueError, match="must be absolute"):
            parse_storage_root("file://relative/path")

    def test_unknown_scheme_is_refused_loudly(self) -> None:
        with pytest.raises(ValueError, match="unsupported storage scheme 'ftp'"):
            parse_storage_root("ftp://host/x")

    def test_bucketless_url_is_refused(self) -> None:
        with pytest.raises(ValueError, match="names no bucket"):
            parse_storage_root("s3://")
        with pytest.raises(ValueError, match="names no bucket"):
            parse_storage_root("gs:///x")
        with pytest.raises(ValueError, match="names no bucket"):
            parse_storage_root("gs:////x")

    def test_empty_local_path_is_refused(self) -> None:
        with pytest.raises(
            ValueError, match=r"storage root .* must be a directory path or bucket URL"
        ):
            parse_storage_root("")
        with pytest.raises(
            ValueError, match="storage root '   ' must be a directory path or bucket URL"
        ):
            parse_storage_root("   ")

    def test_is_bucket_url(self) -> None:
        assert is_bucket_url("gs://b/x.mcap")
        assert is_bucket_url("s3://b/x.mcap")
        assert not is_bucket_url("file:///x.mcap")
        assert not is_bucket_url("/abs/path.mcap")
        assert not is_bucket_url("relative/path.mcap")


class TestLocalStorageRoot:
    def test_round_trip_and_listing(self, tmp_path: Path) -> None:
        root = LocalStorageRoot(tmp_path)
        root.write_bytes("catalog/episodes/a.parquet", b"aa")
        assert root.exists("catalog/episodes/a.parquet")
        assert not root.exists("catalog/episodes/missing.parquet")
        assert root.read_bytes("catalog/episodes/a.parquet") == b"aa"
        assert root.file_size("catalog/episodes/a.parquet") == 2
        assert root.list_names("catalog") == ["catalog/episodes/a.parquet"]
        assert root.list_names("nowhere") == []

    def test_write_bytes_if_absent(self, tmp_path: Path) -> None:
        root = LocalStorageRoot(tmp_path)
        assert root.write_bytes_if_absent("m", b"first") is True
        assert root.write_bytes_if_absent("m", b"second") is False
        assert root.read_bytes("m") == b"first"

    def test_store_file_if_absent(self, tmp_path: Path) -> None:
        root = LocalStorageRoot(tmp_path / "root")
        source_file = tmp_path / "src.parquet"
        source_file.write_bytes(b"rows")
        assert root.store_file_if_absent(source_file, "episodes/x.parquet") is True
        source_file.write_bytes(b"replacement")
        assert root.store_file_if_absent(source_file, "episodes/x.parquet") is False
        assert root.read_bytes("episodes/x.parquet") == b"rows"

    def test_publish_copies_only_when_needed(self, tmp_path: Path) -> None:
        root = LocalStorageRoot(tmp_path / "root")
        outside_file = tmp_path / "made-elsewhere.bin"
        outside_file.write_bytes(b"payload")
        uri = root.publish(outside_file, "episodes/e/canonical.mcap")
        assert uri == str((tmp_path / "root" / "episodes" / "e" / "canonical.mcap").resolve())
        assert root.read_bytes("episodes/e/canonical.mcap") == b"payload"
        in_place = root.fetch("episodes/e/canonical.mcap")
        assert in_place == root.workspace / "episodes/e/canonical.mcap"
        assert root.workspace == tmp_path / "root"
        assert root.publish(in_place, "episodes/e/canonical.mcap") == str(in_place.resolve())

    def test_escaping_keys_are_refused(self, tmp_path: Path) -> None:
        root = LocalStorageRoot(tmp_path)
        for key in (
            "../outside",
            "/absolute",
            "C:/Windows/win.ini",
            r"C:\Windows\win.ini",
            "D:/secrets.txt",
            "C:foo.txt",
            "C:",
        ):
            with pytest.raises(ValueError, match="relative to the storage root"):
                root.read_bytes(key)
        with pytest.raises(ValueError, match="must not be empty"):
            root.read_bytes("")

        if sys.platform != "win32":
            root.write_bytes("weird/C:notdrive.txt", b"payload")
            assert root.read_bytes("weird/C:notdrive.txt") == b"payload"


class TestBucketStorageRoot:
    def test_round_trip_and_listing(self, bucket_over_tmp: tuple[BucketStorageRoot, Path]) -> None:
        root, remote_dir = bucket_over_tmp
        root.write_bytes("catalog/episodes/a.parquet", b"aa")
        assert (remote_dir / "catalog" / "episodes" / "a.parquet").read_bytes() == b"aa"
        assert root.exists("catalog/episodes/a.parquet")
        assert not root.exists("missing")
        assert root.read_bytes("catalog/episodes/a.parquet") == b"aa"
        assert root.file_size("catalog/episodes/a.parquet") == 2
        assert root.list_names("catalog") == ["catalog/episodes/a.parquet"]
        assert root.list_names() == ["catalog/episodes/a.parquet"]

    def test_write_bytes_if_absent_is_store_native(
        self, bucket_over_tmp: tuple[BucketStorageRoot, Path]
    ) -> None:
        root, _ = bucket_over_tmp
        assert root.write_bytes_if_absent("marker", b"v1") is True
        assert root.write_bytes_if_absent("marker", b"v2") is False
        assert root.read_bytes("marker") == b"v1"

    def test_store_file_if_absent_warms_the_mirror(
        self, tmp_path: Path, bucket_over_tmp: tuple[BucketStorageRoot, Path]
    ) -> None:
        root, _ = bucket_over_tmp
        source_file = tmp_path / "row.parquet"
        source_file.write_bytes(b"rows")
        assert root.store_file_if_absent(source_file, "catalog/tags/x.parquet") is True
        source_file.write_bytes(b"replacement")
        assert root.store_file_if_absent(source_file, "catalog/tags/x.parquet") is False
        assert (root.mirror / "catalog/tags/x.parquet").read_bytes() == b"rows"
        assert root.read_bytes("catalog/tags/x.parquet") == b"rows"

    def test_fetch_missing_raises_file_not_found(
        self, bucket_over_tmp: tuple[BucketStorageRoot, Path]
    ) -> None:
        root, _ = bucket_over_tmp
        with pytest.raises(FileNotFoundError):
            root.fetch("landing/missing.mcap")

    def test_publish_uploads_and_warms_mirror(
        self, tmp_path: Path, bucket_over_tmp: tuple[BucketStorageRoot, Path]
    ) -> None:
        root, remote_dir = bucket_over_tmp
        produced_file = tmp_path / "out.mcap"
        produced_file.write_bytes(b"canonical")
        uri = root.publish(produced_file, "episodes/e/e.canonical.mcap")
        assert uri == f"{root.url}/episodes/e/e.canonical.mcap"
        assert (remote_dir / "episodes" / "e" / "e.canonical.mcap").read_bytes() == b"canonical"
        assert root.uri_for("episodes/e/e.canonical.mcap") == uri
        assert (root.mirror / "episodes/e/e.canonical.mcap").read_bytes() == b"canonical"
        assert root.fetch("episodes/e/e.canonical.mcap").read_bytes() == b"canonical"

    def test_publish_from_inside_mirror(
        self, bucket_over_tmp: tuple[BucketStorageRoot, Path]
    ) -> None:
        root, remote_dir = bucket_over_tmp
        staged_file = root.workspace / "episodes" / "e" / "e.canonical.mcap"
        staged_file.parent.mkdir(parents=True)
        staged_file.write_bytes(b"staged")
        root.publish(staged_file, "episodes/e/e.canonical.mcap")
        assert (remote_dir / "episodes" / "e" / "e.canonical.mcap").read_bytes() == b"staged"

    def test_fetch_download_emits_one_debug_record_and_cache_hit_none(
        self, bucket_over_tmp: tuple[BucketStorageRoot, Path], caplog: pytest.LogCaptureFixture
    ) -> None:
        root, _ = bucket_over_tmp
        root.write_bytes("landing/e.mcap", b"episode-bytes")
        with caplog.at_level(logging.DEBUG, logger="hflow.storage"):
            fetched = root.fetch("landing/e.mcap")
        assert fetched.read_bytes() == b"episode-bytes"
        (record,) = caplog.records
        assert record.levelno == logging.DEBUG
        assert "landing/e.mcap" in record.getMessage()
        assert "(missing)" in record.getMessage()
        caplog.clear()
        assert fetched == root.mirror / "landing/e.mcap"
        os.utime(fetched, (1, 1))
        with caplog.at_level(logging.DEBUG, logger="hflow.storage"):
            assert root.fetch("landing/e.mcap").read_bytes() == b"episode-bytes"
        assert caplog.records == []
        assert fetched.stat().st_mtime == 1

    def test_fetch_stale_payload_emits_one_debug_record(
        self, bucket_over_tmp: tuple[BucketStorageRoot, Path], caplog: pytest.LogCaptureFixture
    ) -> None:
        root, _ = bucket_over_tmp
        root.write_bytes("landing/e.mcap", b"version-one")
        root.fetch("landing/e.mcap")
        root.write_bytes("landing/e.mcap", b"version-two!")  # changed size => changed etag
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="hflow.storage"):
            assert root.fetch("landing/e.mcap").read_bytes() == b"version-two!"
        (record,) = caplog.records
        assert record.levelno == logging.DEBUG
        assert "(stale)" in record.getMessage()

    def test_sync_into_mirror_emits_one_info_summary_per_transfer(
        self, bucket_over_tmp: tuple[BucketStorageRoot, Path], caplog: pytest.LogCaptureFixture
    ) -> None:
        root, _ = bucket_over_tmp
        root.write_bytes("catalog/episodes/a.parquet", b"aa")
        root.write_bytes("catalog/episodes/b.parquet", b"bbb")
        root.write_bytes("catalog/tags/t.parquet", b"t")
        with caplog.at_level(logging.INFO, logger="hflow.storage"):
            mirror = root.sync_into_mirror(("catalog/episodes", "catalog/tags"))
        assert (mirror / "catalog" / "episodes" / "b.parquet").read_bytes() == b"bbb"
        (record,) = caplog.records
        assert record.levelno == logging.INFO
        # Three objects, ONE record: the summary is per call, not per object.
        assert record.getMessage().startswith("synced 3 object(s) (6 bytes) into the mirror in ")
        assert re.search(r" in \d+\.\d+s$", record.getMessage())
        caplog.clear()
        # An already warm mirror transfers nothing and says nothing.
        with caplog.at_level(logging.INFO, logger="hflow.storage"):
            root.sync_into_mirror(("catalog/episodes", "catalog/tags"))
        assert caplog.records == []

    def test_sync_into_mirror_counts_only_what_it_transferred(
        self, bucket_over_tmp: tuple[BucketStorageRoot, Path], caplog: pytest.LogCaptureFixture
    ) -> None:
        root, _ = bucket_over_tmp
        root.write_bytes("catalog/episodes/a.parquet", b"aa")
        root.write_bytes("catalog/tags/t.parquet", b"tt")
        mirror = root.sync_into_mirror(("catalog/episodes",))
        existing = mirror / "catalog/episodes/a.parquet"
        assert existing.read_bytes() == b"aa"
        os.utime(existing, (1, 1))
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="hflow.storage"):
            root.sync_into_mirror(("catalog/episodes", "catalog/tags"))
        (record,) = caplog.records
        assert existing.stat().st_mtime == 1
        assert (mirror / "catalog/tags/t.parquet").read_bytes() == b"tt"
        assert record.getMessage().startswith("synced 1 object(s) (2 bytes) into the mirror in ")

    def test_child_shares_the_mirror_subtree(
        self, bucket_over_tmp: tuple[BucketStorageRoot, Path]
    ) -> None:
        root, _ = bucket_over_tmp
        catalog_child = root.child("catalog")
        assert catalog_child.url == f"{root.url}/catalog"
        assert catalog_child.mirror == root.mirror / "catalog"

    def test_workspace_writes_breadcrumb(
        self, bucket_over_tmp: tuple[BucketStorageRoot, Path]
    ) -> None:
        root, _ = bucket_over_tmp
        workspace = root.workspace
        assert (workspace / ".mirror-of").read_text().strip() == root.url

    def test_child_inherits_explicit_store_options(self, tmp_path: Path) -> None:
        from obstore.exceptions import GenericError

        bucket_url = tmp_path.as_uri()
        existing_only = BucketStorageRoot(bucket_url, store_options={"mkdir": False})
        with pytest.raises(GenericError):
            existing_only.child("catalog").write_bytes("row", b"payload")
        assert not (tmp_path / "catalog").exists()

        BucketStorageRoot(bucket_url).child("catalog").write_bytes("row", b"payload")
        assert (tmp_path / "catalog/row").read_bytes() == b"payload"


_LOCAL_FETCHERS = [
    pytest.param(
        lambda tmp_path, relative_path: LocalStorageRoot(tmp_path).fetch(relative_path),
        id="local-root-fetch",
    ),
    pytest.param(
        lambda tmp_path, relative_path: fetch_uri(tmp_path / relative_path), id="fetch-uri"
    ),
]


@pytest.mark.parametrize("fetch_local", _LOCAL_FETCHERS)
def test_fetching_a_missing_local_file_has_oserror_filename(
    tmp_path: Path, fetch_local: Callable[[Path, str], Path]
) -> None:
    missing = tmp_path / "landing" / "missing.mcap"
    with pytest.raises(FileNotFoundError) as excinfo:
        fetch_local(tmp_path, "landing/missing.mcap")
    assert excinfo.value.errno == errno.ENOENT
    assert excinfo.value.filename == str(missing)
    assert "No such file or directory" in str(excinfo.value)
    assert str(missing) in str(excinfo.value)


@pytest.mark.parametrize("fetch_local", _LOCAL_FETCHERS)
def test_fetching_a_local_directory_says_is_a_directory(
    tmp_path: Path, fetch_local: Callable[[Path, str], Path]
) -> None:
    """A directory exists, so ENOENT was the wrong reason. `hflow doctor <a
    directory>` reached this through ``fetch_uri`` and reported ENOENT (#144)."""
    a_directory = tmp_path / "landing"
    a_directory.mkdir()
    with pytest.raises(FileNotFoundError) as excinfo:
        fetch_local(tmp_path, "landing")
    assert excinfo.value.errno == errno.EISDIR
    assert excinfo.value.filename == str(a_directory)
    assert "Is a directory" in str(excinfo.value)


class TestFetchUri:
    def test_local_path_passes_through(self, tmp_path: Path) -> None:
        local_file = tmp_path / "e.mcap"
        local_file.write_bytes(b"x")
        assert fetch_uri(local_file) == local_file
        assert fetch_uri(str(local_file)) == local_file

    def test_default_mirror_is_stable_per_url(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HFLOW_MIRROR_DIR", str(tmp_path / "mirrors"))
        first = BucketStorageRoot("gs://bucket/prefix")
        second = BucketStorageRoot("gs://bucket/prefix/")
        other = BucketStorageRoot("gs://bucket/other")
        assert first.mirror == second.mirror
        assert first.mirror != other.mirror
        assert first.mirror.is_relative_to(tmp_path / "mirrors")

    def test_bucket_uri_naming_no_object_is_refused(self) -> None:
        refused = [
            "gs://bucket/",
            "s3://bucket/prefix/",
            "gs://bucket//",
            "gs://bucket///",
            "gs://bucket",
            "s3://bucket",
        ]
        for uri in refused:
            pattern = rf"^bucket URI {re.escape(repr(uri))} names no object$"
            with pytest.raises(ValueError, match=pattern):
                fetch_uri(uri)

    def test_bucket_uri_naming_no_bucket_says_so(self) -> None:
        """A missing bucket is a different mistake from a missing object.

        ``gs:///x`` names a key and no bucket. Reporting "names no object"
        would point the reader at the half they got right, and would quote a
        truncated parent prefix they never typed.
        """
        for uri in ["gs://", "gs:///", "gs:///x", "gs:////x", "s3:///key"]:
            pattern = rf"^bucket URI {re.escape(repr(uri))} names no bucket$"
            with pytest.raises(ValueError, match=pattern):
                fetch_uri(uri)


class TestBucketPipeline:
    def test_process_publishes_episode_marker_and_catalog(
        self, tmp_path: Path, bucket_over_tmp: tuple[BucketStorageRoot, Path]
    ) -> None:
        data_root, remote_directory = bucket_over_tmp
        source_path = synthesize_episode(
            tmp_path / "source.mcap",
            SyntheticEpisodeSpec(duration_s=1.0, cameras=()),
        )
        app = hflow.App("bucket-pipeline", data_root=data_root)

        @app.check(version="1", name="always-good")
        async def always_good(_episode: hflow.Episode) -> hflow.CheckResult:
            return hflow.CheckResult(verdict=True, measurements={"score": 1.0})

        @app.enrich(version="1", name="write-mask")
        def write_mask(_episode: hflow.Episode) -> hflow.EnrichmentResult:
            artifact_path = tmp_path / "mask.bin"
            artifact_path.write_bytes(b"mask")
            return hflow.EnrichmentResult(artifacts={"left/mask": artifact_path})

        first_report = asyncio.run(app.process(source_path))
        episode_directories = list((remote_directory / "episodes").iterdir())
        assert len(episode_directories) == 1
        episode_directory = episode_directories[0]
        assert (episode_directory / "source.canonical.mcap").is_file()
        assert (episode_directory / ".sync-complete.json").is_file()
        published_artifacts = list((episode_directory / "artifacts").rglob("*.bin"))
        assert len(published_artifacts) == 1
        assert published_artifacts[0].read_bytes() == b"mask"
        assert first_report.catalog_entry is not None
        assert first_report.catalog_entry.written is True

        connection = hflow.open_catalog_connection(data_root.child("catalog"))
        try:
            stored_row = connection.execute("SELECT uri, score FROM episodes").fetchone()
            artifact_row = connection.execute(
                "SELECT value_text FROM measurements WHERE key = 'artifact/left/mask'"
            ).fetchone()
        finally:
            connection.close()
        assert stored_row is not None
        stored_uri, score = stored_row
        assert stored_uri.startswith(f"{data_root.url}/episodes/")
        assert score == 1.0
        assert artifact_row is not None
        assert artifact_row[0].startswith(f"{data_root.url}/episodes/")

        repeated_report = asyncio.run(
            app.process(source_path, stages={hflow.Stage.META, hflow.Stage.LABELS})
        )
        assert repeated_report.catalog_entry is not None
        assert repeated_report.catalog_entry.written is False

    def test_failed_bucket_sync_removes_remote_completion_proof(
        self, tmp_path: Path, bucket_over_tmp: tuple[BucketStorageRoot, Path]
    ) -> None:
        data_root, remote_directory = bucket_over_tmp
        source_path = synthesize_episode(
            tmp_path / "source.mcap",
            SyntheticEpisodeSpec(duration_s=1.0, cameras=()),
        )
        app = hflow.App("bucket-sync-proof", data_root=data_root)
        asyncio.run(app.process(source_path, record=False, stages={hflow.Stage.SYNC}))
        episode_directory = next((remote_directory / "episodes").iterdir())
        published_canonical = episode_directory / "source.canonical.mcap"
        previous_bytes = published_canonical.read_bytes()

        source_path.write_bytes(b"not an mcap")
        with pytest.raises(InvalidMagic):
            asyncio.run(app.process(source_path, record=False, stages={hflow.Stage.SYNC}))

        assert published_canonical.read_bytes() == previous_bytes
        assert not (episode_directory / ".sync-complete.json").exists()
        with pytest.raises(FileNotFoundError, match="sync completion marker"):
            asyncio.run(app.process(source_path, record=False, stages={hflow.Stage.META}))


@pytest.mark.skipif(
    not os.environ.get("HFLOW_TEST_BUCKET_URL"),
    reason="set HFLOW_TEST_BUCKET_URL=gs://bucket/tmp-prefix to run live",
)
class TestLiveBucket:
    def test_live_round_trip(self, tmp_path: Path) -> None:
        base_url = os.environ["HFLOW_TEST_BUCKET_URL"].rstrip("/")
        root = BucketStorageRoot(f"{base_url}/storage-live-test", mirror=tmp_path / "mirror")
        key = "round-trip/probe.bin"
        try:
            root.write_bytes(key, b"live-payload")
            assert root.exists(key)
            assert root.file_size(key) == len(b"live-payload")
            assert root.fetch(key).read_bytes() == b"live-payload"
            assert root.write_bytes_if_absent(key, b"other") is False
            assert key in root.list_names("round-trip")
        finally:
            root.delete(key)


class TestHardening:
    """Regressions from the adversarial review of the bucket feature."""

    def test_reserved_suffix_keys_are_refused(
        self, tmp_path: Path, bucket_over_tmp: tuple[BucketStorageRoot, Path]
    ) -> None:
        # A real object named like a sidecar would collide with mirror
        # bookkeeping (fetch would overwrite it with etag text).
        root, _ = bucket_over_tmp
        with pytest.raises(ValueError, match="reserved"):
            root.write_bytes("landing/e.mcap.remote-etag", b"x")
        with pytest.raises(ValueError, match="reserved"):
            LocalStorageRoot(tmp_path).read_bytes("a/b.mirror-lock")

    def test_failed_download_leaves_no_temp_files(self, tmp_path: Path) -> None:
        from hflow.storage import _download_to_file_atomically

        class ExplodingStream:
            def __iter__(self):  # noqa: ANN204
                yield b"first-chunk"
                raise ConnectionError("link dropped mid-stream")

        destination = tmp_path / "mirror" / "episodes" / "e.mcap"
        with pytest.raises(ConnectionError):
            _download_to_file_atomically(ExplodingStream(), destination)
        assert not destination.exists()
        leftovers = list((tmp_path / "mirror").rglob("*"))
        assert [entry for entry in leftovers if entry.is_file()] == []

    def test_local_writes_honor_umask(self, tmp_path: Path) -> None:
        previous_umask = os.umask(0o022)
        try:
            root = LocalStorageRoot(tmp_path)
            root.write_bytes("catalog/format_version", b"v")
            source_file = tmp_path / "src.parquet"
            source_file.write_bytes(b"rows")
            root.store_file_if_absent(source_file, "catalog/episodes/x.parquet")
            for relative in ("catalog/format_version", "catalog/episodes/x.parquet"):
                mode = (tmp_path / relative).stat().st_mode & 0o777
                assert mode == 0o644, f"{relative} has mode {oct(mode)}"
        finally:
            os.umask(previous_umask)

    def test_empty_credential_env_vars_are_dropped(
        self, monkeypatch: pytest.MonkeyPatch, bucket_over_tmp: tuple[BucketStorageRoot, Path]
    ) -> None:
        root, _ = bucket_over_tmp
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "real-looking-value")
        root.write_bytes("marker", b"version")
        assert "AWS_ACCESS_KEY_ID" not in os.environ
        assert os.environ["AWS_SECRET_ACCESS_KEY"] == "real-looking-value"
