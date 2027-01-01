"""Local and bucket data roots.

Bucket roots stage files in a local mirror. Append-only catalog entries
are final once present. Mutable objects need an etag match for reuse.
"""

import errno
import fcntl
import hashlib
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Generator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from hflow.cache import user_cache_dir

logger = logging.getLogger(__name__)

# Schemes obstore's from_url() accepts that name an object store we support.
# file:// maps to a LocalStorageRoot instead (same semantics, no obstore);
# http(s) is excluded on purpose -- a bare web server has no create-if-absent
# or listing contract, so the catalog's durability idioms cannot hold there.
BUCKET_URL_SCHEMES = frozenset({"s3", "gs", "az", "abfs", "abfss", "azure"})

_ETAG_SIDECAR_SUFFIX = ".remote-etag"
_MIRROR_LOCK_SUFFIX = ".mirror-lock"
_RESERVED_KEY_SUFFIXES = (_ETAG_SIDECAR_SUFFIX, _MIRROR_LOCK_SUFFIX)

_OBSTORE_INSTALL_HINT = (
    "bucket storage roots need the optional obstore backend -- install the "
    'extra: pip install "hflow[bucket]" (uv: uv add "hflow[bucket]")'
)


# Empty Compose credentials block metadata-server authentication.
_CREDENTIAL_ENV_VARS = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_ENDPOINT_URL",
    "AWS_ALLOW_HTTP",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_SERVICE_ACCOUNT",
    "GOOGLE_SERVICE_ACCOUNT_KEY",
    "AZURE_STORAGE_ACCOUNT_NAME",
    "AZURE_STORAGE_ACCOUNT_KEY",
    "AZURE_STORAGE_SAS_KEY",
    "AZURE_STORAGE_TOKEN",
)


def _load_obstore() -> Any:
    """Import obstore lazily so local-path roots never require the extra."""
    for variable_name in _CREDENTIAL_ENV_VARS:
        if os.environ.get(variable_name) == "":
            del os.environ[variable_name]
    try:
        import obstore
        import obstore.exceptions
        import obstore.store
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(_OBSTORE_INSTALL_HINT) from error
    return obstore


def _refuse_unusable_file_path(path: Path) -> None:
    # Keep FileNotFoundError for existing callers, with errno distinguishing directories.
    if path.is_dir():
        raise FileNotFoundError(errno.EISDIR, os.strerror(errno.EISDIR), str(path))
    if not path.is_file():
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))


def is_bucket_url(value: str) -> bool:
    """Whether ``value`` is an object-store URL (``gs://bucket/...`` etc.)."""
    scheme, separator, _rest = value.partition("://")
    return bool(separator) and scheme.lower() in BUCKET_URL_SCHEMES


def _validated_relative_key(relative: str) -> str:
    """Reject anchored paths on every host, including drive-relative keys like C:foo."""
    key = PurePosixPath(str(relative).replace("\\", "/"))
    if not str(key) or str(key) == ".":
        raise ValueError("storage key must not be empty")
    if key.is_absolute() or PureWindowsPath(str(key)).drive or ".." in key.parts:
        raise ValueError(
            f"storage key {relative!r} must be relative to the storage root "
            "(no leading '/', no '..', no Windows drive letter)"
        )
    if key.name.endswith(_RESERVED_KEY_SUFFIXES):
        raise ValueError(
            f"storage key {relative!r} ends with a suffix reserved for mirror "
            f"bookkeeping files ({', '.join(_RESERVED_KEY_SUFFIXES)}); rename the file"
        )
    return str(key)


def _default_mirror_directory(url: str) -> Path:
    override = os.environ.get("HFLOW_MIRROR_DIR")
    base_directory = Path(override) if override else user_cache_dir("mirrors")
    url_digest = hashlib.sha256(url.encode()).hexdigest()[:12]
    return base_directory / url_digest


def _apply_default_permissions(path: Path) -> None:
    """Give a temp-created file the conventional umask-honoring mode.

    ``NamedTemporaryFile``/``mkstemp`` create files ``0600`` regardless of
    umask; files renamed from them into a shared data root would then be
    unreadable to teammates and other tools (DuckDB over a team NFS mount).
    Secrets that genuinely need ``0600`` (the bundle ``.env``) set it
    themselves, deliberately.
    """
    current_umask = os.umask(0)
    os.umask(current_umask)
    path.chmod(0o666 & ~current_umask)


@contextmanager
def _mirror_entry_lock(entry_file: Path) -> Generator[None, None, None]:
    """Serialize the two renames so a current etag cannot mask stale bytes."""
    lock_file = entry_file.with_name(entry_file.name + _MIRROR_LOCK_SUFFIX)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with lock_file.open("a") as lock_stream:
        fcntl.flock(lock_stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_stream, fcntl.LOCK_UN)


def _write_local_bytes_atomically(destination: Path, data: bytes) -> None:
    """Replace one local file only after all bytes are written to a temp file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_stream:
        temporary_stream.write(data)
        temporary_path = Path(temporary_stream.name)
    try:
        _apply_default_permissions(temporary_path)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _etag_sidecar(mirror_file: Path) -> Path:
    return mirror_file.with_name(mirror_file.name + _ETAG_SIDECAR_SUFFIX)


def _record_mirror_etag(mirror_file: Path, etag: str | None) -> None:
    sidecar = _etag_sidecar(mirror_file)
    if etag is None:
        sidecar.unlink(missing_ok=True)
    else:
        _write_local_bytes_atomically(sidecar, etag.encode())


def _copy_local_file_atomically(source: Path, destination: Path) -> None:
    """Copy a local file without exposing a partial destination."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_stream:
        temporary_path = Path(temporary_stream.name)
    try:
        shutil.copyfile(source, temporary_path)
        _apply_default_permissions(temporary_path)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _download_to_file_atomically(get_result: Any, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_stream = tempfile.NamedTemporaryFile(  # noqa: SIM115 -- closed by the with below
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".downloading",
        delete=False,
    )
    temporary_file = Path(temporary_stream.name)
    try:
        with temporary_stream:
            for chunk in get_result:
                temporary_stream.write(chunk)
        _apply_default_permissions(temporary_file)
        temporary_file.replace(destination)
    finally:
        temporary_file.unlink(missing_ok=True)


@dataclass(frozen=True)
class LocalStorageRoot:
    """A data root on the local filesystem -- the pure-stdlib fast path.

    Operations mirror :class:`BucketStorageRoot` exactly so orchestration
    code can hold either; here ``fetch`` and ``publish`` are (near) no-ops
    because the root already IS local.
    """

    path: Path

    def __str__(self) -> str:
        return str(self.path)

    @property
    def workspace(self) -> Path:
        """Where run outputs are staged locally: the root itself."""
        return self.path

    def child(self, name: str) -> "LocalStorageRoot":
        return LocalStorageRoot(self.path / _validated_relative_key(name))

    def exists(self, relative: str) -> bool:
        return (self.path / _validated_relative_key(relative)).is_file()

    def file_size(self, relative: str) -> int:
        return (self.path / _validated_relative_key(relative)).stat().st_size

    def read_bytes(self, relative: str) -> bytes:
        return (self.path / _validated_relative_key(relative)).read_bytes()

    def write_bytes(self, relative: str, data: bytes) -> None:
        destination = self.path / _validated_relative_key(relative)
        _write_local_bytes_atomically(destination, data)

    def write_bytes_if_absent(self, relative: str, data: bytes) -> bool:
        """Create the file with ``data`` unless it exists; True when created."""
        destination = self.path / _validated_relative_key(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_stream:
            temporary_stream.write(data)
            temporary_path = Path(temporary_stream.name)
        try:
            _apply_default_permissions(temporary_path)
            os.link(temporary_path, destination)
        except FileExistsError:
            return False
        finally:
            temporary_path.unlink(missing_ok=True)
        return True

    def store_file_if_absent(self, local_file: Path, relative: str) -> bool:
        """Link a complete copy into place only if the destination is absent."""
        destination = self.path / _validated_relative_key(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_stream:
            temporary_destination = Path(temporary_stream.name)
        try:
            shutil.copyfile(local_file, temporary_destination)
            _apply_default_permissions(temporary_destination)
            try:
                os.link(temporary_destination, destination)
            except FileExistsError:
                return False
        finally:
            temporary_destination.unlink(missing_ok=True)
        return True

    def list_names(self, prefix: str = "") -> list[str]:
        """Relative POSIX keys of every file under ``prefix``, sorted."""
        base = self.path / _validated_relative_key(prefix) if prefix else self.path
        if not base.is_dir():
            return []
        return sorted(
            str(entry.relative_to(self.path).as_posix())
            for entry in base.rglob("*")
            if entry.is_file()
        )

    def fetch(self, relative: str) -> Path:
        """The local file at ``relative`` (it already lives here)."""
        local_file = self.path / _validated_relative_key(relative)
        _refuse_unusable_file_path(local_file)
        return local_file

    def uri_for(self, relative: str) -> str:
        """Absolute filesystem URI for a storage-relative file."""
        return str((self.path / _validated_relative_key(relative)).resolve())

    def delete(self, relative: str) -> None:
        """Remove a file if present."""
        (self.path / _validated_relative_key(relative)).unlink(missing_ok=True)

    def sync_into_mirror(self, prefixes: tuple[str, ...]) -> Path:
        """Local roots already are their complete materialized workspace."""
        del prefixes
        return self.path

    def publish(self, local_file: Path, relative: str) -> str:
        """Place ``local_file`` at ``relative``; returns the destination URI.

        A no-op when the file already is the destination (the common case for
        a local root: runs write in place).
        """
        destination = self.path / _validated_relative_key(relative)
        if local_file.resolve() != destination.resolve():
            _copy_local_file_atomically(local_file, destination)
        return self.uri_for(relative)


class BucketStorageRoot:
    """A data root at an object-store prefix, obstore-backed.

    See the module docstring for the spool-through-mirror model. Instances
    are cheap to construct; the store client is built lazily on first I/O
    (which is also where a missing ``hflow[bucket]`` extra is reported).

    :param url: The prefix URL, e.g. ``gs://bucket/robot-data`` (trailing
        slashes are stripped so joins never double them).
    :param mirror: The local mirror directory; defaults to a stable per-URL
        cache directory (see :func:`_default_mirror_directory`).
    :param store_options: Explicit per-root store configuration forwarded to
        ``obstore.store.from_url`` (credentials, region, endpoint overrides).
        ``None`` keeps today's behavior: the provider's ambient environment.
        This is the injection seam for scoped per-workspace credentials -- a
        control plane can hold several roots with distinct credentials in one
        process instead of mutating ``os.environ``. Values may be secrets, so
        they are never written to disk or included in ``repr``.
    """

    def __init__(
        self,
        url: str,
        *,
        mirror: Path | None = None,
        store_options: dict[str, Any] | None = None,
    ) -> None:
        normalized_url = url.rstrip("/")
        _scheme, separator, remainder = normalized_url.partition("://")
        # Absolute file URLs have an empty authority.
        if not separator or (_scheme.lower() != "file" and not remainder.partition("/")[0]):
            raise ValueError(
                f"bucket URL {url!r} names no bucket/container -- expected e.g. gs://bucket/prefix"
            )
        self.url = normalized_url
        self.mirror = mirror if mirror is not None else _default_mirror_directory(normalized_url)
        self.store_options: dict[str, Any] = dict(store_options) if store_options else {}
        self._store: Any | None = None

    def __str__(self) -> str:
        return self.url

    def __repr__(self) -> str:
        return f"BucketStorageRoot({self.url!r}, mirror={str(self.mirror)!r})"

    @property
    def workspace(self) -> Path:
        """The local mirror directory run outputs are staged in (created)."""
        self.mirror.mkdir(parents=True, exist_ok=True)
        breadcrumb = self.mirror / ".mirror-of"
        if not breadcrumb.exists():
            breadcrumb.write_text(self.url + "\n")
        return self.mirror

    def child(self, name: str) -> "BucketStorageRoot":
        validated_name = _validated_relative_key(name)
        return BucketStorageRoot(
            f"{self.url}/{validated_name}",
            mirror=self.mirror / validated_name,
            store_options=self.store_options or None,
        )

    def uri_for(self, relative: str) -> str:
        return f"{self.url}/{_validated_relative_key(relative)}"

    def _get_store(self) -> Any:
        if self._store is None:
            obstore = _load_obstore()
            store_options: dict[str, Any] = (
                {"mkdir": True} if self.url.startswith("file://") else {}
            )
            store_options.update(self.store_options)
            self._store = obstore.store.from_url(self.url, **store_options)
        return self._store

    def exists(self, relative: str) -> bool:
        obstore = _load_obstore()
        try:
            obstore.head(self._get_store(), _validated_relative_key(relative))
        except FileNotFoundError:
            return False
        return True

    def file_size(self, relative: str) -> int:
        obstore = _load_obstore()
        return int(obstore.head(self._get_store(), _validated_relative_key(relative))["size"])

    def read_bytes(self, relative: str) -> bytes:
        obstore = _load_obstore()
        return bytes(obstore.get(self._get_store(), _validated_relative_key(relative)).bytes())

    def write_bytes(self, relative: str, data: bytes) -> None:
        obstore = _load_obstore()
        obstore.put(self._get_store(), _validated_relative_key(relative), data)

    def write_bytes_if_absent(self, relative: str, data: bytes) -> bool:
        """Atomic create-if-absent (``PutMode::Create``); True when created.

        This is the object-store-native form of the catalog's append idiom:
        the store itself refuses the second writer, so two workers appending
        the same content-named file can never corrupt or duplicate it.
        """
        obstore = _load_obstore()
        try:
            obstore.put(self._get_store(), _validated_relative_key(relative), data, mode="create")
        except obstore.exceptions.AlreadyExistsError:
            return False
        return True

    def store_file_if_absent(self, local_file: Path, relative: str) -> bool:
        """Upload ``local_file`` at ``relative`` unless the object exists.

        On success the mirror is warmed with a copy, so a later read of the
        same file never re-downloads it.
        """
        key = _validated_relative_key(relative)
        obstore = _load_obstore()
        try:
            result = obstore.put(self._get_store(), key, local_file, mode="create")
        except obstore.exceptions.AlreadyExistsError:
            return False
        self._warm_mirror(local_file, key, result.get("e_tag"))
        return True

    def list_names(self, prefix: str = "") -> list[str]:
        """Relative POSIX keys of every object under ``prefix``, sorted."""
        obstore = _load_obstore()
        list_prefix = f"{_validated_relative_key(prefix)}/" if prefix else None
        names: list[str] = []
        for batch in obstore.list(self._get_store(), list_prefix):
            names.extend(str(meta["path"]) for meta in batch)
        return sorted(names)

    def fetch(self, relative: str) -> Path:
        """Reuse cached bytes only if their etag matches the remote object."""
        key = _validated_relative_key(relative)
        local_file = self.mirror / key
        sidecar = _etag_sidecar(local_file)
        obstore = _load_obstore()
        store = self._get_store()
        remote_etag = obstore.head(store, key)["e_tag"]
        with _mirror_entry_lock(local_file):
            if (
                local_file.is_file()
                and remote_etag is not None
                and sidecar.is_file()
                and sidecar.read_text() == remote_etag
            ):
                return local_file
            if not local_file.is_file():
                refresh_reason = "missing"
            elif remote_etag is None:
                refresh_reason = "no remote etag"
            else:
                refresh_reason = "stale"
            logger.debug("downloading %s into the mirror (%s)", key, refresh_reason)
            get_result = obstore.get(store, key)
            # An object can change between HEAD and GET. Record the etag of the bytes read.
            downloaded_etag = get_result.meta["e_tag"]
            _download_to_file_atomically(get_result, local_file)
            _record_mirror_etag(local_file, downloaded_etag)
        return local_file

    def publish(self, local_file: Path, relative: str) -> str:
        """Upload ``local_file`` to ``relative`` (overwrite); returns its URL.

        Overwrite is the correct verb here: canonical episodes and artifacts
        are re-published when their inputs or step versions change, and the
        catalog -- not object identity -- carries the versioning story.
        """
        key = _validated_relative_key(relative)
        obstore = _load_obstore()
        result = obstore.put(self._get_store(), key, local_file)
        self._warm_mirror(local_file, key, result.get("e_tag"))
        return f"{self.url}/{key}"

    def delete(self, relative: str) -> None:
        """Remove an object and its mirror entry if either exists."""
        key = _validated_relative_key(relative)
        obstore = _load_obstore()
        with suppress(FileNotFoundError):
            obstore.delete(self._get_store(), key)
        mirror_file = self.mirror / key
        mirror_file.unlink(missing_ok=True)
        _record_mirror_etag(mirror_file, None)

    def sync_into_mirror(self, prefixes: tuple[str, ...]) -> Path:
        """Download everything under ``prefixes`` the mirror lacks; return it.

        Existence is the only check: this is reserved for append-only,
        content-named trees (the catalog tables), where a file that exists
        locally is final by convention. Mutable files go through
        :meth:`fetch` and its etag sidecar instead.
        """
        obstore = _load_obstore()
        store = self._get_store()
        mirror = self.workspace
        downloaded = 0
        transferred_bytes = 0
        started = time.monotonic()
        for prefix in prefixes:
            for name in self.list_names(prefix):
                local_file = mirror / name
                if local_file.is_file():
                    continue
                # No lock or sidecar: immutable-file convention -- concurrent
                # syncers can only write identical bytes, and the replace is
                # atomic either way.
                get_result = obstore.get(store, name)
                transferred_bytes += get_result.meta["size"]
                _download_to_file_atomically(get_result, local_file)
                downloaded += 1
        if downloaded:
            logger.info(
                "synced %d object(s) (%d bytes) into the mirror in %.2fs",
                downloaded,
                transferred_bytes,
                time.monotonic() - started,
            )
        return mirror

    def _warm_mirror(self, local_file: Path, key: str, etag: str | None) -> None:
        """After an upload, make the mirror agree with what was uploaded."""
        mirror_file = self.mirror / key
        with _mirror_entry_lock(mirror_file):
            if local_file.resolve() != mirror_file.resolve():
                _copy_local_file_atomically(local_file, mirror_file)
            _record_mirror_etag(mirror_file, etag)


StorageRoot = LocalStorageRoot | BucketStorageRoot


def parse_storage_root(value: "str | Path | StorageRoot") -> StorageRoot:
    """Parse a data-root value at the boundary into its storage type.

    Accepted forms: an existing :data:`StorageRoot` (passed through), a
    ``Path`` or plain path string (local), ``file://`` URLs (local), and
    object-store URLs with a scheme in :data:`BUCKET_URL_SCHEMES` (bucket).
    Anything else -- above all a typo'd or unsupported scheme -- is refused
    loudly rather than treated as a strange directory name.
    """
    if isinstance(value, LocalStorageRoot | BucketStorageRoot):
        return value
    if isinstance(value, Path):
        return LocalStorageRoot(value)
    scheme, separator, remainder = value.partition("://")
    if not separator:
        if not value.strip():
            raise ValueError(f"storage root {value!r} must be a directory path or bucket URL")
        return LocalStorageRoot(Path(value))
    normalized_scheme = scheme.lower()
    if normalized_scheme == "file":
        if not remainder.startswith("/"):
            raise ValueError(
                f"file URL {value!r} must be absolute (file:///abs/path); "
                "for a relative directory pass the plain path"
            )
        return LocalStorageRoot(Path(remainder))
    if normalized_scheme in BUCKET_URL_SCHEMES:
        return BucketStorageRoot(value)
    raise ValueError(
        f"unsupported storage scheme {scheme!r} in {value!r} -- supported: a local path, "
        f"file://, or an object-store URL ({', '.join(sorted(BUCKET_URL_SCHEMES))})"
    )


def fetch_uri(uri: "str | Path") -> Path:
    """One-off fetch of a full URI (or local path) to a readable local file.

    Bucket URLs spool into the mirror of their parent prefix (etag-cached, so
    repeated fetches of an unchanged object cost one HEAD). Used by consumers
    that take a single file rather than a data root -- ``hflow doctor``,
    one-off ``app.process("gs://...")`` sources.
    """
    if isinstance(uri, str) and is_bucket_url(uri):
        bucket, _, object_key = uri.partition("://")[2].partition("/")
        if not bucket:
            raise ValueError(f"bucket URI {uri!r} names no bucket")
        if not object_key or object_key.endswith("/"):
            raise ValueError(f"bucket URI {uri!r} names no object")
        parent_url, _, name = uri.rpartition("/")
        return BucketStorageRoot(parent_url).fetch(name)
    local_file = Path(uri)
    _refuse_unusable_file_path(local_file)
    return local_file
