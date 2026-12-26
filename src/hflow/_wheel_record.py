"""Wheel ``RECORD`` rows: parsing, serialization, digests and format validation."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath


class CythonOverlayApplyError(RuntimeError):
    """Raised before or during an overlay application that cannot finish safely."""


class _WheelRecordState(StrEnum):
    ORIGINAL = "original"
    PREPARED = "prepared"
    FINAL = "final"


@dataclass(frozen=True, slots=True)
class _WheelRecordRow:
    path: str
    hash_value: str
    size_value: str
    resolved_path: Path


@dataclass(frozen=True, slots=True)
class _ParsedWheelRecord:
    record_path: Path
    file_mode: int
    serialized_bytes: bytes
    rows: tuple[_WheelRecordRow, ...]


def _parse_wheel_record(
    serialized_record: bytes,
    *,
    installation_root: Path,
    record_path: Path,
) -> tuple[_WheelRecordRow, ...]:
    try:
        record_text = serialized_record.decode("utf-8")
        parsed_csv_rows = tuple(csv.reader(io.StringIO(record_text, newline=""), strict=True))
    except (UnicodeDecodeError, csv.Error) as error:
        raise CythonOverlayApplyError("wheel RECORD is not valid UTF-8 CSV") from error
    parsed_rows: list[_WheelRecordRow] = []
    recorded_paths: set[str] = set()
    resolved_paths: set[Path] = set()
    for csv_row in parsed_csv_rows:
        if len(csv_row) != 3:
            raise CythonOverlayApplyError("every wheel RECORD row must contain three fields")
        recorded_path_text, hash_value, size_value = csv_row
        if not recorded_path_text or "\x00" in recorded_path_text:
            raise CythonOverlayApplyError(
                f"wheel RECORD contains an invalid path: {recorded_path_text!r}"
            )
        if recorded_path_text in recorded_paths:
            raise CythonOverlayApplyError(
                f"wheel RECORD contains a duplicate path: {recorded_path_text}"
            )
        recorded_paths.add(recorded_path_text)
        resolved_path = _resolve_record_row_path(
            installation_root,
            recorded_path_text,
        )
        if resolved_path in resolved_paths:
            raise CythonOverlayApplyError(
                f"wheel RECORD contains duplicate path aliases: {recorded_path_text}"
            )
        resolved_paths.add(resolved_path)
        parsed_rows.append(
            _WheelRecordRow(recorded_path_text, hash_value, size_value, resolved_path)
        )

    absolute_record_path = _lexical_absolute_path(record_path)
    self_rows = [row for row in parsed_rows if row.resolved_path == absolute_record_path]
    if len(self_rows) != 1 or self_rows[0].hash_value or self_rows[0].size_value:
        raise CythonOverlayApplyError("wheel RECORD must contain its own unhashed row")
    return tuple(parsed_rows)


def _validate_wheel_record_metadata(record: _ParsedWheelRecord) -> None:
    for row in record.rows:
        if row.hash_value:
            hash_algorithm, separator, encoded_digest = row.hash_value.partition("=")
            if (
                separator != "="
                or hash_algorithm not in hashlib.algorithms_guaranteed
                or not encoded_digest
                or any(
                    character
                    not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
                    for character in encoded_digest
                )
            ):
                raise CythonOverlayApplyError(
                    f"wheel RECORD contains an invalid hash for {row.path}"
                )
            try:
                decoded_digest = _decode_wheel_record_digest(encoded_digest)
                expected_digest_size = hashlib.new(hash_algorithm).digest_size
            except (ValueError, TypeError) as error:
                raise CythonOverlayApplyError(
                    f"wheel RECORD contains an invalid hash for {row.path}"
                ) from error
            if not expected_digest_size or len(decoded_digest) != expected_digest_size:
                raise CythonOverlayApplyError(
                    f"wheel RECORD contains an invalid hash for {row.path}"
                )
        if row.size_value and (not row.size_value.isascii() or not row.size_value.isdecimal()):
            raise CythonOverlayApplyError(f"wheel RECORD contains an invalid size for {row.path}")


def _serialize_wheel_record(rows: Iterable[_WheelRecordRow]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    for row in sorted(rows, key=lambda candidate: candidate.path):
        writer.writerow((row.path, row.hash_value, row.size_value))
    return output.getvalue().encode("utf-8")


def _wheel_record_hash_from_manifest_sha256(manifest_sha256: str) -> str:
    _, hexadecimal_digest = manifest_sha256.split(":", maxsplit=1)
    encoded_digest = base64.urlsafe_b64encode(bytes.fromhex(hexadecimal_digest)).rstrip(b"=")
    return "sha256=" + encoded_digest.decode("ascii")


def _wheel_record_hash_from_bytes(contents: bytes) -> str:
    encoded_digest = base64.urlsafe_b64encode(hashlib.sha256(contents).digest()).rstrip(b"=")
    return "sha256=" + encoded_digest.decode("ascii")


def _decode_wheel_record_digest(encoded_digest: str) -> bytes:
    padding = "=" * (-len(encoded_digest) % 4)
    return base64.b64decode(
        encoded_digest + padding,
        altchars=b"-_",
        validate=True,
    )


def _resolve_record_row_path(installation_root: Path, serialized_path: str) -> Path:
    posix_path = PurePosixPath(serialized_path)
    if posix_path.is_absolute():
        return _lexical_absolute_path(Path(posix_path.as_posix()))
    return _lexical_absolute_path(installation_root.joinpath(*posix_path.parts))


def _lexical_absolute_path(path: Path) -> Path:
    # RECORD ownership is lexical; resolve() would follow attacker-controlled symlinks.
    return Path(os.path.abspath(os.fspath(path)))  # noqa: PTH100
