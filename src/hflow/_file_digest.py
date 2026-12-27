"""Streaming digests for local files."""

import hashlib
from pathlib import Path


def sha256_hex_of_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()
