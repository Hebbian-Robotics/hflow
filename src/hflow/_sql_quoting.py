"""Shared quoting for strings and file paths handed to DuckDB.

``quote_sql_string`` is for queries that build a string value into the SQL text.
Values bound as query parameters must not be quoted with it, and neither must
identifiers, which use double quotes and different escaping.

Keep this module free of DuckDB imports so importing a utility stays cheap.
"""

import glob
from pathlib import Path


def quote_sql_string(value: str) -> str:
    """Return ``value`` as a single-quoted SQL literal, doubling any apostrophes."""
    return "'" + value.replace("'", "''") + "'"


def exact_path_pattern(path: Path) -> str:
    """Return a ``read_parquet`` pattern that matches only ``path``.

    DuckDB expands ``*``, ``?`` and ``[...]`` anywhere in a file path, even one
    bound as a query parameter, so ``run[1]/*.parquet`` reads the files in
    ``run1``. Append ``/*.parquet`` to the result for a whole directory.

    Not for a constrained connection: DuckDB checks its directory allowlist
    against the escaped pattern and refuses it.
    """
    return glob.escape(str(path))
