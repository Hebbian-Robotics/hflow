"""Shared quoting for string literals embedded in DuckDB SQL text.

Bind values as query parameters wherever DuckDB accepts them. This helper is
for the places that need a literal in the statement itself, such as a ``COPY``
destination or SQL text handed to another caller. It does not quote
identifiers, which use double quotes and different escaping.

Keep this module free of DuckDB imports so importing a utility stays cheap.
"""


def quote_sql_string(value: str) -> str:
    """Return ``value`` as a single-quoted SQL literal, doubling any apostrophes."""
    return "'" + value.replace("'", "''") + "'"
