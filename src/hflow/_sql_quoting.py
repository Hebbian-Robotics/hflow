"""Shared quoting for string literals embedded in DuckDB SQL text.

This helper is for queries that build a string value into the SQL text. Values
bound as query parameters must not be quoted with it, and neither must
identifiers, which use double quotes and different escaping.

Keep this module free of DuckDB imports so importing a utility stays cheap.
"""


def quote_sql_string(value: str) -> str:
    """Return ``value`` as a single-quoted SQL literal, doubling any apostrophes."""
    return "'" + value.replace("'", "''") + "'"
