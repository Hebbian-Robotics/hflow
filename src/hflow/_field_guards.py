"""Refine numeric settings without coercion. Booleans are never numeric settings."""

import math
from numbers import Real
from typing import SupportsFloat


def require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    return value


def require_format_version(value: object, name: str, *, supported: int, source: str) -> int:
    version = require_int(value, f"{name} in {source}")
    if version != supported:
        raise ValueError(f"{source} has {name} {version}; this build reads version {supported}")
    return version


def require_float(value: object, name: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be an int or float, got {type(value).__name__}")
    return value


def require_positive_int(value: object, name: str) -> int:
    number = require_int(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be > 0, got {number}")
    return number


def require_non_negative_int(value: object, name: str) -> int:
    number = require_int(value, name)
    if number < 0:
        raise ValueError(f"{name} must be >= 0, got {number}")
    return number


def require_int_in_range(value: object, name: str, *, minimum: int, maximum: int) -> int:
    number = require_int(value, name)
    if not minimum <= number <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}], got {number}")
    return number


def _require_finite(value: SupportsFloat, name: str) -> None:
    try:
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value}")
    except OverflowError:
        raise ValueError(f"{name} value is too large") from None


def require_finite_float(value: object, name: str) -> int | float:
    number = require_float(value, name)
    _require_finite(number, name)
    return number


def require_positive_float(value: object, name: str) -> int | float:
    number = require_finite_float(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be > 0, got {number}")
    return number


def require_non_negative_float(value: object, name: str) -> int | float:
    number = require_finite_float(value, name)
    if number < 0:
        raise ValueError(f"{name} must be >= 0, got {number}")
    return number


def require_non_negative_real(value: object, name: str) -> Real:
    """Preserve batching's finite, non-negative Real contract, excluding bool."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    _require_finite(value, name)
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value
