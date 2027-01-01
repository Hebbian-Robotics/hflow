"""Shared delivery verification outcomes for the CLI and Python callers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import assert_never


class VerificationReason(StrEnum):
    """Machine-readable reason for a verification finding."""

    MISSING = "missing"
    SIZE_MISMATCH = "size-mismatch"
    CONTENT_ID_MISMATCH = "content-id-mismatch"
    NO_RECEIPT = "no-receipt"


# Keep the original names as public aliases for callers that already import
# the reason constants.
REASON_MISSING = VerificationReason.MISSING
REASON_SIZE_MISMATCH = VerificationReason.SIZE_MISMATCH
REASON_CONTENT_ID_MISMATCH = VerificationReason.CONTENT_ID_MISMATCH
REASON_NO_RECEIPT = VerificationReason.NO_RECEIPT


class VerificationStatus(StrEnum):
    """Outcome of a verify that successfully read its receipt format."""

    OK = "ok"
    DAMAGED = "damaged"
    UNVERIFIABLE = "unverifiable"


@dataclass(frozen=True)
class VerificationFinding:
    """One claimed object that does not match its receipt."""

    uri: str
    reason: VerificationReason
    detail: str


@dataclass(frozen=True)
class VerificationReport:
    """Result of verifying a delivered artifact against its receipts.

    ``.ok`` is True when every claimed object still matches, including the
    empty-claim case (a readable receipt that lists nothing). ``status``
    distinguishes clean, damaged, and unverifiable (no receipt) so CLI exit
    codes stay distinct.
    """

    status: VerificationStatus
    findings: list[VerificationFinding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status is VerificationStatus.OK


def exit_code_for(report: VerificationReport) -> int:
    """Unreadable inputs exit with code 2 before a report exists."""
    if report.status is VerificationStatus.OK:
        return 0
    if report.status is VerificationStatus.DAMAGED:
        return 1
    if report.status is VerificationStatus.UNVERIFIABLE:
        return 3
    assert_never(report.status)
