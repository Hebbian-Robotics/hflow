"""Discovery of installed native-video providers."""

import logging
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest

from hflow import providers
from hflow.providers import discover_providers


class DummyVllmVideoProvider:
    """A well-formed provider, as a plugin package would ship it."""

    name = "dummy-vllm"
    protocol = "vllm-video"

    def prepare_video_request(self, video_path: Path, prompt: str) -> dict[str, object]:
        return {}


class MissingMethodProvider:
    """Has the identity properties but no prepare_video_request."""

    name = "incomplete"
    protocol = "nothing"


class ExplodingConstructorProvider:
    name = "exploding"
    protocol = "boom"

    def __init__(self) -> None:
        raise RuntimeError("constructor requires configuration we do not have")

    def prepare_video_request(self, video_path: Path, prompt: str) -> dict[str, object]:
        return {}


class MisnamedProvider(DummyVllmVideoProvider):
    name = "actual-name"


PREBUILT_INSTANCE = DummyVllmVideoProvider()


def _register_entry_points(
    monkeypatch: pytest.MonkeyPatch, *name_value_pairs: tuple[str, str]
) -> None:
    """Make discovery see exactly these entry points in the provider group."""
    fake_entry_points = [
        EntryPoint(name=name, value=value, group="hflow.video_providers")
        for name, value in name_value_pairs
    ]

    def entry_points_stub(*, group: str) -> list[EntryPoint]:
        return [entry for entry in fake_entry_points if entry.group == group]

    monkeypatch.setattr(providers, "entry_points", entry_points_stub)


def test_registered_provider_class_is_discovered(monkeypatch: pytest.MonkeyPatch) -> None:
    _register_entry_points(monkeypatch, ("dummy-vllm", f"{__name__}:DummyVllmVideoProvider"))
    discovered = discover_providers()
    assert set(discovered) == {"dummy-vllm"}
    provider = discovered["dummy-vllm"]
    assert provider.protocol == "vllm-video"
    assert isinstance(provider, DummyVllmVideoProvider)


@pytest.mark.parametrize(
    ("entry_points", "expected_provider_names", "warning_fragment"),
    [
        pytest.param(
            (
                ("broken", "package_that_does_not_exist:Provider"),
                ("dummy-vllm", f"{__name__}:DummyVllmVideoProvider"),
            ),
            {"dummy-vllm"},
            "failed to load",
            id="unimportable-entry-point",
        ),
        pytest.param(
            (("incomplete", f"{__name__}:MissingMethodProvider"),),
            set(),
            "does not satisfy",
            id="object-not-satisfying-protocol",
        ),
        pytest.param(
            (("exploding", f"{__name__}:ExplodingConstructorProvider"),),
            set(),
            "instantiating",
            id="failing-constructor",
        ),
    ],
)
def test_an_unusable_entry_point_warns_and_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    entry_points: tuple[tuple[str, str], ...],
    expected_provider_names: set[str],
    warning_fragment: str,
) -> None:
    _register_entry_points(monkeypatch, *entry_points)
    with caplog.at_level(logging.WARNING, logger="hflow.providers"):
        discovered = discover_providers()
    assert set(discovered) == expected_provider_names
    assert any(warning_fragment in record.message for record in caplog.records)


def test_duplicate_provider_name_keeps_the_first_and_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _register_entry_points(
        monkeypatch,
        ("dummy-vllm", f"{__name__}:PREBUILT_INSTANCE"),
        ("dummy-vllm", f"{__name__}:DummyVllmVideoProvider"),
    )
    with caplog.at_level(logging.WARNING, logger="hflow.providers"):
        discovered = discover_providers()
    assert discovered["dummy-vllm"] is PREBUILT_INSTANCE
    assert any("duplicate video provider name" in record.message for record in caplog.records)


def test_entry_point_name_drift_warns_but_registers_under_provider_name(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _register_entry_points(monkeypatch, ("stale-metadata-name", f"{__name__}:MisnamedProvider"))
    with caplog.at_level(logging.WARNING, logger="hflow.providers"):
        discovered = discover_providers()
    assert set(discovered) == {"actual-name"}
    assert any("registering under" in record.message for record in caplog.records)
