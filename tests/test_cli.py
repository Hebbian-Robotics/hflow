import json
import subprocess
import sys
from pathlib import Path

import pytest
from episode_test_helpers import synthesize_canonical_episode
from pytest import CaptureFixture

from hflow import __version__
from hflow.catalog import Catalog
from hflow.cli import main
from hflow.testing import SyntheticEpisodeSpec


def test_cli_version(capsys: CaptureFixture) -> None:
    assert main(["--version"]) == 0
    assert f"hflow {__version__}" in capsys.readouterr().out


def test_cli_manifest_prints_the_pipeline_manifest_json(
    tmp_path: Path, capsys: CaptureFixture
) -> None:
    pipeline_file = tmp_path / "kitchen.py"
    pipeline_file.write_text(
        "import hflow\n\n"
        "my_app = hflow.App('kitchen', data_root='./data', default_checks=())\n\n"
        '@my_app.check(version="1", critical=True)\n'
        "async def blackout(ep: hflow.Episode) -> hflow.CheckResult:\n"
        "    return hflow.CheckResult()\n"
    )
    exit_code = main(["manifest", "--pipeline", f"{pipeline_file}:my_app"])
    assert exit_code == 0
    manifest_payload = json.loads(capsys.readouterr().out)
    assert manifest_payload["pipeline_name"] == "kitchen"
    assert manifest_payload["hflow_version"] == __version__
    (check_entry,) = manifest_payload["checks"]
    assert check_entry["name"] == "blackout"
    assert check_entry["version"] == "1"
    assert check_entry["critical"] is True


def test_cli_defaults_follow_the_environment_data_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    workspace = tmp_path / "workspace"
    catalog = workspace / "catalog"
    monkeypatch.setenv("HFLOW_DATA_ROOT", str(workspace))
    assert main(["stale", "--pipeline-version", "abc"]) == 2
    assert str(catalog) in capsys.readouterr().err

    workspace.mkdir()
    catalog.touch()
    assert main(["catalog", "ui", "--no-browser"]) == 2
    assert str(catalog) in capsys.readouterr().err

    monkeypatch.setenv("HFLOW_DATA_ROOT", str(catalog))
    assert main(["up", "--pipeline", "p.py"]) == 2
    assert str(catalog) in capsys.readouterr().err

    monkeypatch.delenv("HFLOW_DATA_ROOT")
    assert main(["stale", "--pipeline-version", "abc"]) == 2
    assert "data/catalog" in capsys.readouterr().err


def test_cli_manifest_reports_a_broken_pipeline_instead_of_crashing(
    tmp_path: Path, capsys: CaptureFixture
) -> None:
    pipeline_file = tmp_path / "broken.py"
    pipeline_file.write_text("raise RuntimeError('boom at import')\n")
    exit_code = main(["manifest", "--pipeline", str(pipeline_file)])
    assert exit_code == 2
    assert "boom at import" in capsys.readouterr().err


def test_cli_manifest_does_not_inherit_a_pipeline_that_exits(
    tmp_path: Path, capsys: CaptureFixture
) -> None:
    pipeline_file = tmp_path / "guarded.py"
    pipeline_file.write_text("import sys\n\nsys.exit('set ROBOT_FLEET')\n")
    exit_code = main(["manifest", "--pipeline", str(pipeline_file)])
    assert exit_code == 2
    error_output = capsys.readouterr().err
    assert str(pipeline_file) in error_output
    assert "set ROBOT_FLEET" in error_output


def _run_module(*args: str) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(
        [sys.executable, "-m", "hflow", *args], capture_output=True, text=True, check=False
    )


def _run_script(*args: str) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(["hflow", *args], capture_output=True, text=True, check=False)


def test_module_and_console_script_report_the_same_doctor_verdict(tmp_path: Path) -> None:
    canonical = synthesize_canonical_episode(
        tmp_path, SyntheticEpisodeSpec(duration_s=1.0, cameras=())
    )
    for recording, expected_status in [(canonical, 0), (tmp_path / "missing.mcap", 2)]:
        module = _run_module("doctor", str(recording))
        script = _run_script("doctor", str(recording))
        assert module.returncode == expected_status
        assert script.returncode == expected_status
        assert module.stdout == script.stdout


@pytest.mark.parametrize("scheme", ["s3", "gs", "az"])
def test_catalog_ui_cli_accepts_bucket_catalog_urls(
    scheme: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hflow.catalog_ui import CatalogUiSettings

    served_catalog_roots: list[str] = []

    def record_serve(settings: CatalogUiSettings) -> None:
        served_catalog_roots.append(str(settings.catalog_root))

    monkeypatch.setattr("hflow.catalog_ui.serve_catalog_ui", record_serve)
    catalog_url = f"{scheme}://robot-data/production/catalog"

    exit_code = main(["catalog", "ui", "--no-browser", "--catalog", catalog_url])

    assert exit_code == 0
    assert served_catalog_roots == [catalog_url]


def test_catalog_ui_cli_reports_a_missing_remote_catalog_marker(
    monkeypatch: pytest.MonkeyPatch, capsys: CaptureFixture
) -> None:
    def raise_missing_marker(_settings: object) -> None:
        raise FileNotFoundError(
            "gs://robot-data/production/catalog is not a catalog root "
            "(no format_version marker); expected the location a Catalog was "
            "created with, e.g. <data_root>/catalog"
        )

    monkeypatch.setattr("hflow.catalog_ui.serve_catalog_ui", raise_missing_marker)

    exit_code = main(
        [
            "catalog",
            "ui",
            "--no-browser",
            "--catalog",
            "gs://robot-data/production/catalog",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.err.startswith("catalog ui:")
    assert "format_version" in captured.err


def test_catalog_ui_cli_reports_a_missing_bucket_extra(
    monkeypatch: pytest.MonkeyPatch, capsys: CaptureFixture
) -> None:
    def raise_missing_obstore() -> object:
        raise ModuleNotFoundError(
            "bucket storage roots need the optional obstore backend -- install the "
            'extra: pip install "hflow[bucket]" (uv: uv add "hflow[bucket]")'
        )

    monkeypatch.setattr("hflow.storage._load_obstore", raise_missing_obstore)

    exit_code = main(
        ["catalog", "ui", "--no-browser", "--catalog", "s3://robot-data/production/catalog"]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.err.startswith("catalog ui:")
    assert "hflow[bucket]" in captured.err


def test_catalog_ui_cli_reports_a_bucket_credentials_error(
    monkeypatch: pytest.MonkeyPatch, capsys: CaptureFixture
) -> None:
    from obstore.exceptions import UnauthenticatedError

    def raise_credentials_error(_settings: object) -> None:
        raise UnauthenticatedError("provider credentials are unavailable")

    monkeypatch.setattr("hflow.catalog_ui.serve_catalog_ui", raise_credentials_error)

    exit_code = main(
        ["catalog", "ui", "--no-browser", "--catalog", "s3://robot-data/production/catalog"]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.err == "catalog ui: provider credentials are unavailable\n"


def test_catalog_ui_cli_does_not_hide_programming_errors_for_bucket_catalogs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_programming_error(_settings: object) -> None:
        raise RuntimeError("unexpected implementation bug")

    monkeypatch.setattr("hflow.catalog_ui.serve_catalog_ui", raise_programming_error)

    with pytest.raises(RuntimeError, match="unexpected implementation bug"):
        main(["catalog", "ui", "--no-browser", "--catalog", "gs://robot-data/catalog"])


def test_import_lerobot_cli_reports_a_missing_bucket_extra(
    monkeypatch: pytest.MonkeyPatch, capsys: CaptureFixture
) -> None:
    def raise_missing_obstore(**_kwargs: object) -> list[str]:
        raise ModuleNotFoundError(
            "bucket storage roots need the optional obstore backend -- install the "
            'extra: pip install "hflow[bucket]" (uv: uv add "hflow[bucket]")'
        )

    monkeypatch.setattr("hflow.importers.lerobot.import_lerobot_dataset", raise_missing_obstore)

    exit_code = main(
        [
            "import",
            "lerobot",
            "--repo",
            "lerobot/pusht",
            "--output-dir",
            "s3://robot-data/production",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.err.startswith("import lerobot:")
    assert "hflow[bucket]" in captured.err


def test_import_lerobot_cli_reports_a_bucket_credentials_error(
    monkeypatch: pytest.MonkeyPatch, capsys: CaptureFixture
) -> None:
    from obstore.exceptions import UnauthenticatedError

    def raise_credentials_error(**_kwargs: object) -> list[str]:
        raise UnauthenticatedError("provider credentials are unavailable")

    monkeypatch.setattr("hflow.importers.lerobot.import_lerobot_dataset", raise_credentials_error)

    exit_code = main(
        [
            "import",
            "lerobot",
            "--repo",
            "lerobot/pusht",
            "--output-dir",
            "s3://robot-data/production",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.err == "import lerobot: provider credentials are unavailable\n"


def test_cli_curate_unknown_output_scheme(tmp_path: Path, capsys: CaptureFixture[str]) -> None:
    """Report the unsupported scheme without writing a partial manifest."""
    catalog_root = tmp_path / "catalog"
    Catalog(catalog_root)

    result = main(
        [
            "curate",
            "SELECT 1 AS one",
            "--catalog",
            str(catalog_root),
            "--output",
            "gcs://bucket/manifest.parquet",
        ]
    )

    assert result == 2
    assert "gcs" in capsys.readouterr().err
    assert not list(tmp_path.rglob("manifest.parquet"))


def test_cli_curate_file_output_scheme_is_case_insensitive(tmp_path: Path) -> None:
    """The CLI accepts both local file scheme spellings."""
    catalog_root = tmp_path / "catalog"
    Catalog(catalog_root)
    for scheme, filename in (("file", "lower.parquet"), ("FILE", "upper.parquet")):
        manifest = tmp_path / "output" / filename
        result = main(
            [
                "curate",
                "SELECT 1 AS one",
                "--catalog",
                str(catalog_root),
                "--output",
                f"{scheme}://{manifest}",
            ]
        )
        assert result == 0
        assert manifest.is_file()


def test_import_lerobot_cli_preserves_bucket_url_and_repeated_episode_indexes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: dict[str, object] = {}

    def record(**kwargs: object) -> list[str]:
        received.update(kwargs)
        return []

    monkeypatch.setattr("hflow.importers.lerobot.import_lerobot_dataset", record)

    exit_code = main(
        [
            "import",
            "lerobot",
            "--repo",
            "lerobot/pusht",
            "--output-dir",
            "s3://robot-data/production",
            "--episode-index",
            "0",
            "--episode-index",
            "4",
        ]
    )

    assert exit_code == 0
    assert received["output_dir"] == "s3://robot-data/production"
    assert received["episode_index"] == [0, 4]
