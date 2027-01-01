"""Public API compatibility and dependency isolation for utility consumers."""

import subprocess
import sys
from pathlib import Path


def test_import_preserves_application_logging_and_propagates_records() -> None:
    application = """
import logging

root_logger = logging.getLogger()
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("host %(name)s %(levelname)s %(message)s"))
root_logger.addHandler(handler)
root_logger.setLevel(logging.INFO)
handlers_before = tuple(root_logger.handlers)
import hflow

assert tuple(root_logger.handlers) == handlers_before
assert root_logger.level == logging.INFO
logging.getLogger("hflow.embedding").warning("host-visible warning")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", application], check=True, capture_output=True, text=True
    )
    assert result.stderr == "host hflow.embedding WARNING host-visible warning\n"


def test_cli_owns_default_and_verbose_log_levels(tmp_path: Path) -> None:
    pipeline = tmp_path / "pipeline.py"
    pipeline.write_text(
        """import logging
import hflow

app = hflow.App("logging")
logger = logging.getLogger("hflow.cli_contract")
logger.warning("visible warning")
logger.info("verbose detail")
"""
    )

    def manifest_stderr(*flags: str) -> str:
        return subprocess.run(
            [sys.executable, "-I", "-m", "hflow", *flags, "manifest", "--pipeline", str(pipeline)],
            check=True,
            capture_output=True,
            text=True,
        ).stderr

    default = manifest_stderr()
    verbose = manifest_stderr("--verbose")
    assert "WARNING hflow.cli_contract: visible warning" in default
    assert "verbose detail" not in default
    assert "WARNING hflow.cli_contract: visible warning" in verbose
    assert "INFO hflow.cli_contract: verbose detail" in verbose


def test_utilities_work_without_site_packages() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            "import runpy, sys; "
            "sys.path.insert(0, sys.argv[1]); "
            "runpy.run_path(sys.argv[2], run_name='__main__')",
            str(repository_root / "src"),
            str(repository_root / "scripts" / "smoke_test_lazy_imports.py"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_public_exports_remain_available_to_full_pipeline_consumers() -> None:
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import hflow\n"
            "exported_names = set(hflow.__all__)\n"
            "assert exported_names <= set(dir(hflow))\n"
            "from hflow import *\n"
            "from hflow.app import App as DirectApp\n"
            "assert App is hflow.App is DirectApp\n"
            "assert checks is hflow.checks\n",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
