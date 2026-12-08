"""Command-line interface for native package overlays."""

import sys
from pathlib import Path

import typer


def _command_package_build(
    package_root: Path,
    package_name: str | None,
    module_names: list[str] | None,
    jobs: int,
    output_dir: Path,
) -> int:
    from hflow.packaging import (
        CythonOverlayApplyError,
        CythonOverlayBuildConfig,
        CythonOverlayBuildError,
        CythonOverlayManifestError,
        build_cython_overlay,
    )

    try:
        manifest = build_cython_overlay(
            CythonOverlayBuildConfig(
                package_root=package_root,
                package_name=package_name,
                module_names=tuple(module_names) if module_names is not None else None,
                jobs=jobs,
            ),
            output_dir,
        )
    except (
        CythonOverlayApplyError,
        CythonOverlayBuildError,
        CythonOverlayManifestError,
        FileExistsError,
        OSError,
    ) as error:
        print(f"package build: {error}", file=sys.stderr)
        return 2
    print(
        f"native overlay: {output_dir} ({len(manifest.artifacts)} modules, {manifest.bundle_digest})"
    )
    return 0


def _command_package_verify(overlay_dir: Path, target_package_root: Path | None) -> int:
    from hflow.packaging import (
        CythonOverlayApplyError,
        CythonOverlayBuildError,
        CythonOverlayManifestError,
        verify_cython_overlay,
    )

    try:
        outcome = verify_cython_overlay(overlay_dir, target_package_root=target_package_root)
    except (
        CythonOverlayApplyError,
        CythonOverlayBuildError,
        CythonOverlayManifestError,
        FileExistsError,
        OSError,
    ) as error:
        print(f"package verify: {error}", file=sys.stderr)
        return 2
    if outcome.succeeded:
        checked_target = (
            f" and applied package {target_package_root}" if target_package_root is not None else ""
        )
        print(f"native overlay verified: {overlay_dir}{checked_target}")
        return 0
    for issue in outcome.issues:
        issue_context = f": {issue.path}" if issue.path is not None else ""
        print(f"package verify: {issue.code.value}{issue_context}", file=sys.stderr)
    return 1


def _command_package_apply(overlay_dir: Path, target_package_root: Path) -> int:
    from hflow.packaging import (
        CythonOverlayApplyError,
        CythonOverlayBuildError,
        CythonOverlayManifestError,
        apply_cython_overlay,
    )

    try:
        manifest = apply_cython_overlay(overlay_dir, target_package_root)
    except (
        CythonOverlayApplyError,
        CythonOverlayBuildError,
        CythonOverlayManifestError,
        FileExistsError,
        OSError,
    ) as error:
        print(f"package apply: {error}", file=sys.stderr)
        return 2
    print(
        f"native overlay applied: {target_package_root} "
        f"({len(manifest.artifacts)} modules, {manifest.bundle_digest})"
    )
    return 0


def register_package_group(app: typer.Typer, result_holder: list[int]) -> None:
    package_app = typer.Typer(no_args_is_help=False)

    @package_app.callback()
    def _package_root() -> None:
        pass

    @package_app.command(
        "build",
        help=(
            "Build a verified Cython extension overlay for the current CPython "
            "ABI and Linux platform. The package itself is not modified."
        ),
    )
    def package_build_command(
        package_root: Path = typer.Option(
            ...,
            "--package-root",
            help="directory containing the installed or source Python package",
        ),
        package_name: str | None = typer.Option(
            None,
            "--package-name",
            help="fully qualified import package (default: package-root directory name)",
        ),
        module_names: list[str] | None = typer.Option(
            None,
            "--module",
            help=(
                "fully qualified implementation module to compile; repeat to select "
                "several (default: every .py except __init__.py and __main__.py)"
            ),
        ),
        jobs: int = typer.Option(
            1, "--jobs", help="parallel Cython and compiler jobs (default: 1)"
        ),
        output_dir: Path = typer.Option(
            ..., "--output-dir", help="new directory to create for the overlay"
        ),
    ) -> int:
        code = _command_package_build(package_root, package_name, module_names, jobs, output_dir)
        result_holder.append(code)
        return code

    @package_app.command("verify", help="verify an overlay and optionally its applied package")
    def package_verify_command(
        overlay_dir: Path = typer.Argument(...),
        target_package_root: Path | None = typer.Option(
            None,
            "--target-package-root",
            help="also verify that this package has the overlay applied",
        ),
    ) -> int:
        code = _command_package_verify(overlay_dir, target_package_root)
        result_holder.append(code)
        return code

    @package_app.command("apply", help="safely apply a verified overlay to an exact package tree")
    def package_apply_command(
        overlay_dir: Path = typer.Argument(...),
        target_package_root: Path = typer.Option(
            ...,
            "--target-package-root",
            help="installed package directory whose matching sources will be replaced",
        ),
    ) -> int:
        code = _command_package_apply(overlay_dir, target_package_root)
        result_holder.append(code)
        return code

    app.add_typer(
        package_app,
        name="package",
        short_help="build, verify, and apply target-bound native runtime overlays",
        help=(
            "Compile Python implementation modules into a runtime-only, target-bound Cython "
            "overlay while preserving the installed wheel's package adapters, "
            "metadata, entry points, and licenses."
        ),
    )
