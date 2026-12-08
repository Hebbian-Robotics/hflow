"""Resolve pipeline references and load their applications."""

import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import hflow

# The module-level name a pipeline file is expected to bind its App to, when
# an address does not spell one out as ``pipeline.py:other_name``. One owner,
# because the CLI, the bundle renderer, and the generated DAG tasks all have
# to agree on it.
DEFAULT_APP_VARIABLE = "app"


def parse_pipeline_address(pipeline_spec: str) -> tuple[Path, str | None]:
    """Split ``path/to/pipeline.py[:app_variable]``, keeping "unnamed" distinct.

    ``None`` means the address named no variable, which is a different fact
    from naming ``app``: it is what lets the loader discover the App instead
    of demanding one particular spelling.
    """
    path_part, separator, variable_part = pipeline_spec.rpartition(":")
    if separator and path_part and variable_part.isidentifier():
        return Path(path_part), variable_part
    return Path(pipeline_spec), None


def parse_pipeline_spec(pipeline_spec: str) -> tuple[Path, str]:
    """Split ``path/to/pipeline.py[:app_variable]`` (default variable: ``app``).

    For the callers that must commit to a NAME rather than resolve an App:
    the bundle renderers bake the variable into generated DAG source without
    ever importing the pipeline, so they cannot discover it. Prefer
    :func:`resolve_pipeline_spec_for_rendering`, which reads the name out of
    the pipeline instead of assuming it.
    """
    pipeline_file, app_variable = parse_pipeline_address(pipeline_spec)
    return pipeline_file, app_variable if app_variable is not None else DEFAULT_APP_VARIABLE


def application_variables_in_source(pipeline_source: str) -> tuple[str, ...]:
    """Module-level names a pipeline file binds to an ``hflow.App(...)`` call.

    A STATIC read, deliberately, and the counterpart to
    :func:`discover_pipeline_application` rather than a competitor: that one
    knows everything but has to import the pipeline, which means having the
    pipeline's dependencies installed. The bundle renderers have neither -- the
    user's dependencies live in the venv the bundle is about to build -- so
    this reads the source instead and settles for what a reader of that file
    would see.

    Matches ``name = hflow.App(...)`` and ``name = App(...)`` at module scope
    and nothing cleverer. An App returned by a factory is invisible here, which
    is why an empty result means "could not tell", never "there is none": the
    caller falls back rather than refusing something that works.
    """
    import ast

    try:
        module = ast.parse(pipeline_source)
    except SyntaxError:
        # Not this function's error to report: the renderers copy the file and
        # the tasks import it, and both produce a better message than a scan.
        return ()

    def constructs_an_application(value: ast.expr) -> bool:
        match value:
            case ast.Call(func=ast.Attribute(attr="App")) | ast.Call(func=ast.Name(id="App")):
                return True
            case _:
                return False

    found: list[str] = []
    for statement in module.body:
        match statement:
            case ast.Assign(targets=[ast.Name(id=name)], value=value) if constructs_an_application(
                value
            ):
                found.append(name)
            case ast.AnnAssign(target=ast.Name(id=name), value=value) if (
                value is not None and constructs_an_application(value)
            ):
                found.append(name)
    return tuple(found)


def resolve_pipeline_spec_for_rendering(pipeline_spec: str) -> tuple[Path, str]:
    """``(pipeline_file, app_variable)`` for a bundle renderer, read not assumed.

    A rendered bundle bakes the variable name into DAG source that runs
    somewhere else, days later. Defaulting it to ``app`` made a pipeline that
    binds ``robot_app`` render and exit 0, then fail every stage task inside a
    container with ``has no hflow.App named 'app'`` -- while every other
    command discovered the name and worked. Reading the source closes that gap
    without importing anything.

    An explicit ``:name`` in the address always wins, unread. Otherwise: one
    App in the source is used, several is refused (the caller must say which),
    and none found falls back to ``app``, because a factory-built App is
    invisible to a static scan and refusing it would break a working setup.
    """
    pipeline_file, addressed_variable = parse_pipeline_address(pipeline_spec)
    if addressed_variable is not None:
        return pipeline_file, addressed_variable
    try:
        source = pipeline_file.read_text()
    except OSError:
        # A missing or unreadable pipeline file is the renderer's error to
        # report, with its own message; do not pre-empt it with a worse one.
        return pipeline_file, DEFAULT_APP_VARIABLE
    match application_variables_in_source(source):
        case (sole_variable,):
            return pipeline_file, sole_variable
        case (_, _, *_) as several:
            raise ValueError(
                f"{pipeline_file} defines more than one hflow.App "
                f"({', '.join(sorted(several))}); a rendered bundle has to name one, "
                f"so address it as {pipeline_file}:{sorted(several)[0]}"
            )
        case _:
            return pipeline_file, DEFAULT_APP_VARIABLE


@dataclass(frozen=True)
class SoleApplicationFound:
    """Exactly one :class:`hflow.app.App` is defined in the pipeline module."""

    variable_name: str
    application: "hflow.App"


@dataclass(frozen=True)
class NoApplicationDefined:
    """The module imported cleanly but binds no :class:`hflow.app.App` at all."""


@dataclass(frozen=True)
class SeveralApplicationsDefined:
    """More than one :class:`hflow.app.App`, so the caller has to say which."""

    variable_names: tuple[str, ...]


ApplicationDiscovery = SoleApplicationFound | NoApplicationDefined | SeveralApplicationsDefined


def discover_pipeline_application(pipeline_module: ModuleType) -> ApplicationDiscovery:
    """Which :class:`hflow.app.App` an imported pipeline module defines, if one is obvious.

    Scanning the module's own globals is deliberately the whole search. It
    cannot reach into ``sys.modules``, so a shared helper that happens to
    construct an App does not make every pipeline that ``import``s it
    ambiguous -- only a name bound in the pipeline file itself counts, which
    is the same set a reader of that file would name.

    Definition order is preserved so the ambiguous case can suggest a real
    address rather than an arbitrary one.
    """
    defined_applications = tuple(
        (name, value)
        for name, value in vars(pipeline_module).items()
        if isinstance(value, hflow.App)
    )
    match defined_applications:
        case ():
            return NoApplicationDefined()
        case ((sole_variable, sole_application),):
            return SoleApplicationFound(variable_name=sole_variable, application=sole_application)
        case _:
            return SeveralApplicationsDefined(
                variable_names=tuple(name for name, _ in defined_applications)
            )


def _add_pipeline_directory_to_import_path(pipeline_file: Path) -> None:
    """Make the pipeline's own directory importable, like running it would.

    ``python pipeline.py`` puts the script's directory on ``sys.path``, which
    is why ``app.run()`` can ``import helpers`` from a sibling file and
    loading that same file BY PATH could not: the CLI, the workspace UI, and
    the generated DAG tasks all address a pipeline by path, so a multi-file
    project raised ``ModuleNotFoundError`` at every vantage except the one
    the quickstart uses. Restoring that one line of CPython's behavior is
    what makes a pipeline an ordinary Python project.

    The entry is left in place rather than restored around the import: a
    step may import a sibling lazily, long after loading returns (inside a
    check body, on the first episode), and each process loads exactly one
    pipeline.
    """
    pipeline_directory = str(pipeline_file.resolve().parent)
    if pipeline_directory not in sys.path:
        sys.path.insert(0, pipeline_directory)


def load_pipeline_application(
    pipeline_file: Path | str, app_variable: str | None = None
) -> "hflow.App":
    """Import a pipeline file by path and return its :class:`hflow.app.App`, loudly.

    The one owner of the "address a pipeline by file" contract, for every
    vantage that must hold a user's pipeline: the CLI's ``manifest``/``up``/
    ``deploy``/``stale``, the workspace UI's pipeline page, and the generated
    DAG tasks (through :func:`hflow.stage_execution.load_pipeline_application`,
    a thin adapter that only translates the error type its boundary wants).

    ``app_variable`` names the module global to take. ``None`` means the
    caller did not say, and the App is resolved instead: the conventional
    ``app`` if the file binds one, else the only :class:`hflow.app.App` the file
    defines. Naming a variable that is absent stays an error either way --
    an address that asks for something specific should never quietly get
    something else.

    The pipeline file is arbitrary user code, so importing EXECUTES it: any
    exception it raises is a boundary failure reported as a ``ValueError``
    naming the file, never a crash of the calling program.
    """
    import importlib.util

    pipeline_path = Path(pipeline_file)
    _add_pipeline_directory_to_import_path(pipeline_path)
    spec = importlib.util.spec_from_file_location("hflow_user_pipeline", pipeline_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot import pipeline file {pipeline_path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except (Exception, SystemExit) as error:
        # SystemExit is a BaseException: a pipeline that guards its config at
        # import time (sys.exit("set ROBOT_FLEET"), or a module-scope argparse)
        # would otherwise walk past `except Exception` and take the calling
        # program's exit status with it -- killing a long-lived UI server at
        # startup, or failing an Airflow task with the pipeline's own exit
        # code instead of a diagnosable message. KeyboardInterrupt stays
        # uncaught on purpose: that one belongs to whoever pressed it.
        raise ValueError(f"importing {pipeline_path} failed: {error}") from error
    if app_variable is not None:
        named_application = getattr(module, app_variable, None)
        if not isinstance(named_application, hflow.App):
            raise ValueError(f"{pipeline_path} has no hflow.App named {app_variable!r}")
        return named_application
    # The conventional name wins before discovery, so a file that binds `app`
    # alongside a second App keeps resolving exactly as it always has.
    conventional_application = getattr(module, DEFAULT_APP_VARIABLE, None)
    if isinstance(conventional_application, hflow.App):
        return conventional_application
    match discover_pipeline_application(module):
        case SoleApplicationFound(application=sole_application):
            return sole_application
        case NoApplicationDefined():
            raise ValueError(
                f"{pipeline_path} defines no hflow.App -- a pipeline file assigns one at "
                f'module level, e.g. `{DEFAULT_APP_VARIABLE} = hflow.App("my-pipeline")`'
            )
        case SeveralApplicationsDefined(variable_names=variable_names):
            named = ", ".join(repr(name) for name in variable_names)
            raise ValueError(
                f"{pipeline_path} defines {len(variable_names)} hflow.App objects ({named}); "
                f"address the one you mean as {pipeline_path}:{variable_names[0]}"
            )


def import_pipeline_application(pipeline_spec: str) -> "hflow.App":
    """Import ``path/to/pipeline.py[:app]`` and return its :class:`hflow.app.App`, loudly.

    The spec-string front door to :func:`load_pipeline_application`, for the
    callers that take a pipeline address as one user-supplied argument. An
    address without ``:variable`` leaves the App to be discovered.
    """
    pipeline_file, app_variable = parse_pipeline_address(pipeline_spec)
    return load_pipeline_application(pipeline_file, app_variable)
