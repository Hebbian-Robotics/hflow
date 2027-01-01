# Contributing

Thanks for helping make robotics data infrastructure easier to use. This
project is pre-v1: focused bug reports, documentation fixes, compatibility
work, and small changes with clear outcomes are especially useful.

New to open-source contribution? GitHub's
[contributing to a project quickstart](https://docs.github.com/en/get-started/exploring-projects-on-github/contributing-to-a-project)
covers the fork, branch, and pull request flow this project uses. For
questions at any point, ask in our [Discord](https://discord.gg/26w9uAkyM).

By submitting a contribution, you agree that it may be distributed under the
repository's [Apache-2.0 license](./LICENSE).

## Development setup

You need:

- Git and [uv](https://docs.astral.sh/uv/)
- Python 3.12 or newer
- A system C compiler/toolchain that provides `cc` for the native-overlay tests
- FFmpeg 5.1 or newer and ffprobe on `PATH` for the test suite. Tests that need
  `-fps_mode` use the `ffmpeg_with_fps_mode` fixture.
- Docker with Compose v2 only when working on the Airflow runtime integration
- [lychee](https://github.com/lycheeverse/lychee) when editing Markdown links

`uv sync --locked` installs the Python-side native-build dependencies, including
Cython and setuptools, but it cannot install the system compiler they invoke.
Before running the default suite, confirm that a compiler is available:

```bash
command -v cc
```

On Ubuntu (including WSL2), install the toolchain with
`sudo apt-get install build-essential` if that command prints nothing. On
macOS, install the Xcode Command Line Tools with `xcode-select --install`.

## Platform support

Linux and macOS both work for native development. CI covers Linux x86-64 and
Apple Silicon. Native overlay builds require CPython on Linux, so the packaging
tests that compile one are skipped on macOS.

Upstream builds and checks use Namespace runners, including pull requests from
forks opened against HFlow. The main test matrix caches uv dependencies by
platform and Python version. Linux also caches HFlow's pinned FFmpeg and
FFprobe on those volumes. Each workspace example has its own volume.
Only runs on `main` can update these volumes. Running workflows in a standalone
fork requires its own Namespace setup. The PyPI publishing job uses GitHub-hosted
Ubuntu.

Native Windows is not supported: pipeline and storage operations use `fcntl`
for file locking (`src/hflow/storage.py`), which does not exist on Windows. Work inside WSL2 with an Ubuntu
distribution instead, following the setup steps below from the WSL2 shell and
keeping both the clone and your data root on the Linux filesystem. The
[runtime prerequisites](./docs/RUNTIME.md#prerequisites) explain why the data
root has to live there.

On supported platforms, HFlow installs a prebuilt `hebbian-mcap` wheel without
a Rust toolchain. Building that package from source requires Rust 1.98 or newer.
For changes in [MCAP Tools](https://github.com/Hebbian-Robotics/mcap-tools),
[test the candidate wheel](#testing-an-mcap-tools-wheel) in HFlow while
the package is still unpublished. After publication, update `uv.lock` and
raise the minimum version for both the base install and the `video` extra
if HFlow requires the new release.

To keep import costs low for utility callers, public exports load lazily.
See the [utility import contract](./docs/EMBEDDED_BOUNDARIES.md#utility-imports)
and the tests for [public imports](./tests/test_public_imports.py),
[module imports](./tests/test_module_boundaries.py), and
[media subprocess boundaries](./tests/test_media_boundaries.py).

Clone the repository and create the locked development environment:

```bash
git clone https://github.com/Hebbian-Robotics/hflow.git
cd hflow
uv sync --locked
```

Every root-project extra the suite exercises is mirrored into the `dev` group,
so a plain sync is the whole root development environment.

Examples that need a substantial or specialized dependency stack are separate
uv workspace projects. Each owns a `pyproject.toml` and colocated tests, while
using the repository's shared lockfile and workspace copy of HFlow. Select one
with `--project` only when working on it:

```bash
uv sync --locked --project examples/path_to_example
```

The `mediapipe` extra also stays opt-in because it is a model that adds ~430 MB
and a second OpenCV distribution. Add it with `--extra mediapipe` when you are
working on it.

Confirm the package and CLI are available:

```bash
uv run python -c "import hflow; print(hflow.__version__)"
uv run hflow --help
```

Run the smallest end-to-end development loop without Docker:

```bash
uv run python examples/quickstart.py
```

Generated episodes, catalogs, and runtime bundles live under `data/`, which is
gitignored. Never commit robot recordings, generated media, credentials, or
runtime `.env` files.

## Testing an MCAP Tools wheel

Run from a synced HFlow checkout. Set `mcap_tools` to the MCAP Tools
checkout you want to test. A fresh directory keeps builds with the same
version number separate. The subshell leaves the locked environment intact.

```bash
(
  set -e
  mcap_tools=../mcap-tools
  candidate=$(mktemp -d)
  (cd "$mcap_tools" && uv run --locked maturin build --release --locked -o "$candidate")
  uv run --locked python -m zipfile -e "$candidate"/*.whl "$candidate/site"
  export PYTHONPATH="$candidate/site"
  uv run --locked python -c 'import hebbian_mcap; print(hebbian_mcap.__file__)'
  uv run --locked pytest -q -n 4
)
```

Check that the import comes from the temporary directory. Run the same
[reader and pipeline benchmarks](./docs/BENCHMARKS.md) inside the subshell
and with the locked version on identical recordings. Compare the outputs as well
as timings. This lets related native changes ship in one release.

## Tests

Run the default suite after every behavior change:

```bash
uv run pytest -q
```

Run a workspace example's colocated tests against its own environment:

```bash
uv run --locked --project examples/path_to_example \
  pytest -q examples/path_to_example/tests
```

CI runs the suite on Python 3.12 and 3.15 on Linux, and on Python 3.15 on macOS.
Changes limited to `.md` files skip media setup, pytest and the workspace
example suites. Markdown link checks, static analysis and the generated format
reference check still run. If CI cannot compare the base commit, it runs all
checks.

When changing compatibility-sensitive code, exercise both Python versions locally:

```bash
uv run --python 3.12 --locked pytest -q
uv run --python 3.15 --locked pytest -q
```

CI uses four pytest workers for the default suite. Linux checks the SHA-256
digest and version of each pinned executable before adding its directory to
`PATH`. macOS uses compatible tools on `PATH` or installs them with Homebrew.
To run with the same tools as Linux CI, unset any `HFLOW_FFMPEG` and
`HFLOW_FFPROBE` overrides and run on Linux:

```bash
media_bin="$(uv run --locked python -c 'from hflow.ffmpeg import ffmpeg_path; print(ffmpeg_path().parent)')"
PATH="$media_bin:$PATH" uv run --locked pytest -q -n 4
```

Opt-in integration test suites (network, Docker, object-store, MediaPipe, and
LeRobot compatibility gates) are skipped by default; see
[Environment variables](./docs/ENVIRONMENT.md#test-only-gates) for the full
list of test environment gates and how to enable each suite.

For a cheap availability check of both pinned Linux archives, run:

```bash
HFLOW_NETWORK_TESTS=1 uv run pytest tests/test_ffmpeg.py::test_pinned_release_assets_available -q
```

This follows release-asset redirects with HTTP HEAD, without downloading the
archives. The `pinned-assets` workflow runs it weekly on Mondays and supports
manual dispatch. The publish workflow repeats it before building distributions.
The separate
`test_real_pinned_download_and_version` downloads into an isolated cache and
executes both binaries for the host architecture. On Linux x86-64 it also
checks both offline verification specifications against the downloaded binaries;
the publish workflow runs this check before building distributions. Run it when changing the
pin, and independently download, hash, and inspect the other architecture's
archive. Select the last successful BtbN build of a completed month from its
release list: these are retained for two years, while ordinary daily builds
expire quickly. A tag's calendar date alone cannot establish retention.

The MediaPipe one brings its own OpenCV, and the OpenCV wheels share one
`cv2/` directory, so syncing back out can leave `import cv2` broken while
`uv sync` still calls the environment correct. One command puts it back:

```bash
uv sync --locked --reinstall-package opencv-python-headless
```

Run the Docker test when changing the runtime bundle, DAG templates, REST
client, runtime lifecycle, or task-venv behavior. It pulls large images on the
first run, starts an isolated Compose project, and removes its containers and
volumes afterward.

Tests must verify HFlow's observable business outcomes. Do not add tests
whose only purpose is to assert mock interactions or third-party library
behavior.

Prefer one test for each distinct contract or boundary. Before adding a
regression test, search for existing coverage and extend the closest behavioral
test when it already exercises the same setup and outcome. A test double is
appropriate at a network, process, clock, or plugin boundary, but assertions
should still describe what the caller observes rather than which private helper
was invoked.

## Documentation and examples

The [documentation home](./docs/README.md) uses the Diátaxis categories:
tutorial, how-to guide, reference, and explanation. Give a new page one primary
purpose, link it from that index, and link task guides to the corresponding
[runnable example](./examples/README.md) when code is involved.

Examples are executable documentation. Each example must state its
prerequisites and external side effects, provide an exact command from the
repository root, and name the observable result. Keep examples on public APIs;
tests belong to business logic and boundary behavior, not to checking that a
documentation snippet copied a third-party SDK correctly.

Give an example its own workspace project when it has a substantial dependency
stack, multiple entry points, or colocated tests that need dependencies the
root suite should not install. Its `pyproject.toml` should set
`tool.uv.package = false`, depend on the workspace copy of `hflow`, and declare
its own development tools. Register the directory in the root workspace. Keep
small examples that only use HFlow or one optional client in the root project.

## Changing how episodes are processed

Identities in HFlow are content hashes, and one of them -- `pipeline_version`
-- is stamped inside the canonical bytes that `episode_id` hashes. A release
number deliberately does **not** feed any of them: a CLI fix or a docs bump
must never invalidate somebody's corpus. What does feed them is
`TRANSFORM_BEHAVIOR_VERSION` in [`src/hflow/behavior.py`](./src/hflow/behavior.py).

**Bump it in the same commit whenever your change makes the transform write
different bytes for the same input** -- encoder settings or defaults,
chunking and grouping, timestamp handling, the provenance record's shape, or
a bugfix to any of those. Bumping re-versions every existing corpus exactly
once, which is the honest cost; not bumping when behavior changed silently
mixes two behaviors under one version, which is worse. When in doubt, bump,
and say so in the pull request.

Before HFlow 1.0, canonical MCAP files are derived artifacts and exact byte
compatibility is not guaranteed. Retain the raw/source recording and regenerate
canonical outputs after a behavior bump. The behavior version exists to make
that rewrite explicit and detectable, not to require adapters for every old
layout.

Changes to checks and enrichments do not require a transform behavior bump.
Instead, bump the step's explicit version when its new results are no longer
comparable with the old ones. Derived channels follow the same author-owned
rule, but their versions feed `pipeline_version` because their samples are
written into canonical episode bytes. `tests/test_identity_stability.py` pins
the transform rules.

## Quality checks

Run the Python quality gate and fix every reported issue:

```bash
uv run ruff check --fix
uv run ruff format
uv run ty check
```

Workspace examples have the same gate, run against their own environments:

```bash
uv run --locked --project examples/path_to_example \
  ruff check --fix examples/path_to_example
uv run --locked --project examples/path_to_example \
  ruff format examples/path_to_example
uv run --locked --project examples/path_to_example \
  ty check --project examples/path_to_example --extra-search-path . \
  examples/path_to_example
```

### Optional: Pre-commit hooks

To catch style issues before you commit, install pre-commit hooks (optional; CI will catch anything you miss):

```bash
uvx pre-commit install
# or: pipx run pre-commit install
```

Hooks will run automatically on `git commit`. To run them manually on all files:

```bash
uvx pre-commit run --all-files
```

Hooks use the same Ruff version as CI through `uv.lock`.

CI checks local Markdown links and the generated format tables. Run
the same documentation checks locally:

```bash
git ls-files -z '*.md' | xargs -0 lychee --offline --include-fragments
uv run --locked python scripts/update_format_reference.py --check
```

After changing layout defaults, GOP presets or Doctor findings, regenerate the tables with
`uv run --locked python scripts/update_format_reference.py`.

`references/` contains pinned third-party source material. Do not edit a mirror
as if it were project documentation: update it from the authoritative upstream
URL, record the new retrieval time, and preserve its license notice in
[references/LICENSE](./references/LICENSE).

## Pull requests

- Keep each pull request focused on one problem.
- Explain the user-visible outcome and why the change is needed.
- Include the exact validation commands you ran.
- Add or update documentation whenever behavior, flags, formats, or operational
  requirements change.
- Add outcome-focused regression coverage for bug fixes and business logic.
- Never delete or corrupt raw/source recordings. For pre-1.0 derived outputs,
  document the behavior bump and regeneration path instead of preserving old
  byte layouts by default.
- Verify `git status` does not include recordings, generated artifacts, caches,
  credentials, or runtime bundles.

Use the issue tracker for reproducible bugs and concrete feature requests. For
security-sensitive reports, follow [SECURITY.md](./SECURITY.md) instead of
opening a public issue.

## Code Style & Philosophy

### Typing & Pattern Matching

- Prefer **explicit types** over raw dicts -- make invalid states unrepresentable where practical
- Prefer **typed variants over string literals** when the set of valid values is known
- Use **exhaustive pattern matching** (`match` in Python and Rust, `ts-pattern` in TypeScript) so the type checker can verify all cases are handled
- Structure types to enable exhaustive matching when handling variants
- Prefer **shared internal functions over factory patterns** when extracting common logic from hooks or functions -- keep each export explicitly defined for better IDE navigation and readability

### Forward Compatibility

- **Unknown values**: Parse to an explicit `Unknown*` variant (never `None`), log at warn level, preserve raw data, gracefully ignore instead of raising exception

### Self-Documenting Code

- **Verbose naming**: Variable and function naming should read like documentation
- **Strategic comments**: Only for non-obvious logic or architectural decisions; avoid restating what code shows
