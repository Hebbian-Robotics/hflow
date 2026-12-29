# Environment-variable reference

HFlow uses environment variables for deployment-specific paths, remote-runtime
credentials, optional measurement assets, and opt-in integration tests. This
page is a lookup index; follow the linked guides for the surrounding workflow.

## Runtime configuration

| Variable or family | Purpose | Default or unset behavior | Scope | Read by |
|---|---|---|---|---|
| `HFLOW_DATA_ROOT` | Selects the workspace root for commands and an `App` that has no explicit data root. | The nearest ancestor `hflow.toml` `data_root`, then `./data`. An explicit `--data-root` or `data_root=` wins over the environment. | CLI and SDK | `hflow` CLI defaults and `hflow.App`; see [runtime data roots](./RUNTIME.md#the-one-rule-the-apps-data-root-is-the-runtimes-data-root) |
| `HFLOW_AIRFLOW_URL` | Selects a remote Airflow API base URL. | Without a remote URL, the CLI looks for a local bundle. Only `ingest` can [fall back to processing in-process](./RUNTIME.md#hflow-ingest-without-a-runtime). | CLI and workspace server | [Remote runtime commands](./RUNTIME.md#remote-runtimes---airflow-url) and [server runs](./SERVE.md#what-the-api-exposes) |
| `HFLOW_AIRFLOW_DAG_ID` | Names the remote ingest DAG. | Required when a remote URL is selected unless the CLI supplies `--dag-id`. | CLI and workspace server | Remote-endpoint resolution |
| `HFLOW_AIRFLOW_TOKEN` | Supplies a pre-issued bearer token for a remote runtime. | Takes precedence over username and password. | CLI and server secret | Remote-endpoint resolution |
| `HFLOW_AIRFLOW_USERNAME` / `HFLOW_AIRFLOW_PASSWORD` | Credentials exchanged for a bearer token at Airflow's `/auth/token` endpoint. | Both are required when a remote URL is selected without a token. | CLI and server secrets | Remote-endpoint resolution |
| `HFLOW_USER_DIR` | Relocates the directory containing the user's pipeline file on Airflow workers. | `/opt/user` | Worker runtime | Generated DAG tasks; see [deployment paths](./RUNTIME.md#bring-your-own-airflow-hflow-deploy) |
| `HFLOW_MIRROR_DIR` | Chooses the base directory for local mirrors of object-store roots. | `$XDG_CACHE_HOME/hflow/mirrors`, or the platform user cache mirrors directory (e.g. `~/Library/Caches/hflow/mirrors` on macOS, `~/.cache/hflow/mirrors` on Linux) when `XDG_CACHE_HOME` is unset. Each storage URL receives a hashed subdirectory. | Storage runtime | `hflow.storage`; see [bucket data roots](./RUNTIME.md#bucket-data-roots---data-root-gsbucketprefix) |
| `HFLOW_FFMPEG` | Pins an operator-managed `ffmpeg` executable. | Linux uses HFlow's verified pinned build. Other platforms fall back to `ffmpeg` on `PATH` with a warning, or fail if none exists. | Measurement runtime | `hflow.ffmpeg` |
| `HFLOW_FFPROBE` | Pins an operator-managed `ffprobe` executable. | Normally follows the `HFLOW_FFMPEG` policy. If only `HFLOW_FFMPEG` is set, its sibling `ffprobe` is preferred, then `PATH` with a warning. | Measurement runtime | `hflow.ffmpeg` |
| `HFLOW_HAND_LANDMARKER_MODEL` | Selects an operator-managed MediaPipe Hand Landmarker model. | HFlow downloads and verifies its pinned float16 model in the user cache. | Optional MediaPipe check | `hflow.mediapipe_hands`; see [hand-presence measurement](./how-to/measure-hand-presence-with-mediapipe.md) |
| `HFLOW_UI_ASSETS` | Points the workspace server at a frontend directory containing `index.html`. | An explicit `ServerSettings.assets_dir` wins; otherwise a packaged `hflow_server/static/` directory is used when present, then the server shows its API placeholder page. | Workspace server | `hflow_server`; see [serving a workspace](./SERVE.md) |

HFlow resolves relative `HFLOW_FFMPEG` and `HFLOW_FFPROBE` paths against
the working directory when it first selects each executable. It keeps
those absolute paths for version checks and video processing, including
jobs that run in temporary directories.

With both a local bundle and `HFLOW_AIRFLOW_URL`, `hflow ingest` and
`hflow status` prefer the remote URL unless you pass `--bundle-dir`.
An explicit `--airflow-url` takes precedence over both. The workspace
server checks for a local bundle first.

Remote Airflow credentials are environment-only by design so they do not appear in
process listings or shell history. Step-specific credentials, such as model API
keys, belong to the step's client code and are not HFlow-owned variables.

## Test-only gates

The default test suite does not enable external network, Docker, object-store,
or model-dependent tests.

| Variable | Purpose | Default or unset behavior | Scope | Read by |
|---|---|---|---|---|
| `HFLOW_NETWORK_TESTS` | Enables pinned FFmpeg asset availability checks and, on supported Linux hosts, a real download test when set to `1`. | Tests are skipped. | Test only | `tests/test_ffmpeg.py` |
| `HFLOW_DOCKER_TESTS` | Enables the Docker Compose runtime integration suite when set to `1`. | Suite is skipped. | Test only | `tests/test_runtime_integration.py` |
| `HFLOW_TEST_BUCKET_URL` | Supplies a writable object-store prefix for live storage round-trip tests. Any non-empty value enables the suite. | Suite is skipped. | Test only | `tests/test_storage.py` |
| `HFLOW_MEDIAPIPE_TESTS` | Enables the real MediaPipe model test when set to `1`; install the `mediapipe` extra as well. | Test is skipped. | Test only | `tests/test_mediapipe_hands.py` |
| `HFLOW_LEROBOT_TESTS` | Enables the official LeRobot v3 loader compatibility test when set to `1`. | Test is skipped. | Test only | `tests/test_lerobot_loader.py` |
| `HFLOW_EXPORT_PYTHON` | Selects the Python interpreter that writes the HFlow export fixture for the LeRobot test. | Uses the interpreter running pytest. | Test only | `tests/test_lerobot_loader.py` |

Run the LeRobot test with pytest in a LeRobot v3 environment and set
`HFLOW_EXPORT_PYTHON` to the HFlow development environment's Python. This
keeps the two packages' Hub SDK dependencies separate.

See [Contributing](../CONTRIBUTING.md#tests) for the other test gates.
