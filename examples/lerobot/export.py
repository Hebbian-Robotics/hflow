"""Export an HFlow-curated selection as a loadable LeRobot Dataset v3 repository.

Reads a curation manifest (``hflow curate`` output parquet) or a SQL query
against the HFlow catalog, resolves each selected episode back to its
LeRobot source via the episode/v1 provenance stamped by the converter
(#189 contract: source_dataset, source_revision, source_episode_index,
task, embodiment), and materializes a local LeRobot Dataset v3 repository
containing exactly the selected episodes.

Byte-faithful: source video chunks are copied unchanged and the selected
episode data rows are sliced from their source chunk parquets, so camera
content, feature schema, dtypes, shapes, and frame timing match the source
exactly. Videos keep their source (chunk, file) identity in the
destination path, so a selection spanning several source files lands in
distinct output files; one data parquet is written per selected episode.
Episode indexes are renumbered sequentially in selection order.

The source archive is materialized through the public
``hflow.import_lerobot_dataset`` entry point (``hflow import lerobot``) and
consumed from the ``_lerobot_cache`` artifacts that entry point writes.

Failures fail before any publishable output is written: mixed source
repositories or revisions, missing provenance, missing source episodes,
duplicate selections, and incompatible feature schemas all abort without
replacing a previously valid destination. Publication is interruption-safe:
the destination holds either the previous export or the new one, and
overlapping exports to one destination each stage in their own directory.

Uploading to the Hugging Face Hub is out of scope; output is local only.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

import hflow

EXPORT_VERSION = "lerobot-export-v4"
# meta/tasks.parquet is positional (the official loader reads
# tasks.iloc[task_index]), so it holds one row per ID up to the largest one.
MAX_TASK_ID = 1_000_000

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class Selection:
    """One selected episode with its resolved LeRobot provenance."""

    episode_id: str
    source_dataset: str
    source_revision: str
    source_episode_index: int
    task: str
    embodiment: str
    tasks: tuple[str, ...] = ()


def _read_selection(manifest: Path | None, sql: str | None) -> list[dict]:
    """Read the curation selection rows (manifest parquet or raw SQL)."""
    if (manifest is None) == (sql is None):
        raise ValueError("provide exactly one of manifest or sql")
    con = duckdb.connect()
    try:
        if manifest is not None:
            quoted = str(manifest).replace("'", "''")
            rows = con.execute(f"SELECT * FROM read_parquet('{quoted}')").fetchall()
        else:
            rows = con.execute(sql or "").fetchall()
        cols = [d[0] for d in con.description]
        return [dict(zip(cols, row, strict=True)) for row in rows]
    finally:
        con.close()


def _resolve_selection(rows: list[dict]) -> list[Selection]:
    """Resolve each row to its LeRobot provenance; fail loudly on gaps."""
    selections: list[Selection] = []
    for row in rows:
        meta = row.get("metadata_json")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except json.JSONDecodeError:
                meta = None
        if not isinstance(meta, dict):
            raise ValueError(
                f"episode {row.get('episode_id', '<unknown>')} lacks LeRobot "
                "provenance (metadata_json); only episodes that entered HFlow "
                "through the LeRobot adapter can be exported"
            )
        ds = meta.get("source_dataset")
        rev = meta.get("source_revision")
        ep_idx = meta.get("source_episode_index")
        if not isinstance(ds, str) or not ds:
            raise ValueError(
                f"episode {row.get('episode_id', '<unknown>')} has no source_dataset "
                "in its provenance"
            )
        if not isinstance(rev, str) or not rev:
            raise ValueError(
                f"episode {row.get('episode_id', '<unknown>')} has no source_revision "
                "in its provenance"
            )
        try:
            ep_num = int(ep_idx)
        except (TypeError, ValueError):
            raise ValueError(
                f"episode {row.get('episode_id', '<unknown>')} has a non-integer "
                f"source_episode_index {ep_idx!r}"
            ) from None
        raw_tasks = meta.get("tasks")
        if isinstance(raw_tasks, list):
            sel_tasks = tuple(str(t) for t in raw_tasks if t is not None)
        elif isinstance(raw_tasks, str) and raw_tasks.strip():
            sel_tasks = (raw_tasks.strip(),)
        else:
            sel_tasks = ()
        selections.append(
            Selection(
                episode_id=str(row.get("episode_id", "")),
                source_dataset=ds,
                source_revision=rev,
                source_episode_index=ep_num,
                task=str(meta.get("task") or ""),
                embodiment=str(meta.get("embodiment") or ""),
                tasks=sel_tasks,
            )
        )
    return selections


def _check_immutable(selections: list[Selection]) -> None:
    """Revisions must be immutable commit shas and single-valued."""
    datasets = {s.source_dataset for s in selections}
    revisions = {s.source_revision for s in selections}
    if len(datasets) != 1:
        raise ValueError(f"selection mixes source repositories: {sorted(datasets)}")
    if len(revisions) != 1:
        raise ValueError(f"selection mixes source revisions: {sorted(revisions)}")
    rev = next(iter(revisions))
    if not _COMMIT_SHA_RE.match(rev):
        raise ValueError(f"source revision {rev!r} is not an immutable commit sha")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _window_index(vw: dict, field: str, cam: str) -> int:
    """The source video window's chunk/file index as an int; gaps are loud."""
    raw = vw.get(field)
    if raw is None or str(raw).strip() == "":
        raise ValueError(f"source video window for {cam} has no {field}")
    try:
        return int(str(raw))
    except ValueError:
        raise ValueError(f"source video window for {cam} has non-integer {field} {raw!r}") from None


def _format_ref(template: str, **values: int | str | None) -> str:
    """Resolve a v3 path template with an episode row's index fields."""
    try:
        return template.format(**values)
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"template {template!r} cannot format references {values!r}: {e}") from e


def _read_task_registry(meta_dir: Path) -> dict[int, str]:
    """Read task registry from meta/tasks.parquet or meta/tasks.jsonl."""
    tasks: dict[int, str] = {}
    tasks_parquet = meta_dir / "tasks.parquet"
    tasks_jsonl = meta_dir / "tasks.jsonl"
    if tasks_parquet.exists():
        table = pq.read_table(str(tasks_parquet))
        cols = table.column_names
        task_column = "task"
        if task_column not in cols:
            pandas_metadata = json.loads((table.schema.metadata or {}).get(b"pandas", b"{}"))
            for column in pandas_metadata.get("index_columns", []):
                if isinstance(column, str) and column in cols:
                    task_column = column
                    break
        if "task_index" in cols:
            indices = table["task_index"].to_pylist()
            names = table[task_column].to_pylist() if task_column in cols else [""] * len(indices)
            for idx, name in zip(indices, names, strict=False):
                if idx is not None:
                    tasks[int(idx)] = str(name or "")
        elif "task" in cols:
            for idx, name in enumerate(table["task"].to_pylist()):
                tasks[idx] = str(name or "")
    elif tasks_jsonl.exists():
        for line_idx, line in enumerate(tasks_jsonl.read_text().splitlines()):
            if line.strip():
                item = json.loads(line)
                idx = item.get("task_index")
                name = item.get("task", "")
                if idx is not None:
                    tasks[int(idx)] = str(name)
                else:
                    tasks[line_idx] = str(name)
    return tasks


def _read_corpus_from_cache(cache_dir: Path) -> dict:
    """Reconstruct the source corpus from the importer's materialized archive.

    ``hflow.import_lerobot_dataset`` writes meta/info.json, the
    meta/episodes parquets, data chunks, and video chunks under
    ``<output_dir>/_lerobot_cache/<resolved revision>``. Export consumes
    exactly those public artifacts; the dictionary mirrors the archive
    shape the converter used.
    """
    info_path = cache_dir / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(
            f"materialized archive has no {info_path}; the public importer writes it during export"
        )
    info = json.loads(info_path.read_text())

    episodes_dir = cache_dir / "meta" / "episodes"
    ep_files = sorted(episodes_dir.rglob("*.parquet"))
    if not ep_files:
        raise FileNotFoundError(
            f"materialized archive has no episode parquets under {episodes_dir}"
        )

    conn = duckdb.connect()
    try:
        rows: list[dict] = []
        windows: dict[int, dict[str, dict]] = {}
        for ep_file in ep_files:
            quoted = str(ep_file).replace("'", "''")
            cols = [
                d[0]
                for d in conn.execute(f"SELECT * FROM read_parquet('{quoted}') LIMIT 0").description
            ]
            data = conn.execute(f"SELECT * FROM read_parquet('{quoted}')").fetchall()
            for row in data:
                d = dict(zip(cols, row, strict=True))
                ep_idx = int(d["episode_index"])
                tasks = d.get("tasks")
                if isinstance(tasks, list):
                    ep_tasks = [str(t) for t in tasks if t is not None]
                    task = ep_tasks[0] if ep_tasks else ""
                elif tasks is not None and str(tasks).strip():
                    ep_tasks = [str(tasks).strip()]
                    task = str(tasks).strip()
                else:
                    ep_tasks = []
                    task = ""
                rows.append(
                    {
                        "episode_index": ep_idx,
                        "task": task,
                        "tasks": ep_tasks,
                        "length": int(d["length"]),
                        "data_chunk": str(d["data/chunk_index"]).split("/")[-1],
                        "data_file": str(d["data/file_index"]).split("/")[-1],
                        "data_from": int(d["dataset_from_index"]),
                        "data_to": int(d["dataset_to_index"]),
                    }
                )
                cam_windows: dict[str, dict] = {}
                for col in cols:
                    if col.startswith("videos/") and col.endswith("/from_timestamp"):
                        cam = col.split("/")[1]
                        raw_chunk = d.get(f"videos/{cam}/chunk_index")
                        raw_file = d.get(f"videos/{cam}/file_index")
                        cam_windows[cam] = {
                            "chunk_index": "" if raw_chunk is None else str(raw_chunk),
                            "file_index": "" if raw_file is None else str(raw_file),
                            "from_timestamp": float(d.get(f"videos/{cam}/from_timestamp") or 0.0),
                            "to_timestamp": float(d.get(f"videos/{cam}/to_timestamp") or 0.0),
                        }
                windows.setdefault(ep_idx, {}).update(cam_windows)

        registry_tasks = _read_task_registry(cache_dir / "meta")
    finally:
        conn.close()

    rows.sort(key=lambda e: e["episode_index"])
    for e in rows:
        e["video_windows"] = dict(windows.get(e["episode_index"], {}))
    return {"info": info, "episodes": rows, "cache_dir": cache_dir, "tasks": registry_tasks}


def _fetch_task_registry(src_ds: str, src_rev: str, cache_dir: Path) -> None:
    """Download meta/tasks.parquet or meta/tasks.jsonl if present in source repository."""
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    for filename in ("meta/tasks.parquet", "meta/tasks.jsonl"):
        target = cache_dir / filename
        if target.exists():
            break
        if Path(src_ds).is_dir():
            src_file = Path(src_ds) / filename
            if src_file.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, target)
                break
            continue
        try:
            downloaded = huggingface_hub.hf_hub_download(
                src_ds,
                filename,
                repo_type="dataset",
                revision=src_rev,
                local_dir=cache_dir,
                library_name="hflow",
            )
            downloaded_path = Path(downloaded)
            if downloaded_path.exists():
                if downloaded_path != target:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(downloaded_path, target)
                break
        except (EntryNotFoundError, RepositoryNotFoundError, FileNotFoundError):
            continue


def _materialize_source_archive(
    src_ds: str,
    src_rev: str,
    cache_dir: Path,
    camera_keys: tuple[str, ...],
    episode_indexes: Sequence[int],
) -> dict:
    """Materialize the selected episodes and shared source archive metadata.

    ``hflow.import_lerobot_dataset`` (exported from ``hflow/__init__.py``;
    ``hflow import lerobot`` on the CLI) resolves the immutable revision and
    downloads the corpus metadata and selected episodes' data/video chunks
    under ``<output_dir>/_lerobot_cache/<resolved revision>``. Calls share the
    same SHA-namespaced cache, including shared video chunks. The canonical
    landing MCAPs are a side effect export does not use.
    """
    for episode_index in episode_indexes:
        hflow.import_lerobot_dataset(
            dataset_repo=src_ds,
            revision=src_rev,
            output_dir=cache_dir.parent,
            episode_index=episode_index,
            camera_keys=camera_keys,
        )
    # main namespaces the materialized archive under the resolved revision
    # sha (fix(lerobot) #328); resolve that single subdirectory loudly.
    namespaces = sorted(p for p in cache_dir.iterdir() if p.is_dir())
    if len(namespaces) != 1:
        raise ValueError(
            f"unexpected importer cache layout under {cache_dir}: "
            f"expected one revision-namespaced directory, found {len(namespaces)}"
        )
    _fetch_task_registry(src_ds, src_rev, namespaces[0])
    return _read_corpus_from_cache(namespaces[0])


def _episode_rows(table: pa.Table) -> list[dict]:
    cols = table.column_names
    out: list[dict] = []
    for row in zip(*[table[col].to_pylist() for col in cols], strict=True):
        out.append(dict(zip(cols, row, strict=True)))
    return out


def _check_written_data_schema(path: Path, source_schema: pa.Schema) -> None:
    """Check the written footer without reading any frame data."""
    written_schema = pq.read_schema(path)
    if written_schema.equals(source_schema, check_metadata=True):
        return
    difference = "schema metadata"
    for source_field, written_field in zip_longest(source_schema, written_schema):
        if source_field is None:
            difference = f"unexpected field {written_field.name!r}"
        elif written_field is None:
            difference = f"missing field {source_field.name!r}"
        elif source_field.equals(written_field, check_metadata=True):
            continue
        else:
            difference = (
                f"field {source_field.name!r} (type, nullability, or metadata): "
                f"expected {source_field}, found {written_field}"
            )
        break
    raise ValueError(f"exported data file {path}: schema differs from source at {difference}")


def _write_v3_repository(
    *,
    corpus: dict,
    selections: list[Selection],
    camera_keys: tuple[str, ...],
    destination: Path,
) -> dict:
    """Write the staged v3 repository; returns provenance metadata dict."""
    src_ds = selections[0].source_dataset
    src_rev = selections[0].source_revision
    cache_dir: Path = corpus["cache_dir"]
    info = corpus["info"]
    src_by_index = {e["episode_index"]: e for e in corpus["episodes"]}

    # Data and video chunks come from the archive the public importer
    # materialized; a missing file is a broken materialization, not a
    # download to retry quietly here.
    def _fetch_data(ep: dict) -> Path:
        chunk = int(ep["data_chunk"])
        file = int(ep["data_file"])
        local = cache_dir / info["data_path"].format(chunk_index=chunk, file_index=file)
        if not local.exists():
            raise FileNotFoundError(f"source data chunk missing: {local}")
        return local

    def _fetch_video(cam: str, vw: dict) -> Path:
        chunk = _window_index(vw, "chunk_index", cam)
        file = _window_index(vw, "file_index", cam)
        video_path_template = info.get(
            "video_path", "videos/{camera_key}/{chunk_index:06d}/{file_index:06d}.mp4"
        )
        local = cache_dir / video_path_template.format(
            chunk_index=chunk, file_index=file, video_key=cam, camera_key=cam
        )
        if not local.exists():
            raise FileNotFoundError(f"source video chunk missing: {local}")
        return local

    # Pre-validate all selections and frame rows before creating directories or writing any files
    registry_task_map = corpus["tasks"] if isinstance(corpus.get("tasks"), dict) else {}
    if not registry_task_map and corpus.get("cache_dir"):
        registry_task_map = _read_task_registry(Path(corpus["cache_dir"]) / "meta")
    largest_task_id = max(registry_task_map, default=-1)
    if largest_task_id > MAX_TASK_ID:
        raise ValueError(
            f"source task_index {largest_task_id} is above the supported maximum "
            f"{MAX_TASK_ID}: meta/tasks.parquet is positional, so it would need "
            f"{largest_task_id + 1} rows; renumber the source tasks"
        )

    has_registry = bool(registry_task_map) or (
        bool(corpus.get("cache_dir"))
        and (
            (Path(corpus["cache_dir"]) / "meta" / "tasks.parquet").exists()
            or (Path(corpus["cache_dir"]) / "meta" / "tasks.jsonl").exists()
        )
    )

    if registry_task_map:
        dataset_tasks: list[str] = [registry_task_map[k] for k in sorted(registry_task_map)]
    else:
        dataset_tasks = (
            list(corpus.get("tasks") or []) if not isinstance(corpus.get("tasks"), dict) else []
        )
    if not dataset_tasks and not has_registry:
        seen_tasks: set[str] = set()
        for s in selections:
            s_src = src_by_index[s.source_episode_index]
            s_tasks = (
                list(s.tasks)
                if s.tasks
                else (
                    list(s_src.get("tasks") or [])
                    if len(s_src.get("tasks") or []) > 1
                    else ([s.task] if s.task else list(s_src.get("tasks") or []))
                )
            )
            for t in s_tasks:
                if t and t not in seen_tasks:
                    seen_tasks.add(t)
                    dataset_tasks.append(t)

    staged_episodes = []
    for new_idx, sel in enumerate(selections):
        src = src_by_index[sel.source_episode_index]
        length = int(src["length"])
        if length < 1:
            raise ValueError(f"source episode {sel.source_episode_index} has no frames")
        data_local = _fetch_data(src)
        conn = duckdb.connect()
        try:
            escaped = str(data_local).replace("'", "''")
            cols = [
                d[0]
                for d in conn.execute(
                    f"SELECT * FROM read_parquet('{escaped}') LIMIT 0"
                ).description
            ]
            if "index" not in cols:
                raise ValueError(
                    f"source data parquet {data_local.name} has no 'index' "
                    "column; selections can only be renumbered from LeRobot "
                    "v3 sources"
                )
            index_col = "index"
            d_from, d_to = int(src["data_from"]), int(src["data_to"])
            rows = conn.execute(
                f"SELECT * FROM read_parquet('{escaped}') "
                f"WHERE {index_col} >= {d_from} AND {index_col} < {d_to} "
                f"ORDER BY {index_col}"
            ).fetchall()
        finally:
            conn.close()
        if not rows:
            raise ValueError(
                f"no data rows for source episode {sel.source_episode_index} window {d_from}-{d_to}"
            )
        if len(rows) != length:
            raise ValueError(
                f"source episode {sel.source_episode_index}: expected {length} data rows, "
                f"found {len(rows)}"
            )

        if sel.tasks:
            ep_published_tasks = list(sel.tasks)
        elif len(src.get("tasks") or []) > 1:
            ep_published_tasks = list(src["tasks"])
        elif sel.task:
            ep_published_tasks = [sel.task]
        elif src.get("tasks"):
            ep_published_tasks = list(src["tasks"])
        else:
            ep_published_tasks = []

        published_task_count = max(len(ep_published_tasks), len(dataset_tasks))
        if "task_index" in cols:
            task_col_idx = cols.index("task_index")
            for local_frame, row in enumerate(rows):
                task_idx = row[task_col_idx]
                if task_idx is not None:
                    t_idx_int = int(task_idx)
                    if has_registry:
                        is_valid = t_idx_int in registry_task_map
                    else:
                        is_valid = 0 <= t_idx_int < published_task_count
                    if not is_valid:
                        raise ValueError(
                            f"source episode {sel.source_episode_index} frame {local_frame}: "
                            f"task_index {task_idx} references an unpublished task"
                        )

        for cam in camera_keys:
            vw = (src.get("video_windows") or {}).get(cam)
            if vw is None:
                raise ValueError(
                    f"source episode {sel.source_episode_index} has no video window "
                    f"for camera {cam}"
                )
            _fetch_video(cam, vw)

        staged_episodes.append(
            (
                new_idx,
                sel,
                src,
                length,
                cols,
                rows,
                index_col,
                ep_published_tasks,
                pq.read_schema(data_local),
            )
        )

    meta_dir = destination / "meta"
    episodes_dir = meta_dir / "episodes" / "chunk-000"
    data_dir = destination / "data" / "chunk-000"
    episodes_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    task_map = registry_task_map or dict(enumerate(dataset_tasks))
    # The official loader uses tasks.iloc[task_index].name. Keep source IDs,
    # including sparse IDs, by leaving null rows at unpublished positions.
    task_positions = range(max(task_map, default=-1) + 1)
    task_table = pa.table(
        {
            "task_index": pa.array(
                [i if i in task_map else None for i in task_positions], type=pa.int64()
            ),
            "task": pa.array([task_map.get(i) for i in task_positions], type=pa.string()),
        }
    )
    # Arrow's pandas metadata makes task strings the DataFrame index without
    # requiring pandas in the exporter environment.
    pandas_metadata = {
        "index_columns": ["task"],
        "column_indexes": [],
        "columns": [
            {
                "name": name,
                "field_name": name,
                "pandas_type": pandas_type,
                "numpy_type": numpy_type,
                "metadata": None,
            }
            for name, pandas_type, numpy_type in (
                ("task_index", "int64", "int64"),
                ("task", "unicode", "object"),
            )
        ],
    }
    task_table = task_table.replace_schema_metadata(
        {b"pandas": json.dumps(pandas_metadata).encode()}
    )
    pq.write_table(task_table, meta_dir / "tasks.parquet")
    src_tasks_jsonl = cache_dir / "meta" / "tasks.jsonl"
    if src_tasks_jsonl.exists():
        shutil.copy2(src_tasks_jsonl, meta_dir / "tasks.jsonl")

    # one data parquet per selected episode: windowed rows, renumbered
    ep_rows_out: list[dict] = []
    data_frames: list[dict] = []
    total_frames = 0
    video_paths: list[Path] = []
    copied_videos: set[tuple[str, int, int]] = set()
    written_data_columns: set[str] = set()

    for (
        new_idx,
        _sel,
        src,
        length,
        cols,
        rows,
        index_col,
        ep_published_tasks,
        source_data_schema,
    ) in staged_episodes:
        frame_rows: list[dict] = []
        for local_frame, row in enumerate(rows):
            d = dict(zip(cols, row, strict=True))
            d["episode_index"] = new_idx
            d["frame_index"] = local_frame
            d[index_col] = len(data_frames)
            data_frames.append(d)
            frame_rows.append(d)
        total_frames += length
        data_path = data_dir / f"file-{new_idx:03d}.parquet"
        pq.write_table(pa.Table.from_pylist(frame_rows, schema=source_data_schema), data_path)
        _check_written_data_schema(data_path, source_data_schema)
        written_data_columns.update(source_data_schema.names)

        # keep the source (chunk, file) identity in the destination path
        ep_video_refs: dict[str, dict] = {}
        for cam in camera_keys:
            vw = (src.get("video_windows") or {}).get(cam)
            if not isinstance(vw, dict):
                raise ValueError(f"source video window missing for camera {cam}")
            vlocal = _fetch_video(cam, vw)
            vchunk = _window_index(vw, "chunk_index", cam)
            vfile = _window_index(vw, "file_index", cam)
            key = (cam, vchunk, vfile)
            dst_dir = destination / "videos" / cam / f"chunk-{vchunk:03d}"
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / f"file-{vfile:03d}.mp4"
            if key not in copied_videos:
                shutil.copy2(vlocal, dst)
                copied_videos.add(key)
                video_paths.append(dst)
            ep_video_refs[cam] = {
                "chunk_index": vchunk,
                "file_index": vfile,
                "from_timestamp": float(vw.get("from_timestamp", 0.0)),
                "to_timestamp": float(vw.get("to_timestamp", 0.0)),
            }

        ep_out: dict = {
            "episode_index": new_idx,
            "length": length,
            "tasks": ep_published_tasks,
            "data/chunk_index": 0,
            "data/file_index": new_idx,
            "dataset_from_index": (total_frames - length),
            "dataset_to_index": total_frames,
        }
        for cam in camera_keys:
            v = ep_video_refs[cam]
            ep_out[f"videos/{cam}/chunk_index"] = v["chunk_index"]
            ep_out[f"videos/{cam}/file_index"] = v["file_index"]
            ep_out[f"videos/{cam}/from_timestamp"] = v["from_timestamp"]
            ep_out[f"videos/{cam}/to_timestamp"] = v["to_timestamp"]
        ep_rows_out.append(ep_out)

    # write per-episode parquet rows
    ep_table = pa.Table.from_pylist(ep_rows_out)
    pq.write_table(ep_table, episodes_dir / "file-000.parquet")

    # meta/info.json
    video_features = {
        cam: corpus["info"]["features"].get(cam, {"dtype": "video", "shape": [480, 640, 3]})
        for cam in camera_keys
    }
    data_features = {
        k: v
        for k, v in corpus["info"].get("features", {}).items()
        if isinstance(v, dict) and v.get("dtype") != "video" and k in written_data_columns
    }
    out_info = {
        "code": "LeRobotDataset/v3",
        "codebase_version": "v3.0",
        "total_tasks": len(task_map),
        "total_episodes": len(selections),
        "total_frames": total_frames,
        "total_videos": len(video_paths),
        "robot_type": selections[0].embodiment or info.get("robot_type", "unknown"),
        "fps": info.get("fps", 30),
        "splits": {"train": f"0:{len(selections)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {**data_features, **video_features},
        "version": 1,
    }
    (destination / "meta" / "info.json").write_text(json.dumps(out_info, indent=2))

    return {
        "exporter_version": EXPORT_VERSION,
        "source_repository": src_ds,
        "source_commit": src_rev,
        "source_episode_indexes": [s.source_episode_index for s in selections],
        "output_episode_count": len(selections),
        "output_frames": total_frames,
        "cameras": list(camera_keys),
        "video_sha256": {
            cam: {
                str(p.relative_to(destination)): _sha256(p)
                for p in video_paths
                if p.parent.parent.name == cam
            }
            for cam in camera_keys
        },
        "data_parquet_sha256": {
            str(p.relative_to(destination)): _sha256(p)
            for p in sorted((destination / "data").rglob("*.parquet"))
        },
    }


def _validate_v3(dataset_dir: Path) -> None:
    """Check staged v3 metadata, windows and file references before publication.

    These are structural checks, not a frame-decoding test. The opt-in
    official-loader integration test exercises metadata and camera reads
    against real MP4s. Keep the exporter-specific ``code`` marker for the
    standalone verifier; ``codebase_version`` is the official format version.
    """
    meta_path = dataset_dir / "meta" / "info.json"
    if not meta_path.exists():
        raise ValueError(f"staged dataset has no meta/info.json: {dataset_dir}")
    info = json.loads(meta_path.read_text())
    if info.get("code") != "LeRobotDataset/v3":
        raise ValueError(f"staged dataset is not LeRobotDataset/v3: {info.get('code')}")
    if info.get("codebase_version") != "v3.0":
        raise ValueError("staged dataset codebase_version must be v3.0")
    if int(info.get("total_episodes", 0)) < 1:
        raise ValueError("staged dataset has no episodes")

    episodes_parquets = sorted((dataset_dir / "meta" / "episodes").rglob("*.parquet"))
    if not episodes_parquets:
        raise ValueError("staged dataset has no episode parquets")
    conn = duckdb.connect()
    try:
        registry_tasks = _read_task_registry(dataset_dir / "meta")
        valid_registry_indices = set(registry_tasks.keys())
        has_registry = bool(valid_registry_indices) or (
            (dataset_dir / "meta" / "tasks.parquet").exists()
            or (dataset_dir / "meta" / "tasks.jsonl").exists()
        )

        all_dataset_tasks: set[str] = set()
        for ep_pq in episodes_parquets:
            quoted = str(ep_pq).replace("'", "''")
            ep_cols = [
                d[0]
                for d in conn.execute(f"SELECT * FROM read_parquet('{quoted}') LIMIT 0").description
            ]
            if "tasks" in ep_cols:
                for r in conn.execute(f"SELECT tasks FROM read_parquet('{quoted}')").fetchall():
                    t_val = r[0]
                    if isinstance(t_val, list):
                        all_dataset_tasks.update(str(x) for x in t_val if x)
                    elif t_val:
                        all_dataset_tasks.add(str(t_val))

        dataset_task_count = len(all_dataset_tasks)

        for ep_pq in episodes_parquets:
            quoted = str(ep_pq).replace("'", "''")
            cols = [
                d[0]
                for d in conn.execute(f"SELECT * FROM read_parquet('{quoted}') LIMIT 0").description
            ]
            rows = conn.execute(f"SELECT * FROM read_parquet('{quoted}')").fetchall()
            for row in rows:
                d = dict(zip(cols, row, strict=True))
                ep = int(d["episode_index"])
                length = int(d["length"])
                if length < 1:
                    raise ValueError(f"episode {ep} in {ep_pq.name} has no frames")
                d_from = int(d["dataset_from_index"])
                d_to = int(d["dataset_to_index"])
                if d_to - d_from != length:
                    raise ValueError(f"episode {ep} window {d_from}-{d_to} != length {length}")
                for cam in info.get("features") or {}:
                    if not str(cam).startswith("observation.images."):
                        continue
                    vrel = _format_ref(
                        info["video_path"],
                        video_key=cam,
                        chunk_index=d.get(f"videos/{cam}/chunk_index"),
                        file_index=d.get(f"videos/{cam}/file_index"),
                    )
                    vpath = dataset_dir / vrel
                    if not vpath.exists():
                        raise ValueError(f"episode {ep} references missing video {vpath}")
                drel = _format_ref(
                    info["data_path"],
                    chunk_index=d.get("data/chunk_index"),
                    file_index=d.get("data/file_index"),
                )
                dpath = dataset_dir / drel
                if not dpath.exists():
                    raise ValueError(f"episode {ep} references missing data file {dpath}")
                dquoted = str(dpath).replace("'", "''")
                dcols = [
                    c[0]
                    for c in conn.execute(
                        f"SELECT * FROM read_parquet('{dquoted}') LIMIT 0"
                    ).description
                ]
                if "task_index" in dcols:
                    tasks = d.get("tasks") or []
                    ep_task_count = len(tasks) if isinstance(tasks, list) else (1 if tasks else 0)
                    published_task_count = max(ep_task_count, dataset_task_count)

                    t_idx_col = dcols.index("task_index")
                    for f_idx, drow in enumerate(
                        conn.execute(f"SELECT * FROM read_parquet('{dquoted}')").fetchall()
                    ):
                        t_val = drow[t_idx_col]
                        if t_val is not None:
                            t_int = int(t_val)
                            if has_registry:
                                is_valid = t_int in valid_registry_indices
                            else:
                                is_valid = 0 <= t_int < published_task_count
                            if not is_valid:
                                raise ValueError(
                                    f"episode {ep} frame {f_idx}: task_index {t_val} "
                                    "references an unpublished task"
                                )
    finally:
        conn.close()

    data_pqs = sorted((dataset_dir / "data").rglob("*.parquet"))
    if not data_pqs:
        raise ValueError("staged dataset has no data parquets")


def _write_dataset_card(
    destination: Path, provenance: dict, sql: str | None, manifest_name: str | None
) -> None:
    card = f"""---
license: unknown
tags:
- hflow
- lerobot-dataset-v3
---

# HFlow curated LeRobot dataset

Exported by the HFlow LeRobot exporter ({EXPORT_VERSION}).

## Provenance

- source repository: `{provenance["source_repository"]}`
- source commit: `{provenance["source_commit"]}`
- selected source episode indexes: {provenance["source_episode_indexes"]}
- output episodes: {provenance["output_episode_count"]}
- output frames: {provenance["output_frames"]}
- cameras: {", ".join(provenance["cameras"])}
- selection manifest: `{manifest_name or "inline SQL"}`
- selection SQL: `{(sql or "").strip() or "(manifest)"}`

Video chunks are byte-for-byte copies of the source; data rows are sliced
from the source chunk parquets for the selected episodes. Frame timing and
feature schema match the source.
"""
    (destination / "README.md").write_text(card)


def export(
    destination: Path,
    *,
    manifest: Path | None = None,
    sql: str | None = None,
    camera_keys: tuple[str, ...],
) -> Path:
    """Export the curated selection into a new local LeRobot v3 repository."""
    rows = _read_selection(manifest, sql)
    if not rows:
        raise ValueError("selection is empty: nothing to export")
    selections = _resolve_selection(rows)
    _check_immutable(selections)

    src_ds = selections[0].source_dataset
    src_rev = selections[0].source_revision
    want_indexes = [s.source_episode_index for s in selections]
    if len(set(want_indexes)) != len(want_indexes):
        raise ValueError("selection contains duplicate source episode indexes")
    if not camera_keys:
        raise ValueError("camera_keys must name at least one camera feature")
    if len(set(camera_keys)) != len(camera_keys):
        raise ValueError("camera_keys must not contain duplicates")

    with tempfile.TemporaryDirectory(prefix="lerobot-export-") as tmp:
        stage_root = Path(tmp)
        cache_dir = stage_root / "_lerobot_cache"
        corpus = _materialize_source_archive(src_ds, src_rev, cache_dir, camera_keys, want_indexes)

        exist = {e["episode_index"] for e in corpus["episodes"]}
        missing = [i for i in want_indexes if i not in exist]
        if missing:
            raise ValueError(f"source episodes not present in {src_ds}@{src_rev[:8]}: {missing}")

        stage = stage_root / "stage"
        stage.mkdir()
        provenance = _write_v3_repository(
            corpus=corpus,
            selections=selections,
            camera_keys=camera_keys,
            destination=stage,
        )

        meta = json.loads((stage / "meta" / "info.json").read_text())
        if meta["total_episodes"] != len(selections):
            raise ValueError("internal error: staged episode count mismatch")
        expected_frames = sum(
            int(e["length"]) for e in corpus["episodes"] if e["episode_index"] in want_indexes
        )
        if meta["total_frames"] != expected_frames:
            raise ValueError(
                f"internal error: staged frame count {meta['total_frames']} != "
                f"expected {expected_frames}"
            )

        _validate_v3(stage)
        _write_dataset_card(stage, provenance, sql, manifest.name if manifest else None)
        (stage / "export-provenance.json").write_text(json.dumps(provenance, indent=2))

        _publish_staged_export(stage, destination)
    return destination


_PUBLICATION_ATTEMPTS = 3


def _refuse_non_directory(path: Path, destination: Path) -> None:
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"export destination is not a directory: {destination}")


def _newest_displaced(publication_directory: Path) -> Path | None:
    """The export most recently moved out of the destination, if any."""
    for attempt in reversed(range(_PUBLICATION_ATTEMPTS)):
        displaced = publication_directory / f"previous-{attempt}"
        if displaced.is_symlink() or displaced.exists():
            return displaced
    return None


def _publish_staged_export(stage: Path, destination: Path) -> None:
    """Replace ``destination`` with the validated ``stage`` directory.

    Each export copies into its own hidden sibling of ``destination``, so
    overlapping exports never share or delete each other's staging. The
    previous export moves aside before the new one moves in and is restored
    if either rename fails or is interrupted, so a published destination
    always holds one complete export. If an overlapping export publishes
    between those two renames, its export moves aside too and this one
    retries, so the export that finishes last wins, as in sequential runs.
    """
    _refuse_non_directory(destination, destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    publication_directory = Path(
        tempfile.mkdtemp(
            dir=destination.parent, prefix=f".{destination.name}.", suffix=".export-tmp"
        )
    )
    try:
        staged_destination = publication_directory / "dataset"
        shutil.copytree(stage, staged_destination)
        try:
            for attempt in range(_PUBLICATION_ATTEMPTS):
                displaced = publication_directory / f"previous-{attempt}"
                # Absent on a first export, or when an overlapping export moved it.
                with contextlib.suppress(FileNotFoundError):
                    destination.replace(displaced)
                # Check what was moved, not the earlier look: something else
                # may have appeared at the destination during the copy.
                _refuse_non_directory(displaced, destination)
                try:
                    staged_destination.replace(destination)
                    return
                except OSError:
                    # Retry only when an overlapping export published first:
                    # our copy is still staged and the destination is taken.
                    overlapped = staged_destination.exists() and destination.exists()
                    if not overlapped or attempt == _PUBLICATION_ATTEMPTS - 1:
                        raise
        except BaseException as error:
            # A signal can arrive after any rename succeeds. Restore the newest
            # displaced export only while nothing else occupies the destination.
            displaced = _newest_displaced(publication_directory)
            if displaced is not None and not destination.exists():
                try:
                    displaced.replace(destination)
                except OSError:
                    error.add_note(f"the previous export is kept at {displaced}")
            raise
    finally:
        # Never delete the only remaining copy of the previous export.
        displaced = _newest_displaced(publication_directory)
        if displaced is None or destination.exists() or destination.is_symlink():
            shutil.rmtree(publication_directory, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination",
        type=Path,
        required=True,
        help="output dataset directory (created on success)",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="hflow curate output parquet")
    parser.add_argument("--sql", type=str, default=None, help="curation SQL over the catalog")
    parser.add_argument(
        "--camera-keys",
        type=str,
        required=True,
        help=(
            "comma-separated camera features to export "
            "(e.g. observation.images.up,observation.images.side)"
        ),
    )
    args = parser.parse_args()

    camera_keys = tuple(k.strip() for k in args.camera_keys.split(",") if k.strip())
    out = export(
        args.destination,
        manifest=args.manifest,
        sql=args.sql,
        camera_keys=camera_keys,
    )
    print(f"exported to {out}")


if __name__ == "__main__":
    main()
