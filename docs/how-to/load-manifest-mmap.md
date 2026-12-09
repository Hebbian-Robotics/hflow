# Load a large manifest with memory mapping

**Goal:** start training against a big `manifest.parquet` without every rank
reading the whole file into RAM. Download it once, memory-map it, and assign
each rank its own shard.

At small scale you do not need this: a manifest of thousands of episodes loads
instantly with `pandas.read_parquet`. The pattern matters when the manifest has
tens of millions of rows and many ranks per node, where per-rank in-memory
reads exceed the node's RAM and a network-mounted columnar read pays a request
per scattered seek. HFlow deliberately ships no training dataloader (see
[the architecture](../ARCHITECTURE.md#the-scale-path)); this page is the recipe
for wiring the pattern into your own.

**Prerequisites:** `pyarrow` (the `arrow` extra: `uv sync --extra arrow`), a
manifest produced by `hflow curate` / `hflow.curate()`, and a writable
`LOCAL_DIR` on each node's local disk.

## The three steps that only work as a set

1. **Download once per node, not per rank.** One rank pulls the manifest from
   object storage onto local node disk with a direct parallel transfer,
   bypassing any network mount. The other ranks wait on a barrier.
2. **Convert once to Arrow IPC, then map.** Parquet pages are compressed, so a
   Parquet read always materializes buffers in RAM. Converting once to an
   **uncompressed Arrow IPC file** makes the bytes on disk the bytes in memory;
   every rank then memory-maps that local copy and only the pages actually
   touched become resident.
3. **Shard on load, zero-copy.** Each rank takes a `slice()` covering its 1/N
   of the rows. On a mapped table a slice is an offset, not a copy -- which is
   why mapping and sharding ship together: slicing an in-memory read has
   already paid for the whole table.

```python
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.parquet as pq

MANIFEST_URL = "s3://robot-data/manifests/training.parquet"
LOCAL_DIR = Path("/mnt/local-nvme/manifests")


def prepare_on_one_rank() -> Path:
    """Rank 0 (or one rank per node): download, convert to IPC, once."""
    import hflow

    parquet_path = hflow.fetch_uri(MANIFEST_URL)  # etag-cached local copy
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    # Keep the same file open for hashing and conversion, even if a concurrent
    # download replaces the cached path.
    with parquet_path.open("rb") as parquet_file:
        digest = file_digest(parquet_file, "sha256").hexdigest()
        arrow_path = LOCAL_DIR / f"training-{digest}.arrow"
        if arrow_path.exists():
            return arrow_path
        parquet_file.seek(0)
        table = pq.read_table(parquet_file)

    with NamedTemporaryFile(dir=LOCAL_DIR, suffix=".partial", delete=False) as temporary_file:
        partial_path = Path(temporary_file.name)
    try:
        # Uncompressed IPC can be memory-mapped without decoding buffers.
        feather.write_feather(table, partial_path, compression="uncompressed")
        partial_path.replace(arrow_path)
    finally:
        partial_path.unlink(missing_ok=True)
    return arrow_path


def load_my_shard(arrow_path: Path, rank: int, world_size: int) -> pa.Table:
    """Every rank: map the local copy and slice its rows, zero-copy."""
    with pa.memory_map(str(arrow_path)) as source:
        table = pa.ipc.open_file(source).read_all()  # pages stay on disk
    rows_per_rank = (table.num_rows + world_size - 1) // world_size
    return table.slice(offset=rank * rows_per_rank, length=rows_per_rank)
```

Use your training framework's node-local communication group to distribute
the path. The leader supplies the result of `prepare_on_one_rank()` even when
it reuses an existing conversion. The other ranks start with an empty value.
Broadcast from the node's leader within that group, then pass the received
path to `load_my_shard()` with the global rank and world size. A barrier
alone does not distribute the path.

The `hflow.fetch_uri` download works for `s3://`, `gs://`, and `az://` URLs
with the `bucket` extra installed. Fetching checks the remote object on a
rerun, then hashing the local Parquet copy lets unchanged bytes reuse their
conversion across jobs. Prune old `training-*.arrow` files once no running or
scheduled job needs those manifest versions.

## Why not just map the Parquet file?

Parquet's footer-first, scattered-seek layout plus per-page compression means a
"mapped" Parquet read still decompresses every touched page into fresh
allocations, and on a network mount each seek is its own request. The IPC
conversion is paid once per manifest per node; every training run on that node
afterwards starts in seconds.

## See also

- [Catalog and curation](../CATALOG.md): producing the manifest this page loads
- [Architecture: the scale path](../ARCHITECTURE.md#the-scale-path): where this
  sits among the deliberately deferred scale mechanisms
