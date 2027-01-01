"""Generate the layout, encoding and diagnostic tables in the format guide."""

import argparse
from pathlib import Path

from hflow import format as episode_format
from hflow.doctor import DiagnosticCode


def layout_defaults() -> str:
    camera_schemas = ", ".join(f"`{name}`" for name in sorted(episode_format.CAMERA_SCHEMA_NAMES))
    return "\n".join(
        [
            "| Default | Value |",
            "|---|---|",
            f"| Camera group | `{episode_format.DEFAULT_CAMERA_GROUP}` for {camera_schemas} |",
            f"| Bulk group | `{episode_format.DEFAULT_BULK_GROUP}` for non-camera topics averaging over {episode_format.BULK_MESSAGE_BYTES:,} bytes per message |",
            f"| Remaining topics | `{episode_format.DEFAULT_STATE_GROUP}` |",
            f"| Adaptive chunk target bounds | {episode_format.MINIMUM_DERIVED_CHUNK_SIZE_BYTES:,} to {episode_format.MAXIMUM_DERIVED_CHUNK_SIZE_BYTES:,} uncompressed bytes |",
        ]
    )


def preset_defaults() -> str:
    return "\n".join(
        [
            "| Preset | Encoder keyframe interval | Chunk read window |",
            "|---|---|---|",
            *(
                f"| `{preset.value}` | {episode_format.GOP_SECONDS[preset]} s | {episode_format.READ_WINDOW_SECONDS[preset]} s |"
                for preset in episode_format.GopPreset
            ),
        ]
    )


def doctor_findings() -> str:
    return "\n".join(
        [
            "| Code | Level | Reported when |",
            "|---|---|---|",
            *(
                f"| `{code.value}` | {code.level.value} | {code.description} |"
                for code in DiagnosticCode
            ),
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check without writing")
    arguments = parser.parse_args()
    format_guide = Path(__file__).resolve().parents[1] / "docs" / "FORMAT.md"
    original = format_guide.read_text(encoding="utf-8")
    expected = original
    for section, table in (
        ("LAYOUT DEFAULTS", layout_defaults()),
        ("GOP PRESETS", preset_defaults()),
        ("DOCTOR FINDINGS", doctor_findings()),
    ):
        begin = f"<!-- BEGIN GENERATED {section} -->"
        end = f"<!-- END GENERATED {section} -->"
        before, _, remainder = expected.partition(begin)
        if expected.count(begin) != 1 or expected.count(end) != 1 or end not in remainder:
            parser.error(f"docs/FORMAT.md must contain one generated {section} table")
        _, _, after = remainder.partition(end)
        expected = f"{before}{begin}\n{table}\n{end}{after}"
    if expected == original:
        return 0
    if arguments.check:
        print(f"Run uv run --locked python scripts/{Path(__file__).name}")
        return 1
    format_guide.write_text(expected, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
