"""Update or check the generated Doctor finding table in the format guide."""

import argparse
from pathlib import Path

from hflow.doctor import _DiagnosticCode

_BEGIN = "<!-- BEGIN GENERATED DOCTOR FINDINGS -->"
_END = "<!-- END GENERATED DOCTOR FINDINGS -->"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check without writing")
    arguments = parser.parse_args()
    format_guide = Path(__file__).resolve().parents[1] / "docs" / "FORMAT.md"
    original = format_guide.read_text(encoding="utf-8")
    before, _, generated_section = original.partition(_BEGIN)
    _, _, after = generated_section.partition(_END)
    if original.count(_BEGIN) != 1 or generated_section.count(_END) != 1:
        parser.error("docs/FORMAT.md must contain one generated Doctor table")
    table = "\n".join(
        [
            "| Code | Level | Reported when |",
            "|---|---|---|",
            *(
                f"| `{code.value}` | {code.level.value} | {code.description} |"
                for code in _DiagnosticCode
            ),
        ]
    )
    expected = f"{before}{_BEGIN}\n{table}\n{_END}{after}"
    if arguments.check:
        if expected != original:
            print("Run uv run --locked python scripts/update_doctor_reference.py")
            return 1
    elif expected != original:
        format_guide.write_text(expected, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
