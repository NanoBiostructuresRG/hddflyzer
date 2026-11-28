# SPDX-License-Identifier: LGPL-3.0-or-later

"""Regenerate the Increment 03 descriptor-engine diagnostic evidence."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from hddflyzer.chem.descriptors.diagnostics import (
    build_increment03_diagnostic_report,
    diagnostic_report_json,
)


DEFAULT_OUTPUT = Path("tests/data/descriptor_engine_diagnostic_2026.03.2.json")


def _git_output(*arguments: str) -> str:
    completed = subprocess.run(
        ("git", *arguments),
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    # Preserve the two status columns at the start of ``git status --short``.
    # Removing leading whitespace would corrupt the first modified path.
    return completed.stdout.rstrip("\r\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()

    source_commit = _git_output("rev-parse", "HEAD")
    paths = {
        line[3:]
        for line in _git_output("status", "--short", "--untracked-files=all").splitlines()
        if len(line) >= 4
    }
    paths.add(arguments.output.as_posix())
    report = build_increment03_diagnostic_report(
        source_commit=source_commit,
        working_tree_modified_paths=paths,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        diagnostic_report_json(report), encoding="utf-8", newline="\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
