# SPDX-License-Identifier: LGPL-3.0-or-later

"""Naming helpers."""

import os
from pathlib import Path, PurePosixPath


def sanitize_tag(tag: str) -> str:
    """
    Sanitize a tag string for safe use in file paths.

    Replaces path separators with underscores and strips whitespace.
    """
    return tag.strip().replace("/", "_").replace("\\", "_")


def validate_tag(tag: str) -> str:
    """Return a safe tag or raise ValueError for path-like input."""
    if not isinstance(tag, str):
        raise ValueError("Tag must be a string.")  # noqa: TRY004
    clean = tag.strip()
    if not clean:
        raise ValueError("Tag must not be empty.")
    if clean in {".", ".."}:
        raise ValueError(f"Unsafe tag: {tag!r}")
    if os.path.isabs(clean):
        raise ValueError(f"Tag must not be an absolute path: {tag!r}")
    if "/" in clean or "\\" in clean:
        raise ValueError(f"Tag must not contain path separators: {tag!r}")
    if ".." in Path(clean).parts:
        raise ValueError(f"Tag must not contain traversal: {tag!r}")
    return clean


def is_descriptor_evidence_path(path: str | Path) -> bool:
    """Recognize segregated attempts, not ordinary dataset outputs.

    Accept manifest-relative or resolved paths with either separator style.
    Reserve only the descriptor workflow's own evidence and temporary names.
    """
    normalized = PurePosixPath(str(path).replace("\\", "/"))
    parts = tuple(part.lower() for part in normalized.parts)
    return any(
        parts[i:i + 2] == ("features", "full")
        and parts[i + 2] in {"diagnostic", "failed"}
        for i in range(len(parts) - 2)
    ) or any(part.startswith((
        ".descriptor-attempt-", ".descriptor-status-",
        ".hddflyzer-descriptor-backup-",
    )) for part in parts)
