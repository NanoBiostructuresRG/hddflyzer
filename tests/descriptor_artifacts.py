# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate real strict descriptor artifacts for consumer interface tests."""

import shutil
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from hddflyzer.chem.descriptor_workflow import run_descriptor_workflow
from hddflyzer.chem.descriptors import ProfileStatus, make_custom_profile
from hddflyzer.config import get_features_path, get_path, settings


def write_strict_features(path: Path, frame: pd.DataFrame) -> None:
    """Calculate supported columns without modifying the test's manifest."""
    columns = [name for name in frame.columns if name not in ("SMILES", "identifier")]
    with tempfile.TemporaryDirectory(dir=path.parent) as temp, pytest.MonkeyPatch.context() as mp:
        mp.setattr(settings, "RESULTS_DIR", temp)
        tag = path.parents[2].name
        registry = Path(get_path("registry", tag, "molecules.csv"))
        registry.parent.mkdir(parents=True, exist_ok=True)
        frame[["SMILES", "identifier"]].to_csv(registry, index=False)
        profile = make_custom_profile(columns, status=ProfileStatus.EXECUTABLE)
        assert run_descriptor_workflow(tag, profile=profile)
        source = Path(get_features_path(tag))
        for name in ("features.csv", "descriptor_results.json", "features_metadata.json",
                     "descriptor_attempt_status.json"):
            shutil.copyfile(source / name, path.parent / name)
