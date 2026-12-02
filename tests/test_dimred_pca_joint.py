# SPDX-License-Identifier: LGPL-3.0-or-later

"""Unit tests for hddflyzer.dimred.pca_joint."""

import pandas as pd
import pytest

from hddflyzer.dimred.pca_joint import run_joint_pca


class TestJointPCA:
    def test_joint_pca_returns_split_and_combined_coordinates(self):
        df_a = pd.DataFrame({
            "MW": [100.0, 110.0, 120.0],
            "TPSA": [20.0, 22.0, 24.0],
            "QED": [0.2, 0.3, 0.4],
        })
        df_b = pd.DataFrame({
            "MW": [200.0, 210.0, 220.0],
            "TPSA": [40.0, 42.0, 44.0],
            "QED": [0.5, 0.6, 0.7],
        })

        joint, coords_a, coords_b, meta = run_joint_pca(
            df_a, df_b, "aocd", "other", ["MW", "TPSA", "QED"])

        assert len(joint) == 6
        assert len(coords_a) == 3
        assert len(coords_b) == 3
        assert {"PC1", "PC2"}.issubset(joint.columns)
        assert meta["tags"] == {"A": "aocd", "B": "other"}


def _historical_fixture():
    # Synthetic schema fixture; not an executable descriptor profile.
    return pd.DataFrame({"MW": [100., 110., 130.], "TPSA": [20., 25., 21.],
                         "QED": [.2, .3, .5], "Desirability_Profile": [.5, .4, .7]})


@pytest.mark.parametrize("defect", ["unclassified", "missing", "duplicate", "wrong_space", "wrong_tag", "omitted"])
def test_r14_joint_pca_rejects_incompatible_schema_before_writing(tmp_path, monkeypatch, defect):
    from hddflyzer.config import settings
    from hddflyzer.dimred import pca_joint
    root = tmp_path / "results"
    monkeypatch.setattr(settings, "RESULTS_DIR", str(root))
    a, b = _historical_fixture(), _historical_fixture()
    metas = {tag: {"tag": tag, "base_valid": ["MW", "TPSA"],
                   "hddf_cols": ["QED", "Desirability_Profile"]} for tag in ("a", "b")}
    if defect == "unclassified":
        b["ExactMolWt"] = [100., 110., 130.]
    elif defect == "missing":
        metas["b"]["base_valid"].append("RingCount")
    elif defect == "duplicate":
        metas["b"]["base_valid"].append("MW")
    elif defect == "wrong_space":
        metas["b"]["hddf_cols"].append("MW")
    elif defect == "wrong_tag":
        metas["b"]["tag"] = "other"
    else:
        b["RingCount"] = [0., 1., 2.]
    monkeypatch.setattr(pca_joint, "load_pca_features", lambda tag: a if tag == "a" else b)
    monkeypatch.setattr(pca_joint, "_load_meta", lambda tag: metas[tag])
    def forbidden(*args, **kwargs):
        pytest.fail("Incompatible metadata reached joint PCA")
    monkeypatch.setattr(pca_joint, "run_joint_pca", forbidden)
    assert not pca_joint.run("a", "b")
    assert not root.exists()


def test_r14_joint_pca_explicit_requested_column_cannot_disappear():
    a = _historical_fixture()
    with pytest.raises(ValueError, match="absent.*ringcount"):
        run_joint_pca(a, a, "a", "b", ["MW", "TPSA", "RingCount"])


def test_r14_joint_pca_historical_selection_allows_documented_zero_variance(tmp_path, monkeypatch):
    from hddflyzer.config import settings
    from hddflyzer.dimred import pca_joint
    root = tmp_path / "results"
    monkeypatch.setattr(settings, "RESULTS_DIR", str(root))
    a, b = _historical_fixture(), _historical_fixture()
    a["RingCount"] = 0.
    b["RingCount"] = [0., 1., 2.]
    metas = {"a": {"tag": "a", "base_valid": ["MW", "TPSA"],
                   "hddf_cols": ["QED", "Desirability_Profile"]},
             "b": {"tag": "b", "base_valid": ["MW", "RingCount", "TPSA"],
                   "hddf_cols": ["QED", "Desirability_Profile"]}}
    monkeypatch.setattr(pca_joint, "load_pca_features", lambda tag: a if tag == "a" else b)
    monkeypatch.setattr(pca_joint, "_load_meta", lambda tag: metas[tag])
    assert pca_joint.run("a", "b")
    import json
    from pathlib import Path

    from hddflyzer.config import get_path
    meta = json.loads(Path(get_path("pca_joint", "a_vs_b", "BASE", "joint_pca_metadata.json")).read_text())
    assert meta["used_columns"] == ["mw", "tpsa"]
