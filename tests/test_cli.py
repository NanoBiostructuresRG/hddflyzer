# SPDX-License-Identifier: LGPL-3.0-or-later

"""Unit tests for the central hddflyzer CLI helpers."""

import sys
import types

import pytest

import hddflyzer.cli as cli


def _fake_module(seen, raises=None):
    module = types.ModuleType("fake_module")

    def main():
        seen.append(sys.argv[:])
        if raises is not None:
            raise raises

    module.main = main
    return module


def test_run_submain_patches_and_restores_sys_argv(monkeypatch):
    seen = []
    original = ["outer", "command"]
    monkeypatch.setattr(sys, "argv", original[:])

    def fake_main():
        seen.append(sys.argv[:])

    cli._run_submain(fake_main, ["hddflyzer", "aocd"])

    assert seen == [["hddflyzer", "aocd"]]
    assert sys.argv == original


def test_run_submain_restores_sys_argv_after_system_exit(monkeypatch):
    original = ["outer", "command"]
    monkeypatch.setattr(sys, "argv", original[:])

    def fake_main():
        raise SystemExit(7)

    with pytest.raises(SystemExit) as exc:
        cli._run_submain(fake_main, ["hddflyzer", "aocd"])

    assert exc.value.code == 7
    assert sys.argv == original


def test_chem_router_delegates_with_standard_argv(monkeypatch):
    seen = []
    monkeypatch.setitem(
        sys.modules,
        "hddflyzer.chem.tanimoto",
        _fake_module(seen),
    )

    cli._chem(["tanimoto", "aocd"])

    assert seen == [["hddflyzer", "aocd"]]


def test_data_prepare_router_preserves_subcommand_in_argv(monkeypatch):
    seen = []
    monkeypatch.setitem(
        sys.modules,
        "hddflyzer.data.registry",
        _fake_module(seen),
    )

    cli._data(["prepare", "aocd", "input.csv"])

    assert seen == [["hddflyzer", "prepare", "aocd", "input.csv"]]


def test_reference_features_router_preserves_reference_mode(monkeypatch):
    seen = []
    monkeypatch.setitem(
        sys.modules,
        "hddflyzer.chem.feature_engineering",
        _fake_module(seen),
    )

    cli._chem(["reference-features", "aocd", "--reference", "custom"])

    assert seen == [["hddflyzer", "reference", "aocd", "--reference", "custom"]]


def test_main_prints_version_for_long_option(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["hddflyzer", "--version"])

    cli.main()

    assert capsys.readouterr().out.strip() == f"HDDFlyzer {cli.__version__}"


def test_main_prints_version_for_short_option(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["hddflyzer", "-V"])

    cli.main()

    assert capsys.readouterr().out.strip() == f"HDDFlyzer {cli.__version__}"


@pytest.mark.parametrize("option,value", [
    ("--profile", "rdkit_2d"),
    ("--profile-file", "profile.json"),
    ("--skip-sample", None),
    ("--skip-dimred", None),
    ("--save-pkl", None),
    ("--continue-on-error", None),
])
def test_pipeline_rejects_repeated_options(monkeypatch, capsys, option, value):
    calls = []
    monkeypatch.setattr(
        "hddflyzer.pipeline.execute_workflow",
        lambda **kw: calls.append(kw) or types.SimpleNamespace(ok=True),
    )
    args = [option] if value is None else [option, value]
    with pytest.raises(SystemExit) as exc:
        cli._pipeline_run(["synthetic", *args, *args])
    assert exc.value.code == 1
    assert calls == []
    assert f"{option} may be specified only once" in capsys.readouterr().out


@pytest.mark.parametrize("option", ["--stages", "--profile", "--profile-file"])
def test_pipeline_rejects_option_as_value(monkeypatch, capsys, option):
    calls = []
    monkeypatch.setattr(
        "hddflyzer.pipeline.execute_workflow",
        lambda **kw: calls.append(kw) or types.SimpleNamespace(ok=True),
    )
    with pytest.raises(SystemExit) as exc:
        cli._pipeline_run(["synthetic", option, "--save-pkl"])
    assert exc.value.code == 1
    assert calls == []
    assert f"{option} requires a value" in capsys.readouterr().out


def test_pipeline_rejects_both_profile_selectors(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        "hddflyzer.pipeline.execute_workflow",
        lambda **kw: calls.append(kw) or types.SimpleNamespace(ok=True),
    )
    with pytest.raises(SystemExit) as exc:
        cli._pipeline_run(["synthetic", "--profile", "rdkit_2d", "--profile-file", "profile.json"])
    assert exc.value.code == 1
    assert calls == []
    assert "mutually exclusive" in capsys.readouterr().out


@pytest.mark.parametrize("args,message", [
    (["--stages", "chem.features"], "explicit descriptor configuration is required"),
    (["--stages", "chem.features", "--profile", "unknown"], "Unknown profile"),
    (["--stages", "chem.features", "--profile-file", "missing-profile.json"], "Cannot read custom profile"),
    (["--stages", "chem.pruning,chem.features"], "Invalid pipeline stage order"),
    (["--stages", "chem.stats.base"], "missing artifacts"),
])
def test_pipeline_reports_real_preflight_errors(monkeypatch, tmp_path, capsys, args, message):
    from hddflyzer.config import settings

    root = tmp_path / "results"
    monkeypatch.setattr(settings, "RESULTS_DIR", str(root))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        cli._pipeline_run(["synthetic", *args])
    assert exc.value.code == 1
    output = capsys.readouterr()
    assert "[ERROR]" in output.out
    assert message in output.out
    assert "Traceback" not in output.out + output.err
    assert not root.exists()
