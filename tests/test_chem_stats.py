# SPDX-License-Identifier: LGPL-3.0-or-later

"""Unit tests for hddflyzer.chem.stats."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr, spearmanr

from hddflyzer.chem import stats as stats_module
from hddflyzer.chem.stats import (
    HDDF_COLUMNS,
    HDDF_NAMES,
    NONCORR_THRESHOLD,
    CorrelationPublicationError,
    CorrelationValidationError,
    calculate_correlations,
    save_reports,
)


class TestHDDFConstants:
    def test_hddf_columns_count(self):
        assert len(HDDF_COLUMNS) == 5

    def test_hddf_names_complete(self):
        for col in HDDF_COLUMNS:
            assert col in HDDF_NAMES, f"Missing name for {col}"

    def test_noncorr_threshold_range(self):
        assert 0 < NONCORR_THRESHOLD < 1


class TestCalculateCorrelations:
    def _make_df(self):
        np.random.seed(42)
        n = 50
        x = np.random.randn(n)
        return pd.DataFrame({
            "QED":                    x,
            "LeadLikeness_Score":     x * 0.9 + np.random.randn(n) * 0.1,
            "Pharma_Complexity":     -x * 0.7 + np.random.randn(n) * 0.2,
            "Synthetic_Accessibility": x * 0.5 + np.random.randn(n) * 0.3,
            "Desirability_Profile":   x * 0.8 + np.random.randn(n) * 0.1,
        })

    def test_returns_correct_shapes(self):
        df = self._make_df()
        pc, sc, stats, _meta = calculate_correlations(
            df, HDDF_COLUMNS, HDDF_NAMES)
        assert pc.shape  == (5, 5)
        assert sc.shape  == (5, 5)
        assert len(stats) == 10   # C(5,2) = 10 pairs

    def test_meta_keys_present(self):
        df = self._make_df()
        _, _, _, meta = calculate_correlations(df, HDDF_COLUMNS, HDDF_NAMES)
        for key in (
            "n", "pairs_calculated", "alpha", "alpha_bonferroni",
            "p_adjustment", "significance_rule",
        ):
            assert key in meta

    def test_significance_uses_bonferroni_adjusted_p_values(self):
        df = self._make_df()
        _, _, stats, meta = calculate_correlations(df, HDDF_COLUMNS, HDDF_NAMES)

        assert "pearson_p_adj_bonferroni" in stats.columns
        assert "spearman_p_adj_bonferroni" in stats.columns
        assert (
            stats["signif_pearson"]
            == (stats["pearson_p_adj_bonferroni"] < meta["alpha"])
        ).all()
        assert (
            stats["signif_spearman"]
            == (stats["spearman_p_adj_bonferroni"] < meta["alpha"])
        ).all()

    def test_pearson_diagonal_is_one(self):
        df = self._make_df()
        pc, _, _, _ = calculate_correlations(df, HDDF_COLUMNS, HDDF_NAMES)
        np.testing.assert_allclose(np.diag(pc.values), 1.0, atol=1e-6)

    def test_successful_results_match_provider_calculations(self):
        df = self._make_df()
        _, _, stats, _ = calculate_correlations(df, HDDF_COLUMNS, HDDF_NAMES)

        for row in stats.to_dict(orient="records"):
            x = df[row["var_a"]].to_numpy()
            y = df[row["var_b"]].to_numpy()
            expected_pearson = pearsonr(x, y)
            expected_spearman = spearmanr(x, y, nan_policy="omit")
            assert row["pearson_r"] == pytest.approx(expected_pearson.statistic)
            assert row["pearson_p"] == pytest.approx(expected_pearson.pvalue)
            assert row["spearman_r"] == pytest.approx(expected_spearman.statistic)
            assert row["spearman_p"] == pytest.approx(expected_spearman.pvalue)

    def test_constant_pairs_are_excluded_not_failed(self):
        df = self._make_df()
        df["QED"] = 0.0

        _, _, stats, meta = calculate_correlations(df, HDDF_COLUMNS, HDDF_NAMES)

        assert len(stats) == 6
        assert meta["pairs_total"] == 10
        assert meta["pairs_eligible"] == 6
        assert meta["pairs_excluded_constant"] == 4
        assert meta["pairs_failed"] == 0
        assert meta["pair_table_complete"] is True
        assert {pair["reason"] for pair in meta["constant_pairs"]} == {
            "constant_input"
        }

    @pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
    def test_provider_exception_marks_pair_table_incomplete(
        self, monkeypatch, tmp_path, error_type,
    ):
        df = self._make_df()
        original = stats_module.pearsonr

        def failing_pearsonr(
            x, y, *, alternative="two-sided", method=None, axis=0,
        ):
            if np.array_equal(x, df["QED"].to_numpy()) and np.array_equal(
                y, df["LeadLikeness_Score"].to_numpy()
            ):
                raise error_type("injected pair failure")
            return original(
                x, y, alternative=alternative, method=method, axis=axis,
            )

        monkeypatch.setattr(stats_module, "pearsonr", failing_pearsonr)
        _, _, stats, meta = calculate_correlations(df, HDDF_COLUMNS, HDDF_NAMES)

        assert len(stats) == 9
        assert meta["pairs_failed"] == 1
        assert meta["pair_table_complete"] is False
        assert meta["failed_pairs"] == [{
            "var_a": "QED",
            "var_b": "LeadLikeness_Score",
            "error_type": error_type.__name__,
            "error": "injected pair failure",
        }]
        with pytest.raises(CorrelationValidationError, match="incomplete"):
            save_reports(
                None, None, stats, meta, str(tmp_path / "correlations"),
                "hddf", HDDF_NAMES,
            )
        assert not (tmp_path / "correlations").exists()

    def test_nonfinite_provider_result_is_rejected(self, monkeypatch):
        df = self._make_df()

        def nonfinite_pearsonr(
            x, y, *, alternative="two-sided", method=None, axis=0,
        ):
            return float("nan"), 0.5

        monkeypatch.setattr(stats_module, "pearsonr", nonfinite_pearsonr)
        _, _, stats, meta = calculate_correlations(df, HDDF_COLUMNS, HDDF_NAMES)

        assert stats.empty
        assert meta["pairs_failed"] == 10
        assert meta["pair_table_complete"] is False

    @pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
    def test_matrix_failure_is_method_specific_and_explicit(
        self, monkeypatch, tmp_path, error_type,
    ):
        df = self._make_df()
        original = pd.DataFrame.corr

        def failing_corr(
            frame, method="pearson", min_periods=1, numeric_only=False,
        ):
            if method == "pearson":
                raise error_type("injected matrix failure")
            return original(
                frame,
                method=method,
                min_periods=min_periods,
                numeric_only=numeric_only,
            )

        monkeypatch.setattr(pd.DataFrame, "corr", failing_corr)
        pearson, spearman, stats, meta = calculate_correlations(
            df, HDDF_COLUMNS, HDDF_NAMES,
        )

        assert pearson is None
        assert spearman is not None
        assert len(stats) == 10
        assert meta["pair_table_complete"] is True
        assert meta["square_matrices_complete"] is False
        assert meta["matrix_status"]["pearson"] == {
            "status": "failed",
            "error": f"{error_type.__name__}: injected matrix failure",
        }
        assert meta["matrix_status"]["spearman"]["status"] == "complete"
        with pytest.raises(CorrelationValidationError, match="square"):
            save_reports(
                pearson, spearman, stats, meta,
                str(tmp_path / "correlations"), "hddf", HDDF_NAMES,
            )
        assert not (tmp_path / "correlations").exists()


def test_incomplete_table_is_not_published(tmp_path):
    frame = TestCalculateCorrelations()._make_df()
    pearson, spearman, stats, meta = calculate_correlations(
        frame, HDDF_COLUMNS, HDDF_NAMES,
    )
    meta["pair_table_complete"] = False
    output = tmp_path / "correlations"

    with pytest.raises(CorrelationValidationError, match="incomplete"):
        save_reports(
            pearson, spearman, stats, meta, str(output), "hddf", HDDF_NAMES,
        )

    assert not output.exists()


@pytest.mark.parametrize("error_type", [OSError, AssertionError, KeyboardInterrupt])
def test_publication_failure_restores_artifacts_and_manifest(
    tmp_path, monkeypatch, error_type,
):
    frame = TestCalculateCorrelations()._make_df()
    pearson, spearman, stats, meta = calculate_correlations(
        frame, HDDF_COLUMNS, HDDF_NAMES,
    )
    root = tmp_path / "synthetic"
    output = root / "features" / "correlations"
    output.mkdir(parents=True)
    stats_path = output / "hddf_correlation_stats.csv"
    metadata_path = output / "hddf_correlation_metadata.json"
    manifest_path = root / "manifest.json"
    workflow_path = root / "workflow_summary.md"
    stats_path.write_bytes(b"prior correlations\n")
    metadata_path.write_text('{"prior": true}', encoding="utf-8")
    manifest_path.write_text('{"prior": true}', encoding="utf-8")
    workflow_path.write_text("prior workflow", encoding="utf-8")
    before = {
        path: path.read_bytes()
        for path in (stats_path, metadata_path, manifest_path, workflow_path)
    }
    meta["tag"] = "synthetic"
    meta["source_matrix"] = {"csv_byte_sha256": "matrix"}
    monkeypatch.setattr(
        stats_module,
        "get_dataset_path",
        lambda tag: str(root),
    )

    def failing_manifest(tag, operation, files, metadata):
        manifest_path.write_text(json.dumps({"damaged": True}), encoding="utf-8")
        workflow_path.write_text("damaged", encoding="utf-8")
        raise error_type("injected manifest failure")

    monkeypatch.setattr(stats_module, "update_manifest", failing_manifest)

    expected_error = (
        KeyboardInterrupt if error_type is KeyboardInterrupt
        else CorrelationPublicationError
    )
    expected_message = (
        "injected manifest failure" if error_type is KeyboardInterrupt
        else "prior outputs were restored"
    )
    with pytest.raises(expected_error, match=expected_message):
        save_reports(
            pearson, spearman, stats, meta, str(output), "hddf", HDDF_NAMES,
        )

    assert {path: path.read_bytes() for path in before} == before
