"""Unit tests for Lee-Carter Stochastic Mortality & Longevity Risk Forecaster."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from lee_carter import (
    build_longevity_prompt,
    build_sample_mortality_surface,
    fit_lee_carter,
    forecast_longevity,
    generate_longevity_memo,
    render_mortality_report_html,
)
from lee_carter.cli import main as cli_main


class TestLeeCarter(unittest.TestCase):
    def test_identifiability_constraints_sum_bx_one_and_sum_kt_zero(self) -> None:
        ages, years, mat = build_sample_mortality_surface(seed=42)
        fit = fit_lee_carter(ages, years, mat)
        self.assertAlmostEqual(sum(fit.bx), 1.0, places=3)
        self.assertAlmostEqual(sum(fit.kt), 0.0, places=2)
        self.assertGreater(fit.explained_variance_pct, 85.0)

    def test_secular_mortality_improvement_gives_negative_drift(self) -> None:
        ages, years, mat = build_sample_mortality_surface(seed=42)
        fit = fit_lee_carter(ages, years, mat)
        self.assertLess(fit.drift, 0.0)
        self.assertGreater(fit.sigma_k, 0.0)

    def test_longevity_forecast_increases_e65_and_annuity_cost(self) -> None:
        ages, years, mat = build_sample_mortality_surface(seed=42)
        fit = fit_lee_carter(ages, years, mat)
        fc = forecast_longevity(fit, horizon_years=25, n_sims=300, seed=7)
        self.assertGreater(fc.e65_projected_median, fc.e65_base)
        self.assertGreater(fc.e65_projected_p95, fc.e65_projected_median)
        self.assertGreater(fc.annuity_pv_p95, fc.annuity_pv_base)
        self.assertGreater(fc.longevity_capital_pct, 0.0)

    def test_fan_chart_ordering_p05_le_median_le_p95(self) -> None:
        ages, years, mat = build_sample_mortality_surface(seed=11)
        fit = fit_lee_carter(ages, years, mat)
        fc = forecast_longevity(fit, horizon_years=15, n_sims=200, seed=11)
        for lo, med, hi in zip(fc.kt_p05, fc.kt_median, fc.kt_p95):
            self.assertLessEqual(lo, med)
            self.assertLessEqual(med, hi)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            fit_lee_carter([60, 65], [2020, 2021], [[0.01, 0.01], [0.02, 0.02]])

    def test_warm_svg_fan_chart_report_generation(self) -> None:
        ages, years, mat = build_sample_mortality_surface(seed=42)
        fit = fit_lee_carter(ages, years, mat)
        fc = forecast_longevity(fit, horizon_years=20, n_sims=200, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mortality.html"
            html = render_mortality_report_html(fc, out)
            self.assertTrue(out.exists())
            self.assertIn("<svg", html)
            self.assertIn("Lee-Carter", html)

    def test_forecast_reproducibility_and_longer_horizon_widens_uncertainty(self) -> None:
        ages, years, mat = build_sample_mortality_surface(seed=42)
        fit = fit_lee_carter(ages, years, mat)
        fc_a = forecast_longevity(fit, horizon_years=10, n_sims=200, seed=99)
        fc_b = forecast_longevity(fit, horizon_years=10, n_sims=200, seed=99)
        fc_long = forecast_longevity(fit, horizon_years=30, n_sims=200, seed=99)
        self.assertAlmostEqual(fc_a.e65_projected_median, fc_b.e65_projected_median, places=8)
        spread_10 = fc_a.kt_p95[-1] - fc_a.kt_p05[-1]
        spread_30 = fc_long.kt_p95[-1] - fc_long.kt_p05[-1]
        self.assertGreater(spread_30, spread_10)

    def test_lm_studio_longevity_memo_live_mock(self) -> None:
        ages, years, mat = build_sample_mortality_surface(seed=42)
        fit = fit_lee_carter(ages, years, mat)
        fc = forecast_longevity(fit, horizon_years=20, n_sims=200, seed=42)
        prompt = build_longevity_prompt(fit, fc)
        self.assertIn("SVD Explained Variance", prompt)
        fake_resp = MagicMock()
        fake_resp.read.return_value = json.dumps(
            {
                "model": "qwen2.5-7b-instruct",
                "choices": [{"message": {"content": "- Hedge retired-in-payment longevity tail via longevity swap."}}],
            }
        ).encode("utf-8")
        fake_resp.__enter__.return_value = fake_resp
        with patch("urllib.request.urlopen", return_value=fake_resp):
            memo = generate_longevity_memo(fit, fc, model="qwen2.5-7b-instruct")
        self.assertEqual(memo.source, "lm_studio")
        self.assertEqual(memo.model, "qwen2.5-7b-instruct")
        self.assertIn("longevity swap", memo.memo_markdown)

    def test_lm_studio_longevity_memo_offline_fallback(self) -> None:
        ages, years, mat = build_sample_mortality_surface(seed=42)
        fit = fit_lee_carter(ages, years, mat)
        fc = forecast_longevity(fit, horizon_years=20, n_sims=200, seed=42)
        with patch("urllib.request.urlopen", side_effect=OSError("connection refused")):
            memo = generate_longevity_memo(fit, fc)
        self.assertEqual(memo.source, "offline_fallback")
        self.assertIn("Reserve Tail Impact", memo.memo_markdown)

    def test_cli_with_lm_studio_flag_fallback(self) -> None:
        buf = io.StringIO()
        with patch("urllib.request.urlopen", side_effect=OSError("offline")), patch("sys.stdout", buf):
            rc = cli_main(["--horizon", "15", "--sims", "100", "--lm-studio"])
        self.assertEqual(rc, 0)
        self.assertIn("Longevity Risk Memo [offline_fallback", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
