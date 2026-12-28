"""Unit tests for Lee-Carter Stochastic Mortality & Longevity Risk Forecaster."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lee_carter import (
    build_sample_mortality_surface,
    fit_lee_carter,
    forecast_longevity,
    render_mortality_report_html,
)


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


if __name__ == "__main__":
    unittest.main()
