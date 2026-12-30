"""Lee-Carter Stochastic Mortality & Longevity Risk Forecaster."""

from .engine import (
    LeeCarterFit,
    LongevityForecast,
    build_sample_mortality_surface,
    fit_lee_carter,
    forecast_longevity,
)
from .lm_studio import LongevityRiskMemo, build_longevity_prompt, generate_longevity_memo
from .report import render_mortality_report_html

__all__ = [
    "LeeCarterFit",
    "LongevityForecast",
    "LongevityRiskMemo",
    "build_sample_mortality_surface",
    "fit_lee_carter",
    "forecast_longevity",
    "build_longevity_prompt",
    "generate_longevity_memo",
    "render_mortality_report_html",
]
