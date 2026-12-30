"""CLI entrypoint for Lee-Carter Stochastic Mortality Forecaster."""

from __future__ import annotations

import argparse
from typing import Sequence

from .engine import build_sample_mortality_surface, fit_lee_carter, forecast_longevity
from .lm_studio import generate_longevity_memo
from .report import render_mortality_report_html


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lee-carter",
        description="Zero-dependency Lee-Carter Stochastic Mortality & Longevity Risk Forecaster.",
    )
    parser.add_argument("--horizon", type=int, default=25, help="Forecast horizon in years (default: 25)")
    parser.add_argument("--sims", type=int, default=500, help="Monte Carlo paths (default: 500)")
    parser.add_argument("--rate", type=float, default=0.04, help="Annuity valuation interest rate (default: 0.04)")
    parser.add_argument("--report", default=None, help="Output path for warm SVG HTML report")
    parser.add_argument("--lm-studio", action="store_true", help="Generate Longevity Risk Memo via local LM Studio")
    parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1", help="LM Studio base URL")
    parser.add_argument("--model", default="local-model", help="LM Studio loaded model identifier")
    args = parser.parse_args(argv)

    ages, years, mat = build_sample_mortality_surface()
    fit = fit_lee_carter(ages, years, mat)
    fc = forecast_longevity(fit, horizon_years=args.horizon, n_sims=args.sims, interest_rate=args.rate)
    print(f"=== Lee-Carter Mortality Fit ({years[0]}–{years[-1]}, {len(ages)} age bands) ===")
    print(f"SVD Explained Var : {fit.explained_variance_pct:.2f}% | Drift={fit.drift:+.4f}/yr | Sigma={fit.sigma_k:.4f}")
    print(
        f"Longevity (Age 65): Base e_65={fc.e65_base:.2f}y -> Median={fc.e65_projected_median:.2f}y "
        f"| 95th Pct={fc.e65_projected_p95:.2f}y | Annuity Capital Shock=+{fc.longevity_capital_pct:.2f}%"
    )
    if args.lm_studio:
        memo = generate_longevity_memo(fit, fc, base_url=args.lm_studio_url, model=args.model)
        print(f"\n--- Longevity Risk Memo [{memo.source} / {memo.model}] ---")
        print(memo.memo_markdown)
    if args.report:
        render_mortality_report_html(fc, args.report)
        print(f"Saved HTML report to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
