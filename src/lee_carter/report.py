"""Warm editorial HTML & inline SVG fan-chart report for Lee-Carter Mortality Forecaster."""

from __future__ import annotations

import math
from pathlib import Path

from .engine import LongevityForecast


def render_mortality_report_html(fc: LongevityForecast, output_path: str | Path | None = None) -> str:
    """Render a standalone warm editorial HTML report with k_t fan chart & age profiles."""
    fit = fc.fit
    all_years = fit.years + fc.forecast_years
    n_hist = len(fit.years)
    n_tot = len(all_years)

    all_vals = fit.kt + fc.kt_p05 + fc.kt_p95
    lo, hi = min(all_vals) - 0.5, max(all_vals) + 0.5
    span = max(hi - lo, 1e-6)
    w, h = 860, 230
    pl, pr, pt, pb = 54, 22, 28, 30
    pw, ph = w - pl - pr, h - pt - pb

    def sx(idx: int) -> float:
        return pl + (idx / max(1, n_tot - 1)) * pw

    def sy(val: float) -> float:
        return pt + (1.0 - (val - lo) / span) * ph

    hist_pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(fit.kt))
    med_pts = f"{sx(n_hist - 1):.1f},{sy(fit.kt[-1]):.1f} " + " ".join(
        f"{sx(n_hist + i):.1f},{sy(v):.1f}" for i, v in enumerate(fc.kt_median)
    )
    upper_poly = [f"{sx(n_hist - 1):.1f},{sy(fit.kt[-1]):.1f}"] + [
        f"{sx(n_hist + i):.1f},{sy(v):.1f}" for i, v in enumerate(fc.kt_p95)
    ]
    lower_poly = [
        f"{sx(n_hist + i):.1f},{sy(v):.1f}" for i, v in reversed(list(enumerate(fc.kt_p05)))
    ]
    fan_poly = " ".join(upper_poly + lower_poly)

    svg_fan = (
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block;'
        f'background:#fffdf9;border:1px solid #f0dfd0;border-radius:12px;">'
        f'<text x="{pl}" y="18" font-size="13" font-weight="700" fill="#7c2d12">'
        f'Lee-Carter Mortality Index κ_t: Historical Fit ({fit.years[0]}–{fit.years[-1]}) &amp; 90% Stochastic Fan ({fc.forecast_years[0]}–{fc.forecast_years[-1]})</text>'
        f'<polygon points="{fan_poly}" fill="#fed7aa" opacity="0.65"/>'
        f'<polyline fill="none" stroke="#7c2d12" stroke-width="2.4" points="{hist_pts}"/>'
        f'<polyline fill="none" stroke="#c2410c" stroke-width="2.2" stroke-dasharray="6 4" points="{med_pts}"/>'
        f'<text x="8" y="{pt + 8}" font-size="10" fill="#8b6b58">{hi:.1f}</text>'
        f'<text x="8" y="{h - pb}" font-size="10" fill="#8b6b58">{lo:.1f}</text>'
        f'<text x="{pl}" y="{h - 8}" font-size="10" fill="#8b6b58">{all_years[0]}</text>'
        f'<text x="{sx(n_hist - 1):.1f}" y="{h - 8}" text-anchor="middle" font-size="10" fill="#9a3412">{fit.years[-1]}</text>'
        f'<text x="{w - pr}" y="{h - 8}" text-anchor="end" font-size="10" fill="#8b6b58">{all_years[-1]}</text>'
        "</svg>"
    )

    age_rows = "\n".join(
        f"<tr><td>Age {a}</td><td>{ax:.4f}</td><td>{bx:.4f}</td><td>{math.exp(ax + bx * fit.kt[-1]) * 1000:.2f}‰</td>"
        f"<td>{math.exp(ax + bx * fc.kt_median[-1]) * 1000:.2f}‰</td></tr>"
        for a, ax, bx in zip(fit.ages, fit.ax, fit.bx)
    )

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lee-Carter Stochastic Mortality &amp; Longevity Risk Report</title>
<style>
body{{margin:0;padding:28px;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
background:linear-gradient(155deg,#fdfaf5 0%,#fff4e6 55%,#fae8d0 100%);color:#3d2b1f}}
.wrap{{max-width:960px;margin:0 auto}}.card{{background:#fffcf8;border:1px solid #efd8c2;border-radius:16px;
padding:20px 22px;margin-bottom:18px;box-shadow:0 8px 24px rgba(124,45,18,.06)}}
h1{{margin:0 0 6px;color:#7c2d12;font-size:26px}}.sub{{color:#785a46;font-size:14px;margin:0 0 14px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px}}
.kpi{{background:#fff7ed;border:1px solid #fed7aa;border-radius:12px;padding:12px 14px}}
.kpi .lbl{{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:#9a3412}}
.kpi .val{{font-size:21px;font-weight:700;color:#431407;margin-top:4px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid #f2e1d0}}
th{{color:#9a3412;font-size:11px;text-transform:uppercase;letter-spacing:.05em}}
</style></head><body><div class="wrap">
<div class="card">
  <h1>Lee-Carter Stochastic Mortality &amp; Longevity Risk Lab</h1>
  <p class="sub">Rank-1 SVD calibration, random-walk-with-drift κ_t fan chart, e_65 projection &amp; annuity longevity capital · <b>actuarial-mortality-lee-carter</b></p>
  <div class="kpis">
    <div class="kpi"><div class="lbl">SVD Variance Explained</div><div class="val">{fit.explained_variance_pct:.1f}%</div></div>
    <div class="kpi"><div class="lbl">Annual κ_t Drift / σ</div><div class="val">{fit.drift:+.3f} / {fit.sigma_k:.3f}</div></div>
    <div class="kpi"><div class="lbl">Base e_65 → Median</div><div class="val">{fc.e65_base:.1f} → {fc.e65_projected_median:.1f} yrs</div></div>
    <div class="kpi"><div class="lbl">95th Pct Longevity e_65</div><div class="val">{fc.e65_projected_p95:.1f} yrs</div></div>
    <div class="kpi"><div class="lbl">Annuity Longevity Shock</div><div class="val">+{fc.longevity_capital_pct:.2f}%</div></div>
  </div>
</div>
<div class="card">{svg_fan}</div>
<div class="card">
  <h2 style="margin:0 0 10px;font-size:16px;color:#7c2d12">Age-Specific Parameters (a_x, b_x) &amp; Mortality Rates (per 1,000)</h2>
  <table><thead><tr><th>Age Group</th><th>Baseline a_x</th><th>Sensitivity b_x</th><th>Base m_x ({fit.years[-1]})</th><th>Projected m_x ({fc.forecast_years[-1]})</th></tr></thead>
  <tbody>{age_rows}</tbody></table>
</div></div></body></html>"""

    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html, encoding="utf-8")
    return html
