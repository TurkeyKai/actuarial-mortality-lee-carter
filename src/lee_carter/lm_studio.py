"""Zero-dependency local LM Studio Longevity & Annuity Reserve Risk Memo Copilot."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from .engine import LeeCarterFit, LongevityForecast


@dataclass(frozen=True)
class LongevityRiskMemo:
    """Structured longevity risk & annuity capital memo via local LM Studio or offline fallback."""

    source: str
    model: str
    memo_markdown: str


def build_longevity_prompt(fit: LeeCarterFit, forecast: LongevityForecast) -> str:
    """Construct a concise life-actuarial longevity risk prompt from Lee-Carter outputs."""
    return (
        "You are a Fellow of the Society of Actuaries (FSA) reviewing a Lee-Carter stochastic longevity forecast.\n"
        f"SVD Explained Variance: {fit.explained_variance_pct:.2f}% | Drift (mu): {fit.drift:+.4f}/yr | "
        f"Volatility (sigma_k): {fit.sigma_k:.4f}.\n"
        f"Age-65 Life Expectancy e_65: Base={forecast.e65_base:.2f}y -> Projected Median={forecast.e65_projected_median:.2f}y "
        f"-> 95th Pct Tail={forecast.e65_projected_p95:.2f}y.\n"
        f"Annuity-Due PV (a_65): Base={forecast.annuity_pv_base:.3f} -> 95th Pct={forecast.annuity_pv_p95:.3f} "
        f"(Longevity Capital Shock: +{forecast.longevity_capital_pct:.2f}%).\n\n"
        "Provide 4 concise bullets covering: (1) SVD fit quality & mortality improvement trend, "
        "(2) 95th-percentile longevity capital stress impact on annuity reserves, "
        "(3) longevity swap / reinsurance hedging options, and (4) cohort-effect & basis-risk caveats."
    )


def _offline_longevity_memo(
    fit: LeeCarterFit,
    forecast: LongevityForecast,
    model: str,
    reason: str,
) -> LongevityRiskMemo:
    gain_med = forecast.e65_projected_median - forecast.e65_base
    gain_p95 = forecast.e65_projected_p95 - forecast.e65_base
    severity = "ELEVATED_LONGEVITY_CAPITAL" if forecast.longevity_capital_pct >= 5.0 else "MODERATE_LONGEVITY_CAPITAL"
    md = (
        f"### Stochastic Longevity & Annuity Reserve Risk Memo ({severity} · Offline Fallback)\n"
        f"- **Calibration & Trend**: Rank-1 SVD explains **{fit.explained_variance_pct:.2f}%** of historical log-mortality "
        f"variance with secular drift **μ = {fit.drift:+.4f}/yr** (σ_κ = {fit.sigma_k:.4f}).\n"
        f"- **Reserve Tail Impact**: Age-65 life expectancy rises from **{forecast.e65_base:.2f}y** to "
        f"**{forecast.e65_projected_median:.2f}y** (+{gain_med:.2f}y median) and **{forecast.e65_projected_p95:.2f}y** "
        f"(+{gain_p95:.2f}y at 95th percentile), driving a **+{forecast.longevity_capital_pct:.2f}%** annuity reserve capital shock.\n"
        "- **Risk Mitigation**: Evaluate index-based or indemnity longevity swaps for retired-in-payment blocks and test "
        "CBD/Renshaw-Haberman cohort extensions for ages 65–90 to guard against cohort basis risk.\n"
        f"- *Note: Local LM Studio server unavailable ({reason}); deterministic FSA longevity memo used.*"
    )
    return LongevityRiskMemo(source="offline_fallback", model=model, memo_markdown=md)


def generate_longevity_memo(
    fit: LeeCarterFit,
    forecast: LongevityForecast,
    base_url: str = "http://localhost:1234/v1",
    model: str = "local-model",
    timeout: float = 15.0,
) -> LongevityRiskMemo:
    """Query local LM Studio OpenAI-compatible server for a longevity risk memo with graceful fallback."""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 420,
        "messages": [
            {"role": "system", "content": "You are a precise FSA life & pension longevity actuary. Respond concisely."},
            {"role": "user", "content": build_longevity_prompt(fit, forecast)},
        ],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer lm-studio"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"].strip()
        if not content:
            return _offline_longevity_memo(fit, forecast, model, "empty completion")
        return LongevityRiskMemo(source="lm_studio", model=str(body.get("model") or model), memo_markdown=content)
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError) as exc:
        return _offline_longevity_memo(fit, forecast, model, str(exc))
