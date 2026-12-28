"""Zero-dependency Lee-Carter (1992) stochastic mortality & longevity risk engine."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class LeeCarterFit:
    """Calibrated Lee-Carter parameters: ln(m_{x,t}) = a_x + b_x * k_t."""

    ages: list[int]
    years: list[int]
    ax: list[float]
    bx: list[float]
    kt: list[float]
    drift: float
    sigma_k: float
    explained_variance_pct: float


@dataclass(frozen=True)
class LongevityForecast:
    """Stochastic mortality projection, life expectancy e_65, and annuity longevity risk."""

    fit: LeeCarterFit
    forecast_years: list[int]
    kt_median: list[float]
    kt_p05: list[float]
    kt_p95: list[float]
    e65_base: float
    e65_projected_median: float
    e65_projected_p95: float       # High-longevity (lower mortality) 95th percentile
    annuity_pv_base: float
    annuity_pv_p95: float
    longevity_capital_pct: float


def build_sample_mortality_surface(
    ages: Sequence[int] | None = None,
    years: Sequence[int] | None = None,
    seed: int = 42,
) -> tuple[list[int], list[int], list[list[float]]]:
    """Generate a realistic HMD-style mortality surface m_{x,t} (ages x years)."""
    age_list = list(ages) if ages is not None else list(range(50, 96, 5))
    year_list = list(years) if years is not None else list(range(1995, 2025))
    rng = random.Random(seed)

    # Gompertz-Makeham base + steady secular mortality improvement (~1.8%/yr)
    matrix: list[list[float]] = []
    for x in age_list:
        row: list[float] = []
        base_m = 0.0004 + 0.000045 * math.exp(0.092 * x)
        age_sens = 1.15 - 0.006 * (x - 50)  # younger retirees improve slightly faster
        for t_idx in range(len(year_list)):
            improv = math.exp(-0.017 * age_sens * t_idx)
            noise = math.exp(rng.gauss(0.0, 0.018))
            row.append(max(1e-5, min(0.85, base_m * improv * noise)))
        matrix.append(row)
    return age_list, year_list, matrix


def _rank1_svd(mat: list[list[float]], iters: int = 80) -> tuple[list[float], float, list[float]]:
    """Pure-Python power iteration for leading singular triplet (u, s, v) of m x n matrix."""
    m = len(mat)
    n = len(mat[0])
    v = [1.0 / math.sqrt(n)] * n
    u = [0.0] * m
    sigma = 0.0

    for _ in range(iters):
        # u = A v
        u = [sum(mat[i][j] * v[j] for j in range(n)) for i in range(m)]
        norm_u = math.sqrt(sum(val * val for val in u))
        if norm_u < 1e-15:
            return [0.0] * m, 0.0, [0.0] * n
        u = [val / norm_u for val in u]

        # v = A^T u
        v = [sum(mat[i][j] * u[i] for i in range(m)) for j in range(n)]
        sigma = math.sqrt(sum(val * val for val in v))
        if sigma < 1e-15:
            return u, 0.0, [0.0] * n
        v = [val / sigma for val in v]

    return u, sigma, v


def fit_lee_carter(
    ages: Sequence[int],
    years: Sequence[int],
    mortality_rates: Sequence[Sequence[float]],
) -> LeeCarterFit:
    """Calibrate Lee-Carter model ln(m_{x,t}) = a_x + b_x * k_t with sum(b_x)=1, sum(k_t)=0."""
    m = len(ages)
    n = len(years)
    if m < 3 or n < 5 or len(mortality_rates) != m or any(len(r) != n for r in mortality_rates):
        raise ValueError("mortality_rates must match (len(ages) >= 3, len(years) >= 5).")

    log_m = [[math.log(max(1e-8, float(val))) for val in row] for row in mortality_rates]
    ax = [sum(row) / n for row in log_m]
    centered = [[log_m[i][j] - ax[i] for j in range(n)] for i in range(m)]

    u, sigma, v = _rank1_svd(centered)
    # Enforce identifiability: sum(b_x) = 1 and positive average b_x
    u_sum = sum(u)
    if u_sum < 0:
        u = [-val for val in u]
        v = [-val for val in v]
        u_sum = -u_sum
    if abs(u_sum) < 1e-12:
        u_sum = 1.0

    bx = [val / u_sum for val in u]
    kt = [sigma * u_sum * val for val in v]

    # Re-center k_t to sum to 0 (absorb mean into a_x)
    k_mean = sum(kt) / n
    kt = [k - k_mean for k in kt]
    ax = [ax[i] + bx[i] * k_mean for i in range(m)]

    # Explained variance ratio
    tot_ss = sum(val * val for row in centered for val in row)
    exp_var = (sigma * sigma / tot_ss * 100.0) if tot_ss > 1e-12 else 100.0

    # Random walk with drift: k_t = k_{t-1} + drift + eps_t
    diffs = [kt[j] - kt[j - 1] for j in range(1, n)]
    drift = sum(diffs) / len(diffs)
    var_d = sum((d - drift) ** 2 for d in diffs) / max(1, len(diffs) - 1)
    sigma_k = math.sqrt(max(var_d, 1e-10))

    return LeeCarterFit(
        ages=list(ages),
        years=list(years),
        ax=[round(x, 5) for x in ax],
        bx=[round(x, 5) for x in bx],
        kt=[round(x, 4) for x in kt],
        drift=round(drift, 5),
        sigma_k=round(sigma_k, 5),
        explained_variance_pct=round(min(100.0, exp_var), 2),
    )


def _life_expectancy_and_annuity_at_65(
    ages: Sequence[int],
    ax: Sequence[float],
    bx: Sequence[float],
    k_val: float,
    interest_rate: float = 0.04,
) -> tuple[float, float]:
    """Compute period curtate life expectancy e_65 and whole-life annuity-due a_65."""
    # Interpolate log mortality by single age from 65 to 105
    def log_m_at_age(age: int) -> float:
        if age <= ages[0]:
            return ax[0] + bx[0] * k_val
        if age >= ages[-1]:
            slope = (ax[-1] - ax[-2]) / max(1, ages[-1] - ages[-2])
            return (ax[-1] + bx[-1] * k_val) + slope * (age - ages[-1])
        for i in range(len(ages) - 1):
            if ages[i] <= age <= ages[i + 1]:
                w = (age - ages[i]) / (ages[i + 1] - ages[i])
                a_interp = ax[i] * (1.0 - w) + ax[i + 1] * w
                b_interp = bx[i] * (1.0 - w) + bx[i + 1] * w
                return a_interp + b_interp * k_val
        return ax[-1] + bx[-1] * k_val

    v = 1.0 / (1.0 + interest_rate)
    surv = 1.0
    e65 = 0.0
    annuity = 1.0  # annuity-due starts with 1 at t=0
    for t in range(1, 45):
        m_x = math.exp(log_m_at_age(65 + t - 1))
        px = math.exp(-min(1.5, m_x))
        surv *= px
        e65 += surv
        annuity += surv * (v ** t)
    return e65, annuity


def forecast_longevity(
    fit: LeeCarterFit,
    horizon_years: int = 25,
    n_sims: int = 500,
    interest_rate: float = 0.04,
    seed: int = 42,
) -> LongevityForecast:
    """Monte Carlo simulation of future k_t paths, life expectancy e_65, and longevity capital."""
    if horizon_years < 1 or n_sims < 20:
        raise ValueError("horizon_years >= 1 and n_sims >= 20 required.")
    rng = random.Random(seed)
    last_year = fit.years[-1]
    f_years = [last_year + h for h in range(1, horizon_years + 1)]

    paths: list[list[float]] = []
    for _ in range(n_sims):
        k = fit.kt[-1]
        p: list[float] = []
        for _ in range(horizon_years):
            k = k + fit.drift + rng.gauss(0.0, fit.sigma_k)
            p.append(k)
        paths.append(p)

    kt_med: list[float] = []
    kt_p05: list[float] = []
    kt_p95: list[float] = []
    for h in range(horizon_years):
        col = sorted(p[h] for p in paths)
        kt_p05.append(round(col[int(0.05 * n_sims)], 4))
        kt_med.append(round(col[int(0.50 * n_sims)], 4))
        kt_p95.append(round(col[int(0.95 * n_sims)], 4))

    e65_base, ann_base = _life_expectancy_and_annuity_at_65(fit.ages, fit.ax, fit.bx, fit.kt[-1], interest_rate)
    # Lower k_t (p05) means lower mortality -> higher longevity (95th percentile of e_65 & annuity cost)
    e65_med, _ = _life_expectancy_and_annuity_at_65(fit.ages, fit.ax, fit.bx, kt_med[-1], interest_rate)
    e65_p95, ann_p95 = _life_expectancy_and_annuity_at_65(fit.ages, fit.ax, fit.bx, kt_p05[-1], interest_rate)
    longevity_cap = max(0.0, (ann_p95 / ann_base - 1.0) * 100.0)

    return LongevityForecast(
        fit=fit,
        forecast_years=f_years,
        kt_median=kt_med,
        kt_p05=kt_p05,
        kt_p95=kt_p95,
        e65_base=round(e65_base, 2),
        e65_projected_median=round(e65_med, 2),
        e65_projected_p95=round(e65_p95, 2),
        annuity_pv_base=round(ann_base, 3),
        annuity_pv_p95=round(ann_p95, 3),
        longevity_capital_pct=round(longevity_cap, 2),
    )
