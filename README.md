# Lee-Carter Stochastic Mortality & Longevity Risk Forecaster

[![CI](https://github.com/TurkeyKai/actuarial-mortality-lee-carter/actions/workflows/ci.yml/badge.svg)](https://github.com/TurkeyKai/actuarial-mortality-lee-carter/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero-15803d.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)

> **Actuarial Mortality Forecasting, Life Expectancy $e_{65}$ & Annuity Longevity Capital Lab (English + 中文详解)**  
> Inspired by trending actuarial GitHub projects (`AITools4Actuaries`, `DAV Mortality_Modeling`) — implements the seminal **Lee-Carter (1992)** stochastic mortality model via pure-Python rank-1 SVD (power iteration), fits a **Random Walk with Drift** to the time index $\kappa_t$, simulates 90% stochastic longevity fan charts, and quantifies **whole-life annuity-due ($\ddot{a}_{65}$) longevity reserve shocks** with zero external dependencies.  
> 参考欧洲精算师协会（DAV）与 GitHub 热门寿险精算项目：零第三方依赖纯 Python 实现经典 **Lee-Carter 随机死亡率模型**（幂迭代奇异值分解 SVD）、带漂移随机游走模拟 $\kappa_t$ 扇形图、65 岁预期余寿 $e_{65}$ 预测以及年金长寿风险资本冲击测算。

---

## 1. Beginner Intuition | 新手直觉速懂

Life insurers and pension funds face **Longevity Risk (长寿风险)**: if medical advances push retirees' life expectancy up by 2–3 years faster than expected, lifetime annuity obligations ($\ddot{a}_{65}$) surge sharply!
- **Lee-Carter Model (1992)**:
  $$\ln(m_{x,t}) = a_x + b_x \kappa_t + \varepsilon_{x,t}$$
  - $a_x$: Average log-mortality curve by age $x$ (baseline shape).
  - $\kappa_t$: Overall mortality level index over time $t$ (trends downward as society gets healthier).
  - $b_x$: Age-specific sensitivity to changes in $\kappa_t$.

---

## 2. Step-by-Step Calibration & Simulation Walkthrough | 分步校准与模拟讲解

1. **Step 1 — Center the Log-Mortality Matrix (对数死亡率去中心化)**:  
   Compute $a_x = \frac{1}{T}\sum_t \ln(m_{x,t})$ for every age band $x$, and form the residual matrix $Z_{x,t} = \ln(m_{x,t}) - a_x$.
2. **Step 2 — Pure-Python Rank-1 SVD via Power Iteration (幂迭代求解奇异值分解)**:  
   Extract the leading singular triplet $(u, \sigma_1, v)$ of $Z$ without `numpy`, and enforce the two standard **identifiability constraints**:
   $$\sum_x b_x = 1, \qquad \sum_t \kappa_t = 0$$
3. **Step 3 — Fit Random Walk with Drift to $\kappa_t$ (拟合时间因子带漂移随机游走)**:  
   $$\kappa_{t+1} = \kappa_t + \mu + \sigma_\kappa \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, 1)$$
   A negative drift ($\mu < 0$) captures secular mortality improvement over decades.
4. **Step 4 — Monte Carlo Fan Chart & Annuity Longevity Shock (蒙特卡洛扇形图与长寿资本冲击)**:  
   Simulate 500 future $\kappa_t$ paths to obtain the 5th / 50th / 95th percentiles. Notice the key actuarial inversion: the **5th percentile of $\kappa_t$** (lowest mortality) produces the **95th percentile of life expectancy $e_{65}$ and annuity PV $\ddot{a}_{65}$**, directly quantifying the insurer's **Longevity Capital Shock**!

---

## 3. Quick Start & Python API | 快速开始与代码调用

```bash
# Fit 30-year mortality surface, run 500-path 25Y longevity simulation & export warm SVG fan chart
PYTHONPATH=src python3 -m lee_carter --horizon 25 --sims 500 --rate 0.04 --report docs/sample_mortality_report.html

# Generate FSA Longevity & Annuity Reserve Risk Memo via local LM Studio (offline fallback if stopped)
PYTHONPATH=src python3 -m lee_carter --horizon 25 --sims 500 --lm-studio --lm-studio-url http://localhost:1234/v1

# Verify all 10 unit tests (SVD constraints, drift sign, fan ordering, longevity shock, LM Studio)
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

```python
from lee_carter import build_sample_mortality_surface, fit_lee_carter, forecast_longevity, generate_longevity_memo

ages, years, mat = build_sample_mortality_surface(seed=42)
fit = fit_lee_carter(ages, years, mat)
fc = forecast_longevity(fit, horizon_years=25, n_sims=500, interest_rate=0.04)
print(f"SVD Explained Variance: {fit.explained_variance_pct:.2f}% | e65: {fc.e65_base} -> {fc.e65_projected_median} yrs")
print(f"95th Pct Annuity Longevity Capital Shock: +{fc.longevity_capital_pct:.2f}%")
print(generate_longevity_memo(fit, fc).memo_markdown)
```

---

## 4. Local LM Studio Longevity Copilot | 本地 LM Studio 长寿风险备忘录
- Pass `--lm-studio` to query your local **LM Studio** server (`http://localhost:1234/v1`) via stdlib `urllib.request` with zero external SDKs and automatic deterministic offline fallback.

---

## 5. Project Structure & Common Pitfalls | 目录结构与新手避坑
- `src/lee_carter/engine.py`: Pure-Python rank-1 SVD power iteration, Lee-Carter calibration, single-age interpolation, $e_{65}$ & $\ddot{a}_{65}$ pricer, Monte Carlo fan simulator.
- `src/lee_carter/lm_studio.py`: Zero-dependency LM Studio Longevity & Annuity Reserve Risk Memo Copilot.
- `src/lee_carter/report.py`: Warm editorial HTML & inline SVG stochastic fan chart (`docs/sample_mortality_report.html`).
- **Pitfall (Sign Flip in SVD)**: SVD singular vectors are only unique up to a simultaneous sign flip $(-u, -v)$. Always enforce $\sum b_x = +1$ so declining mortality reliably maps to declining $\kappa_t$ ($\mu < 0$).
