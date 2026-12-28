# Lee-Carter Stochastic Mortality & Longevity Risk Forecaster

[![CI](https://github.com/TurkeyKai/actuarial-mortality-lee-carter/actions/workflows/ci.yml/badge.svg)](https://github.com/TurkeyKai/actuarial-mortality-lee-carter/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero-15803d.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)

> **Actuarial Mortality Forecasting, Life Expectancy $e_{65}$ & Annuity Longevity Capital Lab (English + 中文详解)**  
> Inspired by trending actuarial GitHub projects (`AITools4Actuaries`, `DAV Mortality_Modeling`) — implements the seminal **Lee-Carter (1992)** stochastic mortality model via pure-Python rank-1 SVD (power iteration), fits a **Random Walk with Drift** to the time index $\kappa_t$, simulates 90% stochastic longevity fan charts, and quantifies **whole-life annuity-due ($\ddot{a}_{65}$) longevity reserve shocks** with zero external dependencies.  
> 参考欧洲精算师协会（DAV）与 GitHub 热门寿险精算项目：零第三方依赖纯 Python 实现经典 **Lee-Carter 随机死亡率模型**（幂迭代奇异值分解 SVD）、带漂移随机游走模拟 $\kappa_t$ 扇形图、65 岁预期余寿 $e_{65}$ 预测以及年金长寿风险资本冲击测算。

---

## Beginner Intuition | 新手直觉速懂

Life insurers and pension funds face **Longevity Risk**: if retirees live 2–3 years longer than expected, lifetime annuity payouts ($\ddot{a}_{65}$) jump sharply.
- **Lee-Carter Decomposition**: $\ln(m_{x,t}) = a_x + b_x \kappa_t + \varepsilon_{x,t}$
  - $a_x$: Average log-mortality profile by age $x$ (rises exponentially with age).
  - $\kappa_t$: Overall mortality level index over time $t$ (trends downward as medicine improves).
  - $b_x$: Age-specific sensitivity to $\kappa_t$ ($\sum_x b_x = 1$, $\sum_t \kappa_t = 0$).
- **Stochastic Projection**: $\kappa_{t+1} = \kappa_t + \mu + \sigma \varepsilon_t$. The **5th percentile** of $\kappa_t$ corresponds to the **95th percentile of longevity** (people living longer), giving the insurer's **Longevity Capital Shock**!

---

## Quick Start | 快速开始

```bash
PYTHONPATH=src python3 -m lee_carter --horizon 25 --sims 500 --report docs/sample_mortality_report.html
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
