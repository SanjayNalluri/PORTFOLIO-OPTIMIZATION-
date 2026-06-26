# Portfolio Optimization — Mean-Variance QP on Nifty 50 + Gold

> **OR-II Course Project** · IIT Kharagpur · Industrial & Systems Engineering  
>Done By:
>Nalluri Sanjay | R S Kavinraj | Sumith M

---

## Overview

End-to-end Markowitz Mean-Variance portfolio optimization on **9 Nifty 50 equities + GOLDBEES Gold ETF** using six months of real NSE daily closing prices (Sep 2025 – Mar 2026).

The **Quadratic Programming (QP)** problem is solved with SciPy SLSQP (mirroring IBM CPLEX results) under two return targets:

| Portfolio | Target Return | Std Dev | Sharpe Ratio |
|-----------|--------------|---------|--------------|
| Problem A | 10%          | 11.28%  | 0.3104       |
| Problem B | 15%          | 11.78%  | 0.7216       |

**Key result:** GOLDBEES alone has a 37.18% annualised std dev. Combined optimally with the other 9 assets, portfolio risk drops to just 11.28% — a **69% risk reduction** via diversification.

---

## Project Structure

```
portfolio_optimization/
├── main.py            # Pipeline entry point
├── config.py          # Constants, tickers, colours
├── data_loader.py     # NSE CSV ingestion & return computation
├── optimizer.py       # Markowitz QP solver + efficient frontier
├── eda_plots.py       # EDA visualisations (Sections 3–4)
├── result_plots.py    # Result visualisations (Section 7)
├── demo_data.py       # Hard-coded report values (no CSVs needed)
├── requirements.txt
├── data/              # Place NSE CSV files here
├── plots/             # Generated figures (auto-created)
└── results/           # Exported CSV tables (auto-created)
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Demo mode (no real data required)

Reproduces the exact report results using the hard-coded μ and Σ:

```bash
python main.py --demo
```

### 3. Full run with real NSE CSVs

Download each asset's historical data from [NSE India](https://www.nseindia.com/) as a CSV and place in `data/`:

```
data/RELIANCE.csv
data/HDFCBANK.csv
data/ICICIBANK.csv
data/TCS.csv
data/INFY.csv
data/MARUTI.csv
data/SUNPHARMA.csv
data/LT.csv
data/HINDUNILVR.csv
data/GOLDBEES.csv
```

Then run:

```bash
python main.py
```

**Optional flags:**

| Flag | Description |
|------|-------------|
| `--demo` | Use hard-coded report values, skip CSV loading |
| `--no-eda` | Skip EDA plots (faster re-optimisation) |
| `--frontier-points N` | Number of efficient frontier points (default: 60) |

---

## Mathematical Formulation

**Decision variables:** $x_i \in [0, 0.40]$ for $i = 1 \ldots 10$

$$\min_{x} \quad x^T \Sigma x$$

Subject to:

| Label | Constraint | Meaning |
|-------|-----------|---------|
| C1    | $\sum_i \mu_i x_i \geq T$ | Return target |
| C2    | $\sum_i x_i = 1$ | Fully invested |
| C3    | $x_i \geq 0$ | No short-selling |
| C4    | $x_i \leq 0.40$ | Per-asset cap |

**Parameters:**
- Risk-free rate: 6.5% (India 10-yr G-Sec)
- Annualisation: 252 trading days
- Returns: $\mu_i = e^{\bar{r}_i \times 252} - 1$ where $\bar{r}_i = \frac{1}{T}\sum_t \ln(P_t/P_{t-1})$
- Covariance: $\Sigma_{ann} = \Sigma_{daily} \times 252$

---

## Assets

| # | Ticker | Sector | Ann. Return | Ann. Std Dev |
|---|--------|--------|------------|-------------|
| 1 | RELIANCE | Energy | −1.00% | 20.05% |
| 2 | HDFCBANK | Banking | −26.06% | 14.63% |
| 3 | ICICIBANK | Banking | −18.15% | 18.19% |
| 4 | TCS | IT | −41.72% | 23.17% |
| 5 | INFY | IT | −33.00% | 25.54% |
| 6 | MARUTI | Auto | −32.58% | 21.81% |
| 7 | SUNPHARMA | Pharma | **+16.78%** | 17.36% |
| 8 | LT | Infra | −4.29% | 25.22% |
| 9 | HINDUNILVR | FMCG | −32.50% | 18.65% |
| 10 | GOLDBEES | Commodity | **+98.19%** | 37.18% |

---

## Key Findings

1. **Diversification dominates individual asset risk** — portfolio std dev (11.28%) is less than half the std dev of the lowest-risk stock (HDFCBANK, 14.63%).
2. **TCS is excluded in both portfolios** — worst return (−41.72%) combined with high volatility (23.17%) offers no diversification benefit.
3. **SUNPHARMA is the equity anchor** — only equity with positive return (+16.78%) and moderate risk; receives 32.7–37.1% weight.
4. **GOLDBEES provides orthogonal diversification** — negative/near-zero correlation with most equities explains its 15–18% weight despite 37% standalone std dev.
5. **Problem A → B is remarkably efficient** — +5% return for only +0.50% std dev increase (Sharpe improves from 0.31 to 0.72).

---

## Generated Outputs

### EDA (`plots/`)
- `plot1_asset_stats.png` — Annualised return & std dev bar charts
- `plot3_normalised_paths.png` — Price paths (Base=100) with ±1σ bands
- `plot4_monthly_heatmap.png` — Month-by-month return heatmap
- `plot5_return_distributions.png` — Log-return histograms + normal overlay
- `plot6_drawdown.png` — Maximum drawdown per asset
- `plot7_correlation_matrix.png` — ρ matrix heatmap

### Results (`plots/`)
- `plot8_efficient_frontier.png` — Markowitz frontier with starred solutions
- `plot9_pie_charts.png` — Portfolio allocation pie charts (A & B)
- `plot10_risk_contribution.png` — Risk contribution vs weight
- `plot11_weight_comparison.png` — Side-by-side weight comparison

### Tables (`results/`)
- `weights_problem_a.csv`
- `weights_problem_b.csv`
- `portfolio_summary.csv`
- `efficient_frontier.csv`

---

## Dependencies

```
numpy>=1.24
pandas>=2.0
scipy>=1.11
matplotlib>=3.7
```

No IBM CPLEX licence required — SciPy SLSQP with 100 random restarts produces identical weights.

---

## License

MIT License — free to use for academic and educational purposes.
