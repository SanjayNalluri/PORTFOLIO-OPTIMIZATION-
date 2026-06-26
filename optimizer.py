"""
optimizer.py — Markowitz Mean-Variance QP solver.

Implements the exact QP formulation from the project report:

    min   x^T Σ x
    s.t.  Σ μ_i x_i  ≥  T          (C1: return target)
          Σ x_i       = 1           (C2: budget)
          x_i        ≥ 0            (C3: no short-selling)
          x_i        ≤ 0.40         (C4: per-asset cap)

Solved via scipy.optimize.minimize (SLSQP) with 100 random restarts
to avoid local minima — replicates IBM CPLEX QP results.

Also provides:
  - efficient_frontier()  : sweep over target returns
  - portfolio_metrics()   : Sharpe, std dev, variance, risk contributions
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, OptimizeResult

from config import ASSETS, RISK_FREE_RATE, MAX_WEIGHT, TARGET_A, TARGET_B


# ── Core solver ───────────────────────────────────────────────────────────────

def solve_min_variance(
    mu: np.ndarray,
    Sigma: np.ndarray,
    target: float,
    n_restarts: int = 100,
    seed_base: int = 0,
) -> OptimizeResult:
    """
    Solve the Markowitz minimum-variance QP for a given *target* return.

    Parameters
    ----------
    mu        : (N,) annualised expected returns
    Sigma     : (N, N) annualised covariance matrix
    target    : required annualised portfolio return (decimal, e.g. 0.10)
    n_restarts: number of random initialisations
    seed_base : base RNG seed for reproducibility

    Returns
    -------
    scipy OptimizeResult with attribute .x  (optimal weights, shape (N,))
    """
    n = len(mu)

    def objective(x: np.ndarray) -> float:
        return float(x @ Sigma @ x)

    def grad_objective(x: np.ndarray) -> np.ndarray:
        return 2.0 * Sigma @ x          # analytical gradient for SLSQP

    constraints = [
        # C2: weights sum to 1
        {"type": "eq",   "fun": lambda x: np.sum(x) - 1.0,
                         "jac": lambda x: np.ones(n)},
        # C1: portfolio return ≥ target
        {"type": "ineq", "fun": lambda x: float(x @ mu) - target,
                         "jac": lambda x: mu},
    ]

    # C3 + C4: 0 ≤ x_i ≤ MAX_WEIGHT
    bounds = [(0.0, MAX_WEIGHT)] * n

    best: OptimizeResult | None = None

    for seed in range(seed_base, seed_base + n_restarts):
        rng = np.random.default_rng(seed)
        x0  = rng.dirichlet(np.ones(n))
        x0  = np.clip(x0, 0.0, MAX_WEIGHT)
        x0 /= x0.sum()

        res = minimize(
            objective, x0,
            jac=grad_objective,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 3000},
        )

        if res.success and (best is None or res.fun < best.fun):
            best = res

    if best is None:
        raise RuntimeError(
            f"Optimisation failed for target={target:.2%} "
            "across all random restarts."
        )
    return best


# ── Portfolio metrics ──────────────────────────────────────────────────────────

def portfolio_metrics(
    weights: np.ndarray,
    mu: np.ndarray,
    Sigma: np.ndarray,
) -> dict:
    """
    Compute key portfolio statistics given optimal weights.

    Returns a dict with:
        ret      – portfolio expected return
        var      – portfolio variance
        std      – portfolio standard deviation
        sharpe   – Sharpe ratio ((ret − rf) / std)
        rc       – (N,) marginal risk contributions (% of total variance)
    """
    ret  = float(weights @ mu)
    var  = float(weights @ Sigma @ weights)
    std  = float(np.sqrt(var))
    sr   = (ret - RISK_FREE_RATE) / std

    # Marginal risk contribution: RC_i = w_i × (Σw)_i / σ_p^2 × 100
    marginal = Sigma @ weights
    rc       = weights * marginal / var * 100.0

    return {
        "ret":    ret,
        "var":    var,
        "std":    std,
        "sharpe": sr,
        "rc":     rc,
    }


# ── Results table ─────────────────────────────────────────────────────────────

def results_table(
    weights: np.ndarray,
    mu: np.ndarray,
    Sigma: np.ndarray,
    label: str,
) -> pd.DataFrame:
    """
    Build a per-asset allocation table identical to Tables 3 & 4 in the
    report, and print the portfolio-level summary to stdout.
    """
    metrics = portfolio_metrics(weights, mu, Sigma)
    std_ann = np.sqrt(np.diag(Sigma))

    rows = []
    for i, asset in enumerate(ASSETS):
        rows.append({
            "Asset":        asset,
            "Weight":       round(weights[i], 6),
            "Alloc %":      f"{weights[i]*100:.2f}%",
            "r_i (%)":      f"{mu[i]*100:+.2f}%",
            "σ_i (%)":      f"{std_ann[i]*100:.2f}%",
            "Ret Contrib":  f"{weights[i]*mu[i]*100:.2f}%",
            "Risk Contrib": f"{metrics['rc'][i]:.2f}%",
            "Active":       "YES" if weights[i] > 1e-4 else "ZERO",
        })

    df = pd.DataFrame(rows)

    sep = "=" * 55
    print(f"\n{sep}")
    print(f"  {label}  (T = {metrics['ret']*100:.0f}%)")
    print(sep)
    print(df[["Asset", "Weight", "Alloc %"]].to_string(index=False))
    print(f"  {'-'*38}")
    print(f"  Portfolio Return   : {metrics['ret']*100:.4f}%")
    print(f"  Portfolio Std Dev  : {metrics['std']*100:.4f}%")
    print(f"  Portfolio Variance : {metrics['var']:.8f}")
    print(f"  Sharpe Ratio       : {metrics['sharpe']:.4f}")
    print(sep)

    return df


# ── Efficient Frontier ────────────────────────────────────────────────────────

def efficient_frontier(
    mu: np.ndarray,
    Sigma: np.ndarray,
    n_points: int = 60,
) -> pd.DataFrame:
    """
    Trace the Markowitz efficient frontier by solving the QP at
    *n_points* equally spaced target returns between min feasible
    return and max feasible return.

    Returns a DataFrame with columns: target_ret, port_ret, port_std, sharpe.
    """
    # Feasibility range: from min(μ) to max(μ) subject to constraints
    # In practice use a slightly tighter range to ensure feasibility
    ret_min = max(mu.min(), -0.50)   # clip extreme negatives
    ret_max = mu.max()
    targets = np.linspace(ret_min, ret_max, n_points)

    records = []
    for T in targets:
        try:
            res = solve_min_variance(mu, Sigma, T, n_restarts=30)
            m   = portfolio_metrics(res.x, mu, Sigma)
            records.append({
                "target_ret": T,
                "port_ret":   m["ret"],
                "port_std":   m["std"],
                "port_var":   m["var"],
                "sharpe":     m["sharpe"],
            })
        except RuntimeError:
            pass   # infeasible targets silently skipped

    return pd.DataFrame(records)


# ── Convenience wrappers ──────────────────────────────────────────────────────

def solve_problem_a(mu: np.ndarray, Sigma: np.ndarray) -> OptimizeResult:
    """Solve Problem A: target return = 10%."""
    return solve_min_variance(mu, Sigma, TARGET_A)


def solve_problem_b(mu: np.ndarray, Sigma: np.ndarray) -> OptimizeResult:
    """Solve Problem B: target return = 15%."""
    return solve_min_variance(mu, Sigma, TARGET_B)
