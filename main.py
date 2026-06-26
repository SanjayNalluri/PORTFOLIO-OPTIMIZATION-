"""
main.py — End-to-end pipeline for the OR-II Portfolio Optimization project.

Usage
-----
    # Run with real NSE CSVs in data/
    python main.py

    # Run in demo mode (uses hard-coded report values, no CSVs needed)
    python main.py --demo

Pipeline
--------
1.  Load & preprocess NSE closing prices          (data_loader)
2.  Compute log-returns, μ, Σ                     (data_loader)
3.  EDA plots (bar charts, price paths, heatmap,
    return distributions, drawdown, correlation)   (eda_plots)
4.  Solve Problem A (target = 10%) via SLSQP       (optimizer)
5.  Solve Problem B (target = 15%) via SLSQP       (optimizer)
6.  Trace the Efficient Frontier                   (optimizer)
7.  Result plots (frontier, pies, risk contrib,
    weight comparison)                             (result_plots)
8.  Export results to CSV                          (results/)
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

# ── Project modules ───────────────────────────────────────────────────────────
from config import ASSETS, TARGET_A, TARGET_B, RISK_FREE_RATE
from optimizer import (
    solve_problem_a,
    solve_problem_b,
    efficient_frontier,
    results_table,
    portfolio_metrics,
)
from eda_plots import (
    plot_asset_stats,
    plot_normalised_paths,
    plot_monthly_heatmap,
    plot_return_distributions,
    plot_drawdown,
    plot_correlation_matrix,
)
from result_plots import (
    plot_efficient_frontier,
    plot_pie_charts,
    plot_risk_contribution,
    plot_weight_comparison,
)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OR-II Portfolio Optimization — Markowitz QP on Nifty 50 + Gold"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run with hard-coded report values (no NSE CSVs required)",
    )
    parser.add_argument(
        "--no-eda",
        action="store_true",
        help="Skip EDA plots (faster run for re-optimisation only)",
    )
    parser.add_argument(
        "--frontier-points",
        type=int,
        default=60,
        help="Number of points on the efficient frontier (default: 60)",
    )
    return parser.parse_args()


# ── Data loading ──────────────────────────────────────────────────────────────

def load_real_data():
    """Load and preprocess real NSE CSVs."""
    from data_loader import (
        load_all,
        compute_log_returns,
        annualised_returns,
        annualised_cov,
        annualised_std,
        summary_table,
    )
    prices  = load_all()
    log_ret = compute_log_returns(prices)
    mu      = annualised_returns(log_ret).values
    Sigma   = annualised_cov(log_ret)
    std_ann = annualised_std(log_ret)

    print("\n[Asset Summary]")
    print(summary_table(prices, log_ret).to_string(index=False))
    return prices, log_ret, mu, Sigma, std_ann


def load_demo_data():
    """Return hard-coded values from the project report."""
    from demo_data import (
        MU, SIGMA, STD_ANN, WEIGHTS_A, WEIGHTS_B, ASSET_TABLE,
    )
    print("\n[DEMO MODE] Using hard-coded values from the OR-II report.")
    print(ASSET_TABLE.to_string(index=False))
    return None, None, MU, SIGMA, STD_ANN


# ── Export helpers ────────────────────────────────────────────────────────────

def export_weights(weights_a, weights_b, mu, Sigma):
    """Save allocation tables and key metrics to results/."""
    os.makedirs("results", exist_ok=True)

    for weights, label, fname in [
        (weights_a, "Problem A (10%)", "results/weights_problem_a.csv"),
        (weights_b, "Problem B (15%)", "results/weights_problem_b.csv"),
    ]:
        m = portfolio_metrics(weights, mu, Sigma)
        std_ann = np.sqrt(np.diag(Sigma))
        rows = []
        for i, asset in enumerate(ASSETS):
            rows.append({
                "Asset":        asset,
                "Weight":       round(weights[i], 6),
                "Alloc_%":      round(weights[i] * 100, 2),
                "Ann_Ret_%":    round(mu[i] * 100, 4),
                "Ann_Std_%":    round(std_ann[i] * 100, 4),
                "Ret_Contrib_%": round(weights[i] * mu[i] * 100, 4),
                "Risk_Contrib_%": round(m["rc"][i], 4),
            })
        df = pd.DataFrame(rows)
        df.to_csv(fname, index=False)
        print(f"  Saved {fname}")

    # Summary metrics
    m_a = portfolio_metrics(weights_a, mu, Sigma)
    m_b = portfolio_metrics(weights_b, mu, Sigma)
    summary = pd.DataFrame([
        {"Problem": "A", "Target": "10%",
         "Return_%":  round(m_a["ret"]*100, 4),
         "Std_Dev_%": round(m_a["std"]*100, 4),
         "Variance":  round(m_a["var"], 8),
         "Sharpe":    round(m_a["sharpe"], 4)},
        {"Problem": "B", "Target": "15%",
         "Return_%":  round(m_b["ret"]*100, 4),
         "Std_Dev_%": round(m_b["std"]*100, 4),
         "Variance":  round(m_b["var"], 8),
         "Sharpe":    round(m_b["sharpe"], 4)},
    ])
    summary.to_csv("results/portfolio_summary.csv", index=False)
    print("  Saved results/portfolio_summary.csv")


def export_frontier(frontier_df: pd.DataFrame):
    frontier_df.to_csv("results/efficient_frontier.csv", index=False)
    print("  Saved results/efficient_frontier.csv")


# ── Main pipeline ─────────────────────────────────────────────────────────────

def main():
    args  = parse_args()
    t0    = time.time()

    print("=" * 65)
    print("  OR-II Project: Mean-Variance QP — Nifty 50 + Gold")
    print("=" * 65)

    # ── 1. Data ──────────────────────────────────────────────────────────────
    if args.demo:
        prices, log_ret, mu, Sigma, std_ann = load_demo_data()
    else:
        try:
            prices, log_ret, mu, Sigma, std_ann = load_real_data()
        except FileNotFoundError as e:
            print(f"\n[ERROR] {e}")
            print("Hint: use --demo flag to run without real CSVs.")
            sys.exit(1)

    # ── 2. EDA Plots ─────────────────────────────────────────────────────────
    if not args.no_eda:
        print("\n[Step 2/4] Generating EDA plots...")
        plot_asset_stats(mu, std_ann)

        if prices is not None and log_ret is not None:
            plot_normalised_paths(prices)
            plot_monthly_heatmap(prices)
            plot_return_distributions(log_ret)
            plot_drawdown(prices)
            plot_correlation_matrix(log_ret)
        else:
            print("  [DEMO] Skipping price-path / drawdown plots (no price data).")
            # Correlation heatmap can still be shown from demo data
            from demo_data import CORR
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import os
            fig, ax = plt.subplots(figsize=(12, 10))
            fig.patch.set_facecolor("#F8F9FA")
            n = len(ASSETS)
            im = ax.imshow(CORR.values, cmap="RdYlGn", vmin=-1, vmax=1)
            ax.set_xticks(range(n)); ax.set_xticklabels(ASSETS, rotation=45, ha="right")
            ax.set_yticks(range(n)); ax.set_yticklabels(ASSETS)
            for i in range(n):
                for j in range(n):
                    ax.text(j, i, f"{CORR.values[i,j]:.3f}", ha="center", va="center", fontsize=8)
            plt.colorbar(im, ax=ax)
            ax.set_title("Correlation Matrix (Demo Data)", fontsize=13, fontweight="bold")
            plt.tight_layout()
            os.makedirs("plots", exist_ok=True)
            fig.savefig("plots/plot7_correlation_matrix.png", dpi=150, bbox_inches="tight")
            plt.close()
            print("  Saved plots/plot7_correlation_matrix.png")
    else:
        print("\n[Step 2/4] EDA plots skipped (--no-eda).")

    # ── 3. Optimise ───────────────────────────────────────────────────────────
    print("\n[Step 3/4] Running optimisation...")

    print(f"\n  Solving Problem A (target = {TARGET_A*100:.0f}%) ...")
    res_a = solve_problem_a(mu, Sigma)
    df_a  = results_table(res_a.x, mu, Sigma, "Problem A")

    print(f"\n  Solving Problem B (target = {TARGET_B*100:.0f}%) ...")
    res_b = solve_problem_b(mu, Sigma)
    df_b  = results_table(res_b.x, mu, Sigma, "Problem B")

    print(f"\n  Tracing Efficient Frontier ({args.frontier_points} points) ...")
    frontier_df = efficient_frontier(mu, Sigma, n_points=args.frontier_points)
    print(f"  Frontier computed: {len(frontier_df)} feasible points.")

    # ── 4. Result Plots ───────────────────────────────────────────────────────
    print("\n[Step 4/4] Generating result plots...")
    plot_efficient_frontier(frontier_df, res_a.x, res_b.x, mu, Sigma)
    plot_pie_charts(res_a.x, res_b.x, mu, Sigma)
    plot_risk_contribution(res_a.x, res_b.x, mu, Sigma)
    plot_weight_comparison(res_a.x, res_b.x, mu)

    # ── 5. Export ─────────────────────────────────────────────────────────────
    print("\n[Export] Saving CSV results...")
    export_weights(res_a.x, res_b.x, mu, Sigma)
    export_frontier(frontier_df)

    elapsed = time.time() - t0
    print(f"\n{'='*65}")
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"  Plots  → plots/")
    print(f"  Tables → results/")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
