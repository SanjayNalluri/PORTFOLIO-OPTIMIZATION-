"""
result_plots.py — Visualisations for the optimisation results (Section 7).

  - plot_efficient_frontier()  : Markowitz frontier with starred solutions
  - plot_pie_charts()          : Side-by-side allocation pie charts
  - plot_risk_contribution()   : Risk contribution bars vs weight diamonds
  - plot_side_by_side()        : Weight comparison bar chart (A vs B)
"""

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ASSETS, COLORS, BG, TARGET_A, TARGET_B
from optimizer import portfolio_metrics

warnings.filterwarnings("ignore")
PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)


def _save(fig: plt.Figure, name: str) -> str:
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ── Plot 8 : Efficient Frontier ───────────────────────────────────────────────

def plot_efficient_frontier(
    frontier_df: pd.DataFrame,
    weights_a: np.ndarray,
    weights_b: np.ndarray,
    mu: np.ndarray,
    Sigma: np.ndarray,
) -> None:
    """
    Plot the Markowitz Efficient Frontier with:
      - colour gradient along the curve (return level)
      - individual assets as labelled scatter points
      - starred markers for Problem A (blue) and Problem B (gold)
    """
    print("Generating Plot 8: Efficient Frontier...")
    std_ann = np.sqrt(np.diag(Sigma))
    m_a = portfolio_metrics(weights_a, mu, Sigma)
    m_b = portfolio_metrics(weights_b, mu, Sigma)

    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor("white")

    # Frontier curve — coloured by return level
    x_front = frontier_df["port_std"].values * 100
    y_front = frontier_df["port_ret"].values * 100
    sc = ax.scatter(x_front, y_front, c=y_front, cmap="plasma",
                    s=18, zorder=3, alpha=0.85)
    plt.colorbar(sc, ax=ax, label="Portfolio Return (%)")

    # Individual assets
    for i, asset in enumerate(ASSETS):
        ax.scatter(std_ann[i] * 100, mu[i] * 100,
                   color=COLORS[asset], s=80, zorder=5, edgecolors="black", linewidth=0.7)
        ax.annotate(asset, (std_ann[i] * 100, mu[i] * 100),
                    textcoords="offset points", xytext=(5, 4),
                    fontsize=8.5, color=COLORS[asset], fontweight="bold")

    # Starred solutions
    ax.scatter(m_a["std"] * 100, m_a["ret"] * 100,
               marker="*", s=420, color="#1B3A6B", zorder=7, edgecolors="black",
               linewidth=0.8, label=f"Portfolio A (10% Return)\nStd = {m_a['std']*100:.2f}%")
    ax.scatter(m_b["std"] * 100, m_b["ret"] * 100,
               marker="*", s=420, color="#D4AC0D", zorder=7, edgecolors="black",
               linewidth=0.8, label=f"Portfolio B (15% Return)\nStd = {m_b['std']*100:.2f}%")

    ax.set_xlabel("Portfolio Standard Deviation (%)", fontsize=11)
    ax.set_ylabel("Portfolio Expected Return (%)", fontsize=11)
    ax.set_title("Markowitz Efficient Frontier\n"
                 "Nifty 50 Portfolio + GOLDBEES  |  Sep 2025 – Mar 2026",
                 fontsize=14, fontweight="bold", color="#1B3A6B")
    ax.legend(fontsize=9, framealpha=0.9, loc="upper left")
    ax.yaxis.grid(True, linestyle="--", alpha=0.3)
    ax.xaxis.grid(True, linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    _save(fig, "plot8_efficient_frontier.png")


# ── Plot 9 : Pie charts ────────────────────────────────────────────────────────

def plot_pie_charts(
    weights_a: np.ndarray,
    weights_b: np.ndarray,
    mu: np.ndarray,
    Sigma: np.ndarray,
) -> None:
    """
    Side-by-side donut/pie charts for Problem A and Problem B.
    Active assets only (weight > 0.001).
    """
    print("Generating Plot 9: Portfolio allocation pie charts...")
    m_a = portfolio_metrics(weights_a, mu, Sigma)
    m_b = portfolio_metrics(weights_b, mu, Sigma)

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Optimal Portfolio Allocation — Markowitz Minimum Variance (CPLEX QP)\n"
                 "NSE India  |  Sep 2025 – Mar 2026  |  10 Assets",
                 fontsize=13, fontweight="bold", color="#1B3A6B")

    for ax, weights, metrics, label, target in [
        (axes[0], weights_a, m_a, "Problem A", TARGET_A),
        (axes[1], weights_b, m_b, "Problem B", TARGET_B),
    ]:
        active_mask = weights > 1e-3
        active_w    = weights[active_mask]
        active_a    = [ASSETS[i] for i in range(len(ASSETS)) if active_mask[i]]
        active_c    = [COLORS[a] for a in active_a]
        labels      = [f"{a}  {w*100:.1f}%" for a, w in zip(active_a, active_w)]

        wedges, _ = ax.pie(
            active_w, labels=None, colors=active_c,
            startangle=90, wedgeprops=dict(width=0.55, edgecolor="white", linewidth=1.5),
        )
        ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(0.85, 0.5),
                  fontsize=9, framealpha=0.9)

        # Centre annotation
        ax.text(0, 0, f"{target*100:.0f}%\nReturn", ha="center", va="center",
                fontsize=18, fontweight="bold", color="#1B3A6B")
        ax.set_title(
            f"{label} — Target Return = {target*100:.0f}%",
            fontsize=12, fontweight="bold", color="#1B3A6B", pad=10,
        )
        ax.text(0, -0.75,
                f"Std Dev: {metrics['std']*100:.2f}%  "
                f"Sharpe: {metrics['sharpe']:.4f}  "
                f"Variance: {metrics['var']:.5f}",
                ha="center", fontsize=9, color="#555555")

    plt.tight_layout()
    _save(fig, "plot9_pie_charts.png")


# ── Plot 10 : Risk contribution bars ─────────────────────────────────────────

def plot_risk_contribution(
    weights_a: np.ndarray,
    weights_b: np.ndarray,
    mu: np.ndarray,
    Sigma: np.ndarray,
) -> None:
    """
    Horizontal bar chart: risk contribution per asset (bars) overlaid
    with portfolio weight (diamond markers connected by a line).
    """
    print("Generating Plot 10: Risk contribution charts...")
    m_a = portfolio_metrics(weights_a, mu, Sigma)
    m_b = portfolio_metrics(weights_b, mu, Sigma)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Risk Contribution per Asset in Optimal Portfolios\n"
                 "RC_i = w_i × (Σw)_i / σ_p² × 100   (each bar = % of total portfolio risk)",
                 fontsize=13, fontweight="bold", color="#1B3A6B")

    for ax, weights, metrics, label, target in [
        (axes[0], weights_a, m_a, "Problem A", TARGET_A),
        (axes[1], weights_b, m_b, "Problem B", TARGET_B),
    ]:
        ax.set_facecolor("white")
        rc = metrics["rc"]
        colors = [COLORS[a] for a in ASSETS]

        bars = ax.barh(ASSETS, rc, color=colors, alpha=0.80, edgecolor="white", linewidth=0.6)
        for bar, val in zip(bars, rc):
            if val > 0.5:
                ax.text(val + 0.2, bar.get_y() + bar.get_height() / 2,
                        f"{val:.1f}%", va="center", fontsize=8.5, fontweight="bold")

        # Weight overlay (diamond markers)
        ax2 = ax.twiny()
        ax2.plot(weights * 100, ASSETS, "D", color="#1B3A6B", markersize=7,
                 zorder=5, label="Portfolio Weight")
        ax2.set_xlabel("Portfolio Weight (%)", fontsize=9, color="#1B3A6B")
        ax2.tick_params(axis="x", colors="#1B3A6B")
        ax2.set_xlim(0, 50)

        ax.set_xlabel("Risk Contribution (% of Total Portfolio Risk)", fontsize=9)
        ax.set_title(
            f"{label} — {target*100:.0f}% Target\nPortfolio Std Dev = {metrics['std']*100:.2f}%",
            fontsize=11, fontweight="bold", color="#1B3A6B",
        )
        ax.xaxis.grid(True, linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    _save(fig, "plot10_risk_contribution.png")


# ── Plot 11 : Side-by-side weight comparison ──────────────────────────────────

def plot_weight_comparison(
    weights_a: np.ndarray,
    weights_b: np.ndarray,
    mu: np.ndarray,
) -> None:
    """
    Grouped bar chart comparing asset weights in Problem A vs Problem B.
    Assets ordered by absolute weight change.
    """
    print("Generating Plot 11: Weight comparison A vs B...")
    delta = weights_b - weights_a
    order = np.argsort(delta)   # ascending delta

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor("white")

    x   = np.arange(len(ASSETS))
    w   = 0.35
    assets_ordered = [ASSETS[i] for i in order]

    bars_a = ax.bar(x - w / 2, [weights_a[i] * 100 for i in order],
                    w, label="Problem A (10%)", color="#1B3A6B", alpha=0.85, edgecolor="white")
    bars_b = ax.bar(x + w / 2, [weights_b[i] * 100 for i in order],
                    w, label="Problem B (15%)", color="#D4AC0D", alpha=0.85, edgecolor="white")

    # Annotate Δ weight
    for xi, i in enumerate(order):
        d = delta[i] * 100
        color = "#2ECC71" if d > 0 else "#E74C3C"
        ax.text(xi, max(weights_a[i], weights_b[i]) * 100 + 0.5,
                f"{d:+.1f}%", ha="center", fontsize=8.5, color=color, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(assets_ordered, rotation=20, fontsize=10)
    ax.set_ylabel("Portfolio Weight (%)", fontsize=11)
    ax.set_title("Asset Weight Comparison: Problem A vs Problem B\n"
                 "Δ weight annotated above each pair",
                 fontsize=13, fontweight="bold", color="#1B3A6B")
    ax.legend(fontsize=10, framealpha=0.9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    _save(fig, "plot11_weight_comparison.png")
