"""
eda_plots.py — Exploratory Data Analysis visualisations.

Generates all EDA figures from Section 3 of the report:
  - Plot 1 : Annualised Std Dev bar chart
  - Plot 2 : Annualised Expected Return bar chart
  - Plot 3 : Normalised price paths with ±1σ rolling bands
  - Plot 4 : Monthly return heatmap
  - Plot 5 : Daily log-return distributions (histograms + normal overlay)
  - Plot 6 : Maximum drawdown per asset

All figures are saved to plots/.
"""

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

from config import ASSETS, COLORS, BG

warnings.filterwarnings("ignore")
PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)


# ── Helper ────────────────────────────────────────────────────────────────────

def _save(fig: plt.Figure, name: str) -> str:
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ── Plot 1 & 2 : Bar charts ───────────────────────────────────────────────────

def plot_asset_stats(mu: np.ndarray, std_ann: np.ndarray) -> None:
    """
    Two-panel bar chart:
      Left  – Annualised Standard Deviation per Asset
      Right – Annualised Expected Return per Asset
    """
    print("Generating Plot 1+2: Asset statistics bar charts...")
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    fig.patch.set_facecolor(BG)

    # Std Dev
    ax = axes[0]
    ax.set_facecolor("white")
    bars = ax.bar(ASSETS, std_ann * 100,
                  color=[COLORS[a] for a in ASSETS], edgecolor="white", linewidth=0.6)
    for bar, val in zip(bars, std_ann * 100):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title("Annualised Standard Deviation per Asset\nσ_ann = std(r_daily, ddof=1) × √252",
                 fontsize=12, fontweight="bold", color="#1B3A6B")
    ax.set_ylabel("Annualised Std Dev (%)", fontsize=10)
    ax.tick_params(axis="x", rotation=30)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Return
    ax = axes[1]
    ax.set_facecolor("white")
    bar_colors = ["#2ECC71" if v >= 0 else "#E74C3C" for v in mu * 100]
    bars = ax.bar(ASSETS, mu * 100, color=bar_colors, edgecolor="white", linewidth=0.6)
    for bar, val in zip(bars, mu * 100):
        ypos = bar.get_height() + 0.5 if val >= 0 else bar.get_height() - 1.5
        ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                f"{val:+.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Annualised Expected Return per Asset\nμ_ann = exp(mean(r_daily) × 252) − 1",
                 fontsize=12, fontweight="bold", color="#1B3A6B")
    ax.set_ylabel("Annualised Expected Return (%)", fontsize=10)
    ax.tick_params(axis="x", rotation=30)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    _save(fig, "plot1_asset_stats.png")


# ── Plot 3 : Normalised price paths ──────────────────────────────────────────

def plot_normalised_paths(prices: pd.DataFrame) -> None:
    """
    Normalise all assets to Base=100 on start date.
    Overlay ±1σ rolling bands (window=20 trading days).
    """
    print("Generating Plot 3: Normalised price paths with rolling bands...")
    fig, ax = plt.subplots(figsize=(16, 7))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor("white")

    base = prices.iloc[0]
    norm_prices = (prices / base) * 100

    for asset in ASSETS:
        col = COLORS[asset]
        series = norm_prices[asset]
        ax.plot(series.index, series.values, color=col, linewidth=1.4,
                label=f"{asset}", zorder=4)

        # ±1σ rolling band
        roll_std = series.rolling(20, min_periods=5).std()
        ax.fill_between(series.index,
                        series.values - roll_std.values,
                        series.values + roll_std.values,
                        color=col, alpha=0.07, zorder=2)

    ax.axhline(100, color="black", linewidth=1.0, linestyle="--", alpha=0.6,
               label="Base = 100")

    ax.set_title("All 10 Assets — Normalised Price Paths (Base = 100) with ±1σ Rolling Bands\n"
                 "Band formula: Norm_t × exp(±σ_rolling × √20)",
                 fontsize=13, fontweight="bold", color="#1B3A6B")
    ax.set_ylabel("Indexed Price (Base = 100)", fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax.get_xticklabels(), rotation=25, fontsize=9)
    ax.legend(fontsize=8, ncol=5, loc="upper left", framealpha=0.9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    _save(fig, "plot3_normalised_paths.png")


# ── Plot 4 : Monthly return heatmap ──────────────────────────────────────────

def plot_monthly_heatmap(prices: pd.DataFrame) -> None:
    """
    Compute month-end simple returns for each asset and display as a
    colour-coded heatmap (red = negative, green = positive).
    """
    print("Generating Plot 4: Monthly return heatmap...")

    # Resample to month-end, compute simple returns
    monthly = prices.resample("ME").last()
    monthly_ret = monthly.pct_change().iloc[1:] * 100   # drop first NaN row

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor("white")

    n_assets = len(ASSETS)
    n_months = len(monthly_ret)
    months   = [d.strftime("%b %Y") for d in monthly_ret.index]

    # Color matrix
    vmax = np.abs(monthly_ret.values).max()
    im = ax.imshow(monthly_ret[ASSETS].values.T,
                   aspect="auto", cmap="RdYlGn",
                   vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(n_months))
    ax.set_xticklabels(months, rotation=25, fontsize=10)
    ax.set_yticks(range(n_assets))
    ax.set_yticklabels(ASSETS, fontsize=10, fontweight="bold")

    # Annotate cells
    for i in range(n_assets):
        for j in range(n_months):
            val = monthly_ret[ASSETS[i]].iloc[j]
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                    fontsize=8.5, fontweight="bold",
                    color="black" if abs(val) < vmax * 0.6 else "white")

    plt.colorbar(im, ax=ax, label="Monthly Simple Return (%)")
    ax.set_title("Monthly Return Heatmap per Asset\n"
                 "Simple Return = (Price_end − Price_start) / Price_start × 100",
                 fontsize=13, fontweight="bold", color="#1B3A6B")
    plt.tight_layout()
    _save(fig, "plot4_monthly_heatmap.png")


# ── Plot 5 : Return distributions ────────────────────────────────────────────

def plot_return_distributions(log_ret: pd.DataFrame) -> None:
    """
    5×2 grid of daily log-return histograms with fitted N(μ, σ²) overlay.
    Annotates μ_daily, σ_daily, annualised values, skewness, and kurtosis.
    """
    print("Generating Plot 5: Return distributions...")
    mu_ann  = (np.exp(log_ret.mean() * 252) - 1).values
    std_ann = (log_ret.std(ddof=1) * np.sqrt(252)).values

    fig, axes = plt.subplots(5, 2, figsize=(18, 26))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Daily Log-Return Distributions with Normal Curve Overlay\n"
                 "r_t = ln(P_t / P_{t−1})  |  Histogram + Fitted N(μ, σ²)",
                 fontsize=14, fontweight="bold", color="#1B3A6B", y=0.99)

    for idx, asset in enumerate(ASSETS):
        ax  = axes.flatten()[idx]
        col = COLORS[asset]
        r   = log_ret[asset].dropna().values * 100   # convert to %

        ax.set_facecolor("white")
        ax.hist(r, bins=28, color=col, alpha=0.55, edgecolor="white",
                linewidth=0.6, density=True, label="Daily Returns", zorder=3)

        mu_r, sig_r = r.mean(), r.std(ddof=1)
        xr = np.linspace(r.min() - 0.3, r.max() + 0.3, 300)
        ax.plot(xr, norm.pdf(xr, mu_r, sig_r), color=col,
                linewidth=2.2, label=f"N({mu_r:.3f}, {sig_r:.3f}²)", zorder=5)

        ax.axvline(0,    color="black", linewidth=1.0, linestyle="--", alpha=0.5)
        ax.axvline(mu_r, color=col,    linewidth=1.5, linestyle="-.", alpha=0.9,
                   label=f"Mean = {mu_r:.3f}%")
        ax.axvline(mu_r + sig_r, color=col, linewidth=0.9, linestyle=":", alpha=0.7)
        ax.axvline(mu_r - sig_r, color=col, linewidth=0.9, linestyle=":", alpha=0.7)

        sk = skew(r)
        ku = kurtosis(r)
        stats_txt = (
            f"μ_daily : {mu_r:.4f}%\n"
            f"σ_daily : {sig_r:.4f}%\n"
            f"Ann. μ  : {mu_ann[idx]*100:+.2f}%\n"
            f"Ann. σ  : {std_ann[idx]*100:.2f}%\n"
            f"Skewness: {sk:.3f}\n"
            f"Kurtosis: {ku:.3f}"
        )
        ax.text(0.98, 0.97, stats_txt, transform=ax.transAxes, fontsize=8,
                va="top", ha="right", family="monospace",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                          edgecolor=col, alpha=0.92, linewidth=1.1))

        ax.set_title(asset, fontsize=13, fontweight="bold", color=col, pad=4)
        ax.set_xlabel("Daily Log Return (%)", fontsize=9)
        ax.set_ylabel("Probability Density", fontsize=9)
        ax.legend(fontsize=8, framealpha=0.9)
        ax.yaxis.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    _save(fig, "plot5_return_distributions.png")


# ── Plot 6 : Maximum drawdown ─────────────────────────────────────────────────

def plot_drawdown(prices: pd.DataFrame) -> None:
    """
    Drawdown from rolling peak for every asset.
    Formula: DD_t = (P_t − max(P_{1..t})) / max(P_{1..t}) × 100
    Marks the Maximum Drawdown date and depth with a red dot.
    """
    print("Generating Plot 6: Drawdown charts...")
    fig, axes = plt.subplots(5, 2, figsize=(18, 24))
    fig.patch.set_facecolor(BG)
    fig.suptitle("Drawdown from Peak (Maximum Drawdown Analysis)\n"
                 "Drawdown_t = (P_t − max(P_{1..t})) / max(P_{1..t}) × 100",
                 fontsize=14, fontweight="bold", color="#1B3A6B", y=0.99)

    for idx, asset in enumerate(ASSETS):
        ax  = axes.flatten()[idx]
        col = COLORS[asset]
        P   = prices[asset]

        running_max = P.cummax()
        dd          = (P - running_max) / running_max * 100
        max_dd      = dd.min()
        max_dd_date = dd.idxmin()

        ax.set_facecolor("white")
        ax.fill_between(dd.index, dd.values, 0, color=col, alpha=0.35)
        ax.plot(dd.index, dd.values, color=col, linewidth=1.5, zorder=4)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)

        ax.scatter([max_dd_date], [max_dd], color="red", s=90, zorder=6,
                   edgecolors="black", linewidth=1,
                   label=f"Max DD = {max_dd:.2f}%")
        ax.annotate(
            f"{max_dd:.1f}%\n{max_dd_date.strftime('%d %b')}",
            xy=(max_dd_date, max_dd),
            xytext=(10, -15), textcoords="offset points",
            fontsize=8.5, color="red", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="red", lw=1.0),
        )

        ax.set_title(asset, fontsize=13, fontweight="bold", color=col, pad=4)
        ax.set_ylabel("Drawdown (%)", fontsize=9)
        ax.legend(fontsize=8.5, framealpha=0.9, loc="lower left")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        plt.setp(ax.get_xticklabels(), rotation=25, fontsize=8)
        ax.yaxis.grid(True, linestyle="--", alpha=0.35, color="#CCCCCC")
        ax.set_xlim(P.index[0], P.index[-1])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, "plot6_drawdown.png")


# ── Correlation heatmap ───────────────────────────────────────────────────────

def plot_correlation_matrix(log_ret: pd.DataFrame) -> None:
    """
    Colour-coded correlation matrix with annotated ρ values.
    """
    print("Generating Plot 7: Correlation matrix...")
    corr = log_ret[ASSETS].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor("white")

    n = len(ASSETS)
    im = ax.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(n)); ax.set_xticklabels(ASSETS, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(n)); ax.set_yticklabels(ASSETS, fontsize=10)

    for i in range(n):
        for j in range(n):
            val = corr.values[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=8.5, fontweight="bold",
                    color="black" if abs(val) < 0.6 else "white")

    plt.colorbar(im, ax=ax, label="Pearson Correlation ρ")
    ax.set_title("Correlation Matrix of Daily Log-Returns\n"
                 "ρ_ij = Σ_ij / (σ_i × σ_j)",
                 fontsize=13, fontweight="bold", color="#1B3A6B")
    plt.tight_layout()
    _save(fig, "plot7_correlation_matrix.png")
