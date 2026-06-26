"""
data_loader.py — NSE CSV ingestion and return computation.

Reads individual NSE-format CSV files, aligns on common trading dates,
and computes daily log-returns, annualised returns, and the annualised
covariance matrix.
"""

import os
import numpy as np
import pandas as pd

from config import (
    ASSETS, CSV_FILES, TRADING_DAYS,
    STUDY_START, STUDY_END,
)


# ── 1. Load a single NSE CSV ──────────────────────────────────────────────────

def load_nse_csv(ticker: str, filepath: str) -> pd.DataFrame:
    """
    Read an NSE end-of-day CSV and return a single-column DataFrame
    indexed by DATE with column named *ticker*.

    NSE CSVs typically have columns: DATE, SERIES, OPEN, HIGH, LOW, CLOSE,
    LAST, PREVCLOSE, TOTTRDQTY, TOTTRDVAL, TIMESTAMP, TOTALTRADES, ISIN.
    Only DATE and CLOSE are used.

    The DATE column is expected in DD-Mon-YYYY format (e.g., 18-Sep-2025).
    CLOSE may contain comma-separated numbers (e.g., "1,415.00").
    """
    df = pd.read_csv(filepath, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()

    # Robust CLOSE parsing — strip commas & whitespace
    df["CLOSE"] = pd.to_numeric(
        df["CLOSE"].astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )

    df["DATE"] = pd.to_datetime(df["DATE"], format="%d-%b-%Y", errors="coerce")

    return (
        df[["DATE", "CLOSE"]]
        .dropna()
        .sort_values("DATE")
        .rename(columns={"CLOSE": ticker})
        .set_index("DATE")
    )


# ── 2. Load & merge all tickers ───────────────────────────────────────────────

def load_all(csv_dir: str = ".") -> pd.DataFrame:
    """
    Load every ticker in CSV_FILES, merge on common trading dates
    (inner join), and optionally filter to the study window.

    Returns a DataFrame of shape (T, N) with daily closing prices.
    """
    frames = []
    for ticker, rel_path in CSV_FILES.items():
        full_path = os.path.join(csv_dir, rel_path) if not os.path.isabs(rel_path) else rel_path
        if not os.path.exists(full_path):
            raise FileNotFoundError(
                f"CSV for {ticker} not found at {full_path}. "
                "Place NSE CSVs in the data/ folder."
            )
        frames.append(load_nse_csv(ticker, full_path))

    df = pd.concat(frames, axis=1).dropna()          # inner join on date

    # Filter to study window
    df = df.loc[STUDY_START:STUDY_END]

    print(f"[data_loader] Loaded {len(df)} common trading days "
          f"({df.index[0].date()} → {df.index[-1].date()}) "
          f"for {len(df.columns)} assets.")
    return df


# ── 3. Return & risk computations ────────────────────────────────────────────

def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log-returns: r_t = ln(P_t / P_{t-1})."""
    return np.log(prices / prices.shift(1)).dropna()


def annualised_returns(log_ret: pd.DataFrame) -> np.ndarray:
    """
    Annualised expected return via geometric compounding:
        μ_i = exp(mean(r_daily) × 252) − 1
    """
    return np.exp(log_ret.mean() * TRADING_DAYS) - 1.0


def annualised_cov(log_ret: pd.DataFrame) -> np.ndarray:
    """
    Annualised covariance matrix:
        Σ_ann = Σ_daily × 252
    Uses ddof=1 (sample covariance).
    """
    return log_ret.cov(ddof=1).values * TRADING_DAYS


def annualised_std(log_ret: pd.DataFrame) -> np.ndarray:
    """Annualised standard deviation: σ_i = std(r_daily) × √252."""
    return log_ret.std(ddof=1).values * np.sqrt(TRADING_DAYS)


def summary_table(prices: pd.DataFrame, log_ret: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a tidy summary DataFrame with start/end price, simple return,
    annualised log-return, and annualised std dev for every asset.
    """
    mu  = annualised_returns(log_ret)
    std = annualised_std(log_ret)

    rows = []
    for i, ticker in enumerate(ASSETS):
        p_start = prices[ticker].iloc[0]
        p_end   = prices[ticker].iloc[-1]
        simple  = (p_end - p_start) / p_start
        rows.append({
            "Ticker":       ticker,
            "Start ₹":      round(p_start, 2),
            "End ₹":        round(p_end, 2),
            "Simple Ret":   f"{simple*100:+.2f}%",
            "Ann. Log Ret": f"{mu[i]*100:+.2f}%",
            "Ann. Std Dev": f"{std[i]*100:.2f}%",
        })
    return pd.DataFrame(rows)


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Will raise FileNotFoundError unless real CSVs are present
    try:
        prices  = load_all()
        log_ret = compute_log_returns(prices)
        print(summary_table(prices, log_ret).to_string(index=False))
    except FileNotFoundError as e:
        print(f"[DEMO MODE] {e}")
        print("Skipping data load — run main.py with real NSE CSVs.")
