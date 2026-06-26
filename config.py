"""
config.py — Global constants for the portfolio optimization project.

Project: Mean-Variance QP on Nifty 50 + Gold (OR-II)
Data   : NSE India | Sep 2025 – Mar 2026
Solver : SciPy SLSQP (mirrors IBM CPLEX QP results)
"""

# ── Study Parameters ──────────────────────────────────────────────────────────
STUDY_START      = "2025-09-18"
STUDY_END        = "2026-03-18"
TRADING_DAYS     = 252          # annualisation factor
RISK_FREE_RATE   = 0.065        # India 10-yr G-Sec yield
MAX_WEIGHT       = 0.40         # per-asset cap (constraint C4)
TARGET_A         = 0.10         # Problem A target return
TARGET_B         = 0.15         # Problem B target return

# ── Asset Universe ─────────────────────────────────────────────────────────────
ASSETS = [
    "RELIANCE",
    "HDFCBANK",
    "ICICIBANK",
    "TCS",
    "INFY",
    "MARUTI",
    "SUNPHARMA",
    "LT",
    "HINDUNILVR",
    "GOLDBEES",
]

# Sector mapping
SECTORS = {
    "RELIANCE":   "Energy",
    "HDFCBANK":   "Banking",
    "ICICIBANK":  "Banking",
    "TCS":        "IT",
    "INFY":       "IT",
    "MARUTI":     "Auto",
    "SUNPHARMA":  "Pharma",
    "LT":         "Infra",
    "HINDUNILVR": "FMCG",
    "GOLDBEES":   "Commodity",
}

# NSE CSV filename mapping  (edit paths if your CSVs live elsewhere)
CSV_FILES = {
    "RELIANCE":   "data/RELIANCE.csv",
    "HDFCBANK":   "data/HDFCBANK.csv",
    "ICICIBANK":  "data/ICICIBANK.csv",
    "TCS":        "data/TCS.csv",
    "INFY":       "data/INFY.csv",
    "MARUTI":     "data/MARUTI.csv",
    "SUNPHARMA":  "data/SUNPHARMA.csv",
    "LT":         "data/LT.csv",
    "HINDUNILVR": "data/HINDUNILVR.csv",
    "GOLDBEES":   "data/GOLDBEES.csv",
}

# ── Colour Palette ────────────────────────────────────────────────────────────
COLORS = {
    "RELIANCE":   "#1B3A6B",
    "HDFCBANK":   "#4A90D9",
    "ICICIBANK":  "#2ECC71",
    "TCS":        "#E74C3C",
    "INFY":       "#9B59B6",
    "MARUTI":     "#F39C12",
    "SUNPHARMA":  "#1ABC9C",
    "LT":         "#E67E22",
    "HINDUNILVR": "#7F8C8D",
    "GOLDBEES":   "#D4AC0D",
}

BG = "#F8F9FA"   # figure background
