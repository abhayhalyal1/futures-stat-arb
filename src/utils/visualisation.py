"""
Plotting for backtest results. Saves everything to disk.
"""

import os
import logging
from typing import List, Dict

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

logger = logging.getLogger("futures_stat_arb")

# Style configuration
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#f8f9fa",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
    }
)


def plot_spread_and_zscore(
    features: pd.DataFrame,
    signals: pd.DataFrame,
    output_dir: str,
) -> str:
    """
    Plot the spread and z-score with entry/exit markers.

    Top panel: raw spread with trade entry/exit points.
    Bottom panel: z-score with threshold bands.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Figure out ticker names from the column names (close_ESF, close_NQF etc)
    close_cols = [c for c in features.columns if c.startswith("close_")]
    if len(close_cols) == 2:
        t1 = close_cols[0].replace("close_", "")
        t2 = close_cols[1].replace("close_", "")
        pair_label = f"{t1}/{t2}"
    else:
        pair_label = "Spread"

    # Top: Spread
    ax1.plot(features.index, features["spread"], color="#2c3e50", linewidth=0.8, label="Spread (log ratio)")
    ax1.set_ylabel(f"Log({pair_label})")
    ax1.set_title(f"{pair_label} Spread and Z-Score with Trading Signals")
    ax1.legend(loc="upper left", fontsize=8)

    # Mark entries and exits on spread
    entries_long = features.index[signals["signal"] == 1]
    entries_short = features.index[signals["signal"] == -1]
    exits = features.index[signals["exit_reason"] != ""]

    ax1.scatter(entries_long, features.loc[entries_long, "spread"],
                marker="^", color="#27ae60", s=40, zorder=5, label="Long entry")
    ax1.scatter(entries_short, features.loc[entries_short, "spread"],
                marker="v", color="#e74c3c", s=40, zorder=5, label="Short entry")
    ax1.scatter(exits, features.loc[exits, "spread"],
                marker="x", color="#7f8c8d", s=30, zorder=5, label="Exit")
    ax1.legend(loc="upper left", fontsize=8)

    # Bottom: Z-score
    ax2.plot(features.index, features["zscore"], color="#2c3e50", linewidth=0.8)
    ax2.axhline(y=0, color="#7f8c8d", linewidth=0.5)
    ax2.axhline(y=2.0, color="#e74c3c", linewidth=0.8, linestyle="--", alpha=0.7, label="Entry threshold")
    ax2.axhline(y=-2.0, color="#27ae60", linewidth=0.8, linestyle="--", alpha=0.7)
    ax2.axhline(y=3.5, color="#e74c3c", linewidth=0.8, linestyle=":", alpha=0.5, label="Stop-loss")
    ax2.axhline(y=-3.5, color="#27ae60", linewidth=0.8, linestyle=":", alpha=0.5)
    ax2.fill_between(features.index, -2.0, 2.0, alpha=0.05, color="#2c3e50")
    ax2.set_ylabel("Z-Score")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper left", fontsize=8)

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.tight_layout()

    path = os.path.join(output_dir, "spread_zscore.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved spread/z-score plot -> {path}")
    return path


def plot_equity_curve(
    equity: pd.Series,
    output_dir: str,
) -> str:
    """Plot the cumulative PnL equity curve."""
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(equity.index, equity.values, color="#2c3e50", linewidth=1.0)
    ax.fill_between(equity.index, equity.values, alpha=0.1, color="#2c3e50")
    ax.axhline(y=0, color="#7f8c8d", linewidth=0.5)

    # Drawdown shading
    running_max = np.maximum.accumulate(equity.values)
    drawdown = equity.values - running_max
    ax.fill_between(equity.index, running_max, equity.values,
                     alpha=0.2, color="#e74c3c", label="Drawdown")

    ax.set_title("Equity Curve (Net of Transaction Costs)")
    ax.set_ylabel("Cumulative PnL (spread units)")
    ax.set_xlabel("Date")
    ax.legend(loc="upper left", fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    plt.tight_layout()
    path = os.path.join(output_dir, "equity_curve.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved equity curve -> {path}")
    return path


def plot_pnl_distribution(
    trades: list,
    output_dir: str,
) -> str:
    """Plot distribution of trade PnL."""
    pnls = np.array([t.net_pnl for t in trades])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    colors = ["#27ae60" if p > 0 else "#e74c3c" for p in pnls]
    ax1.hist(pnls, bins=30, color="#2c3e50", alpha=0.7, edgecolor="white")
    ax1.axvline(x=0, color="#e74c3c", linewidth=1, linestyle="--")
    ax1.axvline(x=pnls.mean(), color="#f39c12", linewidth=1, linestyle="--",
                label=f"Mean: {pnls.mean():.6f}")
    ax1.set_title("PnL Distribution per Trade")
    ax1.set_xlabel("Net PnL (spread units)")
    ax1.set_ylabel("Frequency")
    ax1.legend(fontsize=8)

    # Cumulative PnL by trade
    cum_pnl = np.cumsum(pnls)
    bar_colors = ["#27ae60" if p > 0 else "#e74c3c" for p in pnls]
    ax2.bar(range(len(pnls)), pnls, color=bar_colors, alpha=0.7, width=1.0)
    ax2_twin = ax2.twinx()
    ax2_twin.plot(range(len(pnls)), cum_pnl, color="#2c3e50", linewidth=1.5,
                  label="Cumulative")
    ax2.set_title("PnL per Trade (chronological)")
    ax2.set_xlabel("Trade #")
    ax2.set_ylabel("Trade PnL")
    ax2_twin.set_ylabel("Cumulative PnL")
    ax2_twin.legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    path = os.path.join(output_dir, "pnl_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved PnL distribution -> {path}")
    return path


def plot_hold_time_analysis(
    trades: list,
    output_dir: str,
) -> str:
    """Plot hold time distribution and hold time vs PnL."""
    hold_hours = np.array([t.hold_hours for t in trades])
    pnls = np.array([t.net_pnl for t in trades])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Hold time distribution
    ax1.hist(hold_hours, bins=20, color="#2c3e50", alpha=0.7, edgecolor="white")
    ax1.axvline(x=hold_hours.mean(), color="#f39c12", linewidth=1, linestyle="--",
                label=f"Mean: {hold_hours.mean():.1f}h")
    ax1.set_title("Hold Time Distribution")
    ax1.set_xlabel("Hold Time (hours)")
    ax1.set_ylabel("Frequency")
    ax1.legend(fontsize=8)

    # Hold time vs PnL scatter
    colors = ["#27ae60" if p > 0 else "#e74c3c" for p in pnls]
    ax2.scatter(hold_hours, pnls, c=colors, alpha=0.6, s=20)
    ax2.axhline(y=0, color="#7f8c8d", linewidth=0.5)
    ax2.set_title("Hold Time vs. PnL")
    ax2.set_xlabel("Hold Time (hours)")
    ax2.set_ylabel("Net PnL")

    plt.tight_layout()
    path = os.path.join(output_dir, "hold_time_analysis.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved hold time analysis -> {path}")
    return path


def plot_ou_halflife(
    features: pd.DataFrame,
    output_dir: str,
) -> str:
    """Plot rolling OU half-life estimate over time."""
    fig, ax = plt.subplots(figsize=(14, 4))

    hl = features["ou_halflife"].dropna()
    ax.plot(hl.index, hl.values, color="#2c3e50", linewidth=0.8)
    ax.axhline(y=hl.median(), color="#f39c12", linewidth=1, linestyle="--",
               label=f"Median: {hl.median():.1f} bars")
    ax.set_title("Rolling Ornstein-Uhlenbeck Half-Life Estimate")
    ax.set_ylabel("Half-Life (bars/hours)")
    ax.set_xlabel("Date")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    plt.tight_layout()
    path = os.path.join(output_dir, "ou_halflife.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved OU half-life plot -> {path}")
    return path


def generate_all_plots(
    features: pd.DataFrame,
    signals: pd.DataFrame,
    equity: pd.Series,
    trades: list,
    output_dir: str,
) -> List[str]:
    """Generate all output plots."""
    os.makedirs(output_dir, exist_ok=True)

    paths = []
    paths.append(plot_spread_and_zscore(features, signals, output_dir))
    paths.append(plot_equity_curve(equity, output_dir))
    paths.append(plot_pnl_distribution(trades, output_dir))
    paths.append(plot_hold_time_analysis(trades, output_dir))
    paths.append(plot_ou_halflife(features, output_dir))

    logger.info(f"Generated {len(paths)} plots in {output_dir}")
    return paths
