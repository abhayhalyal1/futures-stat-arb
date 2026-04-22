"""
Futures Statistical Arbitrage Pipeline
=======================================

Main entry point. Orchestrates the full pipeline:
    1. Data ingestion (yfinance)
    2. Data cleaning (spike removal, gap handling)
    3. Feature engineering (spread, z-score, OU half-life)
    4. Signal generation (mean-reversion on z-score)
    5. Backtesting (event-driven, cost-aware)
    6. Output (statistics, trade log, plots)

Usage:
    python main.py
    python main.py --config custom_config.yaml

All parameters are controlled via config.yaml.
"""

import os
import sys
import argparse
from datetime import datetime

import yaml
import pandas as pd
import numpy as np

from src.utils.logger import setup_logger
from src.data.fetcher import (
    YFinanceFetcher,
    align_timestamps,
    save_to_parquet,
    detect_gaps,
)
from src.data.cleaner import clean_multiple
from src.features.engineering import build_feature_matrix
from src.strategy.signal import generate_signals
from src.strategy.backtest import run_backtest, compute_statistics
from src.utils.visualisation import generate_all_plots


def load_config(path: str = "config.yaml") -> dict:
    """Load pipeline configuration from YAML file."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_trade_log(trades: list, path: str) -> None:
    """Save trade log to CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    records = []
    for t in trades:
        records.append(
            {
                "entry_time": t.entry_time,
                "exit_time": t.exit_time,
                "direction": "LONG" if t.direction == 1 else "SHORT",
                "entry_spread": round(t.entry_spread, 6),
                "exit_spread": round(t.exit_spread, 6),
                "entry_zscore": round(t.entry_zscore, 4),
                "exit_zscore": round(t.exit_zscore, 4),
                "gross_pnl": round(t.gross_pnl, 6),
                "cost": round(t.cost, 6),
                "net_pnl": round(t.net_pnl, 6),
                "hold_bars": t.hold_bars,
                "hold_hours": t.hold_hours,
                "exit_reason": t.exit_reason,
            }
        )
    df = pd.DataFrame(records)
    df.to_csv(path, index=False)


def save_summary(stats: dict, path: str) -> None:
    """Save backtest summary to text file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("FUTURES STAT-ARB BACKTEST SUMMARY\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n")
        f.write("=" * 60 + "\n\n")

        f.write("PERFORMANCE\n")
        f.write("-" * 40 + "\n")
        f.write(f"Total Trades:         {stats['total_trades']}\n")
        f.write(f"Total Net PnL:        {stats['total_pnl']:.6f}\n")
        f.write(f"Total Gross PnL:      {stats['total_gross_pnl']:.6f}\n")
        f.write(f"Total Costs:          {stats['total_costs']:.6f}\n")
        f.write(f"Win Rate:             {stats['win_rate']:.1%}\n")
        f.write(f"Profit Factor:        {stats['profit_factor']:.3f}\n")
        f.write(f"Annualised Sharpe:    {stats['annualised_sharpe']:.3f}\n")
        f.write(f"Max Drawdown:         {stats['max_drawdown']:.6f}\n\n")

        f.write("PER-TRADE STATISTICS\n")
        f.write("-" * 40 + "\n")
        f.write(f"Avg PnL/Trade:        {stats['avg_pnl_per_trade']:.6f}\n")
        f.write(f"Avg Winner:           {stats['avg_winner']:.6f}\n")
        f.write(f"Avg Loser:            {stats['avg_loser']:.6f}\n")
        f.write(f"Largest Winner:       {stats['largest_winner']:.6f}\n")
        f.write(f"Largest Loser:        {stats['largest_loser']:.6f}\n\n")

        f.write("HOLD TIME\n")
        f.write("-" * 40 + "\n")
        f.write(f"Avg Hold (hours):     {stats['avg_hold_hours']:.1f}\n")
        f.write(f"Median Hold (hours):  {stats['median_hold_hours']:.1f}\n")
        f.write(f"Avg Hold (bars):      {stats['avg_hold_bars']:.1f}\n\n")

        f.write("DIRECTION BREAKDOWN\n")
        f.write("-" * 40 + "\n")
        f.write(f"Long Trades:          {stats['long_trades']}\n")
        f.write(f"Short Trades:         {stats['short_trades']}\n")
        f.write(f"Long PnL:             {stats['long_pnl']:.6f}\n")
        f.write(f"Short PnL:            {stats['short_pnl']:.6f}\n\n")

        f.write("EXIT REASONS\n")
        f.write("-" * 40 + "\n")
        for reason, count in stats["exit_reasons"].items():
            f.write(f"  {reason}: {count}\n")

        f.write(f"\nPeriod: {stats['start_date']} to {stats['end_date']}\n")


def main(config_path: str = "config.yaml"):
    """Run the full pipeline."""
    # Load config
    cfg = load_config(config_path)

    # Setup logger
    logger = setup_logger(log_file=cfg["output"]["log_file"])
    logger.info("=" * 60)
    logger.info("FUTURES STATISTICAL ARBITRAGE PIPELINE")
    logger.info("=" * 60)

    # Create output directories
    for dir_key in ["raw_data_dir", "clean_data_dir"]:
        os.makedirs(cfg["data"][dir_key], exist_ok=True)
    os.makedirs(cfg["output"]["results_dir"], exist_ok=True)
    os.makedirs(cfg["output"]["plots_dir"], exist_ok=True)

    # ---- STEP 1: Data Ingestion ----
    logger.info("\n>>> STEP 1: Data Ingestion")
    fetcher = YFinanceFetcher()
    raw_data = fetcher.fetch_multiple(
        tickers=cfg["data"]["tickers"],
        interval=cfg["data"]["interval"],
        period=cfg["data"]["period"],
    )

    # Validate that we received data
    all_empty = all(df.empty for df in raw_data.values())
    if all_empty:
        logger.error(
            "Data fetch failed for all tickers. Check network connection "
            "and verify yfinance can reach Yahoo Finance servers."
        )
        sys.exit(1)

    # Detect gaps before alignment
    for ticker, df in raw_data.items():
        detect_gaps(df, ticker, max_gap_hours=cfg["cleaning"]["max_gap_hours"])

    # Align timestamps
    aligned_data = align_timestamps(raw_data)

    # Save raw data
    save_to_parquet(aligned_data, cfg["data"]["raw_data_dir"], prefix="raw")

    # ---- STEP 2: Data Cleaning ----
    logger.info("\n>>> STEP 2: Data Cleaning")
    clean_data, cleaning_stats = clean_multiple(
        aligned_data,
        spike_threshold=cfg["cleaning"]["spike_threshold"],
        min_volume=cfg["cleaning"]["min_volume"],
        ffill_limit=cfg["cleaning"]["forward_fill_limit"],
    )

    # Re-align after cleaning (some bars may have been removed)
    clean_data = align_timestamps(clean_data)
    save_to_parquet(clean_data, cfg["data"]["clean_data_dir"], prefix="clean")

    # ---- STEP 3: Feature Engineering ----
    logger.info("\n>>> STEP 3: Feature Engineering")
    features = build_feature_matrix(
        clean_data,
        tickers=cfg["data"]["tickers"],
        spread_type=cfg["features"]["spread_type"],
        zscore_window=cfg["features"]["zscore_window"],
        ou_window=cfg["features"]["ou_halflife_window"],
        vol_window=cfg["features"]["volatility_window"],
        volume_ratio_window=cfg["features"]["volume_ratio_window"],
    )

    # Drop rows without complete features (warmup period)
    features_complete = features.dropna(subset=["zscore"]).copy()
    logger.info(
        f"Feature matrix after warmup: {len(features_complete)} bars "
        f"(dropped {len(features) - len(features_complete)} warmup bars)"
    )

    # ---- STEP 4: Signal Generation ----
    logger.info("\n>>> STEP 4: Signal Generation")
    signals = generate_signals(
        features_complete,
        entry_z=cfg["strategy"]["entry_z"],
        exit_z=cfg["strategy"]["exit_z"],
        stop_loss_z=cfg["strategy"]["stop_loss_z"],
        max_hold_bars=cfg["strategy"]["max_hold_bars"],
        use_halflife_filter=cfg["strategy"].get("use_halflife_filter", False),
        use_volatility_filter=cfg["strategy"].get("use_volatility_filter", False),
        vol_percentile_cap=cfg["strategy"].get("vol_percentile_cap", 50.0),
    )

    # ---- STEP 5: Backtesting ----
    logger.info("\n>>> STEP 5: Backtesting")
    trades, equity = run_backtest(
        features_complete,
        signals,
        trade_cost_bps=cfg["strategy"]["trade_cost_bps"],
        position_size=cfg["strategy"]["position_size"],
    )

    # ---- STEP 6: Output ----
    logger.info("\n>>> STEP 6: Output")

    # Compute stats
    stats = compute_statistics(trades, equity)

    # Save trade log
    save_trade_log(trades, cfg["output"]["trade_log"])
    logger.info(f"Trade log saved -> {cfg['output']['trade_log']}")

    # Save summary
    save_summary(stats, cfg["output"]["summary_file"])
    logger.info(f"Summary saved -> {cfg['output']['summary_file']}")

    # Generate plots
    generate_all_plots(
        features_complete, signals, equity, trades, cfg["output"]["plots_dir"]
    )

    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)

    return stats, trades, equity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Futures Stat-Arb Pipeline")
    parser.add_argument(
        "--config", type=str, default="config.yaml", help="Path to config file"
    )
    args = parser.parse_args()
    main(args.config)
