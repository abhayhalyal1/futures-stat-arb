"""
Cleaning layer for raw futures data.

Handles spike detection (using MAD, not std), zero-volume bars,
forward-filling small gaps, and logging everything that gets
removed or changed. Nothing is dropped silently.
"""

import logging
from typing import Dict, Tuple

import pandas as pd
import numpy as np

logger = logging.getLogger("futures_stat_arb")


def detect_spikes(
    df: pd.DataFrame, threshold: float = 4.0
) -> pd.Series:
    """
    Detect price spikes using z-score on log returns.

    A spike is defined as a bar whose absolute log return exceeds
    `threshold` standard deviations from the rolling mean return.
    Uses a robust estimator (median absolute deviation) rather than
    standard deviation to avoid masking by the spikes themselves.

    Args:
        df: DataFrame with 'close' column.
        threshold: MAD-based z-score threshold for spike detection.

    Returns:
        Boolean Series where True indicates a spike.
    """
    log_returns = np.log(df["close"] / df["close"].shift(1))

    # Use MAD (median absolute deviation) - more robust than std
    median_ret = log_returns.rolling(window=50, min_periods=10).median()
    mad = (log_returns - median_ret).abs().rolling(window=50, min_periods=10).median()

    # Convert MAD to pseudo-sigma (MAD * 1.4826 ≈ sigma for normal dist)
    robust_sigma = mad * 1.4826

    z_scores = (log_returns - median_ret) / robust_sigma.replace(0, np.nan)

    spikes = z_scores.abs() > threshold
    # Don't flag NaNs as spikes
    spikes = spikes.fillna(False)

    return spikes


def filter_low_volume(
    df: pd.DataFrame, min_volume: int = 1
) -> pd.Series:
    """
    Flag bars with volume below threshold.

    Args:
        df: DataFrame with 'volume' column.
        min_volume: Minimum acceptable volume.

    Returns:
        Boolean Series where True indicates low/zero volume.
    """
    if "volume" not in df.columns:
        return pd.Series(False, index=df.index)

    return df["volume"] < min_volume


def forward_fill_gaps(
    df: pd.DataFrame, limit: int = 2
) -> Tuple[pd.DataFrame, int]:
    """
    Forward-fill small gaps in OHLCV data.

    Only fills gaps up to `limit` consecutive bars. Larger gaps are
    left as NaN to be handled by downstream alignment.

    Args:
        df: DataFrame with OHLCV columns.
        limit: Maximum consecutive NaN bars to fill.

    Returns:
        Tuple of (filled DataFrame, number of bars filled).
    """
    null_before = df.isnull().sum().sum()
    df_filled = df.ffill(limit=limit)
    null_after = df_filled.isnull().sum().sum()
    n_filled = null_before - null_after

    return df_filled, n_filled


def clean_single(
    df: pd.DataFrame,
    ticker: str,
    spike_threshold: float = 4.0,
    min_volume: int = 1,
    ffill_limit: int = 2,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Apply full cleaning pipeline to a single ticker.

    Steps:
        1. Forward-fill small gaps
        2. Detect and remove price spikes
        3. Filter zero-volume bars
        4. Drop any remaining NaN rows
        5. Log all actions taken

    Args:
        df: Raw DataFrame for one ticker.
        ticker: Ticker name for logging.
        spike_threshold: Z-score threshold for spike detection.
        min_volume: Minimum volume threshold.
        ffill_limit: Max consecutive bars to forward-fill.

    Returns:
        Tuple of (cleaned DataFrame, cleaning stats dict).
    """
    stats = {
        "ticker": ticker,
        "raw_bars": len(df),
        "spikes_removed": 0,
        "low_volume_removed": 0,
        "bars_forward_filled": 0,
        "nans_dropped": 0,
        "clean_bars": 0,
    }

    logger.info(f"Cleaning {ticker}: {len(df)} raw bars")

    if df.empty:
        logger.warning(f"  {ticker}: empty DataFrame, nothing to clean")
        return df, stats

    df_clean = df.copy()

    # Step 1: Forward-fill small gaps
    df_clean, n_filled = forward_fill_gaps(df_clean, limit=ffill_limit)
    stats["bars_forward_filled"] = n_filled
    if n_filled > 0:
        logger.info(f"  {ticker}: forward-filled {n_filled} null values")

    # Step 2: Detect and remove spikes
    spikes = detect_spikes(df_clean, threshold=spike_threshold)
    n_spikes = spikes.sum()
    if n_spikes > 0:
        spike_times = df_clean.index[spikes].tolist()
        logger.warning(
            f"  {ticker}: removing {n_spikes} price spikes at: "
            f"{[str(t) for t in spike_times[:5]]}"
            f"{'...' if n_spikes > 5 else ''}"
        )
        df_clean = df_clean[~spikes]
    stats["spikes_removed"] = int(n_spikes)

    # Step 3: Filter low/zero volume bars
    low_vol = filter_low_volume(df_clean, min_volume=min_volume)
    n_low_vol = low_vol.sum()
    if n_low_vol > 0:
        logger.info(f"  {ticker}: removing {n_low_vol} low-volume bars")
        df_clean = df_clean[~low_vol]
    stats["low_volume_removed"] = int(n_low_vol)

    # Step 4: Drop remaining NaNs
    n_before = len(df_clean)
    df_clean = df_clean.dropna(subset=["close"])
    n_dropped = n_before - len(df_clean)
    stats["nans_dropped"] = n_dropped
    if n_dropped > 0:
        logger.info(f"  {ticker}: dropped {n_dropped} remaining NaN rows")

    stats["clean_bars"] = len(df_clean)
    logger.info(
        f"  {ticker}: cleaning complete - "
        f"{stats['raw_bars']} -> {stats['clean_bars']} bars "
        f"({stats['raw_bars'] - stats['clean_bars']} removed)"
    )

    return df_clean, stats


def clean_multiple(
    data: Dict[str, pd.DataFrame],
    spike_threshold: float = 4.0,
    min_volume: int = 1,
    ffill_limit: int = 2,
) -> Tuple[Dict[str, pd.DataFrame], list]:
    """
    Clean all tickers and return aligned clean data.

    Args:
        data: Dict mapping ticker -> raw DataFrame.
        spike_threshold: Z-score threshold for spikes.
        min_volume: Minimum volume.
        ffill_limit: Forward-fill limit.

    Returns:
        Tuple of (dict of clean DataFrames, list of stats dicts).
    """
    all_stats = []
    clean_data = {}

    for ticker, df in data.items():
        df_clean, stats = clean_single(
            df, ticker, spike_threshold, min_volume, ffill_limit
        )
        clean_data[ticker] = df_clean
        all_stats.append(stats)

    return clean_data, all_stats
