"""
Data ingestion for futures market data.

Uses yfinance by default but the interface is abstract so you can
plug in a different source without changing anything downstream.
"""

import os
import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import pandas as pd
import numpy as np
import yfinance as yf

logger = logging.getLogger("futures_stat_arb")


class BaseFetcher(ABC):
    """
    Abstract base class for data fetchers.
    Subclass this and implement fetch_single() for a new data source.
    """

    @abstractmethod
    def fetch_single(
        self, ticker: str, interval: str, period: str
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data for a single ticker.

        Args:
            ticker: Instrument identifier.
            interval: Bar frequency (e.g. '1h', '5m').
            period: Lookback period (e.g. '2y', '60d').

        Returns:
            DataFrame with columns [open, high, low, close, volume]
            and a timezone-aware DatetimeIndex.
        """
        pass

    def fetch_multiple(
        self, tickers: List[str], interval: str, period: str
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for multiple tickers.

        Args:
            tickers: List of instrument identifiers.
            interval: Bar frequency.
            period: Lookback period.

        Returns:
            Dict mapping ticker -> DataFrame.
        """
        data = {}
        for ticker in tickers:
            logger.info(f"Fetching {ticker} | interval={interval} | period={period}")
            df = self.fetch_single(ticker, interval, period)
            if df.empty:
                logger.warning(f"No data returned for {ticker}")
            else:
                logger.info(
                    f"  {ticker}: {len(df)} bars from {df.index[0]} to {df.index[-1]}"
                )
            data[ticker] = df
        return data


class YFinanceFetcher(BaseFetcher):
    """
    yfinance implementation. Note that yfinance only gives you the
    continuous front-month contract (no individual expiries), volume
    can be unreliable, and there are sometimes random gaps.
    """

    def fetch_single(
        self, ticker: str, interval: str, period: str
    ) -> pd.DataFrame:
        """Fetch OHLCV data from yfinance."""
        try:
            yf_ticker = yf.Ticker(ticker)
            df = yf_ticker.history(period=period, interval=interval)

            if df.empty:
                logger.warning(f"yfinance returned empty DataFrame for {ticker}")
                return pd.DataFrame()

            # Standardise column names to lowercase
            df.columns = [c.lower().replace(" ", "_") for c in df.columns]

            # Keep only OHLCV columns
            expected_cols = ["open", "high", "low", "close", "volume"]
            available_cols = [c for c in expected_cols if c in df.columns]
            df = df[available_cols]

            # Drop any rows where all OHLCV are NaN
            df = df.dropna(how="all")

            # Log basic quality metrics
            total_bars = len(df)
            null_counts = df.isnull().sum()
            if null_counts.any():
                logger.warning(
                    f"  {ticker} null counts: {null_counts.to_dict()}"
                )

            logger.info(f"  {ticker}: fetched {total_bars} raw bars")
            return df

        except Exception as e:
            logger.error(f"Failed to fetch {ticker}: {e}")
            return pd.DataFrame()


# --- Contract roll stub ---
# yfinance provides continuous front-month data only, so proper roll
# adjustment is not possible. This stub documents what the interface
# would look like with a proper data source.


def apply_roll_adjustment(
    df: pd.DataFrame,
    roll_dates: Optional[pd.DatetimeIndex] = None,
    method: str = "panama_canal",
) -> pd.DataFrame:
    """
    Apply contract roll adjustment to futures price series.

    This is a STUB - yfinance does not provide individual contract data
    needed for proper roll adjustment. With a production data source
    (e.g. Databento, CME DataMine), this function would:

    1. Identify roll dates (typically 1-2 days before expiry, or based
       on volume crossover between front and second month).
    2. Compute the price gap at each roll.
    3. Apply backward adjustment:
       - Panama Canal method: subtract cumulative price gaps from
         historical prices to create a smooth continuous series.
       - Ratio method: multiply historical prices by cumulative
         adjustment ratios (preserves percentage returns).

    The Panama Canal method is standard for absolute-return strategies;
    the ratio method is preferred when percentage returns matter.

    Args:
        df: Raw price DataFrame with individual contract identifiers.
        roll_dates: Explicit roll dates (if None, infer from volume).
        method: 'panama_canal' or 'ratio'.

    Returns:
        Roll-adjusted continuous DataFrame.
    """
    logger.warning(
        "Roll adjustment stub called - yfinance data is pre-adjusted. "
        "No action taken. See docstring for production implementation."
    )
    return df


def align_timestamps(
    data: Dict[str, pd.DataFrame],
) -> Dict[str, pd.DataFrame]:
    """
    Align multiple DataFrames to common timestamps.

    Uses inner join to keep only bars where ALL tickers have data.
    Logs the number of bars dropped per ticker.

    Args:
        data: Dict mapping ticker -> DataFrame.

    Returns:
        Dict with aligned DataFrames.
    """
    if len(data) < 2:
        return data

    tickers = list(data.keys())
    common_idx = data[tickers[0]].index
    for ticker in tickers[1:]:
        common_idx = common_idx.intersection(data[ticker].index)

    logger.info(f"Aligning {len(tickers)} tickers to {len(common_idx)} common bars")

    aligned = {}
    for ticker, df in data.items():
        n_before = len(df)
        aligned[ticker] = df.loc[common_idx].copy()
        n_dropped = n_before - len(aligned[ticker])
        if n_dropped > 0:
            logger.info(f"  {ticker}: dropped {n_dropped} bars in alignment")

    return aligned


def save_to_parquet(
    data: Dict[str, pd.DataFrame], output_dir: str, prefix: str = "raw"
) -> None:
    """
    Save DataFrames to Parquet files.

    Args:
        data: Dict mapping ticker -> DataFrame.
        output_dir: Directory to save files.
        prefix: Filename prefix (e.g. 'raw', 'clean').
    """
    os.makedirs(output_dir, exist_ok=True)
    for ticker, df in data.items():
        safe_name = ticker.replace("=", "").replace("/", "_")
        path = os.path.join(output_dir, f"{prefix}_{safe_name}.parquet")
        df.to_parquet(path, engine="pyarrow")
        logger.info(f"Saved {ticker} -> {path} ({len(df)} rows)")


def detect_gaps(df: pd.DataFrame, ticker: str, max_gap_hours: float = 16) -> pd.DataFrame:
    """
    Detect and log temporal gaps in the data.

    Gaps larger than max_gap_hours are flagged as potential data quality
    issues (as opposed to expected overnight/weekend gaps).

    Args:
        df: Price DataFrame with DatetimeIndex.
        ticker: Ticker name for logging.
        max_gap_hours: Threshold for flagging unexpected gaps.

    Returns:
        DataFrame of detected gaps with columns [start, end, hours, expected].
    """
    if df.empty or len(df) < 2:
        return pd.DataFrame()

    time_diffs = pd.Series(df.index[1:] - df.index[:-1])
    median_diff = time_diffs.median()

    gaps = []
    for i, diff in enumerate(time_diffs):
        hours = diff.total_seconds() / 3600
        if hours > median_diff.total_seconds() / 3600 * 1.5:
            # Check if gap is an expected overnight/weekend gap
            start = df.index[i]
            end = df.index[i + 1]
            is_weekend = start.dayofweek >= 4  # Friday or later
            is_overnight = (
                start.hour >= 16 and end.hour <= 10 and not is_weekend
            )
            expected = is_weekend or is_overnight

            gaps.append(
                {
                    "start": start,
                    "end": end,
                    "hours": round(hours, 1),
                    "expected": expected,
                }
            )

            if not expected and hours > max_gap_hours:
                logger.warning(
                    f"  {ticker}: UNEXPECTED gap of {hours:.1f}h "
                    f"from {start} to {end}"
                )

    gaps_df = pd.DataFrame(gaps)
    if not gaps_df.empty:
        unexpected = gaps_df[~gaps_df["expected"]]
        logger.info(
            f"  {ticker}: {len(gaps)} total gaps, "
            f"{len(unexpected)} unexpected"
        )

    return gaps_df
