"""
Feature engineering for the futures spread.

Computes features on the ES/NQ spread for the mean-reversion strategy.
We use log(ES/NQ) as the spread because ES and NQ have very different
price levels (~5400 vs ~19000), so a raw difference would be meaningless.

Features: spread, rolling z-score, OU half-life, spread volatility,
and volume ratio.
"""

import logging
from typing import Dict

import pandas as pd
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

logger = logging.getLogger("futures_stat_arb")


def compute_spread(
    data: Dict[str, pd.DataFrame],
    tickers: list,
    spread_type: str = "log_ratio",
) -> pd.Series:
    """
    Compute the spread between two futures contracts.

    Args:
        data: Dict mapping ticker -> clean DataFrame.
        tickers: List of two ticker names [numerator, denominator].
        spread_type: 'log_ratio' or 'raw_diff'.

    Returns:
        Series of spread values.
    """
    t1, t2 = tickers[0], tickers[1]

    if spread_type == "log_ratio":
        spread = np.log(data[t1]["close"] / data[t2]["close"])
        logger.info(
            f"Computed log ratio spread: log({t1}/{t2}) | "
            f"mean={spread.mean():.6f}, std={spread.std():.6f}"
        )
    elif spread_type == "raw_diff":
        spread = data[t1]["close"] - data[t2]["close"]
        logger.info(
            f"Computed raw spread: {t1} - {t2} | "
            f"mean={spread.mean():.2f}, std={spread.std():.2f}"
        )
    else:
        raise ValueError(f"Unknown spread_type: {spread_type}")

    spread.name = "spread"
    return spread


def compute_zscore(spread: pd.Series, window: int = 48) -> pd.Series:
    """
    Compute rolling z-score of the spread.

    z = (spread - rolling_mean) / rolling_std

    Args:
        spread: Spread series.
        window: Rolling window size in bars.

    Returns:
        Series of z-scores.
    """
    rolling_mean = spread.rolling(window=window, min_periods=window // 2).mean()
    rolling_std = spread.rolling(window=window, min_periods=window // 2).std()

    # Avoid division by zero
    zscore = (spread - rolling_mean) / rolling_std.replace(0, np.nan)
    zscore.name = "zscore"

    logger.info(
        f"Z-score (window={window}): "
        f"mean={zscore.mean():.4f}, std={zscore.std():.4f}, "
        f"max={zscore.max():.2f}, min={zscore.min():.2f}"
    )

    return zscore


def estimate_ou_halflife(spread: pd.Series, window: int = 120) -> pd.Series:
    """
    Estimate the Ornstein-Uhlenbeck half-life on a rolling basis.

    The OU process is: dS = theta * (mu - S) * dt + sigma * dW
    Half-life = -log(2) / log(1 + theta)

    Estimation via AR(1) regression:
        delta_S = alpha + beta * S_lag + epsilon
        theta = beta (should be negative for mean reversion)
        half_life = -log(2) / log(1 + beta)

    If beta >= 0, the spread is not mean-reverting in that window,
    and we set half-life to NaN.

    Args:
        spread: Spread series.
        window: Rolling window for estimation.

    Returns:
        Series of estimated half-lives in number of bars.
    """
    halflife = pd.Series(np.nan, index=spread.index, name="ou_halflife")

    spread_vals = spread.values
    for i in range(window, len(spread_vals)):
        y = np.diff(spread_vals[i - window : i])
        x = spread_vals[i - window : i - 1]

        if len(y) == 0 or len(x) == 0:
            continue

        x_const = add_constant(x)
        try:
            model = OLS(y, x_const).fit()
            beta = model.params[1]

            if beta < 0:
                hl = -np.log(2) / np.log(1 + beta)
                # Sanity check: half-life should be positive and reasonable
                if 0 < hl < window * 2:
                    halflife.iloc[i] = hl
        except Exception:
            continue

    valid = halflife.dropna()
    if len(valid) > 0:
        logger.info(
            f"OU half-life (window={window}): "
            f"median={valid.median():.1f} bars, "
            f"mean={valid.mean():.1f} bars, "
            f"coverage={len(valid)/len(spread)*100:.1f}%"
        )
    else:
        logger.warning("OU half-life: no valid estimates produced")

    return halflife


def compute_spread_volatility(
    spread: pd.Series, window: int = 24
) -> pd.Series:
    """
    Compute rolling volatility of spread changes.

    Uses standard deviation of spread first-differences, which measures
    how noisy the spread is - important for position sizing and
    threshold calibration.

    Args:
        spread: Spread series.
        window: Rolling window in bars.

    Returns:
        Series of rolling volatility values.
    """
    spread_changes = spread.diff()
    vol = spread_changes.rolling(window=window, min_periods=window // 2).std()
    vol.name = "spread_vol"

    logger.info(
        f"Spread volatility (window={window}): "
        f"mean={vol.mean():.6f}, current={vol.iloc[-1]:.6f}"
    )

    return vol


def compute_volume_ratio(
    data: Dict[str, pd.DataFrame], tickers: list, window: int = 24
) -> pd.Series:
    """
    Compute rolling volume ratio between the two contracts.

    Volume ratio can signal changes in relative liquidity or
    positioning shifts. Extreme ratios may indicate contract-specific
    events (roll periods, expiry effects).

    Args:
        data: Dict mapping ticker -> DataFrame.
        tickers: List of two ticker names.
        window: Rolling window.

    Returns:
        Series of rolling volume ratios.
    """
    t1, t2 = tickers[0], tickers[1]

    if "volume" not in data[t1].columns or "volume" not in data[t2].columns:
        logger.warning("Volume data missing - returning NaN series")
        return pd.Series(np.nan, index=data[t1].index, name="volume_ratio")

    ratio = data[t1]["volume"] / data[t2]["volume"].replace(0, np.nan)
    vol_ratio = ratio.rolling(window=window, min_periods=window // 2).mean()
    vol_ratio.name = "volume_ratio"

    logger.info(
        f"Volume ratio {t1}/{t2} (window={window}): "
        f"mean={vol_ratio.mean():.4f}"
    )

    return vol_ratio


def build_feature_matrix(
    data: Dict[str, pd.DataFrame],
    tickers: list,
    spread_type: str = "log_ratio",
    zscore_window: int = 48,
    ou_window: int = 120,
    vol_window: int = 24,
    volume_ratio_window: int = 24,
) -> pd.DataFrame:
    """
    Build the complete feature matrix for the strategy.

    Args:
        data: Dict of aligned, clean DataFrames.
        tickers: List of two ticker names.
        spread_type: Spread computation method.
        zscore_window: Z-score rolling window.
        ou_window: OU half-life rolling window.
        vol_window: Spread volatility rolling window.
        volume_ratio_window: Volume ratio rolling window.

    Returns:
        DataFrame with columns: spread, zscore, ou_halflife,
        spread_vol, volume_ratio, and close prices for both tickers.
    """
    logger.info("=" * 60)
    logger.info("Building feature matrix")
    logger.info("=" * 60)

    spread = compute_spread(data, tickers, spread_type)
    zscore = compute_zscore(spread, zscore_window)
    ou_hl = estimate_ou_halflife(spread, ou_window)
    vol = compute_spread_volatility(spread, vol_window)
    vol_ratio = compute_volume_ratio(data, tickers, volume_ratio_window)

    features = pd.DataFrame(
        {
            "spread": spread,
            "zscore": zscore,
            "ou_halflife": ou_hl,
            "spread_vol": vol,
            "volume_ratio": vol_ratio,
            f"close_{tickers[0].replace('=', '')}": data[tickers[0]]["close"],
            f"close_{tickers[1].replace('=', '')}": data[tickers[1]]["close"],
        }
    )

    # Report feature coverage
    n_total = len(features)
    n_complete = features.dropna().shape[0]
    logger.info(
        f"Feature matrix: {n_total} total rows, "
        f"{n_complete} complete rows ({n_complete/n_total*100:.1f}%)"
    )

    return features
