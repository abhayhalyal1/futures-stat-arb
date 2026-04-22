"""
Signal generation for the mean-reversion strategy.

Generates trading signals from the z-score of the ES/NQ spread.
Long when z < -entry_z, short when z > +entry_z, exit at mean
reversion, stop-loss, or time stop.

Uses an explicit event loop (not vectorised) to avoid lookahead bias
and handle state-dependent logic cleanly.
"""

import logging
from enum import IntEnum
from typing import Optional

import pandas as pd
import numpy as np

logger = logging.getLogger("futures_stat_arb")


class Position(IntEnum):
    """Position state."""
    FLAT = 0
    LONG = 1   # long spread (long ES, short NQ)
    SHORT = -1  # short spread (short ES, long NQ)


def generate_signals(
    features: pd.DataFrame,
    entry_z: float = 2.0,
    exit_z: float = 0.0,
    stop_loss_z: float = 3.5,
    max_hold_bars: int = 8,
    use_halflife_filter: bool = True,
    use_volatility_filter: bool = False,
    vol_percentile_cap: float = 50.0,
) -> pd.DataFrame:
    """
    Generate trading signals from the feature matrix.

    This is implemented as an explicit event loop, not a vectorised
    operation. Reasons:
        1. State-dependent logic (can't enter if already in a position)
           is error-prone to vectorise correctly
        2. An event loop makes lookahead bias structurally impossible
        3. It mirrors how a real execution system would work

    Args:
        features: DataFrame with at least 'zscore' column.
        entry_z: Z-score threshold for entry.
        exit_z: Z-score level for mean-reversion exit.
        stop_loss_z: Z-score level for stop-loss.
        max_hold_bars: Maximum bars to hold before forced exit.
        use_halflife_filter: If True, only enter when OU half-life
            is below max_hold_bars.
        use_volatility_filter: If True, only enter when spread
            volatility is below its rolling percentile cap. The idea
            is that low-vol environments are more conducive to
            mean-reversion because deviations are more likely to be
            temporary rather than the start of a breakout.
        vol_percentile_cap: Percentile threshold for the volatility
            filter (e.g. 50 means only trade when vol is below its
            historical median).

    Returns:
        DataFrame with columns: signal, position, entry_bar, exit_reason.
    """
    logger.info("=" * 60)
    logger.info("Generating signals")
    logger.info(
        f"  Parameters: entry_z={entry_z}, exit_z={exit_z}, "
        f"stop_loss_z={stop_loss_z}, max_hold={max_hold_bars}, "
        f"halflife_filter={use_halflife_filter}, "
        f"vol_filter={use_volatility_filter}"
    )
    logger.info("=" * 60)

    n = len(features)
    zscore = features["zscore"].values

    # Get half-life values if we're using the filter
    has_halflife = "ou_halflife" in features.columns
    if use_halflife_filter and has_halflife:
        halflife = features["ou_halflife"].values
        logger.info(f"  OU half-life filter active (threshold={max_hold_bars} bars)")
    elif use_halflife_filter and not has_halflife:
        logger.warning("  Half-life filter requested but ou_halflife column missing, skipping filter")
        use_halflife_filter = False

    # Get volatility values and compute threshold if using vol filter
    has_vol = "spread_vol" in features.columns
    if use_volatility_filter and has_vol:
        spread_vol = features["spread_vol"].values
        # compute the percentile threshold from the data we have so far
        # using an expanding window so we only use past data at each point
        vol_threshold = features["spread_vol"].expanding(min_periods=50).quantile(
            vol_percentile_cap / 100.0
        ).values
        logger.info(f"  Volatility filter active (cap={vol_percentile_cap}th percentile)")
    elif use_volatility_filter and not has_vol:
        logger.warning("  Vol filter requested but spread_vol column missing, skipping filter")
        use_volatility_filter = False

    # Output arrays
    signals = np.zeros(n, dtype=int)       # 1=enter long, -1=enter short, 0=hold/flat
    positions = np.zeros(n, dtype=int)     # current position state
    exit_reasons = [""] * n

    # Track how many entries each filter blocked
    hl_filtered_count = 0
    vol_filtered_count = 0

    # State variables
    current_pos = Position.FLAT
    bars_held = 0
    entry_idx: Optional[int] = None

    for i in range(n):
        z = zscore[i]

        # Skip if z-score is NaN (warmup period)
        if np.isnan(z):
            positions[i] = int(current_pos)
            continue

        # --- Exit logic (check before entry) ---
        if current_pos != Position.FLAT:
            bars_held += 1
            should_exit = False
            reason = ""

            # Mean-reversion exit: z-score crossed back to exit level
            if current_pos == Position.LONG and z >= exit_z:
                should_exit = True
                reason = "mean_reversion"
            elif current_pos == Position.SHORT and z <= exit_z:
                should_exit = True
                reason = "mean_reversion"

            # Stop-loss: spread moved further against us
            if current_pos == Position.LONG and z < -stop_loss_z:
                should_exit = True
                reason = "stop_loss"
            elif current_pos == Position.SHORT and z > stop_loss_z:
                should_exit = True
                reason = "stop_loss"

            # Time stop: held too long
            if bars_held >= max_hold_bars:
                should_exit = True
                reason = "time_stop" if reason == "" else reason

            if should_exit:
                signals[i] = -int(current_pos)  # reverse to exit
                exit_reasons[i] = reason
                current_pos = Position.FLAT
                bars_held = 0
                entry_idx = None
                positions[i] = int(current_pos)
                continue

        # --- Entry logic ---
        if current_pos == Position.FLAT:
            # Check z-score threshold
            z_triggers_entry = (z < -entry_z) or (z > entry_z)

            if z_triggers_entry:
                # Check OU half-life filter
                if use_halflife_filter:
                    hl = halflife[i]
                    if np.isnan(hl) or hl > max_hold_bars:
                        hl_filtered_count += 1
                        positions[i] = int(current_pos)
                        continue

                # Check volatility filter: only trade in low-vol environments
                # where z-score deviations are more likely to revert cleanly
                if use_volatility_filter:
                    sv = spread_vol[i]
                    vt = vol_threshold[i]
                    if np.isnan(sv) or np.isnan(vt) or sv > vt:
                        vol_filtered_count += 1
                        positions[i] = int(current_pos)
                        continue

                if z < -entry_z:
                    # Spread is abnormally low -> go long spread
                    signals[i] = 1
                    current_pos = Position.LONG
                    bars_held = 0
                    entry_idx = i
                elif z > entry_z:
                    # Spread is abnormally high -> go short spread
                    signals[i] = -1
                    current_pos = Position.SHORT
                    bars_held = 0
                    entry_idx = i

        positions[i] = int(current_pos)

    # Build output
    signal_df = pd.DataFrame(
        {
            "signal": signals,
            "position": positions,
            "exit_reason": exit_reasons,
        },
        index=features.index,
    )

    # Log signal summary
    n_entries = (signals != 0).sum()
    n_long = (signals == 1).sum()
    n_short = (signals == -1).sum()

    exit_reason_counts = pd.Series(exit_reasons).value_counts()
    exit_reason_counts = exit_reason_counts[exit_reason_counts.index != ""]

    logger.info(f"Signals generated: {n_entries} total events")
    logger.info(f"  Long entries: {n_long}, Short entries: {n_short}")
    if use_halflife_filter:
        logger.info(f"  Entries blocked by half-life filter: {hl_filtered_count}")
    if use_volatility_filter:
        logger.info(f"  Entries blocked by volatility filter: {vol_filtered_count}")
    if not exit_reason_counts.empty:
        logger.info(f"  Exit reasons: {exit_reason_counts.to_dict()}")

    return signal_df
