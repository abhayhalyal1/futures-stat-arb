"""
Event-driven backtest engine.

Processes signals bar-by-bar, tracks positions, applies transaction
costs per leg, and produces a complete trade log. Uses an event loop
rather than vectorised PnL to match how a real system would work
and to avoid any lookahead bias.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Dict

import pandas as pd
import numpy as np

logger = logging.getLogger("futures_stat_arb")


@dataclass
class Trade:
    """Record of a single completed trade."""
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    direction: int           # 1 = long spread, -1 = short spread
    entry_spread: float
    exit_spread: float
    entry_zscore: float
    exit_zscore: float
    gross_pnl: float
    cost: float
    net_pnl: float
    hold_bars: int
    hold_hours: float
    exit_reason: str


@dataclass
class BacktestState:
    """Mutable state during backtest execution."""
    position: int = 0
    entry_time: Optional[pd.Timestamp] = None
    entry_spread: float = 0.0
    entry_zscore: float = 0.0
    bars_held: int = 0


def run_backtest(
    features: pd.DataFrame,
    signals: pd.DataFrame,
    trade_cost_bps: float = 2.0,
    position_size: float = 1.0,
) -> tuple:
    """
    Execute the backtest using pre-generated signals.

    Processes the signal DataFrame bar-by-bar, tracking positions
    and computing PnL on the spread.

    PnL calculation:
        gross_pnl = direction * (exit_spread - entry_spread) * position_size
        cost = 2 * trade_cost_bps / 10000 * 2  (two legs, entry + exit)
        net_pnl = gross_pnl - cost

    Args:
        features: Feature matrix with 'spread', 'zscore' columns.
        signals: Signal DataFrame with 'signal', 'exit_reason' columns.
        trade_cost_bps: Transaction cost per leg in basis points.
        position_size: Notional position multiplier.

    Returns:
        Tuple of (list of Trade objects, equity curve Series).
    """
    logger.info("=" * 60)
    logger.info("Running backtest")
    logger.info(f"  Cost: {trade_cost_bps} bps/leg | Position size: {position_size}")
    logger.info("=" * 60)

    trades: List[Trade] = []
    state = BacktestState()

    spread = features["spread"].values
    zscore = features["zscore"].values
    sig = signals["signal"].values
    exit_reasons = signals["exit_reason"].values
    timestamps = features.index

    # Track equity curve
    equity = np.zeros(len(features))
    cumulative_pnl = 0.0

    # Per-trade cost: entry + exit, two legs each
    # Cost is applied as a fraction of position size
    round_trip_cost = 2 * (trade_cost_bps / 10000) * 2 * position_size

    for i in range(len(features)):
        s = sig[i]
        z = zscore[i]
        sp = spread[i]

        if np.isnan(sp) or np.isnan(z):
            equity[i] = cumulative_pnl
            continue

        # Check for exit signal
        if state.position != 0 and exit_reasons[i] != "":
            # Close position
            gross = state.position * (sp - state.entry_spread) * position_size
            net = gross - round_trip_cost

            hold_bars = state.bars_held + 1
            hold_hours = 0.0
            if state.entry_time is not None:
                td = timestamps[i] - state.entry_time
                hold_hours = td.total_seconds() / 3600

            trade = Trade(
                entry_time=state.entry_time,
                exit_time=timestamps[i],
                direction=state.position,
                entry_spread=state.entry_spread,
                exit_spread=sp,
                entry_zscore=state.entry_zscore,
                exit_zscore=z,
                gross_pnl=gross,
                cost=round_trip_cost,
                net_pnl=net,
                hold_bars=hold_bars,
                hold_hours=round(hold_hours, 1),
                exit_reason=exit_reasons[i],
            )
            trades.append(trade)
            cumulative_pnl += net

            # Reset state
            state = BacktestState()

        # Check for entry signal
        elif state.position == 0 and s != 0:
            state.position = s
            state.entry_time = timestamps[i]
            state.entry_spread = sp
            state.entry_zscore = z
            state.bars_held = 0

        # Increment hold counter
        if state.position != 0:
            state.bars_held += 1

        equity[i] = cumulative_pnl

    equity_series = pd.Series(equity, index=features.index, name="equity")

    logger.info(f"Backtest complete: {len(trades)} trades executed")

    return trades, equity_series


def compute_statistics(
    trades: List[Trade],
    equity: pd.Series,
) -> Dict:
    """
    Compute comprehensive backtest statistics.

    Args:
        trades: List of completed Trade objects.
        equity: Equity curve Series.

    Returns:
        Dict of performance statistics.
    """
    if not trades:
        logger.warning("No trades to compute statistics on")
        return {"error": "no trades"}

    pnls = np.array([t.net_pnl for t in trades])
    gross_pnls = np.array([t.gross_pnl for t in trades])
    hold_hours = np.array([t.hold_hours for t in trades])
    hold_bars = np.array([t.hold_bars for t in trades])

    # Basic stats
    total_pnl = pnls.sum()
    n_trades = len(trades)
    n_winners = (pnls > 0).sum()
    n_losers = (pnls < 0).sum()
    win_rate = n_winners / n_trades if n_trades > 0 else 0

    avg_win = pnls[pnls > 0].mean() if n_winners > 0 else 0
    avg_loss = pnls[pnls < 0].mean() if n_losers > 0 else 0
    profit_factor = (
        abs(pnls[pnls > 0].sum() / pnls[pnls < 0].sum())
        if n_losers > 0 and pnls[pnls < 0].sum() != 0
        else np.inf
    )

    # Sharpe ratio (annualised)
    # Assuming ~252 trading days, ~6.5 trading hours/day
    # With hourly bars that's ~1638 bars/year
    bars_per_year = 1638
    if pnls.std() > 0:
        sharpe = (pnls.mean() / pnls.std()) * np.sqrt(bars_per_year / np.mean(hold_bars))
    else:
        sharpe = 0.0

    # Max drawdown
    equity_vals = equity.values
    running_max = np.maximum.accumulate(equity_vals)
    drawdowns = equity_vals - running_max
    max_dd = drawdowns.min()

    # Hold time stats
    avg_hold_hours = hold_hours.mean()
    median_hold_hours = np.median(hold_hours)

    # Exit reason breakdown
    exit_reasons = [t.exit_reason for t in trades]
    reason_counts = pd.Series(exit_reasons).value_counts().to_dict()

    # Long vs short breakdown
    long_trades = [t for t in trades if t.direction == 1]
    short_trades = [t for t in trades if t.direction == -1]
    long_pnl = sum(t.net_pnl for t in long_trades)
    short_pnl = sum(t.net_pnl for t in short_trades)

    stats = {
        "total_trades": n_trades,
        "total_pnl": round(total_pnl, 6),
        "total_gross_pnl": round(gross_pnls.sum(), 6),
        "total_costs": round((gross_pnls.sum() - total_pnl), 6),
        "win_rate": round(win_rate, 4),
        "profit_factor": round(profit_factor, 3),
        "avg_pnl_per_trade": round(pnls.mean(), 6),
        "avg_winner": round(avg_win, 6),
        "avg_loser": round(avg_loss, 6),
        "largest_winner": round(pnls.max(), 6),
        "largest_loser": round(pnls.min(), 6),
        "annualised_sharpe": round(sharpe, 3),
        "max_drawdown": round(max_dd, 6),
        "avg_hold_hours": round(avg_hold_hours, 1),
        "median_hold_hours": round(median_hold_hours, 1),
        "avg_hold_bars": round(hold_bars.mean(), 1),
        "long_trades": len(long_trades),
        "short_trades": len(short_trades),
        "long_pnl": round(long_pnl, 6),
        "short_pnl": round(short_pnl, 6),
        "exit_reasons": reason_counts,
        "start_date": str(equity.index[0]),
        "end_date": str(equity.index[-1]),
    }

    # Log summary
    logger.info("=" * 60)
    logger.info("BACKTEST RESULTS")
    logger.info("=" * 60)
    for key, val in stats.items():
        if key != "exit_reasons":
            logger.info(f"  {key}: {val}")
    logger.info(f"  exit_reasons: {reason_counts}")

    return stats
