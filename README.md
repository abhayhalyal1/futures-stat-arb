# Futures Statistical Arbitrage Pipeline

Research pipeline for intraday stat arb on futures spreads. Pulls data, cleans it, builds mean-reversion features, generates signals, and backtests with transaction costs. Tested across four futures pairs.

The focus is on the pipeline itself (data handling, cleaning, logging, cost-aware backtesting) and on using the OU half-life to systematically identify which pairs are suitable for short-hold mean-reversion.

## What it does

Trades the spread between two correlated futures contracts. The log price ratio between them tends to mean-revert, so the strategy enters when the spread deviates far enough from its rolling mean and exits when it comes back. An OU half-life filter ensures we only trade when the spread is actually reverting fast enough to capture within our holding window.

## Pipeline

```
Raw Data (yfinance) -> Cleaning -> Feature Engineering -> Signal Generation -> Backtest -> Output
```

### 1. Data Ingestion (`src/data/fetcher.py`)

Pulls ~2 years of hourly bars from yfinance. The fetcher is built around an abstract base class so you can swap in a different source (Databento, IBKR, etc) by implementing one method. Aligns tickers to common timestamps, detects and logs gaps, stores everything in Parquet.

### 2. Data Cleaning (`src/data/cleaner.py`)

Spike detection using MAD (Median Absolute Deviation) instead of std - MAD isn't distorted by the outliers it's trying to find. Also filters zero-volume bars, forward-fills small gaps, and logs everything it removes.

### 3. Feature Engineering (`src/features/engineering.py`)

- **Spread** - log ratio of the two contracts, unit-free and handles different price levels
- **Z-score** - rolling z-score of the spread, main signal input
- **OU half-life** - rolling Ornstein-Uhlenbeck half-life via AR(1) regression, measures mean-reversion speed
- **Spread volatility** - rolling std of spread changes
- **Volume ratio** - rolling volume ratio between the two contracts

### 4. Signal Generation (`src/strategy/signal.py`)

Mean-reversion on the z-score with three entry filters available:
- **OU half-life filter** - only enter when the spread is reverting fast enough to capture within the hold window
- **Volatility filter** - only enter in low-vol environments (tested but found to hurt performance across all pairs)
- Both filters are configurable via `config.yaml`

Implemented as an explicit event loop to avoid lookahead bias and handle state-dependent logic cleanly.

### 5. Backtest (`src/strategy/backtest.py`)

Event-driven, cost-aware (4 legs per round trip), full trade log with timestamps, PnL, hold time, exit reason.

### 6. Output (`src/utils/visualisation.py`)

Summary stats, trade log CSV, five plots.

## Running it

```bash
git clone https://github.com/abhayhalyal1/futures-stat-arb.git
cd futures-stat-arb
pip install -r requirements.txt
python main.py                                  # ES/NQ short hold (default)
python main.py --config config_cl_bz.yaml       # CL/BZ short hold (best pair)
python main.py --config config_gc_si.yaml       # GC/SI short hold
python main.py --config config_zn_zb.yaml       # ZN/ZB short hold
python main.py --config config_es_nq_long.yaml  # ES/NQ long hold
python main.py --config config_zn_zb_long.yaml  # ZN/ZB long hold
python main.py --config config_gc_si_long.yaml  # GC/SI long hold
```

## Structure

```
futures-stat-arb/
├── main.py
├── config.yaml                 # ES/NQ default config
├── config_cl_bz.yaml           # CL/BZ config (best performing pair)
├── requirements.txt
├── .gitignore
├── src/
│   ├── data/
│   │   ├── fetcher.py
│   │   └── cleaner.py
│   ├── features/
│   │   └── engineering.py
│   ├── strategy/
│   │   ├── signal.py
│   │   └── backtest.py
│   └── utils/
│       ├── logger.py
│       └── visualisation.py
└── outputs/                    # regenerated each run, gitignored
```

## Results across four futures pairs

Tested with identical parameters (entry z=2.5, exit z=0.5, 5-bar max hold, 1 bps/leg, OU filter on):

| Pair | What it is | OU Half-life | Trades | MR Exits | Sharpe |
|------|-----------|-------------|--------|----------|--------|
| CL/BZ | WTI vs Brent crude | 5.7 bars | 103 | 40 (39%) | 11.7* |
| ES/NQ | S&P 500 vs Nasdaq | 16.7 bars | 11 | 0 (0%) | 0.75 |
| ZN/ZB | 10yr vs 30yr Treasury | 14.8 bars | 13 | 0 (0%) | -4.6 |
| GC/SI | Gold vs Silver | 17.9 bars | 13 | 1 (8%) | -2.8 |

*CL/BZ Sharpe is inflated by optimistic fill assumptions and BZ data quality issues. Realistic estimate is probably 2-3.

**The OU half-life is the key diagnostic.** CL/BZ has a half-life of 5.7 bars which fits within the 5-bar hold window. The other three pairs have half-lives of 15-18 bars, meaning the spread doesn't revert fast enough to capture with a short hold. The pipeline identified this automatically using identical parameters across all four pairs.

### What happens when you match hold period to half-life

For pairs with slow mean-reversion, extending the hold period to ~1.5x the half-life makes some of them profitable:

| Pair | Max Hold | Trades | MR Exits | Sharpe |
|------|----------|--------|----------|--------|
| ES/NQ | 25 bars | 67 | 14 (21%) | 1.24 |
| ZN/ZB | 22 bars | 51 | 10 (20%) | 0.63 |
| GC/SI | 27 bars | 69 | 11 (16%) | -1.62 |

ES/NQ and ZN/ZB become profitable with longer holds (~30 hour average). GC/SI still doesn't work because the gold/silver ratio has fat tails - the largest loser (-0.149) is 3x the largest winner, and stop-losses destroy the edge.

### Volatility filter

Tested a spread volatility filter (only trade when vol is below its rolling median) across all pairs. It hurt performance everywhere. The intuition was that low-vol environments would be cleaner for mean-reversion, but in practice the z-score needs volatility to reach the entry threshold. The best opportunities happen during moderate volatility, not calm periods.

## Design decisions

- **Log ratio not raw spread** - ES is ~5400, NQ is ~19000. Raw spread would be dominated by NQ. Log ratio is unit-free and changes approximate return differentials.
- **MAD not std for spikes** - std gets inflated by outliers, masking the very spikes you're trying to detect.
- **Event loop not vectorised backtest** - avoids lookahead bias structurally, handles state-dependent logic correctly.
- **Parquet not CSV** - compressed, typed, preserves timezones.

## Limitations

- **Contract rolls** - yfinance gives continuous front-month only, roll adjustment method undocumented. Stub in `fetcher.py` for Panama Canal adjustment.
- **Data quality** - yfinance has gaps, unreliable volume. BZ=F particularly rough (728 low-vol bars removed).
- **Execution** - fills at bar close, no slippage model beyond cost parameter. Oil spreads likely have wider real-world costs than 1 bps/leg.
- **Bar frequency** - hourly bars limit hold period precision. 5-min bars would be better but yfinance only gives ~60 days at that frequency.

## Dependencies

Python 3.10+, pandas, numpy, scipy, statsmodels, yfinance, pyarrow, matplotlib, pyyaml
