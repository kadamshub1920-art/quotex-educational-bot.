# Quotex Educational Bot (Enhanced Backtester)

**What this is**
- An educational, single-file Python backtester that implements a simple Moving Average + RSI + MACD strategy.
- Includes a grid-search (brute force) with a simple walk-forward split and outputs performance metrics and a trade log.

**Important**
- This is for educational/demo use only. **Do not** use on real money without extensive testing.
- I do **not** provide code that breaks broker/platform terms of service or automates actions in ways that would violate platform rules.

## Files
- `quotex_enhanced_bot.py` - main script (backtester + grid search)
- `requirements.txt` - Python dependencies
- `sample_prices.csv` - small example CSV (optional)

## Usage
1. Create a CSV file with at least a `close` column. Recommended columns: `timestamp,open,high,low,close,volume`.
2. Run:
```bash
python quotex_enhanced_bot.py prices.csv
```
3. Script will run a grid-search, perform a final backtest with the top parameters, and export `trade_log.csv`.

## Customize
- Edit `GRID`, `STARTING_BALANCE`, `BASE_STAKE`, and other settings in the script top section.
- Replace `place_trade()` with an official broker API call only if the broker allows automated trading (and you follow their ToS).

## License & Disclaimer
- Provided as-is for educational purposes. No financial advice. Trading is risky.
