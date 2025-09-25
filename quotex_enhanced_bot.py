"""
quotex_enhanced_bot.py
Educational backtester + simple strategy explorer (MA + RSI + MACD)
- Input: CSV with columns ['timestamp','open','high','low','close','volume'] (at least 'close')
- Output: trade_log.csv and printed summary stats
- Includes: grid search, simple walk-forward split, live-trade stub

USAGE:
  python quotex_enhanced_bot.py prices.csv

WARNING:
  For educational/demo use only. Do NOT use without testing on demo accounts.
"""

import sys
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
import itertools
import math
import csv
import warnings
warnings.filterwarnings("ignore")

# -------------------------
# CONFIG (tune these)
# -------------------------
STARTING_BALANCE = 1000.0
BASE_STAKE = 2.0
PAYOUT = 0.8             # e.g., 0.8 means 80% profit on stake when win
USE_MARTINGALE = False
MARTINGALE_MULTIPLIER = 2.0

GRID = {
    "ma_short": [5, 8],
    "ma_long": [20, 30],
    "rsi_period": [7, 14],
    "rsi_oversold": [30],
    "rsi_overbought": [70],
    "macd_fast": [12],
    "macd_slow": [26],
    "macd_signal": [9],
}

WALK_FORWARD_SPLITS = 3   # number of sequential folds for simple walk-forward

TRADE_RESOLVE_SHIFT = 1   # trade opened at idx resolves at idx + TRADE_RESOLVE_SHIFT

# -------------------------
# Data classes
# -------------------------
@dataclass
class Trade:
    entry_idx: int
    entry_time: any
    direction: str    # 'call' or 'put'
    entry_price: float
    stake: float
    exit_idx: Optional[int] = None
    exit_price: Optional[float] = None
    result: Optional[str] = None
    pnl: float = 0.0

# -------------------------
# Indicators
# -------------------------
def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()

def macd(df: pd.DataFrame, fast=12, slow=26, signal=9) -> pd.Series:
    fast_ema = ema(df['close'], fast)
    slow_ema = ema(df['close'], slow)
    macd_line = fast_ema - slow_ema
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.rolling(period).mean()
    ma_down = down.rolling(period).mean()
    rs = ma_up / (ma_down + 1e-9)
    return 100 - (100 / (1 + rs))

# -------------------------
# Backtester / Strategy
# -------------------------
class EnhancedBacktester:
    def __init__(self, df: pd.DataFrame, params: Dict, starting_balance=STARTING_BALANCE):
        self.df = df.copy().reset_index(drop=True)
        self.params = params
        self.starting_balance = starting_balance
        self.balance = starting_balance
        self.trades: List[Trade] = []
        self.current_stake = BASE_STAKE
        self.prepare_indicators()

    def prepare_indicators(self):
        p = self.params
        self.df['ma_short'] = self.df['close'].rolling(p['ma_short']).mean()
        self.df['ma_long'] = self.df['close'].rolling(p['ma_long']).mean()
        macd_line, macd_signal, macd_hist = macd(self.df, fast=p['macd_fast'], slow=p['macd_slow'], signal=p['macd_signal'])
        self.df['macd'] = macd_line
        self.df['macd_signal'] = macd_signal
        self.df['macd_hist'] = macd_hist
        self.df['rsi'] = rsi(self.df['close'], p['rsi_period'])

    def signal_at(self, idx) -> Optional[str]:
        # returns 'call' or 'put' or None
        row = self.df.loc[idx]
        # require both MAs present
        if np.isnan(row['ma_short']) or np.isnan(row['ma_long']):
            return None
        # MA crossover
        prev = self.df.loc[idx-1] if idx-1 >=0 else None
        if prev is None:
            return None
        cross_up = (prev['ma_short'] <= prev['ma_long']) and (row['ma_short'] > row['ma_long'])
        cross_down = (prev['ma_short'] >= prev['ma_long']) and (row['ma_short'] < row['ma_long'])
        rsi = row['rsi']
        macd_hist = row['macd_hist']
        p = self.params
        # Filter with RSI and MACD direction
        if cross_up and (rsi is not None) and (rsi < p['rsi_overbought']) and (macd_hist > 0):
            return 'call'
        if cross_down and (rsi is not None) and (rsi > p['rsi_oversold']) and (macd_hist < 0):
            return 'put'
        return None

    def simulate(self):
        df = self.df
        n = len(df)
        for idx in range(1, n - TRADE_RESOLVE_SHIFT):
            sig = self.signal_at(idx)
            if sig:
                self.open_trade(idx, sig)
            # resolve trades that are pending and due at this index
            self.resolve_trades(idx + TRADE_RESOLVE_SHIFT)
        # force-close remaining
        self.resolve_trades(n-1, force_close=True)

    def open_trade(self, idx, direction):
        time = self.df.loc[idx, 'timestamp'] if 'timestamp' in self.df.columns else idx
        price = self.df.loc[idx, 'close']
        stake = min(self.current_stake, self.balance)
        if stake <= 0:
            return
        t = Trade(entry_idx=idx, entry_time=time, direction=direction, entry_price=price, stake=stake)
        self.trades.append(t)
        self.balance -= stake

    def resolve_trades(self, idx, force_close=False):
        for t in [tr for tr in self.trades if tr.result is None]:
            if t.entry_idx + TRADE_RESOLVE_SHIFT > idx and not force_close:
                continue
            exit_price = self.df.loc[idx, 'close']
            t.exit_idx = idx
            t.exit_price = exit_price
            if t.direction == 'call':
                win = exit_price > t.entry_price
            else:
                win = exit_price < t.entry_price
            if abs(exit_price - t.entry_price) < 1e-9:
                t.result = 'draw'
                t.pnl = t.stake
                self.balance += t.stake
                self.current_stake = BASE_STAKE
            elif win:
                t.result = 'win'
                profit = t.stake * PAYOUT
                t.pnl = t.stake + profit
                self.balance += t.stake + profit
                self.current_stake = BASE_STAKE
            else:
                t.result = 'lose'
                t.pnl = 0.0
                if USE_MARTINGALE:
                    new_stake = self.current_stake * MARTINGALE_MULTIPLIER
                    self.current_stake = min(new_stake, max(self.balance, 0.0))
                else:
                    self.current_stake = BASE_STAKE

    # -------------------------
    # Performance metrics
    # -------------------------
    def summary(self) -> Dict:
        trades = self.trades
        total = len(trades)
        wins = sum(1 for t in trades if t.result == 'win')
        loses = sum(1 for t in trades if t.result == 'lose')
        draws = sum(1 for t in trades if t.result == 'draw')
        end_balance = self.balance
        pnl = end_balance - self.starting_balance
        win_rate = wins / total if total else 0.0
        avg_win = np.mean([t.pnl - t.stake for t in trades if t.result == 'win']) if wins else 0.0
        avg_loss = np.mean([-t.stake for t in trades if t.result == 'lose']) if loses else 0.0
        expectancy = (win_rate * avg_win + (1 - win_rate) * avg_loss)
        # equity curve and max drawdown
        equity = [self.starting_balance]
        for t in trades:
            equity.append(equity[-1] + (t.pnl - t.stake))
        equity = np.array(equity[1:])
        cum = np.maximum.accumulate(np.insert(equity, 0, self.starting_balance))
        drawdowns = (cum - np.insert(equity, 0, self.starting_balance)) / cum
        max_dd = float(np.nanmax(drawdowns)) if len(drawdowns)>0 else 0.0
        # approximate Sharpe (daily not known; use trade-level stdev)
        returns = np.array([ (t.pnl - t.stake)/self.starting_balance for t in trades]) if trades else np.array([])
        sharpe = (np.mean(returns) / (np.std(returns) + 1e-9)) * math.sqrt(len(returns)) if returns.size>1 else 0.0
        metrics = {
            "total_trades": total,
            "wins": wins,
            "losses": loses,
            "draws": draws,
            "win_rate": round(win_rate, 4),
            "pnl": round(pnl,2),
            "end_balance": round(end_balance,2),
            "avg_win": round(avg_win,4),
            "avg_loss": round(avg_loss,4),
            "expectancy": round(expectancy,4),
            "max_drawdown": round(max_dd,4),
            "sharpe_approx": round(sharpe,4),
        }
        return metrics

    def export_trades(self, fname="trade_log.csv"):
        if not self.trades:
            return
        keys = ["entry_time","entry_idx","direction","entry_price","stake","exit_idx","exit_price","result","pnl"]
        with open(fname, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(keys)
            for t in self.trades:
                writer.writerow([t.entry_time, t.entry_idx, t.direction, t.entry_price, t.stake, t.exit_idx, t.exit_price, t.result, t.pnl])

# -------------------------
# Utility: grid search + walk-forward
# -------------------------
def param_grid_search(df: pd.DataFrame, grid: Dict, wf_splits: int = WALK_FORWARD_SPLITS) -> List[Tuple[Dict, Dict]]:
    keys, values = zip(*grid.items())
    combos = [dict(zip(keys, v)) for v in itertools.product(*values)]
    results = []
    n = len(df)
    if wf_splits <= 1:
        # simple single-run per combo
        for c in combos:
            bt = EnhancedBacktester(df, c)
            bt.simulate()
            metrics = bt.summary()
            results.append((c, metrics))
        return results

    # simple walk-forward: split dataset into sequential folds
    split_points = np.linspace(0, n, wf_splits+1, dtype=int)
    for c in combos:
        wf_metrics = []
        for i in range(wf_splits):
            start = split_points[i]
            end = split_points[i+1]
            if end - start < 50:
                continue
            train = df.iloc[start:end].reset_index(drop=True)
            bt = EnhancedBacktester(train, c)
            bt.simulate()
            wf_metrics.append(bt.summary())
        # aggregate metric: average pnl across folds
        if not wf_metrics:
            continue
        avg_pnl = np.mean([m['pnl'] for m in wf_metrics])
        avg_win_rate = np.mean([m['win_rate'] for m in wf_metrics])
        results.append((c, {"avg_pnl": round(avg_pnl,2), "avg_win_rate": round(avg_win_rate,4), "folds": len(wf_metrics)}))
    return results

# -------------------------
# Live trading stub
# -------------------------
def place_trade(direction: str, stake: float, duration_seconds: int):
    """
    PLACEHOLDER: Replace with broker API / Selenium automation that respects platform TOS.
    Example returns: {'status':'ok','trade_id':123}
    """
    print(f"[STUB] Place {direction} stake={stake} duration={duration_seconds}s")
    return {"status":"ok","trade_id":0}

# -------------------------
# Main
# -------------------------
def load_prices(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if 'close' not in df.columns:
        raise ValueError("CSV must contain 'close' column")
    # ensure numeric
    df['close'] = pd.to_numeric(df['close'], errors='coerce')
    if 'timestamp' not in df.columns:
        df['timestamp'] = df.index
    return df.dropna().reset_index(drop=True)

def best_from_grid(df: pd.DataFrame):
    print("Running grid search with walk-forward...")
    results = param_grid_search(df, GRID, wf_splits=WALK_FORWARD_SPLITS)
    # sort by pnl or avg_pnl
    if not results:
        print("No valid results from grid search.")
        return None
    # check if results use 'pnl' or 'avg_pnl'
    key = 'pnl' if 'pnl' in results[0][1] else 'avg_pnl'
    results_sorted = sorted(results, key=lambda x: x[1].get(key, -1), reverse=True)
    top = results_sorted[0]
    print("Top params:", top[0])
    print("Top metrics:", top[1])
    return top

def main(csv_path):
    df = load_prices(csv_path)
    # quick run with default GRID top combo selection
    top = best_from_grid(df)
    if top is None:
        return
    params = top[0]
    # final full-sample backtest with chosen params
    final_bt = EnhancedBacktester(df, params)
    final_bt.simulate()
    metrics = final_bt.summary()
    print("\n=== FINAL BACKTEST METRICS ===")
    for k,v in metrics.items():
        print(f"{k}: {v}")
    final_bt.export_trades("trade_log.csv")
    print("Trade log exported to trade_log.csv")
    print("Tip: Inspect trade_log.csv and tune GRID in script for more experiments.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python quotex_enhanced_bot.py prices.csv")
    else:
        main(sys.argv[1])
