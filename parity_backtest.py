"""
Parity Backtesting & Chronological Walk-Forward Validation Utility.

Simulates the Parity Quantitative Engine over historical tick data with zero lookahead bias:
1. Feeds ticks one by one into ParityStrategyEngine.
2. Emits trade execution signals based strictly on past observed information.
3. Evaluates contract settlement on the immediate subsequent tick (1-tick duration).
4. Computes performance statistics: Win Rate, Total P&L, Profit Factor, Max Drawdown,
   and Brier Score (probability calibration).
"""

import argparse
import asyncio
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CONFIG, resolve_pip_size
from deriv_client import DerivClient
from parity_strategy import ParityStrategyEngine
from strategy import SignalType, TickData

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ParityBacktest")


class ParityBacktester:
    """
    Chronological walk-forward simulator for the Parity Quantitative Engine.
    """

    def __init__(
        self,
        strategy: Optional[ParityStrategyEngine] = None,
        stake: float = 0.35,
        payout_multiplier: float = 1.8857  # ~53.03% break-even hurdle
    ):
        self.strategy = strategy or ParityStrategyEngine(
            min_ticks_required=100,
            stake_amount=stake,
            default_payout_multiplier=payout_multiplier
        )
        self.stake = stake
        self.payout_multiplier = payout_multiplier

    def run_simulation(self, ticks: List[TickData]) -> Dict[str, Any]:
        """
        Execute chronological walk-forward backtest over given tick stream.
        """
        if len(ticks) < 150:
            raise ValueError(f"Insufficient ticks for backtest (need at least 150, got {len(ticks)})")

        self.strategy.clear_history()

        trades = []
        equity_curve = [0.0]
        peak_equity = 0.0
        max_drawdown = 0.0

        brier_scores = []

        # 1. Warm-up Phase: Pre-seed initial minimum required ticks
        warmup_count = self.strategy.min_ticks_required
        for t in ticks[:warmup_count]:
            self.strategy.tick_history.append(t)
            self.strategy.analyzer.add_tick(t)

        logger.info(f"Warmed up strategy with {warmup_count} ticks. Simulating walk-forward...")

        # 2. Chronological Walk-Forward Phase
        for i in range(warmup_count, len(ticks) - 1):
            curr_tick = ticks[i]
            next_tick = ticks[i + 1]

            # Process current tick
            self.strategy.tick_history.append(curr_tick)
            self.strategy.analyzer.add_tick(curr_tick)

            # Measure probability forecast calibration (Brier Score)
            report = self.strategy.analyzer.analyze()
            forecast = self.strategy.prob_engine.forecast(report, min_total_ticks=self.strategy.min_ticks_required)
            if forecast.is_valid:
                actual_even = 1.0 if (next_tick.last_digit % 2 == 0) else 0.0
                brier_score = (forecast.p_even - actual_even) ** 2
                brier_scores.append(brier_score)

            # Evaluate strategy decision
            signal = self.strategy.evaluate_strategy(self.strategy.tick_history)

            if signal.signal_type in (SignalType.DIGITEVEN, SignalType.DIGITODD):
                exit_digit = next_tick.last_digit
                is_even = (exit_digit % 2 == 0)

                won = False
                if signal.signal_type == SignalType.DIGITEVEN:
                    won = is_even
                elif signal.signal_type == SignalType.DIGITODD:
                    won = not is_even

                profit = round(self.stake * (self.payout_multiplier - 1.0), 2) if won else -self.stake
                new_equity = equity_curve[-1] + profit
                equity_curve.append(new_equity)

                # Drawdown tracking
                if new_equity > peak_equity:
                    peak_equity = new_equity
                dd = peak_equity - new_equity
                if dd > max_drawdown:
                    max_drawdown = dd

                trades.append({
                    "trade_index": len(trades) + 1,
                    "tick_index": i,
                    "symbol": curr_tick.symbol,
                    "contract_type": signal.signal_type.value,
                    "stake": self.stake,
                    "profit": profit,
                    "status": "won" if won else "lost",
                    "exit_digit": exit_digit,
                    "equity": new_equity
                })

                self.strategy.on_trade_completed("won" if won else "lost", barrier=0)

        # 3. Compute Summary Statistics
        total_trades = len(trades)
        wins = sum(1 for t in trades if t["status"] == "won")
        losses = sum(1 for t in trades if t["status"] == "lost")
        win_rate = (wins / total_trades * 100.0) if total_trades > 0 else 0.0

        gross_profits = sum(t["profit"] for t in trades if t["profit"] > 0)
        gross_losses = abs(sum(t["profit"] for t in trades if t["profit"] < 0))
        profit_factor = (gross_profits / gross_losses) if gross_losses > 0 else (999.0 if gross_profits > 0 else 0.0)
        net_profit = sum(t["profit"] for t in trades)
        avg_brier = (sum(brier_scores) / len(brier_scores)) if brier_scores else 0.25

        return {
            "total_ticks": len(ticks),
            "simulated_steps": len(ticks) - warmup_count,
            "total_trades": total_trades,
            "wins": wins,
            "losses": losses,
            "win_rate_pct": round(win_rate, 2),
            "break_even_pct": round(1.0 / self.payout_multiplier * 100.0, 2),
            "net_profit_usd": round(net_profit, 2),
            "gross_profits_usd": round(gross_profits, 2),
            "gross_losses_usd": round(gross_losses, 2),
            "profit_factor": round(profit_factor, 2),
            "max_drawdown_usd": round(max_drawdown, 2),
            "brier_score": round(avg_brier, 4),
            "trades": trades
        }

    @staticmethod
    def print_summary(res: Dict[str, Any]) -> None:
        """Render a formatted backtest report."""
        print("\n" + "=" * 70)
        print("📈 QUANTITATIVE PARITY ENGINE BACKTEST REPORT")
        print("=" * 70)
        print(f" Total Ticks Processed:     {res['total_ticks']:,} ticks")
        print(f" Simulated Test Steps:      {res['simulated_steps']:,} steps")
        print(f" Total Trades Executed:     {res['total_trades']}")
        print(f" Won / Lost:                {res['wins']} Won / {res['losses']} Lost")
        print(f" Realized Win Rate:         {res['win_rate_pct']:.2f}% (Hurdle: {res['break_even_pct']:.2f}%)")
        print(f" Net Realized Profit:       ${res['net_profit_usd']:+.2f} USD")
        print(f" Profit Factor:             {res['profit_factor']:.2f}")
        print(f" Maximum Drawdown:          ${res['max_drawdown_usd']:.2f} USD")
        print(f" Mean Brier Score:          {res['brier_score']:.4f} (0.0 = perfect, 0.25 = random)")
        print("=" * 70 + "\n")


async def main():
    parser = argparse.ArgumentParser(description="Parity Strategy Chronological Walk-Forward Backtest")
    parser.add_argument("--symbol", type=str, default="1HZ100V", help="Deriv Volatility Index symbol")
    parser.add_argument("--ticks", type=int, default=2000, help="Number of historical ticks to test")
    parser.add_argument("--stake", type=float, default=0.35, help="Stake per trade in USD")
    parser.add_argument("--payout", type=float, default=1.8857, help="Payout multiplier (default: 1.8857x)")
    args = parser.parse_args()

    client = DerivClient(
        app_id=CONFIG.APP_ID,
        api_token=CONFIG.API_TOKEN,
        ws_url_template=CONFIG.WS_URL_TEMPLATE
    )

    logger.info(f"Connecting to Deriv WebSocket to fetch {args.ticks} ticks for [{args.symbol}]...")
    connected = await client.connect()
    if not connected:
        logger.error("Failed to connect to Deriv API.")
        return

    try:
        res = await client.fetch_ticks_history(args.symbol, count=args.ticks)
        history = res.get("history", {})
        prices = history.get("prices", [])
        times = history.get("times", [])
        pip_size = resolve_pip_size(res.get("pip_size"), args.symbol)

        ticks: List[TickData] = []
        for p, t in zip(prices, times):
            d = ParityStrategyEngine.extract_last_digit(p, pip_size) if hasattr(ParityStrategyEngine, 'extract_last_digit') else int(str(f"{float(p):.{pip_size}f}")[-1])
            ticks.append(TickData(
                symbol=args.symbol,
                quote=float(p),
                pip_size=pip_size,
                last_digit=d,
                epoch=int(t)
            ))

        logger.info(f"Successfully loaded {len(ticks)} ticks. Starting backtest...")
        tester = ParityBacktester(stake=args.stake, payout_multiplier=args.payout)
        results = tester.run_simulation(ticks)
        ParityBacktester.print_summary(results)

    finally:
        await client.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
