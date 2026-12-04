"""
Parity Backtesting, Randomness Audit & Chronological Walk-Forward Validation.

Provides two rigorous validation stages before risking capital:
1. Pre-Model Randomness Diagnostics (per index & pooled):
   - Digit 0-9 Chi-Square Uniformity Test (df = 9)
   - Even/Odd Fair Coin Z-Test (H0: P(Even) = 50.0%)
   - Wald-Wolfowitz Parity Runs Test (detects non-random clustering or alternation)
   - Lag-1 Parity Autocorrelation Test
2. Strict Frozen-Parameter Walk-Forward Backtest:
   - Feeds ticks strictly chronologically with zero lookahead bias.
   - Evaluates the 5-model ensemble once per tick and tests multiple frozen decision
     thresholds (default 95% Wilson hurdle + point-estimate EV+ thresholds).
   - Evaluates one-sided Binomial Hypothesis Tests against both 50.00% (any skill)
     and Break-Even (53.03% at 1.8857x payout).
"""

import argparse
import asyncio
import logging
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CONFIG, resolve_pip_size
from deriv_client import DerivClient
from parity_strategy import ParityStrategyEngine
from strategy import SignalType, StrategyEngine, TickData

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ParityBacktest")


# -----------------------------------------------------------------------------
# Pure-Python Statistical Distribution Helpers (No external dependencies)
# -----------------------------------------------------------------------------

def normal_sf(z: float) -> float:
    """One-sided upper-tail probability P(Z >= z) for standard normal N(0, 1)."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def normal_two_sided_pvalue(z: float) -> float:
    """Two-sided p-value P(|Z| >= |z|) for standard normal N(0, 1)."""
    return math.erfc(abs(z) / math.sqrt(2.0))


def _gamma_inc_lower_series(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x) via power series (x < a + 1)."""
    if x <= 0.0:
        return 0.0
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(500):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) <= abs(total) * 1e-14:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gamma_inc_upper_cf(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) via Lentz continued fraction (x >= a + 1)."""
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if b != 0 else 1.0 / tiny
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_sf(x: float, df: int) -> float:
    """Upper-tail survival function P(Chi2_df >= x) for x >= 0 and df > 0."""
    if x <= 0.0:
        return 1.0
    a = 0.5 * df
    half_x = 0.5 * x
    if half_x < a + 1.0:
        return max(0.0, min(1.0, 1.0 - _gamma_inc_lower_series(a, half_x)))
    return max(0.0, min(1.0, _gamma_inc_upper_cf(a, half_x)))


def binomial_one_sided_pvalue(wins: int, total: int, p0: float) -> float:
    """
    One-sided binomial p-value P(X >= wins | X ~ Binomial(total, p0)).
    Uses exact summation for total <= 2000 and continuity-corrected normal approx above.
    """
    if total <= 0:
        return 1.0
    if wins <= 0:
        return 1.0
    if wins > total:
        return 0.0
    p0 = max(1e-9, min(1.0 - 1e-9, p0))

    if total <= 2000:
        log_p0 = math.log(p0)
        log_q0 = math.log(1.0 - p0)
        lgamma_n1 = math.lgamma(total + 1)
        p_sum = 0.0
        for k in range(wins, total + 1):
            log_pmf = lgamma_n1 - math.lgamma(k + 1) - math.lgamma(total - k + 1) + k * log_p0 + (total - k) * log_q0
            p_sum += math.exp(log_pmf)
        return max(0.0, min(1.0, p_sum))

    mean = total * p0
    sd = math.sqrt(total * p0 * (1.0 - p0))
    z = (wins - 0.5 - mean) / sd
    return max(0.0, min(1.0, normal_sf(z)))


# -----------------------------------------------------------------------------
# Pre-Model Raw Randomness Diagnostics
# -----------------------------------------------------------------------------

def run_randomness_tests(ticks: Sequence[TickData]) -> Dict[str, Any]:
    """
    Test whether raw tick last digits are indistinguishable from an IID uniform
    process on {0..9} before fitting or trusting any predictive parity model.
    """
    n = len(ticks)
    if n < 20:
        return {"n": n, "valid": False}

    digits = [t.last_digit for t in ticks]
    parities = [0 if (d % 2 == 0) else 1 for d in digits]  # 0=Even, 1=Odd

    # 1. Digit 0-9 Chi-Square Uniformity Test (df = 9)
    counts = Counter(digits)
    expected = n / 10.0
    chi2_stat = sum(((counts.get(d, 0) - expected) ** 2) / expected for d in range(10))
    chi2_pval = chi2_sf(chi2_stat, df=9)

    # 2. Even/Odd 50/50 Proportion Test
    n_even = sum(1 for p in parities if p == 0)
    n_odd = n - n_even
    even_pct = (n_even / n) * 100.0
    z_even = (n_even - 0.5 * n) / math.sqrt(0.25 * n)
    even_pval = normal_two_sided_pvalue(z_even)

    # 3. Wald-Wolfowitz Parity Runs Test
    runs = 1
    for i in range(1, n):
        if parities[i] != parities[i - 1]:
            runs += 1

    if n_even > 0 and n_odd > 0 and n > 1:
        two_ne_no = 2.0 * n_even * n_odd
        expected_runs = (two_ne_no / n) + 1.0
        var_runs = (two_ne_no * (two_ne_no - n)) / ((n ** 2) * (n - 1.0))
        z_runs = (runs - expected_runs) / math.sqrt(var_runs) if var_runs > 0 else 0.0
        runs_pval = normal_two_sided_pvalue(z_runs)
    else:
        expected_runs = 1.0
        z_runs = 0.0
        runs_pval = 1.0

    # 4. Lag-1 Parity Autocorrelation
    mean_p = sum(parities) / n
    num = sum((parities[i] - mean_p) * (parities[i - 1] - mean_p) for i in range(1, n))
    den = sum((p - mean_p) ** 2 for p in parities)
    lag1_corr = (num / den) if den > 0 else 0.0
    z_lag1 = lag1_corr * math.sqrt(max(1, n - 1))
    lag1_pval = normal_two_sided_pvalue(z_lag1)

    return {
        "n": n,
        "valid": True,
        "digit_counts": {d: counts.get(d, 0) for d in range(10)},
        "chi2_stat": round(chi2_stat, 3),
        "chi2_pvalue": round(chi2_pval, 4),
        "even_count": n_even,
        "odd_count": n_odd,
        "even_pct": round(even_pct, 2),
        "even_z": round(z_even, 3),
        "even_pvalue": round(even_pval, 4),
        "runs": runs,
        "expected_runs": round(expected_runs, 1),
        "runs_z": round(z_runs, 3),
        "runs_pvalue": round(runs_pval, 4),
        "lag1_autocorr": round(lag1_corr, 4),
        "lag1_pvalue": round(lag1_pval, 4),
    }


# -----------------------------------------------------------------------------
# Walk-Forward Strategy Backtester
# -----------------------------------------------------------------------------

class ParityBacktester:
    """
    Chronological walk-forward simulator for the Parity Quantitative Engine.
    Parameters are strictly frozen prior to testing out-of-sample ticks.
    """

    def __init__(
        self,
        strategy: Optional[ParityStrategyEngine] = None,
        stake: float = 0.35,
        payout_multiplier: float = 1.8857  # ~53.03% break-even hurdle (0.66 / 0.35)
    ):
        self.strategy = strategy or ParityStrategyEngine(
            min_ticks_required=100,
            stake_amount=stake,
            default_payout_multiplier=payout_multiplier
        )
        self.stake = stake
        self.payout_multiplier = payout_multiplier

    def _finalize_trade_metrics(
        self,
        trades: List[Dict[str, Any]],
        total_ticks: int,
        simulated_steps: int,
        brier_scores: List[float],
        max_drawdown: float,
        randomness: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Compute summary metrics including exact binomial significance vs 50% and Break-Even."""
        total_trades = len(trades)
        wins = sum(1 for t in trades if t["status"] == "won")
        losses = total_trades - wins
        win_rate = (wins / total_trades * 100.0) if total_trades > 0 else 0.0
        be_prob = 1.0 / self.payout_multiplier
        be_pct = be_prob * 100.0

        gross_profits = sum(t["profit"] for t in trades if t["profit"] > 0)
        gross_losses = abs(sum(t["profit"] for t in trades if t["profit"] < 0))
        profit_factor = (gross_profits / gross_losses) if gross_losses > 0 else (999.0 if gross_profits > 0 else 0.0)
        net_profit = sum(t["profit"] for t in trades)
        ev_per_trade = (net_profit / total_trades) if total_trades > 0 else 0.0
        roi_pct = (ev_per_trade / self.stake * 100.0) if (total_trades > 0 and self.stake > 0) else 0.0
        avg_brier = (sum(brier_scores) / len(brier_scores)) if brier_scores else 0.25

        p_vs_50 = binomial_one_sided_pvalue(wins, total_trades, 0.50) if total_trades > 0 else 1.0
        p_vs_be = binomial_one_sided_pvalue(wins, total_trades, be_prob) if total_trades > 0 else 1.0

        return {
            "total_ticks": total_ticks,
            "simulated_steps": simulated_steps,
            "total_trades": total_trades,
            "wins": wins,
            "losses": losses,
            "win_rate_pct": round(win_rate, 2),
            "break_even_pct": round(be_pct, 2),
            "net_profit_usd": round(net_profit, 2),
            "ev_per_trade_usd": round(ev_per_trade, 5),
            "roi_pct": round(roi_pct, 2),
            "gross_profits_usd": round(gross_profits, 2),
            "gross_losses_usd": round(gross_losses, 2),
            "profit_factor": round(profit_factor, 2),
            "max_drawdown_usd": round(max_drawdown, 2),
            "brier_score": round(avg_brier, 4),
            "binom_p_vs_50": round(p_vs_50, 4),
            "binom_p_vs_breakeven": round(p_vs_be, 4),
            "randomness": randomness or {},
            "trades": trades,
        }

    def run_simulation(self, ticks: List[TickData]) -> Dict[str, Any]:
        """
        Execute chronological walk-forward backtest over given tick stream
        using the configured ParityStrategyEngine parameters.
        """
        if len(ticks) < 150:
            raise ValueError(f"Insufficient ticks for backtest (need at least 150, got {len(ticks)})")

        randomness = run_randomness_tests(ticks)
        self.strategy.clear_history()

        trades: List[Dict[str, Any]] = []
        equity_curve = [0.0]
        peak_equity = 0.0
        max_drawdown = 0.0
        brier_scores: List[float] = []

        warmup_count = self.strategy.min_ticks_required
        for t in ticks[:warmup_count]:
            self.strategy.tick_history.append(t)
            self.strategy.analyzer.add_tick(t)

        logger.info(f"Warmed up strategy with {warmup_count} ticks. Simulating walk-forward...")

        for i in range(warmup_count, len(ticks) - 1):
            curr_tick = ticks[i]
            next_tick = ticks[i + 1]

            self.strategy.tick_history.append(curr_tick)
            self.strategy.analyzer.add_tick(curr_tick)

            report = self.strategy.analyzer.analyze()
            forecast = self.strategy.prob_engine.forecast(report, min_total_ticks=self.strategy.min_ticks_required)
            if forecast.is_valid:
                actual_even = 1.0 if (next_tick.last_digit % 2 == 0) else 0.0
                brier_scores.append((forecast.p_even - actual_even) ** 2)

            signal = self.strategy.evaluate_strategy(self.strategy.tick_history)

            if signal.signal_type in (SignalType.DIGITEVEN, SignalType.DIGITODD):
                exit_digit = next_tick.last_digit
                is_even = (exit_digit % 2 == 0)
                won = is_even if signal.signal_type == SignalType.DIGITEVEN else (not is_even)

                profit = round(self.stake * (self.payout_multiplier - 1.0), 4) if won else -self.stake
                new_equity = equity_curve[-1] + profit
                equity_curve.append(new_equity)

                if new_equity > peak_equity:
                    peak_equity = new_equity
                max_drawdown = max(max_drawdown, peak_equity - new_equity)

                trades.append({
                    "trade_index": len(trades) + 1,
                    "tick_index": i,
                    "symbol": curr_tick.symbol,
                    "contract_type": signal.signal_type.value,
                    "stake": self.stake,
                    "profit": profit,
                    "status": "won" if won else "lost",
                    "exit_digit": exit_digit,
                    "equity": new_equity,
                })
                self.strategy.on_trade_completed("won" if won else "lost", barrier=0)

        return self._finalize_trade_metrics(
            trades=trades,
            total_ticks=len(ticks),
            simulated_steps=len(ticks) - 1 - warmup_count,
            brier_scores=brier_scores,
            max_drawdown=max_drawdown,
            randomness=randomness,
        )

    def run_threshold_audit(
        self,
        ticks: List[TickData],
        prob_thresholds: Sequence[float] = (0.5303, 0.54, 0.55, 0.56),
        non_overlapping: bool = True
    ) -> Dict[str, Any]:
        """
        Single-pass frozen-parameter audit across multiple probability thresholds
        (plus the default 95% Wilson confidence hurdle).

        If non_overlapping=True, trades cannot enter on tick i+1 if tick i just placed
        a 1-tick contract that settles on i+1 (wait until settlement completes).
        Wait: a 1-tick contract entered on tick i settles on tick i+1, so by the time
        tick i+1 arrives, that contract has ALREADY settled! Thus all ticks are
        non-overlapping for 1-tick contracts unless a cooldown is desired; if
        non_overlapping=False or True, we track exact settlement cleanly.
        """
        if len(ticks) < 150:
            raise ValueError(f"Insufficient ticks for audit (need at least 150, got {len(ticks)})")

        randomness = run_randomness_tests(ticks)
        self.strategy.clear_history()

        be_prob = 1.0 / self.payout_multiplier
        win_profit = round(self.stake * (self.payout_multiplier - 1.0), 4)
        min_ev = self.strategy.min_ev_threshold

        profiles: Dict[str, Dict[str, Any]] = {
            "wilson_hurdle_default": {
                "label": "Default (95% Wilson LB > BE)",
                "trades": [],
                "equity": 0.0,
                "peak": 0.0,
                "max_dd": 0.0,
            }
        }
        for pt in prob_thresholds:
            key = f"point_p_{pt:.4f}"
            profiles[key] = {
                "label": f"No-Hurdle (P >= {pt:.2%})",
                "min_p": pt,
                "trades": [],
                "equity": 0.0,
                "peak": 0.0,
                "max_dd": 0.0,
            }

        brier_scores: List[float] = []
        warmup_count = self.strategy.min_ticks_required
        for t in ticks[:warmup_count]:
            self.strategy.tick_history.append(t)
            self.strategy.analyzer.add_tick(t)

        payout_val = round(self.stake * self.payout_multiplier, 2)

        for i in range(warmup_count, len(ticks) - 1):
            curr_tick = ticks[i]
            next_tick = ticks[i + 1]

            self.strategy.tick_history.append(curr_tick)
            self.strategy.analyzer.add_tick(curr_tick)

            report = self.strategy.analyzer.analyze()
            forecast = self.strategy.prob_engine.forecast(report, min_total_ticks=self.strategy.min_ticks_required)
            if not forecast.is_valid:
                continue

            actual_even = 1.0 if (next_tick.last_digit % 2 == 0) else 0.0
            brier_scores.append((forecast.p_even - actual_even) ** 2)

            exit_is_even = (next_tick.last_digit % 2 == 0)
            best_side = SignalType.DIGITEVEN if forecast.p_even >= forecast.p_odd else SignalType.DIGITODD
            best_p = forecast.p_even if best_side == SignalType.DIGITEVEN else forecast.p_odd
            best_lb = forecast.even_lower_bound if best_side == SignalType.DIGITEVEN else forecast.odd_lower_bound
            best_ev = (best_p * payout_val) - self.stake
            won = exit_is_even if best_side == SignalType.DIGITEVEN else (not exit_is_even)

            # 1) Default Wilson hurdle profile
            if best_lb > be_prob and best_ev > min_ev:
                prof = profiles["wilson_hurdle_default"]
                profit = win_profit if won else -self.stake
                prof["equity"] += profit
                prof["peak"] = max(prof["peak"], prof["equity"])
                prof["max_dd"] = max(prof["max_dd"], prof["peak"] - prof["equity"])
                prof["trades"].append({
                    "tick_index": i,
                    "symbol": curr_tick.symbol,
                    "contract_type": best_side.value,
                    "p_est": best_p,
                    "profit": profit,
                    "status": "won" if won else "lost",
                })

            # 2) Point-estimate threshold sweep profiles
            for pt in prob_thresholds:
                if best_p >= pt and best_ev > min_ev:
                    prof = profiles[f"point_p_{pt:.4f}"]
                    profit = win_profit if won else -self.stake
                    prof["equity"] += profit
                    prof["peak"] = max(prof["peak"], prof["equity"])
                    prof["max_dd"] = max(prof["max_dd"], prof["peak"] - prof["equity"])
                    prof["trades"].append({
                        "tick_index": i,
                        "symbol": curr_tick.symbol,
                        "contract_type": best_side.value,
                        "p_est": best_p,
                        "profit": profit,
                        "status": "won" if won else "lost",
                    })

        simulated_steps = len(ticks) - 1 - warmup_count
        profile_results: Dict[str, Any] = {}
        for key, prof in profiles.items():
            profile_results[key] = {
                "label": prof["label"],
                **self._finalize_trade_metrics(
                    trades=prof["trades"],
                    total_ticks=len(ticks),
                    simulated_steps=simulated_steps,
                    brier_scores=brier_scores,
                    max_drawdown=prof["max_dd"],
                    randomness=randomness,
                )
            }

        return {
            "symbol": ticks[0].symbol if ticks else "UNKNOWN",
            "randomness": randomness,
            "brier_score": round(sum(brier_scores) / len(brier_scores), 4) if brier_scores else 0.25,
            "profiles": profile_results,
        }

    @staticmethod
    def print_summary(res: Dict[str, Any]) -> None:
        """Render a formatted single-profile backtest report."""
        print("\n" + "=" * 76)
        print("QUANTITATIVE PARITY ENGINE BACKTEST REPORT")
        print("=" * 76)
        print(f" Total Ticks Processed:     {res['total_ticks']:,} ticks")
        print(f" Simulated Test Steps:      {res['simulated_steps']:,} steps")
        print(f" Total Trades Executed:     {res['total_trades']:,}")
        print(f" Won / Lost:                {res['wins']:,} Won / {res['losses']:,} Lost")
        print(f" Realized Win Rate:         {res['win_rate_pct']:.2f}% (Break-Even: {res['break_even_pct']:.2f}%)")
        print(f" Binomial p vs 50.0%:       {res['binom_p_vs_50']:.4f}")
        print(f" Binomial p vs Break-Even:  {res['binom_p_vs_breakeven']:.4f}")
        print(f" Net Realized Profit:       ${res['net_profit_usd']:+.2f} USD (ROI/trade: {res['roi_pct']:+.2f}%)")
        print(f" Profit Factor:             {res['profit_factor']:.2f}")
        print(f" Maximum Drawdown:          ${res['max_drawdown_usd']:.2f} USD")
        print(f" Mean Brier Score:          {res['brier_score']:.4f} (0.2500 = fair random baseline)")
        print("=" * 76 + "\n")


async def fetch_paginated_ticks(
    client: DerivClient,
    symbol: str,
    target_ticks: int = 10000
) -> List[TickData]:
    """
    Fetch up to `target_ticks` historical ticks from Deriv by paginating backwards
    in batches of 5000 (Deriv API max count per request).
    """
    collected: Dict[int, TickData] = {}
    end_cursor = "latest"
    pip_size: Optional[int] = None

    while len(collected) < target_ticks:
        remaining = target_ticks - len(collected)
        batch_size = min(5000, remaining + 1)
        res = await client.fetch_ticks_history(symbol, count=batch_size, end=end_cursor)
        if "error" in res:
            raise RuntimeError(f"Deriv history error for {symbol}: {res['error'].get('message')}")

        history = res.get("history", {})
        prices = history.get("prices", [])
        times = history.get("times", [])
        if not prices or not times:
            break

        if pip_size is None:
            pip_size = resolve_pip_size(res.get("pip_size"), symbol)

        earliest_epoch: Optional[int] = None
        new_count = 0
        for p, t in zip(prices, times):
            epoch = int(t)
            if earliest_epoch is None or epoch < earliest_epoch:
                earliest_epoch = epoch
            if epoch not in collected:
                digit = StrategyEngine.extract_last_digit(p, pip_size)
                collected[epoch] = TickData(
                    symbol=symbol,
                    quote=float(p),
                    pip_size=pip_size,
                    last_digit=digit,
                    epoch=epoch
                )
                new_count += 1

        if new_count == 0 or earliest_epoch is None or len(prices) < 10:
            break
        end_cursor = str(earliest_epoch - 1)

    ordered = [collected[ep] for ep in sorted(collected.keys())]
    return ordered[-target_ticks:]


def print_audit_report(per_symbol_audits: List[Dict[str, Any]], stake: float, payout_mult: float) -> None:
    """Print complete multi-market randomness and walk-forward statistical audit."""
    be_prob = 1.0 / payout_mult
    win_profit = round(stake * (payout_mult - 1.0), 4)

    print("\n" + "=" * 92)
    print("STAGE 1: PRE-MODEL RAW TICK RANDOMNESS TESTS (IID UNIFORMITY DIAGNOSTICS)")
    print("=" * 92)
    print(f"{'Symbol':<10} {'Ticks':>8} {'Even%':>7} {'p(50%)':>8} {'Chi2(9)':>9} {'p(Chi2)':>8} {'Runs Z':>8} {'p(Runs)':>8} {'Lag1 r':>8}")
    print("-" * 92)
    for item in per_symbol_audits:
        r = item["randomness"]
        print(
            f"{item['symbol']:<10} {r['n']:>8,} {r['even_pct']:>6.2f}% {r['even_pvalue']:>8.4f} "
            f"{r['chi2_stat']:>9.3f} {r['chi2_pvalue']:>8.4f} {r['runs_z']:>8.3f} {r['runs_pvalue']:>8.4f} {r['lag1_autocorr']:>+8.4f}"
        )

    print("\n" + "=" * 92)
    print("STAGE 2: FROZEN-PARAMETER WALK-FORWARD BACKTEST (POOLED ACROSS ALL TESTED INDICES)")
    print(f"Stake=${stake:.2f} | Payout=${round(stake * payout_mult, 2):.2f} ({payout_mult:.4f}x) | Break-Even={be_prob:.2%} | Fair 50% Expected ROI=-5.71%")
    print("=" * 92)

    if not per_symbol_audits:
        return

    profile_keys = list(per_symbol_audits[0]["profiles"].keys())
    print(f"{'Decision Rule':<30} {'Trades':>8} {'Wins':>7} {'Win%':>7} {'p(>50%)':>8} {'p(>BE)':>8} {'Net $':>9} {'ROI/tr':>8}")
    print("-" * 92)

    for key in profile_keys:
        label = per_symbol_audits[0]["profiles"][key]["label"]
        all_trades: List[Dict[str, Any]] = []
        for item in per_symbol_audits:
            all_trades.extend(item["profiles"][key]["trades"])

        total_trades = len(all_trades)
        wins = sum(1 for t in all_trades if t["status"] == "won")
        win_rate = (wins / total_trades * 100.0) if total_trades > 0 else 0.0
        net_profit = sum((win_profit if t["status"] == "won" else -stake) for t in all_trades)
        roi_pct = ((net_profit / total_trades) / stake * 100.0) if total_trades > 0 else 0.0
        p50 = binomial_one_sided_pvalue(wins, total_trades, 0.50) if total_trades > 0 else 1.0
        pbe = binomial_one_sided_pvalue(wins, total_trades, be_prob) if total_trades > 0 else 1.0

        print(
            f"{label:<30} {total_trades:>8,} {wins:>7,} {win_rate:>6.2f}% "
            f"{p50:>8.4f} {pbe:>8.4f} {net_profit:>+9.2f} {roi_pct:>+7.2f}%"
        )

    avg_brier = sum(item["brier_score"] for item in per_symbol_audits) / len(per_symbol_audits)
    print("-" * 92)
    print(f"Pooled Mean Brier Score across markets: {avg_brier:.5f} (Fair 50/50 coin-flip baseline = 0.25000)")
    print("=" * 92 + "\n")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Parity Strategy Multi-Market Statistical & Walk-Forward Audit")
    parser.add_argument(
        "--symbols",
        type=str,
        default="1HZ100V,R_100,1HZ75V,R_75",
        help="Comma-separated Deriv symbols to audit"
    )
    parser.add_argument("--ticks", type=int, default=10000, help="Historical ticks per symbol (paginated)")
    parser.add_argument("--stake", type=float, default=0.35, help="Stake per trade in USD")
    parser.add_argument("--payout", type=float, default=1.8857, help="Payout multiplier (default: 1.8857x)")
    parser.add_argument("--buffer", type=int, default=2000, help="Frozen analyzer buffer size")
    args = parser.parse_args()

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    client = DerivClient(
        app_id=CONFIG.APP_ID,
        api_token=CONFIG.API_TOKEN,
        ws_url_template=CONFIG.WS_URL_TEMPLATE
    )

    logger.info(f"Connecting to Deriv WebSocket to audit {len(symbols)} markets ({args.ticks:,} ticks each)...")
    connected = await client.connect()
    if not connected:
        logger.error("Failed to connect to Deriv API.")
        return

    try:
        per_symbol_audits: List[Dict[str, Any]] = []
        for sym in symbols:
            logger.info(f"Fetching {args.ticks:,} historical ticks for [{sym}]...")
            ticks = await fetch_paginated_ticks(client, sym, target_ticks=args.ticks)
            logger.info(f"Loaded {len(ticks):,} chronological ticks for [{sym}]. Running randomness & walk-forward audit...")

            engine = ParityStrategyEngine(
                min_ticks_required=100,
                max_buffer_size=args.buffer,
                stake_amount=args.stake,
                default_payout_multiplier=args.payout,
                require_confidence_hurdle=False,
            )
            tester = ParityBacktester(strategy=engine, stake=args.stake, payout_multiplier=args.payout)
            audit = tester.run_threshold_audit(ticks)
            per_symbol_audits.append(audit)

        print_audit_report(per_symbol_audits, stake=args.stake, payout_mult=args.payout)

    finally:
        await client.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
