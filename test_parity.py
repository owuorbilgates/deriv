"""
Unit Test Suite for Quantitative Parity Engine (Even/Odd Strategy).
Tests all 5 mathematical models, Bayesian ensemble, EV calculations, and backtester.
"""

import asyncio
import contextlib
import io
import sys
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import TradingConfig
from main import DerivTradingBot, enforce_safety_guards, parse_arguments
from parity_analyzer import ParityAnalyzer, RegimeStatus
from parity_probability import EnsembleForecast, ParityProbabilityEngine
from parity_strategy import ParityStrategyEngine, binom_sf
from parity_backtest import (
    ParityBacktester,
    binomial_one_sided_pvalue,
    chi2_sf,
    run_randomness_tests,
)
from risk_manager import RiskManager
from strategy import SignalType, StrategySignal, TickData
from trade_executor import TradeExecutor


def generate_mock_ticks(digit_sequence, symbol="R_100", pip_size=2):
    """Helper to convert list of digits into TickData list."""
    ticks = []
    epoch = 1000
    for d in digit_sequence:
        epoch += 1
        ticks.append(TickData(
            symbol=symbol,
            quote=float(f"100.{d:02d}"),
            pip_size=pip_size,
            last_digit=d,
            epoch=epoch
        ))
    return ticks


class TestParityAnalyzer(unittest.TestCase):
    """Verify the 5 individual analytical parity models."""

    def test_model_a_rolling_distributions(self):
        analyzer = ParityAnalyzer()
        # 60 even digits (0) followed by 40 odd digits (1) = 100 ticks
        digits = [0] * 60 + [1] * 40
        ticks = generate_mock_ticks(digits)
        analyzer.seed_history(ticks)

        dist, persistence = analyzer.get_rolling_distributions()
        self.assertIn(50, dist)
        self.assertIn(100, dist)

        # Last 50 ticks are: 10 evens + 40 odds -> 10/50 = 20% even, 80% odd
        p_e_50, p_o_50, cnt_50 = dist[50]
        self.assertEqual(cnt_50, 50)
        self.assertAlmostEqual(p_e_50, 0.20, places=2)
        self.assertAlmostEqual(p_o_50, 0.80, places=2)

        # Last 100 ticks are: 60 evens + 40 odds -> 60/100 = 60% even, 40% odd
        p_e_100, p_o_100, cnt_100 = dist[100]
        self.assertEqual(cnt_100, 100)
        self.assertAlmostEqual(p_e_100, 0.60, places=2)
        self.assertAlmostEqual(p_o_100, 0.40, places=2)

    def test_model_b_transition_matrix(self):
        analyzer = ParityAnalyzer()
        # Strictly alternating pattern: E, O, E, O, E, O... (0, 1, 0, 1...)
        digits = [0, 1] * 50  # 100 ticks
        ticks = generate_mock_ticks(digits)
        analyzer.seed_history(ticks)

        matrix, next_p_even = analyzer.get_transition_matrix()
        # After Even (0), next is always Odd (1), so P(E|E) is close to 0, P(O|E) close to 1
        # After Odd (1), next is always Even (0), so P(E|O) is close to 1, P(O|O) close to 0
        self.assertLess(matrix["E->E"], 0.10)
        self.assertGreater(matrix["E->O"], 0.90)
        self.assertGreater(matrix["O->E"], 0.90)
        self.assertLess(matrix["O->O"], 0.10)

        # Since last tick is digit 1 (Odd), next_p_even should be P(E|O) > 0.90
        self.assertGreater(next_p_even, 0.90)

    def test_model_c_higher_order_sequences(self):
        analyzer = ParityAnalyzer()
        # Pattern: (0, 0) is always followed by 1 (O), except rare times
        # Repeat [0, 0, 1] 20 times (60 ticks)
        digits = [0, 0, 1] * 20
        ticks = generate_mock_ticks(digits)
        analyzer.seed_history(ticks)

        seq, p_even, obs, is_suff = analyzer.get_sequence_probability(max_order=2)
        self.assertEqual(seq, (0, 1))  # Last two parities are 0, 1
        self.assertGreaterEqual(obs, 10)
        self.assertTrue(is_suff)

    def test_model_d_digit_decomposition(self):
        analyzer = ParityAnalyzer()
        # Digit 7 is always followed by an Even digit (0 or 2)
        digits = [7, 0, 7, 2, 7, 4, 7, 6, 7, 8] * 5  # 50 ticks
        ticks = generate_mock_ticks(digits)
        analyzer.seed_history(ticks)

        p_even, obs, breakdown = analyzer.get_digit_decomposition()
        self.assertIn(7, breakdown)
        # P(E | D=7) must be very high
        self.assertGreater(breakdown[7], 0.85)

    def test_model_e_regime_detection(self):
        analyzer = ParityAnalyzer()
        # Normal fair data: 50 evens, 50 odds
        fair_digits = [0, 1] * 50
        analyzer.seed_history(generate_mock_ticks(fair_digits))
        regime_normal = analyzer.detect_regime()
        self.assertEqual(regime_normal.regime, "NORMAL")
        self.assertFalse(regime_normal.is_significant)

        # Heavily biased data: 90 evens out of 100 ticks (Z > 7.0)
        biased_digits = [0] * 90 + [1] * 10
        analyzer.seed_history(generate_mock_ticks(biased_digits))
        regime_biased = analyzer.detect_regime()
        self.assertEqual(regime_biased.regime, "PERSISTENT_DEVIATION")
        self.assertTrue(regime_biased.is_significant)
        self.assertGreater(regime_biased.z_score, 5.0)


class TestParityProbabilityEngine(unittest.TestCase):
    """Verify Bayesian estimation, Wilson score intervals, and ensemble weighting."""

    def test_wilson_score_interval_bounds(self):
        engine = ParityProbabilityEngine()
        lower, upper = engine.calculate_wilson_interval(0.60, 100)
        # For p=0.60, N=100: 95% CI is roughly [0.50, 0.69]
        self.assertGreater(lower, 0.49)
        self.assertLess(lower, 0.60)
        self.assertGreater(upper, 0.60)
        self.assertLess(upper, 0.71)
        self.assertLess(lower, upper)

    def test_ensemble_combination(self):
        engine = ParityProbabilityEngine()
        analyzer = ParityAnalyzer()
        # Interleaved 60% evens, 40% odds
        digits = ([0, 2, 4] + [1, 3]) * 20  # 100 ticks
        analyzer.seed_history(generate_mock_ticks(digits))
        report = analyzer.analyze()

        forecast = engine.forecast(report, min_total_ticks=50)
        self.assertTrue(forecast.is_valid)
        self.assertGreater(forecast.p_even, 0.40)
        self.assertLess(forecast.p_even, 0.75)
        self.assertAlmostEqual(forecast.p_even + forecast.p_odd, 1.0, places=4)
        self.assertLess(forecast.even_lower_bound, forecast.p_even)
        self.assertGreater(forecast.even_upper_bound, forecast.p_even)


class TestParityStrategyEngine(unittest.TestCase):
    """Verify execution hurdles, EV calculations, and signal generation."""

    def test_accumulating_wait_signal(self):
        strategy = ParityStrategyEngine(min_ticks_required=100)
        ticks = generate_mock_ticks([0] * 20)  # Only 20 ticks
        strategy.seed_history(ticks)
        signal = strategy.evaluate_strategy(strategy.tick_history)
        self.assertEqual(signal.signal_type, SignalType.WAIT)
        self.assertIn("accumulating", signal.reason.lower())

    def test_execute_even_when_edge_and_ev_positive(self):
        # Configure strategy without confidence hurdle for pure EV verification
        strategy = ParityStrategyEngine(
            min_ticks_required=50,
            require_confidence_hurdle=False,
            min_ev_threshold=0.001,
            default_payout_multiplier=1.95,  # 0.35 * 1.95 = 0.68 payout
            stake_amount=0.35
        )
        # Interleaved heavy even bias: 80% even over 100 ticks
        digits = ([0, 2, 4, 6] + [1]) * 20
        ticks = generate_mock_ticks(digits)
        strategy.seed_history(ticks)

        signal = strategy.evaluate_strategy(strategy.tick_history)
        self.assertEqual(signal.signal_type, SignalType.DIGITEVEN)
        self.assertGreater(signal.confidence, 0.65)
        self.assertIn("DIGITEVEN qualified", signal.reason)

    def test_execute_odd_when_odd_edge_positive(self):
        strategy = ParityStrategyEngine(
            min_ticks_required=50,
            require_confidence_hurdle=False,
            min_ev_threshold=0.001,
            default_payout_multiplier=1.95,
            stake_amount=0.35
        )
        # Interleaved heavy odd bias: 80% odd over 100 ticks
        digits = ([1, 3, 5, 7] + [0]) * 20
        ticks = generate_mock_ticks(digits)
        strategy.seed_history(ticks)

        signal = strategy.evaluate_strategy(strategy.tick_history)
        self.assertEqual(signal.signal_type, SignalType.DIGITODD)
        self.assertGreater(signal.confidence, 0.65)
        self.assertIn("DIGITODD qualified", signal.reason)

    def test_wait_when_fair_and_no_edge(self):
        import random
        strategy = ParityStrategyEngine(
            min_ticks_required=100,
            require_confidence_hurdle=True,
            min_ev_threshold=0.002,
            default_payout_multiplier=1.8857,  # BE = 53.03%
            stake_amount=0.35
        )
        # Unpredictable pseudo-random fair coin flips
        random.seed(42)
        fair_digits = [random.choice([0, 1]) for _ in range(200)]
        ticks = generate_mock_ticks(fair_digits)
        strategy.seed_history(ticks)

        signal = strategy.evaluate_strategy(strategy.tick_history)
        # Under random 50/50, 95% lower bound does not exceed 53.03% BE hurdle
        self.assertEqual(signal.signal_type, SignalType.WAIT)

    def test_parity_dashboard_output(self):
        strategy = ParityStrategyEngine(min_ticks_required=50)
        ticks = generate_mock_ticks([0, 1] * 50)
        strategy.seed_history(ticks)

        dashboard = strategy.get_parity_dashboard("1HZ100V")
        self.assertIn("QUANTITATIVE PARITY ENGINE MONITOR - 1HZ100V", dashboard)
        self.assertIn("Rolling Even Frequencies", dashboard)
        self.assertIn("Markov Transitions", dashboard)
        self.assertIn("Ensemble Forecast P(EVEN)", dashboard)
        self.assertIn("Ensemble Forecast P(ODD)", dashboard)
        self.assertIn("Strategy Execution Decision", dashboard)


class TestParityBacktester(unittest.TestCase):
    """Verify walk-forward backtest simulation and Brier score."""

    def test_backtest_simulation_execution(self):
        # 300 ticks with alternating bias
        digits = [0, 0, 1] * 100  # 300 ticks
        ticks = generate_mock_ticks(digits)

        tester = ParityBacktester(stake=0.35, payout_multiplier=1.90)
        results = tester.run_simulation(ticks)

        self.assertEqual(results["total_ticks"], 300)
        self.assertGreater(results["simulated_steps"], 150)
        self.assertIn("brier_score", results)
        self.assertIn("win_rate_pct", results)
        self.assertIn("net_profit_usd", results)
        self.assertIn("binom_p_vs_50", results)
        self.assertIn("binom_p_vs_breakeven", results)

    def test_statistical_helpers_and_randomness_suite(self):
        # Chi-square df=9 critical value at alpha=0.05 is 16.919
        self.assertAlmostEqual(chi2_sf(16.919, df=9), 0.05, places=3)

        # Binomial exact and large-N tests
        # 5000 wins out of 10000 at p0=0.50 -> p ~ 0.50
        p_fair = binomial_one_sided_pvalue(5000, 10000, 0.50)
        self.assertGreater(p_fair, 0.45)
        self.assertLess(p_fair, 0.55)
        # 5500 wins out of 10000 at p0=0.5303 -> highly significant (< 0.001)
        p_edge = binomial_one_sided_pvalue(5500, 10000, 0.5303)
        self.assertLess(p_edge, 0.001)

        # Uniform digits 0..9 repeated -> Chi2 = 0, p = 1.0
        uniform_ticks = generate_mock_ticks(list(range(10)) * 50)
        res_uni = run_randomness_tests(uniform_ticks)
        self.assertTrue(res_uni["valid"])
        self.assertAlmostEqual(res_uni["chi2_stat"], 0.0, places=3)
        self.assertAlmostEqual(res_uni["chi2_pvalue"], 1.0, places=3)
        self.assertAlmostEqual(res_uni["even_pct"], 50.0, places=2)

        # Skewed stream -> tiny chi2 p-value
        skewed_ticks = generate_mock_ticks([0] * 450 + [1] * 50)
        res_skew = run_randomness_tests(skewed_ticks)
        self.assertLess(res_skew["chi2_pvalue"], 0.0001)
        self.assertLess(res_skew["even_pvalue"], 0.0001)

    def test_threshold_audit_pipeline(self):
        digits = ([0, 2, 4, 6] + [1]) * 60  # 300 biased ticks
        ticks = generate_mock_ticks(digits)
        tester = ParityBacktester(stake=0.35, payout_multiplier=1.8857)
        audit = tester.run_threshold_audit(ticks, prob_thresholds=(0.5303, 0.55))

        self.assertIn("randomness", audit)
        self.assertIn("profiles", audit)
        self.assertIn("wilson_hurdle_default", audit["profiles"])
        self.assertIn("point_p_0.5303", audit["profiles"])
        self.assertGreater(audit["profiles"]["point_p_0.5303"]["total_trades"], 0)


class TestParityExperimentalPipeline(unittest.TestCase):
    """Tests for exec-test cadence, block reasons, min_probability, binom_sf, ledger, and safety guards."""

    def test_exec_test_cadence_and_tag(self):
        import random
        strategy = ParityStrategyEngine(
            min_ticks_required=100,
            require_confidence_hurdle=True,
            exec_test_mode=True,
            exec_test_every_n=5,
        )
        # Pseudo-random fair coin flips: no edge, so non-N ticks return WAIT
        random.seed(42)
        fair_digits = [random.choice([0, 1]) for _ in range(200)]
        strategy.seed_history(generate_mock_ticks(fair_digits))

        signals = [strategy.evaluate_strategy(strategy.tick_history) for _ in range(10)]
        for idx, sig in enumerate(signals, start=1):
            if idx % 5 == 0:
                self.assertIn(sig.signal_type, (SignalType.DIGITEVEN, SignalType.DIGITODD))
                self.assertIn("[EXEC-TEST] NEGATIVE-EV EXPERIMENT", sig.reason)
            else:
                self.assertEqual(sig.signal_type, SignalType.WAIT)

    def test_exec_test_picks_higher_p_and_respects_allow_flags(self):
        strategy = ParityStrategyEngine(
            min_ticks_required=50,
            exec_test_mode=True,
            exec_test_every_n=1,
            allow_even=False,
            allow_odd=True,
        )
        # Heavy even bias, but allow_even=False -> must pick DIGITODD
        strategy.seed_history(generate_mock_ticks([0, 2, 4, 6, 1] * 20))
        sig = strategy.evaluate_strategy(strategy.tick_history)
        self.assertEqual(sig.signal_type, SignalType.DIGITODD)
        self.assertIn("[EXEC-TEST] NEGATIVE-EV EXPERIMENT", sig.reason)

    def test_block_reason_strings_and_dashboard_consistency(self):
        import random
        strategy = ParityStrategyEngine(
            min_ticks_required=100,
            require_confidence_hurdle=True,
            min_ev_threshold=0.002,
            default_payout_multiplier=1.8857,
        )
        random.seed(42)
        fair_digits = [random.choice([0, 1]) for _ in range(200)]
        strategy.seed_history(generate_mock_ticks(fair_digits))
        sig = strategy.evaluate_strategy(strategy.tick_history)
        self.assertEqual(sig.signal_type, SignalType.WAIT)
        self.assertIn("blocked by -> ", sig.reason)
        self.assertIn("Even:", sig.reason)
        self.assertIn("Odd:", sig.reason)

        dashboard = strategy.get_parity_dashboard("1HZ100V")
        self.assertIn("blocked by -> ", dashboard)

    def test_min_probability_path_and_experiment_tag(self):
        # Moderate even bias (~58% even), CI lower bound might be < BE or EV negative at 1.8857,
        # with confidence hurdle off and min_probability=0.51 it should qualify with EXPERIMENT tag.
        strategy = ParityStrategyEngine(
            min_ticks_required=50,
            require_confidence_hurdle=False,
            min_probability=0.51,
            default_payout_multiplier=1.8857,
            stake_amount=0.35,
        )
        digits = ([0, 2, 4] + [1, 3]) * 20  # 60% even
        strategy.seed_history(generate_mock_ticks(digits))
        sig = strategy.evaluate_strategy(strategy.tick_history)
        self.assertEqual(sig.signal_type, SignalType.DIGITEVEN)
        self.assertIn("EXPERIMENT", sig.reason)
        self.assertNotIn("PARITY EXECUTION", sig.reason)

        dashboard = strategy.get_parity_dashboard("1HZ100V")
        self.assertIn("EXPERIMENT DIGITEVEN", dashboard)

    def test_cached_report_forecast_reused(self):
        strategy = ParityStrategyEngine(min_ticks_required=50)
        strategy.seed_history(generate_mock_ticks([0, 1] * 30))
        _, sig = strategy.on_new_tick("1HZ100V", 100.12, 2, 2000)
        self.assertIsNotNone(strategy.last_report)
        self.assertIsNotNone(strategy.last_forecast)

        with patch.object(strategy.analyzer, "analyze", wraps=strategy.analyzer.analyze) as spy_analyze:
            summary = strategy.get_distribution_summary()
            dash = strategy.get_parity_dashboard("1HZ100V")
            self.assertEqual(spy_analyze.call_count, 0)
            self.assertIn("PARITY", summary)
            self.assertIn("QUANTITATIVE PARITY ENGINE MONITOR", dash)

    def test_binom_sf_known_values(self):
        self.assertAlmostEqual(binom_sf(10, 10, 0.5), 1.0 / 1024.0, places=10)
        self.assertAlmostEqual(binom_sf(2, 3, 0.5), 0.5, places=10)
        self.assertAlmostEqual(binom_sf(0, 10, 0.5), 1.0, places=10)
        self.assertAlmostEqual(binom_sf(11, 10, 0.5), 0.0, places=10)
        self.assertAlmostEqual(binom_sf(50, 100, 0.5), 0.53979461869, places=6)
        self.assertLess(binom_sf(70, 100, 0.5), 1e-4)

    def test_ledger_accumulation_with_real_profit_and_fallback(self):
        strategy = ParityStrategyEngine(stake_amount=0.35, default_payout_multiplier=1.8857)
        # Real profit provided
        strategy.on_trade_completed(status="won", barrier=0, profit=0.33, side="DIGITEVEN", p=0.52)
        strategy.on_trade_completed(status="lost", barrier=0, profit=-0.35, side="DIGITODD", p=0.51)
        # Fallback when profit=None
        strategy.on_trade_completed(status="won", barrier=0, profit=None, side="DIGITEVEN", p=0.53)

        self.assertEqual(len(strategy.ledger), 3)
        self.assertEqual(strategy.ledger[0], {"side": "DIGITEVEN", "p": 0.52, "won": True, "profit": 0.33})
        self.assertEqual(strategy.ledger[1], {"side": "DIGITODD", "p": 0.51, "won": False, "profit": -0.35})
        self.assertAlmostEqual(strategy.ledger[2]["profit"], 0.31, places=2)
        self.assertAlmostEqual(strategy.net_profit, 0.33 - 0.35 + 0.31, places=4)

        # Trigger 100-trade milestone log
        with self.assertLogs("ParityStrategyEngine", level="INFO") as cm:
            for i in range(97):
                strategy.on_trade_completed(
                    status="won" if i % 2 == 0 else "lost",
                    profit=0.31 if i % 2 == 0 else -0.35,
                    side="DIGITEVEN",
                    p=0.50,
                )
        self.assertTrue(any("[PARITY LEDGER @ 100 TRADES]" in msg for msg in cm.output))

    def test_cli_safety_refusal_guards(self):
        # 1. Plain run without --paper/--sim/--live when paper & sim are False -> REFUSED exit 2
        base_cfg = TradingConfig(PAPER_TRADING_MODE=False, SIMULATION_MODE=False)
        args_plain = parse_arguments([])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                enforce_safety_guards(args_plain, base_cfg)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("REFUSED", buf.getvalue())

        # 2. --exec-test on non-paper/non-sim (even with --live) -> REFUSED exit 2
        args_exec_live = parse_arguments(["--live", "--exec-test"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                enforce_safety_guards(args_exec_live, base_cfg)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("REFUSED", buf.getvalue())

        # 3. --min-prob on non-paper/non-sim -> REFUSED exit 2
        args_min_prob_live = parse_arguments(["--live", "--min-prob", "0.51"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                enforce_safety_guards(args_min_prob_live, base_cfg)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("REFUSED", buf.getvalue())

        # 4. --live alone with PAPER=False, SIM=False -> allowed
        args_live = parse_arguments(["--live"])
        enforce_safety_guards(args_live, base_cfg)

        # 5. --exec-test and --min-prob with PAPER=True -> allowed
        paper_cfg = TradingConfig(PAPER_TRADING_MODE=True, SIMULATION_MODE=False)
        args_paper_exp = parse_arguments(["--real-sim", "--exec-test", "--min-prob", "0.51"])
        enforce_safety_guards(args_paper_exp, paper_cfg)


class TestParityExecutorAndRiskGuards(unittest.IsolatedAsyncioTestCase):
    """Verify TradeExecutor parity wiring, Barrier log suppression, and live _pending_open guard."""

    async def test_paper_settlement_updates_ledger_and_suppresses_barrier_zero_log(self):
        cfg = TradingConfig(PAPER_TRADING_MODE=True, SIMULATION_MODE=False, STAKE_AMOUNT=0.35, DURATION=1)
        rm = RiskManager(base_stake=0.35, paper_trading=True, cooldown_seconds=0.0)
        strat = ParityStrategyEngine(stake_amount=0.35)
        client = MagicMock()
        executor = TradeExecutor(client=client, risk_manager=rm, config=cfg, strategy=strat)

        sig = StrategySignal(
            signal_type=SignalType.DIGITEVEN,
            predicted_barrier=0,
            confidence=0.54,
            reason="[EXEC-TEST] NEGATIVE-EV EXPERIMENT",
        )
        entry_tick = TickData(symbol="1HZ100V", quote=100.11, pip_size=2, last_digit=1, epoch=1000)
        opened = await executor.execute_signal(sig, entry_tick, "1HZ100V")
        self.assertTrue(opened)

        exit_tick = TickData(symbol="1HZ100V", quote=100.12, pip_size=2, last_digit=2, epoch=1001)
        with self.assertLogs("TradeExecutor", level="INFO") as cm:
            await executor.on_simulated_tick(exit_tick)

        self.assertEqual(len(strat.ledger), 1)
        self.assertEqual(strat.ledger[0]["side"], "DIGITEVEN")
        self.assertAlmostEqual(strat.ledger[0]["p"], 0.54, places=4)
        self.assertTrue(strat.ledger[0]["won"])
        self.assertFalse(any("Barrier: [0]" in line for line in cm.output))

    async def test_live_path_omits_barrier_and_blocks_concurrent_buys(self):
        cfg = TradingConfig(PAPER_TRADING_MODE=False, SIMULATION_MODE=False, STAKE_AMOUNT=0.35, DURATION=1)
        rm = RiskManager(base_stake=0.35, paper_trading=False, cooldown_seconds=0.0)
        strat = ParityStrategyEngine(stake_amount=0.35)

        buy_started = asyncio.Event()
        allow_buy_finish = asyncio.Event()

        async def slow_buy(**kwargs):
            buy_started.set()
            await allow_buy_finish.wait()
            return {"buy": {"contract_id": 99901, "balance_after": 99.65}}

        client = MagicMock()
        client.buy_contract = AsyncMock(side_effect=slow_buy)
        executor = TradeExecutor(client=client, risk_manager=rm, config=cfg, strategy=strat)

        sig = StrategySignal(
            signal_type=SignalType.DIGITODD,
            predicted_barrier=0,
            confidence=0.56,
            reason="PARITY EXECUTION",
        )
        tick = TickData(symbol="1HZ100V", quote=100.13, pip_size=2, last_digit=3, epoch=1000)

        t1 = asyncio.create_task(executor.execute_signal(sig, tick, "1HZ100V"))
        await buy_started.wait()

        # While first buy_contract is awaiting, second signal must be blocked synchronously
        res2 = await executor.execute_signal(sig, tick, "1HZ100V")
        self.assertFalse(res2)
        self.assertEqual(client.buy_contract.call_count, 1)
        self.assertIsNone(client.buy_contract.call_args.kwargs["barrier"])

        allow_buy_finish.set()
        res1 = await t1
        self.assertTrue(res1)

        # Settle contract and verify ledger received live profit and _pending_open cleared
        await executor.handle_contract_update({
            "proposal_open_contract": {
                "contract_id": 99901,
                "is_sold": 1,
                "status": "won",
                "profit": 0.31,
                "payout": 0.66,
                "buy_price": 0.35,
                "exit_tick_display_value": "100.15",
            }
        })
        self.assertFalse(rm._pending_open)
        self.assertEqual(len(strat.ledger), 1)
        self.assertAlmostEqual(strat.ledger[0]["profit"], 0.31, places=4)
        self.assertEqual(strat.ledger[0]["side"], "DIGITODD")


if __name__ == "__main__":
    unittest.main()
