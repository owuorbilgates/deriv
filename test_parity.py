"""
Unit Test Suite for Quantitative Parity Engine (Even/Odd Strategy).
Tests all 5 mathematical models, Bayesian ensemble, EV calculations, and backtester.
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from parity_analyzer import ParityAnalyzer, RegimeStatus
from parity_probability import EnsembleForecast, ParityProbabilityEngine
from parity_strategy import ParityStrategyEngine
from parity_backtest import (
    ParityBacktester,
    binomial_one_sided_pvalue,
    chi2_sf,
    run_randomness_tests,
)
from strategy import SignalType, TickData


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


if __name__ == "__main__":
    unittest.main()
