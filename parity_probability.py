"""
Parity Quantitative Engine: Bayesian Probability & Ensemble Forecasting.

Combines the five individual parity models into a unified probabilistic forecast:
1. Model A: Multi-window Bayesian Rolling Probability (Weight: 30%)
2. Model B: First-Order Markov Transition Model (Weight: 25%)
3. Model C: Higher-Order Sequence Model (Weight: 20%)
4. Model D: Digit-Level Conditional Model (Weight: 15%)
5. Model E: Statistical Regime Model (Weight: 10%)

Computes lower 95% Wilson score confidence bounds to enforce conservative risk criteria.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, Optional, Tuple

from parity_analyzer import ParityAnalysisReport


@dataclass
class EnsembleForecast:
    """Output of the probability ensemble."""
    p_even: float                       # Combined P(Even)
    p_odd: float                        # Combined P(Odd) = 1 - P(Even)
    even_lower_bound: float             # Lower 95% Wilson confidence bound for Even
    even_upper_bound: float             # Upper 95% Wilson confidence bound for Even
    odd_lower_bound: float              # Lower 95% Wilson confidence bound for Odd
    odd_upper_bound: float              # Upper 95% Wilson confidence bound for Odd
    effective_sample_size: int          # Sample size used for confidence calculation
    model_predictions: Dict[str, float] # Individual model predictions
    model_weights: Dict[str, float]     # Active normalized weights after data sufficiency checks
    is_valid: bool                      # False if data insufficient or all models invalid


class ParityProbabilityEngine:
    """
    Bayesian Estimator and Multi-Model Ensemble Combiner.
    Calculates robust probability estimates and conservative confidence bounds.
    """

    # Baseline Research Weights (Sum = 1.00)
    DEFAULT_WEIGHTS = {
        "rolling_distribution": 0.30,
        "markov_transition": 0.25,
        "higher_order_sequence": 0.20,
        "digit_decomposition": 0.15,
        "statistical_regime": 0.10,
    }

    # Z-value for 95% two-tailed confidence interval (alpha = 0.05)
    Z_95 = 1.95996

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or dict(self.DEFAULT_WEIGHTS)
        # Verify weight normalization
        total_w = sum(self.weights.values())
        if total_w > 0:
            self.weights = {k: v / total_w for k, v in self.weights.items()}

    @staticmethod
    def calculate_wilson_interval(p_hat: float, n: int, confidence_z: float = 1.95996) -> Tuple[float, float]:
        """
        Compute Wilson Score Interval for a binomial proportion.
        More robust than normal approximation, especially near 0 or 1, or for moderate N.
        
        Args:
            p_hat: Observed or estimated proportion (0.0 to 1.0)
            n: Effective sample size
            confidence_z: Critical value (default: 1.96 for 95% CI)
            
        Returns:
            (lower_bound, upper_bound)
        """
        if n <= 0:
            return 0.0, 1.0

        p_hat = max(0.0, min(1.0, p_hat))
        z2 = confidence_z ** 2
        denom = 1.0 + (z2 / n)
        center = (p_hat + (z2 / (2.0 * n))) / denom
        
        # Radicand for margin of error
        radicand = (p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * (n ** 2)))
        radicand = max(0.0, radicand)
        margin = (confidence_z * math.sqrt(radicand)) / denom

        lower = max(0.0, center - margin)
        upper = min(1.0, center + margin)
        return round(lower, 4), round(upper, 4)

    def compute_model_a_probability(self, report: ParityAnalysisReport) -> Tuple[float, int]:
        """
        Model A: Multi-window Bayesian estimate.
        Blends rolling windows with exponential decaying weights (shorter windows react faster,
        longer windows reduce variance).
        """
        if not report.rolling_distributions:
            return 0.5, 0

        # Weights for windows: 50 -> 0.35, 100 -> 0.25, 250 -> 0.20, 500 -> 0.10, 1000 -> 0.10
        window_weights = {50: 0.35, 100: 0.25, 250: 0.20, 500: 0.10, 1000: 0.07, 5000: 0.03}
        weighted_p = 0.0
        weight_sum = 0.0
        max_n = 0

        for w, (p_e, p_o, cnt) in report.rolling_distributions.items():
            ww = window_weights.get(w, 0.05)
            weighted_p += ww * p_e
            weight_sum += ww
            max_n = max(max_n, cnt)

        if weight_sum > 0:
            return round(weighted_p / weight_sum, 4), max_n
        return 0.5, 0

    def compute_model_e_probability(self, report: ParityAnalysisReport) -> float:
        """
        Model E: Statistical Regime adjustment.
        If persistent deviation is detected, provides directional confirmation;
        if normal, anchors to 0.50.
        """
        regime = report.regime
        if regime.regime == "PERSISTENT_DEVIATION":
            # Significant deviation: reinforce the direction
            return regime.even_ratio
        elif regime.regime == "TEMPORARY_DEVIATION":
            # Moderate deviation: half weight toward observed, half toward 0.50
            return 0.5 * regime.even_ratio + 0.5 * 0.50
        else:
            # Normal or insufficient data: strictly fair 50/50 baseline
            return 0.50

    def forecast(self, report: ParityAnalysisReport, min_total_ticks: int = 50) -> EnsembleForecast:
        """
        Combine all five models and compute confidence intervals.
        
        Args:
            report: ParityAnalysisReport produced by ParityAnalyzer
            min_total_ticks: Minimum ticks required before generating actionable forecast
            
        Returns:
            EnsembleForecast with p_even, p_odd, confidence bounds, and diagnostics
        """
        if report.total_ticks < min_total_ticks:
            return EnsembleForecast(
                p_even=0.5,
                p_odd=0.5,
                even_lower_bound=0.0,
                even_upper_bound=1.0,
                odd_lower_bound=0.0,
                odd_upper_bound=1.0,
                effective_sample_size=report.total_ticks,
                model_predictions={},
                model_weights={},
                is_valid=False
            )

        # 1. Evaluate individual model probabilities
        p_a, n_a = self.compute_model_a_probability(report)
        p_b = report.transition_p_even
        p_c = report.sequence_p_even
        p_d = report.digit_p_even
        p_e = self.compute_model_e_probability(report)

        predictions = {
            "rolling_distribution": p_a,
            "markov_transition": p_b,
            "higher_order_sequence": p_c,
            "digit_decomposition": p_d,
            "statistical_regime": p_e,
        }

        # 2. Dynamic Weight Adaptation based on data sufficiency
        active_weights = dict(self.weights)

        # If sequence model has insufficient observations, discount its weight
        if not report.sequence_sufficient:
            active_weights["higher_order_sequence"] = 0.0

        # If digit model has very few observations (< 10), discount
        if report.digit_observations < 10:
            active_weights["digit_decomposition"] = 0.0

        # If regime is insufficient data, discount
        if report.regime.regime == "INSUFFICIENT_DATA":
            active_weights["statistical_regime"] = 0.0

        # Re-normalize active weights
        total_active_w = sum(active_weights.values())
        if total_active_w <= 0:
            # Fallback to pure rolling distribution
            active_weights = {"rolling_distribution": 1.0}
            total_active_w = 1.0

        normalized_weights = {k: v / total_active_w for k, v in active_weights.items()}

        # 3. Compute Ensemble P(Even)
        combined_p_even = 0.0
        for model_name, w in normalized_weights.items():
            combined_p_even += w * predictions.get(model_name, 0.5)

        combined_p_even = max(0.01, min(0.99, round(combined_p_even, 4)))
        combined_p_odd = round(1.0 - combined_p_even, 4)

        # 4. Compute 95% Wilson Confidence Bounds
        # Effective sample size: min of recent rolling window (e.g. 500) and total ticks
        eff_n = min(500, report.total_ticks)
        e_lower, e_upper = self.calculate_wilson_interval(combined_p_even, eff_n, self.Z_95)
        o_lower, o_upper = self.calculate_wilson_interval(combined_p_odd, eff_n, self.Z_95)

        return EnsembleForecast(
            p_even=combined_p_even,
            p_odd=combined_p_odd,
            even_lower_bound=e_lower,
            even_upper_bound=e_upper,
            odd_lower_bound=o_lower,
            odd_upper_bound=o_upper,
            effective_sample_size=eff_n,
            model_predictions=predictions,
            model_weights=normalized_weights,
            is_valid=True
        )
