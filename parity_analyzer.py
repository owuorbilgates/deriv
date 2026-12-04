"""
Parity Quantitative Engine: Multi-Model Parity Analyzer.

Implements the five analytical models:
- Model A: Multi-window rolling parity distribution (50, 100, 250, 500, 1000, 5000 ticks).
- Model B: Parity transition matrix (First-order Markov transitions P(E|E), P(E|O)).
- Model C: Higher-order parity sequences (n-grams across 2-5 ticks with Laplace smoothing).
- Model D: Digit-level parity decomposition (P(E | D_prev = d) for individual digits 0-9).
- Model E: Statistical regime detection (Z-score test against fair 50/50 baseline).
"""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import math
from typing import Any, Deque, Dict, List, Optional, Tuple

from strategy import TickData


@dataclass
class RegimeStatus:
    """Result of statistical regime analysis."""
    regime: str                     # "NORMAL", "TEMPORARY_DEVIATION", "PERSISTENT_DEVIATION", "INSUFFICIENT_DATA"
    z_score: float                  # Standard normal z-score against 50/50 null
    sample_size: int                # Number of observations used
    even_ratio: float               # Observed proportion of even digits
    p_value_approx: float           # Approximate two-tailed p-value
    is_significant: bool            # True if |z| >= 1.96 (95% confidence)


@dataclass
class ParityAnalysisReport:
    """Consolidated outputs across all five parity models."""
    current_tick: Optional[TickData]
    current_parity: int             # 0 for Even, 1 for Odd
    current_digit: int              # 0 to 9
    total_ticks: int
    
    # Model A: Rolling Distributions {window_size: (p_even, p_odd, count)}
    rolling_distributions: Dict[int, Tuple[float, float, int]]
    persistence_score: float        # Fraction of windows that agree on deviation direction
    
    # Model B: First-Order Transition Matrix
    transition_matrix: Dict[str, float]  # {"E->E": p, "E->O": p, "O->E": p, "O->O": p}
    transition_p_even: float        # P(Next=Even | Current Parity)
    
    # Model C: Higher-Order Sequence
    active_sequence: Tuple[int, ...]
    sequence_p_even: float          # P(Next=Even | Active Sequence)
    sequence_observations: int      # Count of historical occurrences of this sequence
    sequence_sufficient: bool       # True if observations >= min_threshold
    
    # Model D: Digit-Level Decomposition
    digit_p_even: float             # P(Next=Even | Current Digit)
    digit_observations: int         # Count of occurrences of this specific digit
    digit_breakdown: Dict[int, float] # {digit: P(E | digit)}
    
    # Model E: Statistical Regime
    regime: RegimeStatus


class ParityAnalyzer:
    """
    Quantitative Parity Analysis Engine for Deriv Synthetic Indices.
    Processes live and historical tick streams to build stateful statistical models.
    """

    ROLLING_WINDOWS = (50, 100, 250, 500, 1000, 5000)
    MAX_SEQUENCE_ORDER = 5
    MIN_SEQUENCE_OBSERVATIONS = 10
    MIN_DIGIT_OBSERVATIONS = 10

    def __init__(self, max_buffer_size: int = 5000):
        self.max_buffer_size = max_buffer_size
        self.tick_history: Deque[TickData] = deque(maxlen=max_buffer_size)
        
        # Parity values: 0 = Even, 1 = Odd
        self.parity_history: Deque[int] = deque(maxlen=max_buffer_size)
        self.digit_history: Deque[int] = deque(maxlen=max_buffer_size)

        # Transition counts: (prev_parity, next_parity) -> count
        self.transition_counts: Dict[Tuple[int, int], int] = defaultdict(int)

        # Sequence counts: tuple of previous parities -> {next_parity: count}
        # e.g., (0, 1, 0) -> {0: count_even, 1: count_odd}
        self.sequence_counts: Dict[Tuple[int, ...], Counter] = defaultdict(Counter)

        # Digit conditional counts: prev_digit -> {next_parity: count}
        self.digit_to_parity_counts: Dict[int, Counter] = defaultdict(Counter)

    def clear(self) -> None:
        """Reset internal history and counters."""
        self.tick_history.clear()
        self.parity_history.clear()
        self.digit_history.clear()
        self.transition_counts.clear()
        self.sequence_counts.clear()
        self.digit_to_parity_counts.clear()

    def seed_history(self, ticks: List[TickData]) -> None:
        """Pre-seed analyzer with historical ticks."""
        self.clear()
        for t in ticks:
            self.add_tick(t)

    def add_tick(self, tick: TickData) -> None:
        """Process a single incoming tick and update all model counts."""
        parity = 0 if (tick.last_digit % 2 == 0) else 1
        digit = tick.last_digit

        # If we have previous history, update transition and sequence models
        if self.parity_history:
            prev_parity = self.parity_history[-1]
            prev_digit = self.digit_history[-1]

            # 1. Update First-Order Transition
            self.transition_counts[(prev_parity, parity)] += 1

            # 2. Update Digit Decomposition
            self.digit_to_parity_counts[prev_digit][parity] += 1

            # 3. Update Higher-Order Sequences (orders 2 to 5)
            # Look at past k parities as context for this new parity
            p_list = list(self.parity_history)
            for order in range(2, min(self.MAX_SEQUENCE_ORDER + 1, len(p_list) + 1)):
                seq_context = tuple(p_list[-order:])
                self.sequence_counts[seq_context][parity] += 1

        self.tick_history.append(tick)
        self.parity_history.append(parity)
        self.digit_history.append(digit)

    # -------------------------------------------------------------------------
    # Model A: Rolling Parity Distributions
    # -------------------------------------------------------------------------
    def get_rolling_distributions(self) -> Tuple[Dict[int, Tuple[float, float, int]], float]:
        """
        Compute Even/Odd proportions across multiple rolling windows.
        Returns:
            dict: {window_size: (p_even, p_odd, count)}
            persistence_score: float (0.0 to 1.0, agreement across scales)
        """
        results: Dict[int, Tuple[float, float, int]] = {}
        total = len(self.parity_history)
        if total == 0:
            return {}, 0.0

        p_list = list(self.parity_history)
        even_biases = []

        for w in self.ROLLING_WINDOWS:
            sub = p_list[-w:] if total >= w else p_list
            cnt = len(sub)
            if cnt == 0:
                continue
            evens = sum(1 for p in sub if p == 0)
            p_even = evens / cnt
            p_odd = 1.0 - p_even
            results[w] = (round(p_even, 4), round(p_odd, 4), cnt)

            if p_even > 0.500:
                even_biases.append(1)
            elif p_even < 0.500:
                even_biases.append(-1)
            else:
                even_biases.append(0)

        # Persistence: fraction of windows pointing towards the dominant side
        if even_biases:
            pos = sum(1 for b in even_biases if b > 0)
            neg = sum(1 for b in even_biases if b < 0)
            persistence = max(pos, neg) / len(even_biases)
        else:
            persistence = 0.0

        return results, round(persistence, 2)

    # -------------------------------------------------------------------------
    # Model B: Parity Transition Matrix (Markov First Order)
    # -------------------------------------------------------------------------
    def get_transition_matrix(self) -> Tuple[Dict[str, float], float]:
        """
        Compute first-order Markov transition probabilities with Laplace smoothing.
        Returns:
            matrix: {"E->E": p, "E->O": p, "O->E": p, "O->O": p}
            next_p_even: P(Next=Even | Current State)
        """
        # Laplace smoothing: (count + 1) / (total + 2)
        ee = self.transition_counts.get((0, 0), 0)
        eo = self.transition_counts.get((0, 1), 0)
        total_e = ee + eo

        p_ee = (ee + 1.0) / (total_e + 2.0)
        p_eo = 1.0 - p_ee

        oe = self.transition_counts.get((1, 0), 0)
        oo = self.transition_counts.get((1, 1), 0)
        total_o = oe + oo

        p_oe = (oe + 1.0) / (total_o + 2.0)
        p_oo = 1.0 - p_oe

        matrix = {
            "E->E": round(p_ee, 4),
            "E->O": round(p_eo, 4),
            "O->E": round(p_oe, 4),
            "O->O": round(p_oo, 4)
        }

        # Predict next tick based on current tick parity
        if not self.parity_history:
            return matrix, 0.5

        current_parity = self.parity_history[-1]
        next_p_even = p_ee if current_parity == 0 else p_oe
        return matrix, round(next_p_even, 4)

    # -------------------------------------------------------------------------
    # Model C: Higher-Order Parity Sequences
    # -------------------------------------------------------------------------
    def get_sequence_probability(self, max_order: int = 3) -> Tuple[Tuple[int, ...], float, int, bool]:
        """
        Estimate P(Next=Even | Sequence) using highest order with sufficient data.
        Falls back to lower orders if higher order observations < MIN_SEQUENCE_OBSERVATIONS.
        Returns:
            active_sequence: tuple of recent parities (e.g. (0, 1, 0))
            p_even: smoothed probability
            observations: number of times this sequence occurred
            is_sufficient: bool
        """
        if len(self.parity_history) < 2:
            return (), 0.5, 0, False

        p_list = list(self.parity_history)

        # Try from highest order down to order 2
        for order in range(min(max_order, len(p_list)), 1, -1):
            seq = tuple(p_list[-order:])
            counts = self.sequence_counts.get(seq)
            if counts:
                evens = counts.get(0, 0)
                odds = counts.get(1, 0)
                total = evens + odds
                if total >= self.MIN_SEQUENCE_OBSERVATIONS:
                    # Laplace smoothing
                    p_even = (evens + 1.0) / (total + 2.0)
                    return seq, round(p_even, 4), total, True

        # Fallback to order 2 even if small sample
        if len(p_list) >= 2:
            seq = tuple(p_list[-2:])
            counts = self.sequence_counts.get(seq)
            total = sum(counts.values()) if counts else 0
            evens = counts.get(0, 0) if counts else 0
            p_even = (evens + 1.0) / (total + 2.0)
            return seq, round(p_even, 4), total, (total >= self.MIN_SEQUENCE_OBSERVATIONS)

        return (), 0.5, 0, False

    # -------------------------------------------------------------------------
    # Model D: Digit-Level Parity Decomposition
    # -------------------------------------------------------------------------
    def get_digit_decomposition(self) -> Tuple[float, int, Dict[int, float]]:
        """
        Estimate P(Next=Even | Current Exact Digit 0-9) with Laplace smoothing.
        Returns:
            p_even: conditional probability for the current last digit
            observations: total times this digit has appeared
            breakdown: {d: P(E | d)} for all digits 0-9
        """
        breakdown: Dict[int, float] = {}
        for d in range(10):
            counts = self.digit_to_parity_counts.get(d)
            evens = counts.get(0, 0) if counts else 0
            total = sum(counts.values()) if counts else 0
            p_e = (evens + 1.0) / (total + 2.0)
            breakdown[d] = round(p_e, 4)

        if not self.digit_history:
            return 0.5, 0, breakdown

        curr_digit = self.digit_history[-1]
        counts = self.digit_to_parity_counts.get(curr_digit)
        evens = counts.get(0, 0) if counts else 0
        total = sum(counts.values()) if counts else 0
        p_even = (evens + 1.0) / (total + 2.0)
        return round(p_even, 4), total, breakdown

    # -------------------------------------------------------------------------
    # Model E: Statistical Regime Detection
    # -------------------------------------------------------------------------
    def detect_regime(self, sample_window: int = 500) -> RegimeStatus:
        """
        Perform hypothesis test against uniform 50/50 fair distribution:
        H0: p = 0.5 vs H1: p != 0.5
        Z = (p_hat - 0.5) / sqrt(0.25 / N)
        """
        total = len(self.parity_history)
        if total < 50:
            return RegimeStatus(
                regime="INSUFFICIENT_DATA",
                z_score=0.0,
                sample_size=total,
                even_ratio=0.5,
                p_value_approx=1.0,
                is_significant=False
            )

        n = min(total, sample_window)
        recent = list(self.parity_history)[-n:]
        evens = sum(1 for p in recent if p == 0)
        p_hat = evens / n

        # Standard error under null hypothesis p0 = 0.5
        se = math.sqrt(0.25 / n)
        z = (p_hat - 0.5) / se

        # Two-tailed p-value approximation via error function
        p_value = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0))))

        if abs(z) < 1.645:
            regime = "NORMAL"
        elif abs(z) < 2.576:
            regime = "TEMPORARY_DEVIATION"
        else:
            regime = "PERSISTENT_DEVIATION"

        return RegimeStatus(
            regime=regime,
            z_score=round(z, 2),
            sample_size=n,
            even_ratio=round(p_hat, 4),
            p_value_approx=round(p_value, 4),
            is_significant=(abs(z) >= 1.96)
        )

    # -------------------------------------------------------------------------
    # Comprehensive Analysis Pipeline
    # -------------------------------------------------------------------------
    def analyze(self) -> ParityAnalysisReport:
        """Run all five models and produce a consolidated analysis report."""
        curr_tick = self.tick_history[-1] if self.tick_history else None
        curr_parity = self.parity_history[-1] if self.parity_history else 0
        curr_digit = self.digit_history[-1] if self.digit_history else 0
        total = len(self.parity_history)

        rolling_dist, persistence = self.get_rolling_distributions()
        trans_matrix, trans_p_even = self.get_transition_matrix()
        seq, seq_p_even, seq_obs, seq_suff = self.get_sequence_probability(max_order=3)
        digit_p_even, digit_obs, digit_breakdown = self.get_digit_decomposition()
        regime = self.detect_regime()

        return ParityAnalysisReport(
            current_tick=curr_tick,
            current_parity=curr_parity,
            current_digit=curr_digit,
            total_ticks=total,
            rolling_distributions=rolling_dist,
            persistence_score=persistence,
            transition_matrix=trans_matrix,
            transition_p_even=trans_p_even,
            active_sequence=seq,
            sequence_p_even=seq_p_even,
            sequence_observations=seq_obs,
            sequence_sufficient=seq_suff,
            digit_p_even=digit_p_even,
            digit_observations=digit_obs,
            digit_breakdown=digit_breakdown,
            regime=regime
        )
