"""
Parity Quantitative Strategy Engine.

Orchestrates the Quantitative Parity Engine:
- Analyzes tick stream via ParityAnalyzer (Rolling distributions, Markov transitions, Sequences, Digit decomposition, Regimes).
- Computes Bayesian Ensemble forecasts and Wilson confidence bounds via ParityProbabilityEngine.
- Evaluates live contract proposals, calculates mathematical Expected Value (EV), and enforces break-even hurdles.
- Generates execution signals: DIGITEVEN, DIGITODD, or WAIT.
"""

from collections import deque
from dataclasses import dataclass, field
import logging
from typing import Any, Deque, Dict, List, Optional, Tuple

from parity_analyzer import ParityAnalysisReport, ParityAnalyzer
from parity_probability import EnsembleForecast, ParityProbabilityEngine
from strategy import SignalType, StrategySignal, TickData

logger = logging.getLogger("ParityStrategyEngine")


class ParityStrategyEngine:
    """
    Stateful Quantitative Parity Strategy Engine.
    Executes trades only when the mathematical lower bound demonstrates positive expected value.
    """

    def __init__(
        self,
        min_ticks_required: int = 100,
        max_buffer_size: int = 5000,
        min_ev_threshold: float = 0.002,
        require_confidence_hurdle: bool = True,
        default_payout_multiplier: float = 1.8857,  # Default Deriv payout: 0.66 on 0.35 stake (~53.03% break-even)
        allow_even: bool = True,
        allow_odd: bool = True,
        stake_amount: float = 0.35
    ):
        self.min_ticks_required = min_ticks_required
        self.max_buffer_size = max_buffer_size
        self.min_ev_threshold = min_ev_threshold
        self.require_confidence_hurdle = require_confidence_hurdle
        self.default_payout_multiplier = default_payout_multiplier
        self.allow_even = allow_even
        self.allow_odd = allow_odd
        self.stake_amount = stake_amount

        # Core Components
        self.analyzer = ParityAnalyzer(max_buffer_size=max_buffer_size)
        self.prob_engine = ParityProbabilityEngine()

        # Tick History Buffer
        self.tick_history: Deque[TickData] = deque(maxlen=max_buffer_size)

        # Performance & State Tracking
        self.total_trades: int = 0
        self.wins: int = 0
        self.losses: int = 0
        self.consecutive_losses: int = 0
        self.consecutive_wins: int = 0
        self.net_profit: float = 0.0

        # Latest proposal cache {contract_type: {"ask_price": float, "payout": float}}
        self.latest_proposals: Dict[str, Dict[str, float]] = {}

    def clear_history(self) -> None:
        """Clear historical tick buffer when switching instruments."""
        self.tick_history.clear()
        self.analyzer.clear()

    def seed_history(self, ticks: List[TickData]) -> None:
        """Pre-seed analyzer and tick buffer with historical ticks."""
        self.clear_history()
        for t in ticks[-self.max_buffer_size:]:
            self.tick_history.append(t)
            self.analyzer.add_tick(t)
        logger.info(f"ParityStrategyEngine pre-seeded with {len(self.tick_history)} historical ticks.")

    def on_new_tick(
        self,
        symbol: str,
        quote: float,
        pip_size: int,
        epoch: int,
        live_proposals: Optional[Dict[str, Dict[str, float]]] = None
    ) -> Tuple[TickData, StrategySignal]:
        """Process incoming live tick, update analytical state, and evaluate trading signal."""
        from strategy import StrategyEngine
        last_digit = StrategyEngine.extract_last_digit(quote, pip_size)
        tick = TickData(
            symbol=symbol,
            quote=quote,
            pip_size=pip_size,
            last_digit=last_digit,
            epoch=epoch
        )
        self.tick_history.append(tick)
        self.analyzer.add_tick(tick)

        if live_proposals:
            self.latest_proposals.update(live_proposals)

        signal = self.evaluate_strategy(self.tick_history, self.latest_proposals)
        return tick, signal

    @staticmethod
    def calculate_ev(probability: float, ask_price: float, payout: float) -> float:
        """
        Calculate mathematical expected value:
        EV = (Probability * Payout) - AskPrice
        """
        return (probability * payout) - ask_price

    def evaluate_strategy(
        self,
        tick_history: Deque[TickData],
        live_proposals: Optional[Dict[str, Dict[str, float]]] = None
    ) -> StrategySignal:
        """
        Evaluate full analytical pipeline and apply expected-value decision rules:
        1. Check data sufficiency (ticks >= min_ticks_required).
        2. Run 5-model analysis & Bayesian ensemble forecast.
        3. Retrieve contract proposal prices and payouts (live or calibrated default).
        4. Calculate Expected Value and Break-Even probabilities for Even and Odd.
        5. Verify execution hurdles: EV > 0 and (optional) 95% Confidence Lower Bound > Break-Even.
        6. Return execution signal (DIGITEVEN, DIGITODD, or WAIT).
        """
        current_ticks = len(tick_history)
        if current_ticks < self.min_ticks_required:
            return StrategySignal(
                signal_type=SignalType.WAIT,
                predicted_barrier=0,
                confidence=0.0,
                reason=f"[PARITY ENGINE] Accumulating tick history ({current_ticks}/{self.min_ticks_required} required)"
            )

        # 1. Run Parity Models & Probability Ensemble
        report = self.analyzer.analyze()
        forecast = self.prob_engine.forecast(report, min_total_ticks=self.min_ticks_required)

        if not forecast.is_valid:
            return StrategySignal(
                signal_type=SignalType.WAIT,
                predicted_barrier=0,
                confidence=0.0,
                reason="[PARITY ENGINE] Statistical models invalid or insufficient data"
            )

        # 2. Determine Pricing & Payouts for Even and Odd
        stake = self.stake_amount
        even_quote = (live_proposals or {}).get("DIGITEVEN") or self.latest_proposals.get("DIGITEVEN")
        odd_quote = (live_proposals or {}).get("DIGITODD") or self.latest_proposals.get("DIGITODD")

        even_ask = float(even_quote.get("ask_price", stake)) if even_quote else stake
        even_payout = float(even_quote.get("payout", round(stake * self.default_payout_multiplier, 2))) if even_quote else round(stake * self.default_payout_multiplier, 2)

        odd_ask = float(odd_quote.get("ask_price", stake)) if odd_quote else stake
        odd_payout = float(odd_quote.get("payout", round(stake * self.default_payout_multiplier, 2))) if odd_quote else round(stake * self.default_payout_multiplier, 2)

        # 3. Calculate Expected Value & Break-Even Probabilities
        even_ev = self.calculate_ev(forecast.p_even, even_ask, even_payout)
        odd_ev = self.calculate_ev(forecast.p_odd, odd_ask, odd_payout)

        even_be = (even_ask / even_payout) if even_payout > 0 else 0.50
        odd_be = (odd_ask / odd_payout) if odd_payout > 0 else 0.50

        # Distribution summary for audits
        distribution_dict = {
            0: round(forecast.p_even * 100.0, 1),  # Even %
            1: round(forecast.p_odd * 100.0, 1),   # Odd %
        }

        # 4. Decision Engine: Parity Execution Rules
        candidates: List[Tuple[SignalType, float, float, float, float]] = []

        # Candidate A: EVEN
        if self.allow_even:
            hurdle_met = (forecast.even_lower_bound > even_be) if self.require_confidence_hurdle else (forecast.p_even > even_be)
            if hurdle_met and even_ev > self.min_ev_threshold:
                candidates.append((SignalType.DIGITEVEN, even_ev, forecast.p_even, forecast.even_lower_bound, even_be))

        # Candidate B: ODD
        if self.allow_odd:
            hurdle_met = (forecast.odd_lower_bound > odd_be) if self.require_confidence_hurdle else (forecast.p_odd > odd_be)
            if hurdle_met and odd_ev > self.min_ev_threshold:
                candidates.append((SignalType.DIGITODD, odd_ev, forecast.p_odd, forecast.odd_lower_bound, odd_be))

        # 5. Selection
        if candidates:
            # Select candidate with highest expected value
            best_type, best_ev, best_p, best_lb, best_be = max(candidates, key=lambda c: c[1])
            confidence = best_p
            return StrategySignal(
                signal_type=best_type,
                predicted_barrier=0,  # Even/Odd does not use a digit barrier
                confidence=confidence,
                reason=(
                    f"🔥 [PARITY EXECUTION] {best_type.value} qualified! "
                    f"P={best_p:.1%} (95% CI Lower: {best_lb:.1%} > BE: {best_be:.1%}) | "
                    f"EV=+${best_ev:.4f} > ${self.min_ev_threshold:.4f} threshold."
                ),
                distribution=distribution_dict
            )

        # No trade qualified: build detailed explanation for log transparency
        diag_parts = []
        if self.allow_even:
            diag_parts.append(
                f"Even: P={forecast.p_even:.1%} (CI_L={forecast.even_lower_bound:.1%}, BE={even_be:.1%}, EV=${even_ev:+.4f})"
            )
        if self.allow_odd:
            diag_parts.append(
                f"Odd: P={forecast.p_odd:.1%} (CI_L={forecast.odd_lower_bound:.1%}, BE={odd_be:.1%}, EV=${odd_ev:+.4f})"
            )
        diag_str = " | ".join(diag_parts)

        return StrategySignal(
            signal_type=SignalType.WAIT,
            predicted_barrier=0,
            confidence=max(forecast.p_even, forecast.p_odd),
            reason=f"[PARITY WAIT] No positive edge exceeding confidence hurdle. ({diag_str})",
            distribution=distribution_dict
        )

    def on_trade_completed(self, status: str, barrier: int = 0) -> None:
        """Update strategy performance metrics on contract settlement."""
        self.total_trades += 1
        if status == "won":
            self.wins += 1
            self.consecutive_wins += 1
            self.consecutive_losses = 0
            # Net profit estimation (+88.5% on stake)
            profit = round(self.stake_amount * (self.default_payout_multiplier - 1.0), 2)
            self.net_profit += profit
            logger.info(f"🎉 [PARITY RECORD] Trade #{self.total_trades} WON! Win Streak: {self.consecutive_wins}")
        else:
            self.losses += 1
            self.consecutive_losses += 1
            self.consecutive_wins = 0
            self.net_profit -= self.stake_amount
            logger.warning(f"💥 [PARITY RECORD] Trade #{self.total_trades} LOST! Loss Streak: {self.consecutive_losses}")

    def get_distribution_summary(self) -> str:
        """Compact single-line summary of rolling parity distributions for logs."""
        if not self.tick_history:
            return "[PARITY] No ticks recorded yet"
        report = self.analyzer.analyze()
        forecast = self.prob_engine.forecast(report, min_total_ticks=self.min_ticks_required)
        
        rd = report.rolling_distributions
        parts = []
        for w in (50, 100, 250, 500, 1000):
            if w in rd:
                pe, po, cnt = rd[w]
                parts.append(f"W{w}:{pe:.1%}/{po:.1%}")

        ens_str = f"Ensemble: E={forecast.p_even:.1%}/O={forecast.p_odd:.1%}" if forecast.is_valid else "Accumulating"
        return f"[PARITY ({len(self.tick_history)} ticks)] [{' '.join(parts)}] | {ens_str}"

    def get_parity_dashboard(self, symbol: str = "") -> str:
        """
        Render comprehensive research dashboard matching the AI architectural specification.
        Displays multi-model outputs, transition matrix, regime, EV calculations, and trade records.
        """
        if not self.tick_history:
            return f"No tick history available for {symbol} (Window: {self.max_buffer_size} ticks)"

        report = self.analyzer.analyze()
        forecast = self.prob_engine.forecast(report, min_total_ticks=self.min_ticks_required)

        stake = self.stake_amount
        even_quote = self.latest_proposals.get("DIGITEVEN")
        odd_quote = self.latest_proposals.get("DIGITODD")
        even_ask = float(even_quote.get("ask_price", stake)) if even_quote else stake
        even_payout = float(even_quote.get("payout", round(stake * self.default_payout_multiplier, 2))) if even_quote else round(stake * self.default_payout_multiplier, 2)
        odd_ask = float(odd_quote.get("ask_price", stake)) if odd_quote else stake
        odd_payout = float(odd_quote.get("payout", round(stake * self.default_payout_multiplier, 2))) if odd_quote else round(stake * self.default_payout_multiplier, 2)

        even_ev = self.calculate_ev(forecast.p_even, even_ask, even_payout)
        odd_ev = self.calculate_ev(forecast.p_odd, odd_ask, odd_payout)
        even_be = (even_ask / even_payout) if even_payout > 0 else 0.50
        odd_be = (odd_ask / odd_payout) if odd_payout > 0 else 0.50

        sym_tag = f" - {symbol}" if symbol else ""
        win_rate = (self.wins / self.total_trades * 100.0) if self.total_trades > 0 else 0.0

        lines = [
            "====================================================================",
            f"📊 QUANTITATIVE PARITY ENGINE MONITOR{sym_tag}",
            "====================================================================",
            f" Metric                           | Value",
            "--------------------------------------------------------------------",
            f" Total Ticks Analyzed             | {report.total_ticks:,} ticks",
            f" Last Digit & Parity              | [{report.current_digit}] ({'EVEN' if report.current_parity == 0 else 'ODD'})",
        ]

        # Model A: Rolling Distributions
        rd = report.rolling_distributions
        rd_str = " / ".join([f"W{w}: {pe:.1%}" for w, (pe, po, _) in sorted(rd.items()) if w in (50, 100, 250, 500, 1000)])
        lines.append(f" Rolling Even Frequencies         | {rd_str or 'N/A'}")
        lines.append(f" Scale Persistence Agreement      | {report.persistence_score:.0%}")

        # Model B: Transition Matrix
        tm = report.transition_matrix
        tm_str = f"E->E: {tm.get('E->E', 0.5):.1%} | O->E: {tm.get('O->E', 0.5):.1%}"
        lines.append(f" Markov Transitions P(E|prev)     | {tm_str}")

        # Model C: Sequence
        seq_str = "-".join(["E" if p == 0 else "O" for p in report.active_sequence]) if report.active_sequence else "N/A"
        lines.append(f" Sequence Model (Pattern: {seq_str})| P(E|seq): {report.sequence_p_even:.1%} ({report.sequence_observations} obs)")

        # Model D: Digit Decomposition
        lines.append(f" Digit Decomposition              | Prev [{report.current_digit}] -> P(E): {report.digit_p_even:.1%} ({report.digit_observations} obs)")

        # Model E: Regime
        lines.append(f" Statistical Regime Status        | {report.regime.regime} (Z={report.regime.z_score:+.2f}, p={report.regime.p_value_approx:.3f})")

        lines.append("--------------------------------------------------------------------")
        # Ensemble & Confidence Bounds
        lines.append(f" Ensemble Forecast P(EVEN)        | {forecast.p_even:.1%} (95% CI Lower: {forecast.even_lower_bound:.1%})")
        lines.append(f" Ensemble Forecast P(ODD)         | {forecast.p_odd:.1%} (95% CI Lower: {forecast.odd_lower_bound:.1%})")
        lines.append(f" Deriv Payout / Break-Even Hurdle | Even: ${even_payout:.2f} (BE {even_be:.1%}) | Odd: ${odd_payout:.2f} (BE {odd_be:.1%})")
        lines.append(f" Expected Value (EV)              | Even: ${even_ev:+.4f} | Odd: ${odd_ev:+.4f}")

        # Execution decision
        if forecast.even_lower_bound > even_be and even_ev > self.min_ev_threshold:
            decision = f"🔥 EXECUTE DIGITEVEN (EV=+${even_ev:.4f}, CI_L={forecast.even_lower_bound:.1%} > BE={even_be:.1%})"
        elif forecast.odd_lower_bound > odd_be and odd_ev > self.min_ev_threshold:
            decision = f"🔥 EXECUTE DIGITODD (EV=+${odd_ev:.4f}, CI_L={forecast.odd_lower_bound:.1%} > BE={odd_be:.1%})"
        else:
            decision = "⏸️  NO TRADE (Hurdles not exceeded: CI_L <= BE or EV <= 0)"
        lines.append(f" Strategy Execution Decision      | {decision}")

        lines.append("--------------------------------------------------------------------")
        lines.append(f" Strategy Performance Record      | Trades: {self.total_trades} | Wins: {self.wins} | Losses: {self.losses} | Win Rate: {win_rate:.1f}%")
        lines.append(f" Session Cumulative Net Profit    | ${self.net_profit:+.2f} USD")
        lines.append("====================================================================")
        return "\n".join(lines)
