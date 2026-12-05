"""
Parity Quantitative Strategy Engine.

Orchestrates the Quantitative Parity Engine:
- Analyzes tick stream via ParityAnalyzer (Rolling distributions, Markov transitions, Sequences, Digit decomposition, Regimes).
- Computes Bayesian Ensemble forecasts and Wilson confidence bounds via ParityProbabilityEngine.
- Evaluates live contract proposals, calculates mathematical Expected Value (EV), and enforces break-even hurdles.
- Generates execution signals: DIGITEVEN, DIGITODD, or WAIT.
"""

from collections import deque
import logging
import math
from typing import Any, Deque, Dict, List, Optional, Tuple

from parity_analyzer import ParityAnalysisReport, ParityAnalyzer
from parity_probability import EnsembleForecast, ParityProbabilityEngine
from strategy import SignalType, StrategySignal, TickData

logger = logging.getLogger("ParityStrategyEngine")


def binom_sf(k: int, n: int, p: float) -> float:
    """
    Log-space binomial upper tail P(X >= k | X ~ Binomial(n, p)).
    Computes exact binomial PMFs via math.lgamma in log space to avoid overflow.
    """
    if n <= 0:
        return 1.0 if k <= 0 else 0.0
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0

    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    lg_n1 = math.lgamma(n + 1)

    if k >= n * p:
        total = 0.0
        for j in range(k, n + 1):
            log_pmf = (
                lg_n1
                - math.lgamma(j + 1)
                - math.lgamma(n - j + 1)
                + j * log_p
                + (n - j) * log_q
            )
            total += math.exp(log_pmf)
        return max(0.0, min(1.0, total))

    lower = 0.0
    for j in range(0, k):
        log_pmf = (
            lg_n1
            - math.lgamma(j + 1)
            - math.lgamma(n - j + 1)
            + j * log_p
            + (n - j) * log_q
        )
        lower += math.exp(log_pmf)
    return max(0.0, min(1.0, 1.0 - lower))


class ParityStrategyEngine:
    """
    Stateful Quantitative Parity Strategy Engine.
    Executes trades only when the mathematical lower bound demonstrates positive expected value,
    or when explicitly running paper-only pipeline/measurement experiments.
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
        stake_amount: float = 0.35,
        exec_test_mode: bool = False,
        exec_test_every_n: int = 5,
        min_probability: Optional[float] = None,
        live_proposals: Optional[Dict[str, Dict[str, float]]] = None,
    ):
        self.min_ticks_required = min_ticks_required
        self.max_buffer_size = max_buffer_size
        self.min_ev_threshold = min_ev_threshold
        self.require_confidence_hurdle = require_confidence_hurdle
        self.default_payout_multiplier = default_payout_multiplier
        self.allow_even = allow_even
        self.allow_odd = allow_odd
        self.stake_amount = stake_amount
        self.exec_test_mode = exec_test_mode
        self.exec_test_every_n = max(1, int(exec_test_every_n))
        self.min_probability = min_probability

        # Core Components
        self.analyzer = ParityAnalyzer(max_buffer_size=max_buffer_size)
        self.prob_engine = ParityProbabilityEngine()

        # Tick History Buffer & Cached Analysis
        self.tick_history: Deque[TickData] = deque(maxlen=max_buffer_size)
        self._tick_counter: int = 0
        self.last_report: Optional[ParityAnalysisReport] = None
        self.last_forecast: Optional[EnsembleForecast] = None

        # Performance & State Tracking
        self.total_trades: int = 0
        self.wins: int = 0
        self.losses: int = 0
        self.consecutive_losses: int = 0
        self.consecutive_wins: int = 0
        self.net_profit: float = 0.0
        self.ledger: List[Dict[str, Any]] = []

        # Latest proposal cache {contract_type: {"ask_price": float, "payout": float}}
        self.latest_proposals: Dict[str, Dict[str, float]] = dict(live_proposals) if live_proposals else {}

    def clear_history(self) -> None:
        """Clear historical tick buffer and cached analysis when switching instruments."""
        self.tick_history.clear()
        self.analyzer.clear()
        self.last_report = None
        self.last_forecast = None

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
        self.last_report = None
        self.last_forecast = None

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

    def _resolve_side_quotes(
        self,
        live_proposals: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> Tuple[float, float, float, float]:
        """Resolve Even and Odd (ask_price, payout) from live proposals or default multiplier."""
        stake = self.stake_amount
        default_payout = round(stake * self.default_payout_multiplier, 2)

        even_quote = (live_proposals or {}).get("DIGITEVEN") or self.latest_proposals.get("DIGITEVEN")
        odd_quote = (live_proposals or {}).get("DIGITODD") or self.latest_proposals.get("DIGITODD")

        even_ask = float(even_quote.get("ask_price", stake)) if even_quote else stake
        even_payout = float(even_quote.get("payout", default_payout)) if even_quote else default_payout
        odd_ask = float(odd_quote.get("ask_price", stake)) if odd_quote else stake
        odd_payout = float(odd_quote.get("payout", default_payout)) if odd_quote else default_payout
        return even_ask, even_payout, odd_ask, odd_payout

    def _build_sides(
        self,
        forecast: EnsembleForecast,
        live_proposals: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> Tuple[List[Dict[str, Any]], float, float, float, float, float, float]:
        """Build side evaluation entries respecting allow_even / allow_odd."""
        even_ask, even_payout, odd_ask, odd_payout = self._resolve_side_quotes(live_proposals)

        even_ev = self.calculate_ev(forecast.p_even, even_ask, even_payout)
        odd_ev = self.calculate_ev(forecast.p_odd, odd_ask, odd_payout)
        even_be = (even_ask / even_payout) if even_payout > 0 else 0.50
        odd_be = (odd_ask / odd_payout) if odd_payout > 0 else 0.50

        sides: List[Dict[str, Any]] = []
        if self.allow_even:
            sides.append({
                "signal_type": SignalType.DIGITEVEN,
                "label": "Even",
                "p": forecast.p_even,
                "lb": forecast.even_lower_bound,
                "ask": even_ask,
                "payout": even_payout,
                "be": even_be,
                "ev": even_ev,
            })
        if self.allow_odd:
            sides.append({
                "signal_type": SignalType.DIGITODD,
                "label": "Odd",
                "p": forecast.p_odd,
                "lb": forecast.odd_lower_bound,
                "ask": odd_ask,
                "payout": odd_payout,
                "be": odd_be,
                "ev": odd_ev,
            })
        return sides, even_payout, odd_payout, even_be, odd_be, even_ev, odd_ev

    def _evaluate_sides(
        self,
        sides: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Evaluate qualification gates and build per-side human-readable block reasons."""
        qualifying: List[Dict[str, Any]] = []
        block_reasons: List[str] = []

        for side in sides:
            reasons: List[str] = []
            if self.require_confidence_hurdle and side["lb"] <= side["be"]:
                reasons.append(f"CI_L {side['lb']:.1%} <= BE {side['be']:.1%}")

            floor = self.min_probability if self.min_probability is not None else side["be"]
            if side["p"] <= floor:
                floor_name = "min_prob" if self.min_probability is not None else "BE"
                reasons.append(f"P {side['p']:.1%} <= {floor_name} {floor:.1%}")

            if self.min_probability is None and side["ev"] <= self.min_ev_threshold:
                reasons.append(f"EV ${side['ev']:+.4f} <= ${self.min_ev_threshold:.4f}")

            if reasons:
                block_reasons.append(f"{side['label']}: {', '.join(reasons)}")
            else:
                qualifying.append(side)

        return qualifying, block_reasons

    def evaluate_strategy(
        self,
        tick_history: Deque[TickData],
        live_proposals: Optional[Dict[str, Dict[str, float]]] = None
    ) -> StrategySignal:
        """
        Evaluate full analytical pipeline and apply expected-value decision rules.
        """
        current_ticks = len(tick_history)
        if current_ticks < self.min_ticks_required:
            self.last_report = None
            self.last_forecast = None
            return StrategySignal(
                signal_type=SignalType.WAIT,
                predicted_barrier=0,
                confidence=0.0,
                reason=f"[PARITY ENGINE] Accumulating tick history ({current_ticks}/{self.min_ticks_required} required)"
            )

        # 1. Run Parity Models & Probability Ensemble once per tick and cache
        report = self.analyzer.analyze()
        forecast = self.prob_engine.forecast(report, min_total_ticks=self.min_ticks_required)
        self.last_report = report
        self.last_forecast = forecast

        if not forecast.is_valid:
            return StrategySignal(
                signal_type=SignalType.WAIT,
                predicted_barrier=0,
                confidence=0.0,
                reason="[PARITY ENGINE] Statistical models invalid or insufficient data"
            )

        self._tick_counter += 1

        # Distribution summary for audits
        distribution_dict = {
            0: round(forecast.p_even * 100.0, 1),  # Even %
            1: round(forecast.p_odd * 100.0, 1),   # Odd %
        }

        # 2. Build Even/Odd sides respecting allow_even / allow_odd
        sides, _, _, _, _, _, _ = self._build_sides(forecast, live_proposals)

        # 3a. Experimental exec-test cadence
        if self.exec_test_mode and (self._tick_counter % self.exec_test_every_n == 0) and sides:
            best = max(sides, key=lambda s: s["p"])
            return StrategySignal(
                signal_type=best["signal_type"],
                predicted_barrier=0,
                confidence=best["p"],
                reason=(
                    f"🧪 [EXEC-TEST] NEGATIVE-EV EXPERIMENT: {best['signal_type'].value} "
                    f"(tick #{self._tick_counter}, P={best['p']:.1%}, BE={best['be']:.1%}, EV=${best['ev']:+.4f})"
                ),
                distribution=distribution_dict,
            )

        # 3b. Evaluate hurdles and record per-side block reasons
        qualifying, block_reasons = self._evaluate_sides(sides)

        # 3c. Choose qualifying side with highest EV
        if qualifying:
            best = max(qualifying, key=lambda s: s["ev"])
            if self.min_probability is not None:
                reason = (
                    f"🧪 [PARITY EXPERIMENT] {best['signal_type'].value} qualified! "
                    f"P={best['p']:.1%} > min_prob={self.min_probability:.1%} "
                    f"(BE={best['be']:.1%}, EV=${best['ev']:+.4f}) [NEGATIVE-EV EXPERIMENT]"
                )
            else:
                reason = (
                    f"🔥 [PARITY EXECUTION] {best['signal_type'].value} qualified! "
                    f"P={best['p']:.1%} (95% CI Lower: {best['lb']:.1%} > BE: {best['be']:.1%}) | "
                    f"EV=+${best['ev']:.4f} > ${self.min_ev_threshold:.4f} threshold."
                )
            return StrategySignal(
                signal_type=best["signal_type"],
                predicted_barrier=0,  # Even/Odd does not use a digit barrier
                confidence=best["p"],
                reason=reason,
                distribution=distribution_dict,
            )

        # 3d. Nothing qualified
        detail = " | ".join(block_reasons) if block_reasons else "both Even and Odd disabled"
        return StrategySignal(
            signal_type=SignalType.WAIT,
            predicted_barrier=0,
            confidence=max((s["p"] for s in sides), default=0.0),
            reason=f"[PARITY WAIT] blocked by -> {detail}",
            distribution=distribution_dict,
        )

    def _active_payout_multiplier(self) -> float:
        """Return effective payout multiplier from latest live proposals or default."""
        mults: List[float] = []
        for ctype in ("DIGITEVEN", "DIGITODD"):
            quote = self.latest_proposals.get(ctype)
            if quote:
                ask = float(quote.get("ask_price", 0.0))
                payout = float(quote.get("payout", 0.0))
                if ask > 0 and payout > 0:
                    mults.append(payout / ask)
        if mults:
            return sum(mults) / len(mults)
        return self.default_payout_multiplier

    def on_trade_completed(
        self,
        status: str,
        barrier: int = 0,
        profit: Optional[float] = None,
        side: Optional[str] = None,
        p: Optional[float] = None,
    ) -> None:
        """Update strategy performance metrics and ledger on contract settlement."""
        won = (status == "won")
        self.total_trades += 1

        if profit is None:
            if won:
                actual_profit = round(self.stake_amount * (self.default_payout_multiplier - 1.0), 2)
            else:
                actual_profit = -self.stake_amount
        else:
            actual_profit = float(profit)

        self.net_profit += actual_profit

        if won:
            self.wins += 1
            self.consecutive_wins += 1
            self.consecutive_losses = 0
            logger.info(
                f"🎉 [PARITY RECORD] Trade #{self.total_trades} WON! "
                f"Win Streak: {self.consecutive_wins} | PnL: ${actual_profit:+.2f}"
            )
        else:
            self.losses += 1
            self.consecutive_losses += 1
            self.consecutive_wins = 0
            logger.warning(
                f"💥 [PARITY RECORD] Trade #{self.total_trades} LOST! "
                f"Loss Streak: {self.consecutive_losses} | PnL: ${actual_profit:+.2f}"
            )

        self.ledger.append({
            "side": side,
            "p": p,
            "won": won,
            "profit": actual_profit,
        })

        if self.total_trades % 100 == 0:
            win_rate = self.wins / self.total_trades
            p_gt_50 = binom_sf(self.wins, self.total_trades, 0.5)
            mult = self._active_payout_multiplier()
            be_prob = (1.0 / mult) if mult > 0 else 0.5
            p_gt_be = binom_sf(self.wins, self.total_trades, be_prob)
            logger.info(
                f"📊 [PARITY LEDGER @ {self.total_trades} TRADES] "
                f"Win Rate: {win_rate:.2%} ({self.wins}/{self.total_trades}) | "
                f"p(>50%): {p_gt_50:.4f} | p(>break-even {be_prob:.2%}): {p_gt_be:.4f} | "
                f"Net PnL: ${self.net_profit:+.2f}"
            )

    def _get_or_compute_analysis(self) -> Tuple[ParityAnalysisReport, EnsembleForecast]:
        """Return cached report/forecast if available, otherwise compute and cache."""
        if self.last_report is not None and self.last_forecast is not None:
            return self.last_report, self.last_forecast
        report = self.analyzer.analyze()
        forecast = self.prob_engine.forecast(report, min_total_ticks=self.min_ticks_required)
        self.last_report = report
        self.last_forecast = forecast
        return report, forecast

    def format_distribution_summary(
        self,
        report: ParityAnalysisReport,
        forecast: EnsembleForecast,
    ) -> str:
        """Format compact single-line summary from pre-computed report and forecast."""
        rd = report.rolling_distributions
        parts = []
        for w in (50, 100, 250, 500, 1000):
            if w in rd:
                pe, po, cnt = rd[w]
                parts.append(f"W{w}:{pe:.1%}/{po:.1%}")

        ens_str = (
            f"Ensemble: E={forecast.p_even:.1%}/O={forecast.p_odd:.1%}"
            if forecast.is_valid
            else "Accumulating"
        )
        return f"[PARITY ({len(self.tick_history)} ticks)] [{' '.join(parts)}] | {ens_str}"

    def get_distribution_summary(self) -> str:
        """Compact single-line summary of rolling parity distributions for logs."""
        if not self.tick_history:
            return "[PARITY] No ticks recorded yet"
        report, forecast = self._get_or_compute_analysis()
        return self.format_distribution_summary(report, forecast)

    def get_parity_dashboard(self, symbol: str = "") -> str:
        """
        Render comprehensive research dashboard.
        Reuses cached report/forecast and mirrors the engine's exact decision flags.
        """
        if not self.tick_history:
            return f"No tick history available for {symbol} (Window: {self.max_buffer_size} ticks)"

        report, forecast = self._get_or_compute_analysis()
        sides, even_payout, odd_payout, even_be, odd_be, even_ev, odd_ev = self._build_sides(forecast)
        qualifying, block_reasons = self._evaluate_sides(sides)

        sym_tag = f" - {symbol}" if symbol else ""
        win_rate = (self.wins / self.total_trades * 100.0) if self.total_trades > 0 else 0.0

        lines = [
            "====================================================================",
            f"📊 QUANTITATIVE PARITY ENGINE MONITOR{sym_tag}",
            "====================================================================",
            " Metric                           | Value",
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

        # Execution decision (mirrors engine flags)
        if qualifying:
            best = max(qualifying, key=lambda s: s["ev"])
            if self.min_probability is not None:
                decision = (
                    f"🧪 EXPERIMENT {best['signal_type'].value} "
                    f"(P={best['p']:.1%} > min_prob={self.min_probability:.1%}, EV=${best['ev']:+.4f})"
                )
            else:
                gate = f"CI_L={best['lb']:.1%} > BE={best['be']:.1%}" if self.require_confidence_hurdle else f"P={best['p']:.1%} > BE={best['be']:.1%}"
                decision = f"🔥 EXECUTE {best['signal_type'].value} (EV=+${best['ev']:.4f}, {gate})"
        else:
            detail = " | ".join(block_reasons) if block_reasons else "both Even and Odd disabled"
            decision = f"⏸️  NO TRADE (blocked by -> {detail})"

        if self.exec_test_mode:
            decision += f" [EXEC-TEST every {self.exec_test_every_n} ticks]"

        lines.append(f" Strategy Execution Decision      | {decision}")

        lines.append("--------------------------------------------------------------------")
        lines.append(f" Strategy Performance Record      | Trades: {self.total_trades} | Wins: {self.wins} | Losses: {self.losses} | Win Rate: {win_rate:.1f}%")
        lines.append(f" Session Cumulative Net Profit    | ${self.net_profit:+.2f} USD")
        lines.append("====================================================================")
        return "\n".join(lines)
