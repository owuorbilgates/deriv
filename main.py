"""
Main Application Orchestrator for Deriv Digit Trading Bot.

Supports Three Execution Modes with 2-Trade Capped Match/Differs Strategy:
1. Live Trading (python main.py):
   - Real Deriv market stream (symbols, momentum, ticks).
   - Real contracts placed on Deriv account with real funds.
2. Real Deriv Simulation / Paper Trading (python main.py --real-sim or --paper):
   - Connects with API token & App ID to REAL Deriv market gateway.
   - Monitors REAL Deriv charts, live 5-minute momentum, and streams REAL live ticks.
   - Executes contracts LOCALLY on your machine with ZERO real money at risk!
3. Offline Simulation (python main.py --sim):
   - Completely offline synthetic random walk for software tests without internet.
"""

import argparse
import asyncio
import logging
import os
import random
import signal
import sys
import time
from decimal import Decimal
from typing import Any, Callable, Dict, List, Optional, Tuple

from config import CONFIG, TradingConfig, resolve_pip_size
from deriv_client import DerivClient
from risk_manager import RiskManager, TradeOutcome
from scanner import MultiMarketScanner
from strategy import SignalType, StrategyEngine, TickData
from parity_strategy import ParityStrategyEngine
from trade_executor import TradeExecutor


def setup_logging(log_file: str, log_level_str: str) -> logging.Logger:
    """Configure dual console and file logging."""
    if sys.platform == "win32":
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")

    log_level = getattr(logging, log_level_str.upper(), logging.INFO)
    logger = logging.getLogger()
    logger.setLevel(log_level)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)-8s] %(name)-14s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


class DerivTradingBot:
    """Central Asynchronous Bot Controller."""

    def __init__(
        self,
        config: TradingConfig,
        exec_test: bool = False,
        exec_test_every: int = 5,
        min_probability: Optional[float] = None,
        pin_symbol: bool = False,
        event_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ):
        self.config = config
        self.exec_test = exec_test
        self.exec_test_every = exec_test_every
        self.min_probability = min_probability
        self.pin_symbol = pin_symbol
        self._event_callback = event_callback
        self.logger = logging.getLogger("DerivBot")
        
        # 1. Strategy Engine Selection
        if config.STRATEGY_TYPE == "EVEN_ODD":
            self.strategy = ParityStrategyEngine(
                min_ticks_required=config.PARITY_MIN_TICKS,
                max_buffer_size=config.PARITY_BUFFER_SIZE,
                min_ev_threshold=config.PARITY_MIN_EV,
                require_confidence_hurdle=config.PARITY_REQUIRE_CONFIDENCE_HURDLE,
                default_payout_multiplier=config.PARITY_PAYOUT_MULTIPLIER,
                allow_even=config.PARITY_ALLOW_EVEN,
                allow_odd=config.PARITY_ALLOW_ODD,
                stake_amount=config.STAKE_AMOUNT,
                exec_test_mode=self.exec_test,
                exec_test_every_n=self.exec_test_every,
                min_probability=self.min_probability,
            )
        else:
            self.strategy = StrategyEngine(
                buffer_size=config.DIGIT_WINDOW_SIZE,
                differs_cold_threshold=config.DIFFERS_COLD_THRESHOLD_PERCENT,
                match_hot_threshold=config.MATCH_HOT_THRESHOLD_PERCENT,
                strategy_mode=config.STRATEGY_MODE,
                blacklist_duration_trades=config.DIGIT_BLACKLIST_TRADES,
                dynamic_mode_switch=config.DYNAMIC_MODE_SWITCH,
                max_match_attempts=config.MATCH_MAX_ATTEMPTS
            )
        
        # 2. Risk Manager
        self.risk_manager = RiskManager(
            base_stake=config.STAKE_AMOUNT,
            use_martingale=config.USE_MARTINGALE,
            martingale_multiplier=config.MARTINGALE_MULTIPLIER,
            martingale_max_steps=config.MARTINGALE_MAX_STEPS,
            daily_stop_loss=config.DAILY_STOP_LOSS,
            daily_take_profit=config.DAILY_TAKE_PROFIT,
            cooldown_seconds=config.COOLDOWN_SECONDS,
            max_consecutive_losses=config.MAX_CONSECUTIVE_LOSSES,
            paper_trading=config.PAPER_TRADING_MODE,
            starting_balance=config.PAPER_STARTING_BALANCE if config.PAPER_TRADING_MODE else 0.0
        )
        
        # 3. Deriv Client
        self.client = DerivClient(
            app_id=config.APP_ID,
            api_token=config.API_TOKEN,
            ws_url_template=config.WS_URL_TEMPLATE,
            ping_interval=config.PING_INTERVAL_SECONDS,
            reconnect_initial_delay=config.RECONNECT_INITIAL_DELAY,
            reconnect_max_delay=config.RECONNECT_MAX_DELAY,
            reconnect_factor=config.RECONNECT_BACKOFF_FACTOR,
            max_reconnect_attempts=config.MAX_RECONNECT_ATTEMPTS
        )
        
        # 4. Multi-Market Scanner (The 5-Minute Rule)
        self.scanner = MultiMarketScanner(
            symbols=list(config.SCANNER_SYMBOLS),
            public_ws_url=config.WS_URL_TEMPLATE
        )
        self.current_symbol: str = config.SYMBOL
        
        # 5. Trade Executor
        self.executor = TradeExecutor(
            client=self.client,
            risk_manager=self.risk_manager,
            config=self.config,
            strategy=self.strategy
        )
        self.executor.on_trade_settled = self._on_trade_settled

        self._shutdown_event = asyncio.Event()
        self._scanner_task: Optional[asyncio.Task] = None

    def _emit_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """Forward optional telemetry events to external UI listeners without interrupting trading."""
        if not self._event_callback:
            return
        try:
            self._event_callback(event_type, data)
        except Exception:
            pass

    async def start(self) -> None:
        """Start bot execution."""
        if self.config.SIMULATION_MODE:
            exec_mode = "OFFLINE SIMULATION (Synthetic Random Walk)"
        elif self.config.PAPER_TRADING_MODE:
            exec_mode = "REAL DERIV SIMULATION (Real Live Deriv Ticks, Local Paper Orders - ZERO RISK)"
        else:
            exec_mode = "LIVE TRADING (Real Deriv Ticks, Real Money Contracts)"

        self.logger.info("=" * 80)
        self.logger.info("🚀 DERIV QUANTITATIVE TRADING BOT")
        self.logger.info(f"Execution Mode:     [{exec_mode}]")
        if self.config.STRATEGY_TYPE == "EVEN_ODD":
            self.logger.info("Active Strategy:    [EVEN/ODD - Quantitative Parity Engine]")
            gate_label = (
                "CI lower bound > BE"
                if self.config.PARITY_REQUIRE_CONFIDENCE_HURDLE
                else "point estimate > BE (no CI)"
            )
            if self.min_probability is not None:
                gate_desc = f"{gate_label} | P > min_prob ({self.min_probability:.1%})"
            else:
                gate_desc = f"{gate_label} & EV > ${self.config.PARITY_MIN_EV:.4f}"
            self.logger.info(f"Parity Gate:        {gate_desc}")
            if self.exec_test:
                self.logger.warning(
                    f"Experimental Mode:  [EXEC-TEST every {self.exec_test_every} ticks] "
                    f"⚠️ NEGATIVE-EV EXPERIMENT (pipeline verification only)"
                )
            if self.min_probability is not None:
                self.logger.warning(
                    f"Experimental Mode:  [MIN-PROB floor={self.min_probability:.1%}] "
                    f"⚠️ NEGATIVE-EV EXPERIMENT (measurement only)"
                )
            self.logger.info("Ensemble Models:    Rolling Windows (30%), Markov Transitions (25%), Sequences (20%), Digits (15%), Regimes (10%)")
        else:
            self.logger.info(f"Selected Strategy:  [{self.strategy.strategy_mode}] (Separated Mode)")
            if self.strategy.strategy_mode == "DIFFERS":
                self.logger.info(f"Strategy Trigger:   Cold Digits <= {self.config.DIFFERS_COLD_THRESHOLD_PERCENT:.1f}% in {self.config.DIGIT_WINDOW_SIZE} ticks")
            else:
                self.logger.info(f"Strategy Trigger:   Hot Digits >= {self.config.MATCH_HOT_THRESHOLD_PERCENT:.1f}% in {self.config.DIGIT_WINDOW_SIZE} ticks")
        strat_name = getattr(self.strategy, "strategy_mode", self.config.STRATEGY_TYPE)
        if self.pin_symbol:
            self.logger.info(f"On Loss Behavior:   Pinned to [{self.config.SYMBOL}] (scanner & market switching disabled)")
        elif not self.config.SCAN_ON_LOSS:
            self.logger.info(f"On Loss Behavior:   Stay on active market (SCAN_ON_LOSS=false) -> Continue on [{strat_name}]")
        else:
            self.logger.info(f"On Loss Behavior:   Scan 13 indices for new momentum leader -> Switch market -> Continue on [{strat_name}]")
        self.logger.info(f"Candidate Markets:  {list(self.config.SCANNER_SYMBOLS)}")
        self.logger.info(f"Anti-Revenge Guard: {self.config.DIGIT_BLACKLIST_TRADES} trades quarantine on losing digits")
        self.logger.info(f"Stake Management:   Flat ${self.config.STAKE_AMOUNT:.2f} {self.config.CURRENCY} (Zero Martingale)")
        self.logger.info(f"Hard Boundaries:    Take Profit: +${self.config.DAILY_TAKE_PROFIT:.2f} | Stop Loss: -${self.config.DAILY_STOP_LOSS:.2f}")
        self.logger.info("=" * 80)

        # Wire client callbacks
        self.client.on_tick = self._on_tick_received
        self.client.on_contract_update = self.executor.handle_contract_update

        if self.config.SIMULATION_MODE:
            await self._run_offline_simulation_mode()
        else:
            await self._run_live_mode()

    async def _run_live_mode(self) -> None:
        """Execute live gateway connection (used by both Live Mode and Real Deriv Simulation)."""
        try:
            self.config.validate()
        except ValueError as err:
            self.logger.critical(f"Configuration Validation Error: {err}")
            return

        while not self._shutdown_event.is_set() and not self.risk_manager.is_halted:
            try:
                # 1. Connect & Authorize
                await self.client.connect()
                auth_info = await self.client.authorize()
                initial_balance = float(auth_info.get("balance", 0.0))
                
                if not self.config.PAPER_TRADING_MODE:
                    self.risk_manager.update_balance(initial_balance)
                else:
                    self.logger.info(
                        f"🛡️ [REAL SIMULATION ACTIVE] Connected to Deriv as {self.client.login_id}. "
                        f"Real Balance: ${initial_balance:.2f} (UNTOUCHED). Starting Paper Bankroll: ${self.risk_manager.current_balance:.2f}."
                    )

                # 2. Symbol selection: pin_symbol or 5-Minute Momentum Scan
                if self.pin_symbol:
                    self.current_symbol = self.config.SYMBOL
                    self.logger.info(f"📌 [PINNED SYMBOL] Using [{self.current_symbol}] (skipping initial momentum scan)")
                else:
                    top_symbol, top_pct, scan_results = await self.scanner.scan_highest_momentum(self.client)
                    self.current_symbol = top_symbol
                    self._emit_event("scanner", {"top_symbol": top_symbol, "top_pct": top_pct, "results": scan_results})

                # 2b. Fetch live parity quotes so BE/EV use real Deriv payouts
                if self.config.STRATEGY_TYPE == "EVEN_ODD":
                    await self._refresh_parity_proposals(self.current_symbol)

                # 3. Seed Strategy with historical ticks
                await self._seed_market_history(self.current_symbol)

                # 4. Subscribe to REAL live market ticks
                await self.client.subscribe_ticks(self.current_symbol)
                self._emit_event("status", {
                    "status": "running",
                    "status_message": f"Streaming live ticks on {self.current_symbol}",
                })

                # 5. Start background scanner (unless symbol is pinned)
                if not self.pin_symbol and (not self._scanner_task or self._scanner_task.done()):
                    self._scanner_task = asyncio.create_task(self._scanner_loop(), name="MarketScannerLoop")

                # 6. Main monitoring loop
                while not self._shutdown_event.is_set():
                    if self.risk_manager.is_halted:
                        self.logger.warning(f"🛑 Session halted by Risk Manager: {self.risk_manager.halt_reason}")
                        return

                    if not self.client.is_connected:
                        self.logger.warning("WebSocket dropped! Reconnecting...")
                        break

                    await asyncio.sleep(1.0)

                if self._shutdown_event.is_set():
                    break

                reconnected = await self.client.reconnect_loop()
                if not reconnected:
                    self.logger.critical("Failed to reconnect after maximum retries. Halting bot.")
                    break

            except (KeyboardInterrupt, asyncio.CancelledError):
                break
            except Exception as e:
                self.logger.error(f"Engine error: {e}", exc_info=True)
                reconnected = await self.client.reconnect_loop()
                if not reconnected:
                    break

    async def _refresh_parity_proposals(self, symbol: str) -> None:
        """Fetch live DIGITEVEN/DIGITODD quotes, log real payout multipliers, and wire into strategy."""
        if not isinstance(self.strategy, ParityStrategyEngine):
            return
        try:
            even_q, odd_q = await asyncio.gather(
                self.client.get_proposal(
                    "DIGITEVEN",
                    symbol,
                    self.config.STAKE_AMOUNT,
                    duration=self.config.DURATION,
                    duration_unit=self.config.DURATION_UNIT,
                    currency=self.config.CURRENCY,
                ),
                self.client.get_proposal(
                    "DIGITODD",
                    symbol,
                    self.config.STAKE_AMOUNT,
                    duration=self.config.DURATION,
                    duration_unit=self.config.DURATION_UNIT,
                    currency=self.config.CURRENCY,
                ),
                return_exceptions=True,
            )
            live_proposals: Dict[str, Dict[str, float]] = {}
            for ctype, q in (("DIGITEVEN", even_q), ("DIGITODD", odd_q)):
                if isinstance(q, dict) and q.get("ask_price", 0) > 0 and q.get("payout", 0) > 0:
                    live_proposals[ctype] = q
                    real_mult = q["payout"] / q["ask_price"]
                    be_pct = (q["ask_price"] / q["payout"]) * 100.0
                    self.logger.info(
                        f"💰 [LIVE PROPOSAL] {ctype} on [{symbol}]: "
                        f"ask=${q['ask_price']:.2f}, payout=${q['payout']:.2f}, "
                        f"multiplier={real_mult:.4f}x (BE={be_pct:.2f}%)"
                    )
                    if abs(real_mult - self.config.PARITY_PAYOUT_MULTIPLIER) > 0.001:
                        self.logger.warning(
                            f"⚠️ Real {ctype} payout multiplier ({real_mult:.4f}x) differs from "
                            f"PARITY_PAYOUT_MULTIPLIER ({self.config.PARITY_PAYOUT_MULTIPLIER:.4f}x)!"
                        )
            if live_proposals:
                self.strategy.latest_proposals.update(live_proposals)
            else:
                self.logger.warning(
                    f"⚠️ Could not fetch live parity proposals for [{symbol}]; "
                    f"falling back to PARITY_PAYOUT_MULTIPLIER={self.config.PARITY_PAYOUT_MULTIPLIER:.4f}x."
                )
        except Exception as e:
            self.logger.warning(f"Notice refreshing parity proposals for [{symbol}]: {e}")

    async def _seed_market_history(self, symbol: str) -> None:
        """Pre-fill window immediately using real Deriv historical ticks."""
        try:
            self.logger.info(f"📥 Loading real Deriv historical ticks ({self.config.DIGIT_WINDOW_SIZE} ticks) for [{symbol}]...")
            res = await self.client.fetch_ticks_history(symbol, count=self.config.DIGIT_WINDOW_SIZE)
            history = res.get("history", {})
            prices = history.get("prices", [])
            times = history.get("times", [])
            pip_size = resolve_pip_size(res.get("pip_size"), symbol)

            ticks: List[TickData] = []
            for p, t in zip(prices, times):
                last_digit = StrategyEngine.extract_last_digit(p, pip_size)
                ticks.append(TickData(
                    symbol=symbol,
                    quote=float(p),
                    pip_size=pip_size,
                    last_digit=last_digit,
                    epoch=int(t)
                ))

            self.strategy.seed_history(ticks)
            if hasattr(self.strategy, "get_parity_dashboard"):
                table = self.strategy.get_parity_dashboard(symbol)
            elif hasattr(self.strategy, "get_deriv_prediction_table"):
                table = self.strategy.get_deriv_prediction_table(symbol)
            else:
                table = self.strategy.get_distribution_summary()

            self.logger.info(
                f"✅ Pre-seeded {len(ticks)} real ticks for [{symbol}] (pip_size={pip_size}).\n"
                f"{table}"
            )
        except Exception as e:
            self.logger.warning(f"Failed to pre-seed tick history for {symbol}: {e}")

    async def _scanner_loop(self) -> None:
        """Background loop querying real 5-minute moves every SCANNER_INTERVAL_SECONDS."""
        while not self._shutdown_event.is_set() and not self.risk_manager.is_halted:
            try:
                await asyncio.sleep(self.config.SCANNER_INTERVAL_SECONDS)
                if self.risk_manager.is_trade_active:
                    continue

                top_symbol, top_pct, scan_results = await self.scanner.scan_highest_momentum(self.client)
                self._emit_event("scanner", {"top_symbol": top_symbol, "top_pct": top_pct, "results": scan_results})

                if top_symbol != self.current_symbol:
                    self.logger.info(
                        f"🔄 [DYNAMIC SWITCH] Market [{top_symbol}] took momentum lead ({top_pct:.4f}% move)! "
                        f"Switching active instrument from [{self.current_symbol}] to [{top_symbol}]..."
                    )
                    old_symbol = self.current_symbol
                    self.current_symbol = top_symbol

                    await self.client.unsubscribe_ticks(old_symbol)
                    if self.config.STRATEGY_TYPE == "EVEN_ODD":
                        await self._refresh_parity_proposals(self.current_symbol)
                    await self._seed_market_history(self.current_symbol)
                    await self.client.subscribe_ticks(self.current_symbol)

            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.warning(f"Notice in scanner loop: {e}")

    async def _on_trade_settled(self, outcome: TradeOutcome) -> None:
        """Handle post-trade events. When a loss occurs, scan for a new market while staying on the chosen strategy."""
        self._emit_event("trade_settled", {"outcome": outcome})
        if outcome.status == "lost" and self.config.SCAN_ON_LOSS and not self.pin_symbol:
            strat_label = getattr(self.strategy, "strategy_mode", self.config.STRATEGY_TYPE)
            self.logger.warning(
                f"💥 [LOSS EVENT] Trade #{outcome.contract_id} lost on [{outcome.symbol}]. "
                f"Preserving strategy [{strat_label}] and scanning for a new market..."
            )
            await self._switch_market_on_loss(losing_symbol=outcome.symbol)

    async def _switch_market_on_loss(self, losing_symbol: str) -> None:
        """Scan candidate volatility indices and switch active symbol to a new momentum leader."""
        try:
            if self.config.SIMULATION_MODE:
                # In offline simulation, pick a different symbol from candidate list
                candidates = [s for s in self.config.SCANNER_SYMBOLS if s != losing_symbol]
                new_symbol = random.choice(candidates) if candidates else losing_symbol
                strat_label = getattr(self.strategy, "strategy_mode", self.config.STRATEGY_TYPE)
                self.logger.info(
                    f"🔄 [MARKET SWITCH ON LOSS] Offline simulation switching from [{losing_symbol}] "
                    f"to [{new_symbol}] (Preserving [{strat_label}] strategy)..."
                )
                self.current_symbol = new_symbol
                pip_size = resolve_pip_size(None, self.current_symbol)
                sim_spot = 1250.50 if pip_size == 2 else (4864.835 if pip_size == 3 else 89.3331)
                initial_ticks = []
                epoch = int(time.time())
                for _ in range(self.config.DIGIT_WINDOW_SIZE):
                    sim_spot += round(random.uniform(-0.35, 0.35), pip_size)
                    epoch += 1
                    last_digit = StrategyEngine.extract_last_digit(sim_spot, pip_size)
                    initial_ticks.append(TickData(
                        symbol=self.current_symbol,
                        quote=sim_spot,
                        pip_size=pip_size,
                        last_digit=last_digit,
                        epoch=epoch
                    ))
                self.strategy.seed_history(initial_ticks)
                return

            # Live Trading & Real Deriv Simulation:
            top_symbol, top_pct, scan_results = await self.scanner.scan_highest_momentum(
                self.client,
                exclude_symbol=losing_symbol
            )
            self._emit_event("scanner", {"top_symbol": top_symbol, "top_pct": top_pct, "results": scan_results})

            if top_symbol != self.current_symbol:
                strat_label = getattr(self.strategy, "strategy_mode", self.config.STRATEGY_TYPE)
                self.logger.info(
                    f"🔄 [DYNAMIC SWITCH ON LOSS] Market [{top_symbol}] is new momentum leader ({top_pct:.4f}% move)! "
                    f"Switching active instrument from [{self.current_symbol}] to [{top_symbol}] "
                    f"(Preserving [{strat_label}] strategy)..."
                )
                old_symbol = self.current_symbol
                self.current_symbol = top_symbol

                await self.client.unsubscribe_ticks(old_symbol)
                if self.config.STRATEGY_TYPE == "EVEN_ODD":
                    await self._refresh_parity_proposals(self.current_symbol)
                await self._seed_market_history(self.current_symbol)
                await self.client.subscribe_ticks(self.current_symbol)
            else:
                strat_label = getattr(self.strategy, "strategy_mode", self.config.STRATEGY_TYPE)
                self.logger.info(
                    f"ℹ️ Retaining active market [{self.current_symbol}] after scan. Continuing [{strat_label}]."
                )
                await self._seed_market_history(self.current_symbol)

        except Exception as e:
            self.logger.error(f"Error during post-loss market switch: {e}", exc_info=True)

    def _format_tick_summary(self) -> str:
        """Format tick summary, reusing cached report/forecast when available."""
        last_report = getattr(self.strategy, "last_report", None)
        last_forecast = getattr(self.strategy, "last_forecast", None)
        if last_report is not None and last_forecast is not None and hasattr(self.strategy, "format_distribution_summary"):
            return self.strategy.format_distribution_summary(last_report, last_forecast)
        return self.strategy.get_distribution_summary()

    async def _on_tick_received(self, msg: Dict[str, Any]) -> None:
        """Handle incoming real market ticks streamed from Deriv."""
        tick_info = msg.get("tick") if isinstance(msg, dict) and "tick" in msg else msg
        if not tick_info:
            return

        symbol = tick_info.get("symbol", self.current_symbol)
        if symbol != self.current_symbol:
            return

        quote = float(tick_info.get("quote", 0.0))
        raw_pip = tick_info.get("pip_size")
        pip_size = resolve_pip_size(raw_pip, symbol)
        epoch = int(tick_info.get("epoch", int(time.time())))

        # Process real tick through strategy engine (high precision Decimal extraction)
        tick, signal = self.strategy.on_new_tick(symbol, quote, pip_size, epoch)

        # Progress any open paper-trading contracts on incoming live tick
        if self.config.PAPER_TRADING_MODE:
            await self.executor.on_simulated_tick(tick)

        formatted_quote = f"{Decimal(str(quote)):.{pip_size}f}"
        mode_tag = " [REAL-SIM]" if self.config.PAPER_TRADING_MODE else ""
        self.logger.info(
            f"📈 [TICK{mode_tag}] {symbol} | Spot: {formatted_quote} | Digit: [{tick.last_digit}] | "
            f"{self._format_tick_summary()}"
        )

        if signal.signal_type in (SignalType.DIGITDIFF, SignalType.DIGITMATCH, SignalType.DIGITEVEN, SignalType.DIGITODD):
            await self.executor.execute_signal(signal, tick, self.current_symbol)

        self._emit_event("tick", {"tick": tick, "signal": signal})

    async def _run_offline_simulation_mode(self) -> None:
        """Offline simulation loop using synthetic ticks."""
        self.logger.info("🧪 RUNNING IN OFFLINE SIMULATION MODE (Synthetic Random Walk)")
        pip_size = resolve_pip_size(None, self.current_symbol)
        sim_spot = 1250.50 if pip_size == 2 else (4864.835 if pip_size == 3 else 89.3331)
        epoch = int(time.time())

        initial_ticks = []
        for i in range(100):
            sim_spot += round(random.uniform(-0.35, 0.35), pip_size)
            epoch += 1
            last_digit = StrategyEngine.extract_last_digit(sim_spot, pip_size)
            initial_ticks.append(TickData(
                symbol=self.current_symbol,
                quote=sim_spot,
                pip_size=pip_size,
                last_digit=last_digit,
                epoch=epoch
            ))
        self.strategy.seed_history(initial_ticks)
        self._emit_event("status", {
            "status": "running",
            "status_message": f"Offline simulation running on {self.current_symbol}",
        })

        while not self._shutdown_event.is_set() and not self.risk_manager.is_halted:
            sim_spot += round(random.uniform(-0.40, 0.40), pip_size)
            epoch += 1
            last_digit = StrategyEngine.extract_last_digit(sim_spot, pip_size)
            tick = TickData(
                symbol=self.current_symbol,
                quote=sim_spot,
                pip_size=pip_size,
                last_digit=last_digit,
                epoch=epoch
            )

            tick, signal = self.strategy.on_new_tick(self.current_symbol, sim_spot, pip_size, epoch)

            self.logger.info(
                f"📈 [OFFLINE TICK] {self.current_symbol} | Spot: {sim_spot:.{pip_size}f} | "
                f"Digit: [{tick.last_digit}] | {self._format_tick_summary()}"
            )

            await self.executor.on_simulated_tick(tick)

            if signal.signal_type in (SignalType.DIGITDIFF, SignalType.DIGITMATCH, SignalType.DIGITEVEN, SignalType.DIGITODD):
                await self.executor.execute_signal(signal, tick, self.current_symbol)

            self._emit_event("tick", {"tick": tick, "signal": signal})

            await asyncio.sleep(1.0)

        if self.risk_manager.is_halted:
            self.logger.warning(f"🛑 Offline simulation halted by Risk Manager: {self.risk_manager.halt_reason}")

    async def stop(self) -> None:
        """Gracefully shutdown."""
        self.logger.info("Initiating graceful shutdown...")
        self._shutdown_event.set()

        if self._scanner_task and not self._scanner_task.done():
            self._scanner_task.cancel()
        
        await self.client.disconnect()

        self.logger.info("=" * 80)
        self.logger.info("📊 FINAL TRADING SESSION SUMMARY")
        self.logger.info(f"Total Trades Executed: {self.risk_manager.total_trades}")
        self.logger.info(f"Winning Trades:        {self.risk_manager.winning_trades}")
        self.logger.info(f"Losing Trades:         {self.risk_manager.losing_trades}")
        win_rate = (
            (self.risk_manager.winning_trades / self.risk_manager.total_trades * 100)
            if self.risk_manager.total_trades > 0 else 0.0
        )
        self.logger.info(f"Win Rate:              {win_rate:.2f}%")
        self.logger.info(f"Net Realized PnL:      ${self.risk_manager.net_pnl:+.2f}")
        bal_label = "Final Paper Balance" if self.config.PAPER_TRADING_MODE else "Final Balance"
        self.logger.info(f"{bal_label}:         ${self.risk_manager.current_balance:.2f}")
        self.logger.info("=" * 80)


def prompt_strategy_menu() -> Tuple[str, str]:
    """
    Prompt user interactively to choose strategy:
    [1] MATCHES / DIFFERS (Digit Barrier Strategy)
    [2] EVEN / ODD (Quantitative Parity Engine)
    """
    if not sys.stdin or not sys.stdin.isatty():
        return ("MATCHES_DIFFERS", "DIFFERS")

    print("\n" + "=" * 68)
    print("🎯 SELECT TRADING STRATEGY")
    print("=" * 68)
    print("  [1] MATCHES / DIFFERS  - Digit Barrier Strategy (Cold/Hot Digits)")
    print("  [2] EVEN / ODD         - Quantitative Parity Engine (Bayesian EV+)")
    print("=" * 68)

    try:
        choice = input("Enter choice [1 or 2] (default: 1 - MATCHES/DIFFERS): ").strip()
        if choice in ("2", "EVEN_ODD", "even_odd", "even", "odd", "parity", "p", "P"):
            print(">> Selected: [2] EVEN / ODD Quantitative Parity Engine\n")
            return ("EVEN_ODD", "EVEN_ODD")
        else:
            print(">> Selected: [1] MATCHES / DIFFERS Strategy")
            sub_choice = prompt_matches_differs_submode("DIFFERS")
            return ("MATCHES_DIFFERS", sub_choice)
    except (EOFError, KeyboardInterrupt):
        print("\nUsing default: MATCHES / DIFFERS (DIFFERS)\n")
        return ("MATCHES_DIFFERS", "DIFFERS")


def prompt_matches_differs_submode(default_mode: str = "DIFFERS") -> str:
    """Prompt user interactively to choose between [1] DIFFERS and [2] MATCH."""
    print("  [1] DIFFERS  - Bet on Cold Digits (<= 9.0% frequency in 1000 ticks)")
    print("  [2] MATCH    - Bet on Hot Digits  (>= 11.5% frequency in 1000 ticks)")
    try:
        sub = input("Enter sub-mode [1 or 2] (default: 1 - DIFFERS): ").strip()
        if sub in ("2", "MATCH", "match", "m", "M"):
            print(">> Selected: [2] MATCH Strategy\n")
            return "MATCH"
        else:
            print(">> Selected: [1] DIFFERS Strategy\n")
            return "DIFFERS"
    except (EOFError, KeyboardInterrupt):
        return default_mode


def parse_arguments(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """CLI Argument parser."""
    parser = argparse.ArgumentParser(
        description="Deriv Dynamic Match/Differs Quantitative Trading Bot"
    )
    # Execution modes
    parser.add_argument("--real-sim", action="store_true", help="Run Real Deriv Simulation (live Deriv ticks & momentum, local paper orders)")
    parser.add_argument("--paper", action="store_true", help="Alias for --real-sim")
    parser.add_argument("--sim", action="store_true", help="Run offline synthetic simulation (no internet required)")
    parser.add_argument("--live", action="store_true", help="Explicitly opt into live real-money trading (required when not in paper or sim mode)")
    
    # Strategy & parameters
    parser.add_argument("--strategy", "-s", choices=["MATCHES_DIFFERS", "EVEN_ODD", "parity", "matches-differs", "1", "2"], help="Strategy: [1] MATCHES_DIFFERS or [2] EVEN_ODD (parity)")
    parser.add_argument("--mode", "-m", choices=["DIFFERS", "MATCH", "1", "2"], help="Matches/Differs sub-mode: [1] DIFFERS or [2] MATCH")
    parser.add_argument("--parity-min-ev", type=float, help="Minimum EV threshold in USD for Parity trades (default: 0.002)")
    parser.add_argument("--no-confidence-hurdle", action="store_true", help="Disable lower 95%% Wilson confidence bound hurdle")
    parser.add_argument("--exec-test", action="store_true", help="PAPER/SIM ONLY: Force parity trade every N ticks for pipeline verification (NEGATIVE-EV EXPERIMENT)")
    parser.add_argument("--exec-test-every", type=int, default=5, help="Tick cadence for --exec-test (default: 5)")
    parser.add_argument("--min-prob", type=float, default=None, help="PAPER/SIM ONLY: Minimum probability floor for parity experiment (NEGATIVE-EV EXPERIMENT)")
    parser.add_argument("--pin-symbol", action="store_true", help="Pin to configured --symbol / DERIV_SYMBOL and disable scanner & post-loss market switching")
    parser.add_argument("--match-cap", type=int, default=2, help="Max Match trades before reverting to Differs (default: 2)")
    parser.add_argument("--window-size", "--ticks", type=int, help="Rolling digit history window size (default: 1000 ticks to match Deriv platform)")
    parser.add_argument("--symbol", type=str, help="Initial Volatility Index (e.g. R_100)")
    parser.add_argument("--stake", type=float, help="Base stake amount in USD (default: 0.35)")
    parser.add_argument("--differs-threshold", type=float, help="Cold digit %% threshold for DIFFERS (default: 9.0 for 1000 ticks, 2.0 for 100 ticks)")
    parser.add_argument("--match-threshold", type=float, help="Hot digit %% threshold for MATCH (default: 11.5 for 1000 ticks, 19.0 for 100 ticks)")
    parser.add_argument("--threshold", type=float, help="Legacy alias for --match-threshold")
    parser.add_argument("--blacklist-trades", type=int, help="Quarantine duration on losing digit (default: 10)")
    parser.add_argument("--static-mode", action="store_true", help="Disable dynamic mode switching")
    parser.add_argument("--stop-loss", type=float, help="Session Stop-Loss in USD (default: 25.00)")
    parser.add_argument("--take-profit", type=float, help="Session Take-Profit in USD (default: 5.00)")
    parser.add_argument("--cooldown", type=float, default=None, help="Post-trade cooldown in seconds (default: 3.0)")
    parser.add_argument("--max-consec-losses", type=int, default=None, help="Circuit breaker max consecutive losses (default: 6)")
    parser.add_argument("--scanner-interval", type=float, help="Seconds between momentum scans (default: 60)")
    return parser.parse_args(argv)


def enforce_safety_guards(args: argparse.Namespace, active_config: TradingConfig) -> None:
    """
    Block experimental flags outside paper/sim modes and block real-money trading
    unless --live is explicitly passed.
    """
    is_paper_or_sim = bool(active_config.PAPER_TRADING_MODE or active_config.SIMULATION_MODE)
    has_experimental_flag = bool(args.exec_test or (args.min_prob is not None))

    if args.live and (args.real_sim or args.paper or args.sim):
        print("REFUSED: Cannot combine --live with --real-sim, --paper, or --sim.")
        sys.exit(2)

    if has_experimental_flag and not is_paper_or_sim:
        print(
            "REFUSED: Experimental flags (--exec-test, --min-prob) are blocked outside "
            "PAPER_TRADING_MODE or SIMULATION_MODE."
        )
        sys.exit(2)

    if not is_paper_or_sim and not args.live:
        print(
            "REFUSED: Real-money live trading requires --live "
            "(or pass --real-sim / --paper / --sim for safe simulation)."
        )
        sys.exit(2)


async def main() -> None:
    args = parse_arguments()

    overrides: Dict[str, Any] = {}
    if args.real_sim or args.paper:
        overrides["PAPER_TRADING_MODE"] = True
        overrides["SIMULATION_MODE"] = False
    elif args.sim:
        overrides["SIMULATION_MODE"] = True
        overrides["PAPER_TRADING_MODE"] = False
    elif args.live:
        overrides["PAPER_TRADING_MODE"] = False
        overrides["SIMULATION_MODE"] = False

    # Strategy Type & Sub-mode parsing
    if args.strategy:
        if args.strategy in ("2", "EVEN_ODD", "parity"):
            strat_type = "EVEN_ODD"
            strat_mode = "EVEN_ODD"
        else:
            strat_type = "MATCHES_DIFFERS"
            strat_mode = "DIFFERS" if (not args.mode or args.mode in ("1", "DIFFERS")) else "MATCH"
    elif args.mode:
        strat_type = "MATCHES_DIFFERS"
        strat_mode = "DIFFERS" if args.mode in ("1", "DIFFERS") else "MATCH"
    else:
        strat_type, strat_mode = prompt_strategy_menu()

    overrides["STRATEGY_TYPE"] = strat_type
    overrides["STRATEGY_MODE"] = strat_mode

    if args.parity_min_ev is not None:
        overrides["PARITY_MIN_EV"] = args.parity_min_ev
    if args.no_confidence_hurdle:
        overrides["PARITY_REQUIRE_CONFIDENCE_HURDLE"] = False
    if args.window_size:
        overrides["DIGIT_WINDOW_SIZE"] = args.window_size
    if args.match_cap:
        overrides["MATCH_MAX_ATTEMPTS"] = args.match_cap
    if args.symbol:
        overrides["SYMBOL"] = args.symbol
    if args.stake:
        overrides["STAKE_AMOUNT"] = args.stake
    if args.differs_threshold is not None:
        overrides["DIFFERS_COLD_THRESHOLD_PERCENT"] = args.differs_threshold
    if args.match_threshold is not None:
        overrides["MATCH_HOT_THRESHOLD_PERCENT"] = args.match_threshold
    elif args.threshold:
        overrides["MATCH_HOT_THRESHOLD_PERCENT"] = args.threshold
        overrides["DIGIT_THRESHOLD_PERCENT"] = args.threshold
    if args.blacklist_trades is not None:
        overrides["DIGIT_BLACKLIST_TRADES"] = args.blacklist_trades
    if args.static_mode:
        overrides["DYNAMIC_MODE_SWITCH"] = False
    if args.stop_loss:
        overrides["DAILY_STOP_LOSS"] = args.stop_loss
    if args.take_profit:
        overrides["DAILY_TAKE_PROFIT"] = args.take_profit
    if args.cooldown is not None:
        overrides["COOLDOWN_SECONDS"] = args.cooldown
    if args.max_consec_losses is not None:
        overrides["MAX_CONSECUTIVE_LOSSES"] = args.max_consec_losses
    if args.scanner_interval:
        overrides["SCANNER_INTERVAL_SECONDS"] = args.scanner_interval

    active_config = TradingConfig(**{**CONFIG.__dict__, **overrides})
    enforce_safety_guards(args, active_config)
    setup_logging(active_config.LOG_FILE, active_config.LOG_LEVEL)

    bot = DerivTradingBot(
        active_config,
        exec_test=args.exec_test,
        exec_test_every=args.exec_test_every,
        min_probability=args.min_prob,
        pin_symbol=args.pin_symbol,
    )

    loop = asyncio.get_running_loop()
    def handle_exit():
        asyncio.create_task(bot.stop())

    if sys.platform != "win32":
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, handle_exit)

    try:
        await bot.start()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await bot.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nShutdown completed by user.")
