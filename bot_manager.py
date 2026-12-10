"""
Web Bot Manager & Real-Time State Bridge for Deriv Quantitative Trading Bot.

Manages the lifecycle of DerivTradingBot in an async background task, captures
live ticks, strategy telemetry, trade outcomes, market scanner rankings, and
logs, and broadcasts structured events to connected WebSocket clients.
"""

import asyncio
from collections import Counter, deque
from dataclasses import asdict
import logging
import random
import time
from typing import Any, Callable, Coroutine, Deque, Dict, List, Optional, Set

from config import CONFIG, TradingConfig, resolve_pip_size
from deriv_client import DerivClient
from parity_backtest import (
    ParityBacktester,
    fetch_paginated_ticks,
    run_randomness_tests,
)
from parity_strategy import ParityStrategyEngine
from risk_manager import TradeOutcome
from scanner import MarketMomentum, MultiMarketScanner
from strategy import SignalType, StrategyEngine, StrategySignal, TickData


def mask_secret(value: str) -> str:
    """Return a safe masked representation of an API token."""
    if not value or value.startswith("your_"):
        return ""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


class WebSocketLogHandler(logging.Handler):
    """Captures log records into a ring buffer and notifies async listeners."""

    def __init__(self, on_log: Callable[[Dict[str, Any]], None]):
        super().__init__()
        self.on_log = on_log

    def emit(self, record: logging.LogRecord) -> None:
        try:
            entry = {
                "ts": time.strftime("%H:%M:%S", time.localtime(record.created)),
                "epoch": record.created,
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            }
            self.on_log(entry)
        except Exception:
            pass


class BotManager:
    """Coordinates bot execution, telemetry serialization, and WebSocket fan-out."""

    def __init__(self) -> None:
        self._lifecycle_lock = asyncio.Lock()
        self._bot: Optional[Any] = None
        self._bot_task: Optional[asyncio.Task] = None
        self._status: str = "idle"  # idle | starting | running | stopping | halted | error
        self._status_message: str = "Ready to launch"
        self._started_at: Optional[float] = None
        self._active_config: TradingConfig = CONFIG
        self._last_start_params: Dict[str, Any] = {}

        # Real-time telemetry buffers
        self._recent_ticks: Deque[Dict[str, Any]] = deque(maxlen=150)
        self._trades: List[Dict[str, Any]] = []
        self._equity_curve: List[Dict[str, Any]] = []
        self._logs: Deque[Dict[str, Any]] = deque(maxlen=300)
        self._last_signal: Optional[Dict[str, Any]] = None
        self._last_tick: Optional[Dict[str, Any]] = None
        self._scanner_results: List[Dict[str, Any]] = []
        self._last_scan_at: Optional[float] = None
        self._active_trade: Optional[Dict[str, Any]] = None

        # Connected WebSocket broadcast queues
        self._subscribers: Set[asyncio.Queue] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        # Install log handler once
        self._log_handler = WebSocketLogHandler(self._handle_log_record)
        self._log_handler.setLevel(logging.INFO)
        root_logger = logging.getLogger()
        if not any(isinstance(h, WebSocketLogHandler) for h in root_logger.handlers):
            root_logger.addHandler(self._log_handler)

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    def _broadcast(self, event_type: str, payload: Dict[str, Any]) -> None:
        if not self._subscribers:
            return
        message = {"type": event_type, "data": payload, "server_time": time.time()}
        for q in list(self._subscribers):
            try:
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                q.put_nowait(message)
            except Exception:
                self._subscribers.discard(q)

    def _handle_log_record(self, entry: Dict[str, Any]) -> None:
        self._logs.append(entry)
        if self._loop and self._loop.is_running():
            try:
                self._loop.call_soon_threadsafe(self._broadcast, "log", entry)
            except RuntimeError:
                pass

    def get_default_config_payload(self) -> Dict[str, Any]:
        """Return safe configuration defaults (never exposes raw API token)."""
        has_token = bool(CONFIG.API_TOKEN and not CONFIG.API_TOKEN.startswith("your_"))
        return {
            "has_env_token": has_token,
            "masked_token": mask_secret(CONFIG.API_TOKEN),
            "app_id": CONFIG.APP_ID,
            "account_id": CONFIG.ACCOUNT_ID,
            "scanner_symbols": list(CONFIG.SCANNER_SYMBOLS),
            "symbol": CONFIG.SYMBOL,
            "execution_mode": (
                "offline_sim"
                if CONFIG.SIMULATION_MODE
                else ("real_sim" if CONFIG.PAPER_TRADING_MODE else "live")
            ),
            "strategy_type": CONFIG.STRATEGY_TYPE,
            "strategy_mode": CONFIG.STRATEGY_MODE,
            "dynamic_mode_switch": CONFIG.DYNAMIC_MODE_SWITCH,
            "scan_on_loss": CONFIG.SCAN_ON_LOSS,
            "pin_symbol": False,
            "stake_amount": CONFIG.STAKE_AMOUNT,
            "currency": CONFIG.CURRENCY,
            "duration": CONFIG.DURATION,
            "daily_take_profit": CONFIG.DAILY_TAKE_PROFIT,
            "daily_stop_loss": CONFIG.DAILY_STOP_LOSS,
            "cooldown_seconds": CONFIG.COOLDOWN_SECONDS,
            "max_consecutive_losses": CONFIG.MAX_CONSECUTIVE_LOSSES,
            "use_martingale": CONFIG.USE_MARTINGALE,
            "martingale_multiplier": CONFIG.MARTINGALE_MULTIPLIER,
            "martingale_max_steps": CONFIG.MARTINGALE_MAX_STEPS,
            "paper_starting_balance": CONFIG.PAPER_STARTING_BALANCE,
            "scanner_interval": CONFIG.SCANNER_INTERVAL_SECONDS,
            # Matches / Differs
            "digit_window_size": CONFIG.DIGIT_WINDOW_SIZE,
            "differs_cold_threshold": CONFIG.DIFFERS_COLD_THRESHOLD_PERCENT,
            "match_hot_threshold": CONFIG.MATCH_HOT_THRESHOLD_PERCENT,
            "match_max_attempts": CONFIG.MATCH_MAX_ATTEMPTS,
            "digit_blacklist_trades": CONFIG.DIGIT_BLACKLIST_TRADES,
            # Parity
            "parity_min_ticks": CONFIG.PARITY_MIN_TICKS,
            "parity_buffer_size": CONFIG.PARITY_BUFFER_SIZE,
            "parity_min_ev": CONFIG.PARITY_MIN_EV,
            "parity_require_confidence_hurdle": CONFIG.PARITY_REQUIRE_CONFIDENCE_HURDLE,
            "parity_allow_even": CONFIG.PARITY_ALLOW_EVEN,
            "parity_allow_odd": CONFIG.PARITY_ALLOW_ODD,
            "parity_payout_multiplier": CONFIG.PARITY_PAYOUT_MULTIPLIER,
            "exec_test": False,
            "exec_test_every": 5,
            "min_probability": None,
        }

    def _serialize_risk(self) -> Dict[str, Any]:
        bot = self._bot
        if not bot:
            cfg = self._active_config
            return {
                "starting_balance": cfg.PAPER_STARTING_BALANCE if cfg.PAPER_TRADING_MODE else 0.0,
                "current_balance": cfg.PAPER_STARTING_BALANCE if cfg.PAPER_TRADING_MODE else 0.0,
                "net_pnl": 0.0,
                "total_trades": 0,
                "winning_trades": 0,
                "losing_trades": 0,
                "win_rate": 0.0,
                "consecutive_losses": 0,
                "current_stake": cfg.STAKE_AMOUNT,
                "current_martingale_step": 0,
                "is_trade_active": False,
                "active_trade_id": None,
                "is_halted": False,
                "halt_reason": "",
                "cooldown_remaining": 0.0,
                "daily_stop_loss": cfg.DAILY_STOP_LOSS,
                "daily_take_profit": cfg.DAILY_TAKE_PROFIT,
                "max_consecutive_losses": cfg.MAX_CONSECUTIVE_LOSSES,
            }

        rm = bot.risk_manager
        win_rate = (rm.winning_trades / rm.total_trades * 100.0) if rm.total_trades > 0 else 0.0
        elapsed = time.time() - rm._last_trade_closed_time if rm._last_trade_closed_time > 0 else rm.cooldown_seconds
        cooldown_rem = max(0.0, round(rm.cooldown_seconds - elapsed, 1)) if rm._last_trade_closed_time > 0 else 0.0
        return {
            "starting_balance": round(rm.starting_balance, 2),
            "current_balance": round(rm.current_balance, 2),
            "net_pnl": round(rm.net_pnl, 2),
            "total_trades": rm.total_trades,
            "winning_trades": rm.winning_trades,
            "losing_trades": rm.losing_trades,
            "win_rate": round(win_rate, 2),
            "consecutive_losses": rm.consecutive_losses,
            "current_stake": rm.get_current_stake(),
            "current_martingale_step": rm.current_martingale_step,
            "is_trade_active": rm.is_trade_active,
            "active_trade_id": rm._active_trade_id,
            "is_halted": rm.is_halted,
            "halt_reason": rm.halt_reason,
            "cooldown_remaining": cooldown_rem,
            "daily_stop_loss": rm.daily_stop_loss,
            "daily_take_profit": rm.daily_take_profit,
            "max_consecutive_losses": rm.max_consecutive_losses,
        }

    def _serialize_strategy(self) -> Dict[str, Any]:
        bot = self._bot
        cfg = self._active_config
        if not bot:
            return {
                "strategy_type": cfg.STRATEGY_TYPE,
                "strategy_mode": cfg.STRATEGY_MODE,
                "tick_count": 0,
                "buffer_size": cfg.PARITY_BUFFER_SIZE if cfg.STRATEGY_TYPE == "EVEN_ODD" else cfg.DIGIT_WINDOW_SIZE,
                "digits": [],
                "parity": None,
            }

        strat = bot.strategy
        if isinstance(strat, ParityStrategyEngine):
            ticks = list(strat.tick_history)
            digit_counts = Counter(t.last_digit for t in ticks)
            total = len(ticks)
            digits_summary = [
                {
                    "digit": d,
                    "count": digit_counts.get(d, 0),
                    "pct": round((digit_counts.get(d, 0) / total) * 100.0, 2) if total > 0 else 0.0,
                    "parity": "EVEN" if d % 2 == 0 else "ODD",
                }
                for d in range(10)
            ]

            parity_data: Dict[str, Any] = {
                "min_ticks_required": strat.min_ticks_required,
                "max_buffer_size": strat.max_buffer_size,
                "min_ev_threshold": strat.min_ev_threshold,
                "require_confidence_hurdle": strat.require_confidence_hurdle,
                "allow_even": strat.allow_even,
                "allow_odd": strat.allow_odd,
                "min_probability": strat.min_probability,
                "exec_test_mode": strat.exec_test_mode,
                "exec_test_every_n": strat.exec_test_every_n,
                "total_ticks": total,
                "total_trades": strat.total_trades,
                "wins": strat.wins,
                "losses": strat.losses,
                "consecutive_wins": strat.consecutive_wins,
                "consecutive_losses": strat.consecutive_losses,
                "net_profit": round(strat.net_profit, 2),
                "has_report": False,
            }

            if strat.tick_history:
                report, forecast = strat._get_or_compute_analysis()
                sides, even_payout, odd_payout, even_be, odd_be, even_ev, odd_ev = strat._build_sides(forecast)
                qualifying, block_reasons = strat._evaluate_sides(sides)
                parity_data.update({
                    "has_report": True,
                    "current_digit": report.current_digit,
                    "current_parity": "EVEN" if report.current_parity == 0 else "ODD",
                    "rolling_distributions": {
                        str(w): {"p_even": pe, "p_odd": po, "count": cnt}
                        for w, (pe, po, cnt) in sorted(report.rolling_distributions.items())
                    },
                    "persistence_score": report.persistence_score,
                    "transition_matrix": report.transition_matrix,
                    "transition_p_even": report.transition_p_even,
                    "active_sequence": ["E" if p == 0 else "O" for p in report.active_sequence],
                    "sequence_p_even": report.sequence_p_even,
                    "sequence_observations": report.sequence_observations,
                    "sequence_sufficient": report.sequence_sufficient,
                    "digit_p_even": report.digit_p_even,
                    "digit_observations": report.digit_observations,
                    "digit_breakdown": {str(k): v for k, v in report.digit_breakdown.items()},
                    "regime": asdict(report.regime),
                    "forecast": asdict(forecast),
                    "quotes": {
                        "even_payout": even_payout,
                        "odd_payout": odd_payout,
                        "even_be": even_be,
                        "odd_be": odd_be,
                        "even_ev": even_ev,
                        "odd_ev": odd_ev,
                    },
                    "sides": [
                        {
                            "signal_type": s["signal_type"].value,
                            "label": s["label"],
                            "p": s["p"],
                            "lb": s["lb"],
                            "ask": s["ask"],
                            "payout": s["payout"],
                            "be": s["be"],
                            "ev": s["ev"],
                            "qualifies": s in qualifying,
                        }
                        for s in sides
                    ],
                    "block_reasons": block_reasons,
                })

            return {
                "strategy_type": "EVEN_ODD",
                "strategy_mode": "EVEN_ODD",
                "tick_count": total,
                "buffer_size": strat.max_buffer_size,
                "digits": digits_summary,
                "parity": parity_data,
            }

        # StrategyEngine (MATCHES / DIFFERS)
        ticks = list(strat.tick_history)
        total = len(ticks)
        freq = Counter(t.last_digit for t in ticks)
        digits_summary = []
        for d in range(10):
            cnt = freq.get(d, 0)
            pct = round((cnt / total) * 100.0, 2) if total > 0 else 0.0
            bl_rem = strat.digit_blacklist.get(d, 0)
            is_cold = total > 0 and pct <= strat.differs_cold_threshold
            is_hot = total > 0 and pct >= strat.match_hot_threshold
            digits_summary.append({
                "digit": d,
                "count": cnt,
                "pct": pct,
                "blacklisted_trades": bl_rem,
                "is_cold": is_cold,
                "is_hot": is_hot,
                "parity": "EVEN" if d % 2 == 0 else "ODD",
            })

        return {
            "strategy_type": "MATCHES_DIFFERS",
            "strategy_mode": strat.strategy_mode,
            "tick_count": total,
            "buffer_size": strat.buffer_size,
            "differs_cold_threshold": strat.differs_cold_threshold,
            "match_hot_threshold": strat.match_hot_threshold,
            "digit_blacklist": {str(k): v for k, v in strat.digit_blacklist.items()},
            "dynamic_mode_switch": strat.dynamic_mode_switch,
            "match_attempts": strat.match_attempts,
            "max_match_attempts": strat.max_match_attempts,
            "digits": digits_summary,
            "parity": None,
        }

    def get_snapshot(self) -> Dict[str, Any]:
        """Return complete dashboard state snapshot."""
        cfg = self._active_config
        exec_mode = (
            "offline_sim"
            if cfg.SIMULATION_MODE
            else ("real_sim" if cfg.PAPER_TRADING_MODE else "live")
        )
        return {
            "status": self._status,
            "status_message": self._status_message,
            "started_at": self._started_at,
            "execution_mode": exec_mode,
            "current_symbol": self._bot.current_symbol if self._bot else cfg.SYMBOL,
            "pin_symbol": self._bot.pin_symbol if self._bot else False,
            "client_connected": bool(self._bot and self._bot.client.is_connected),
            "login_id": self._bot.client.login_id if self._bot else "",
            "active_config": self._serialize_active_config(cfg),
            "risk": self._serialize_risk(),
            "strategy": self._serialize_strategy(),
            "last_tick": self._last_tick,
            "last_signal": self._last_signal,
            "active_trade": self._active_trade,
            "recent_ticks": list(self._recent_ticks),
            "trades": list(self._trades[-200:]),
            "equity_curve": list(self._equity_curve[-300:]),
            "scanner": {
                "last_scan_at": self._last_scan_at,
                "results": list(self._scanner_results),
            },
            "logs": list(self._logs),
        }

    def _serialize_active_config(self, cfg: TradingConfig) -> Dict[str, Any]:
        return {
            "symbol": cfg.SYMBOL,
            "strategy_type": cfg.STRATEGY_TYPE,
            "strategy_mode": cfg.STRATEGY_MODE,
            "dynamic_mode_switch": cfg.DYNAMIC_MODE_SWITCH,
            "scan_on_loss": cfg.SCAN_ON_LOSS,
            "stake_amount": cfg.STAKE_AMOUNT,
            "currency": cfg.CURRENCY,
            "duration": cfg.DURATION,
            "daily_stop_loss": cfg.DAILY_STOP_LOSS,
            "daily_take_profit": cfg.DAILY_TAKE_PROFIT,
            "cooldown_seconds": cfg.COOLDOWN_SECONDS,
            "max_consecutive_losses": cfg.MAX_CONSECUTIVE_LOSSES,
            "use_martingale": cfg.USE_MARTINGALE,
            "martingale_multiplier": cfg.MARTINGALE_MULTIPLIER,
            "martingale_max_steps": cfg.MARTINGALE_MAX_STEPS,
            "paper_starting_balance": cfg.PAPER_STARTING_BALANCE,
            "scanner_interval": cfg.SCANNER_INTERVAL_SECONDS,
            "digit_window_size": cfg.DIGIT_WINDOW_SIZE,
            "differs_cold_threshold": cfg.DIFFERS_COLD_THRESHOLD_PERCENT,
            "match_hot_threshold": cfg.MATCH_HOT_THRESHOLD_PERCENT,
            "match_max_attempts": cfg.MATCH_MAX_ATTEMPTS,
            "digit_blacklist_trades": cfg.DIGIT_BLACKLIST_TRADES,
            "parity_min_ticks": cfg.PARITY_MIN_TICKS,
            "parity_buffer_size": cfg.PARITY_BUFFER_SIZE,
            "parity_min_ev": cfg.PARITY_MIN_EV,
            "parity_require_confidence_hurdle": cfg.PARITY_REQUIRE_CONFIDENCE_HURDLE,
            "parity_allow_even": cfg.PARITY_ALLOW_EVEN,
            "parity_allow_odd": cfg.PARITY_ALLOW_ODD,
            "parity_payout_multiplier": cfg.PARITY_PAYOUT_MULTIPLIER,
            "masked_token": mask_secret(cfg.API_TOKEN),
            "app_id": cfg.APP_ID,
            "account_id": cfg.ACCOUNT_ID,
        }

    async def start_bot(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Validate configuration, construct DerivTradingBot, and start it."""
        async with self._lifecycle_lock:
            if self._bot_task and not self._bot_task.done():
                raise ValueError("Bot is already running. Stop the current session first.")

            mode = params.get("execution_mode", "offline_sim")
            if mode not in ("offline_sim", "real_sim", "live"):
                raise ValueError(f"Invalid execution_mode: {mode}")

            exec_test = bool(params.get("exec_test", False))
            exec_test_every = int(params.get("exec_test_every", 5))
            raw_min_prob = params.get("min_probability")
            min_probability = float(raw_min_prob) if raw_min_prob not in (None, "") else None

            if mode == "live":
                if not params.get("confirm_live", False):
                    raise ValueError("Live real-money trading requires explicit confirmation.")
                if exec_test or min_probability is not None:
                    raise ValueError("Experimental flags (exec_test, min_probability) are blocked in Live mode.")

            overrides: Dict[str, Any] = {}
            if mode == "offline_sim":
                overrides["SIMULATION_MODE"] = True
                overrides["PAPER_TRADING_MODE"] = False
            elif mode == "real_sim":
                overrides["SIMULATION_MODE"] = False
                overrides["PAPER_TRADING_MODE"] = True
            else:
                overrides["SIMULATION_MODE"] = False
                overrides["PAPER_TRADING_MODE"] = False

            # Optional credential overrides (blank keeps .env CONFIG value)
            if params.get("api_token"):
                overrides["API_TOKEN"] = str(params["api_token"]).strip()
            if params.get("app_id"):
                overrides["APP_ID"] = str(params["app_id"]).strip()
            if params.get("account_id") is not None and str(params.get("account_id")).strip() != "":
                overrides["ACCOUNT_ID"] = str(params["account_id"]).strip()

            strategy_type = str(params.get("strategy_type", CONFIG.STRATEGY_TYPE)).upper()
            if strategy_type not in ("MATCHES_DIFFERS", "EVEN_ODD"):
                raise ValueError(f"Unsupported strategy_type: {strategy_type}")
            overrides["STRATEGY_TYPE"] = strategy_type

            strategy_mode = str(params.get("strategy_mode", "DIFFERS")).upper()
            if strategy_type == "EVEN_ODD":
                strategy_mode = "EVEN_ODD"
            elif strategy_mode not in ("DIFFERS", "MATCH"):
                strategy_mode = "DIFFERS"
            overrides["STRATEGY_MODE"] = strategy_mode

            field_map = {
                "symbol": ("SYMBOL", str),
                "dynamic_mode_switch": ("DYNAMIC_MODE_SWITCH", bool),
                "scan_on_loss": ("SCAN_ON_LOSS", bool),
                "stake_amount": ("STAKE_AMOUNT", float),
                "duration": ("DURATION", int),
                "daily_stop_loss": ("DAILY_STOP_LOSS", float),
                "daily_take_profit": ("DAILY_TAKE_PROFIT", float),
                "cooldown_seconds": ("COOLDOWN_SECONDS", float),
                "max_consecutive_losses": ("MAX_CONSECUTIVE_LOSSES", int),
                "use_martingale": ("USE_MARTINGALE", bool),
                "martingale_multiplier": ("MARTINGALE_MULTIPLIER", float),
                "martingale_max_steps": ("MARTINGALE_MAX_STEPS", int),
                "paper_starting_balance": ("PAPER_STARTING_BALANCE", float),
                "scanner_interval": ("SCANNER_INTERVAL_SECONDS", float),
                "digit_window_size": ("DIGIT_WINDOW_SIZE", int),
                "differs_cold_threshold": ("DIFFERS_COLD_THRESHOLD_PERCENT", float),
                "match_hot_threshold": ("MATCH_HOT_THRESHOLD_PERCENT", float),
                "match_max_attempts": ("MATCH_MAX_ATTEMPTS", int),
                "digit_blacklist_trades": ("DIGIT_BLACKLIST_TRADES", int),
                "parity_min_ticks": ("PARITY_MIN_TICKS", int),
                "parity_buffer_size": ("PARITY_BUFFER_SIZE", int),
                "parity_min_ev": ("PARITY_MIN_EV", float),
                "parity_require_confidence_hurdle": ("PARITY_REQUIRE_CONFIDENCE_HURDLE", bool),
                "parity_allow_even": ("PARITY_ALLOW_EVEN", bool),
                "parity_allow_odd": ("PARITY_ALLOW_ODD", bool),
                "parity_payout_multiplier": ("PARITY_PAYOUT_MULTIPLIER", float),
            }
            for req_key, (cfg_key, caster) in field_map.items():
                if req_key in params and params[req_key] is not None:
                    overrides[cfg_key] = caster(params[req_key])

            active_config = TradingConfig(**{**CONFIG.__dict__, **overrides})
            active_config.validate()

            # Reset telemetry for fresh session
            self._recent_ticks.clear()
            self._trades.clear()
            self._equity_curve = [{
                "step": 0,
                "ts": time.strftime("%H:%M:%S"),
                "net_pnl": 0.0,
                "balance": round(active_config.PAPER_STARTING_BALANCE if active_config.PAPER_TRADING_MODE else 0.0, 2),
            }]
            self._last_signal = None
            self._last_tick = None
            self._active_trade = None
            self._active_config = active_config
            self._last_start_params = params

            from main import DerivTradingBot

            pin_symbol = bool(params.get("pin_symbol", False))
            bot = DerivTradingBot(
                active_config,
                exec_test=exec_test,
                exec_test_every=exec_test_every,
                min_probability=min_probability,
                pin_symbol=pin_symbol,
                event_callback=self._on_bot_event,
            )
            self._bot = bot
            self._status = "starting"
            self._status_message = f"Starting {mode.replace('_', ' ').upper()} session..."
            self._started_at = time.time()

            self._bot_task = asyncio.create_task(self._run_bot_task(bot), name="WebDerivBotTask")
            self._broadcast("snapshot", self.get_snapshot())
            return self.get_snapshot()

    async def _run_bot_task(self, bot: Any) -> None:
        """Run bot.start() and cleanly track lifecycle status."""
        try:
            self._status = "running"
            self._status_message = "Bot active and streaming telemetry"
            self._broadcast("status", {"status": self._status, "status_message": self._status_message})
            await bot.start()
        except asyncio.CancelledError:
            self._status = "idle"
            self._status_message = "Session stopped by user"
        except Exception as e:
            logging.getLogger("BotManager").error(f"Bot execution failed: {e}", exc_info=True)
            self._status = "error"
            self._status_message = f"Error: {e}"
        finally:
            try:
                await bot.stop()
            except Exception:
                pass
            if bot.risk_manager.is_halted:
                self._status = "halted"
                self._status_message = bot.risk_manager.halt_reason
            elif self._status not in ("error",):
                self._status = "idle"
                if self._status_message == "Bot active and streaming telemetry":
                    self._status_message = "Session finished"
            self._active_trade = None
            self._broadcast("snapshot", self.get_snapshot())

    def _on_bot_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """Receive synchronous telemetry events emitted by DerivTradingBot."""
        if event_type == "tick":
            tick: TickData = data["tick"]
            signal: StrategySignal = data["signal"]
            tick_dict = {
                "symbol": tick.symbol,
                "quote": tick.quote,
                "pip_size": tick.pip_size,
                "formatted_quote": f"{tick.quote:.{tick.pip_size}f}",
                "last_digit": tick.last_digit,
                "parity": "EVEN" if tick.last_digit % 2 == 0 else "ODD",
                "epoch": tick.epoch,
            }
            sig_dict = {
                "signal_type": signal.signal_type.value,
                "predicted_barrier": signal.predicted_barrier,
                "confidence": round(signal.confidence, 4),
                "reason": signal.reason,
            }
            self._last_tick = tick_dict
            self._last_signal = sig_dict
            self._recent_ticks.append(tick_dict)

            # Sync active trade indicator from executor
            if self._bot:
                if self._bot.executor._pending_contracts:
                    first_ctx = next(iter(self._bot.executor._pending_contracts.values()))
                    self._active_trade = {
                        "contract_id": first_ctx.get("contract_id"),
                        "contract_type": first_ctx.get("contract_type"),
                        "symbol": first_ctx.get("symbol"),
                        "stake": first_ctx.get("stake"),
                        "barrier": first_ctx.get("barrier"),
                        "ticks_remaining": first_ctx.get("duration"),
                    }
                elif self._bot.executor._simulated_trades:
                    first_sim = next(iter(self._bot.executor._simulated_trades.values()))
                    self._active_trade = {
                        "contract_id": first_sim.get("contract_id"),
                        "contract_type": first_sim.get("contract_type"),
                        "symbol": first_sim.get("symbol"),
                        "stake": first_sim.get("stake"),
                        "barrier": first_sim.get("barrier"),
                        "ticks_remaining": first_sim.get("ticks_remaining"),
                    }
                else:
                    self._active_trade = None

            self._broadcast("tick", {
                "tick": tick_dict,
                "signal": sig_dict,
                "current_symbol": self._bot.current_symbol if self._bot else tick.symbol,
                "client_connected": bool(self._bot and self._bot.client.is_connected),
                "login_id": self._bot.client.login_id if self._bot else "",
                "risk": self._serialize_risk(),
                "strategy": self._serialize_strategy(),
                "active_trade": self._active_trade,
            })

        elif event_type == "trade_settled":
            outcome: TradeOutcome = data["outcome"]
            risk = self._serialize_risk()
            trade_record = {
                "index": len(self._trades) + 1,
                "ts": time.strftime("%H:%M:%S"),
                "contract_id": outcome.contract_id,
                "contract_type": outcome.contract_type,
                "symbol": outcome.symbol,
                "stake": round(outcome.stake, 2),
                "payout": round(outcome.payout, 2),
                "profit": round(outcome.profit, 2),
                "status": outcome.status,
                "barrier": outcome.barrier,
                "exit_digit": outcome.exit_digit,
                "duration_ticks": outcome.duration_ticks,
                "net_pnl": risk["net_pnl"],
                "balance": risk["current_balance"],
            }
            self._trades.append(trade_record)
            self._equity_curve.append({
                "step": len(self._trades),
                "ts": trade_record["ts"],
                "net_pnl": risk["net_pnl"],
                "balance": risk["current_balance"],
            })
            self._active_trade = None
            self._broadcast("trade_settled", {
                "trade": trade_record,
                "equity_point": self._equity_curve[-1],
                "risk": risk,
                "strategy": self._serialize_strategy(),
            })

        elif event_type == "scanner":
            results: Dict[str, MarketMomentum] = data.get("results", {})
            active_sym = data.get("top_symbol", "")
            self._update_scanner_cache(results, active_sym)
            self._broadcast("scanner", {
                "last_scan_at": self._last_scan_at,
                "results": list(self._scanner_results),
                "current_symbol": active_sym,
            })

        elif event_type == "status":
            if "status" in data:
                self._status = data["status"]
            if "status_message" in data:
                self._status_message = data["status_message"]
            self._broadcast("status", {
                "status": self._status,
                "status_message": self._status_message,
                "current_symbol": self._bot.current_symbol if self._bot else self._active_config.SYMBOL,
                "client_connected": bool(self._bot and self._bot.client.is_connected),
                "login_id": self._bot.client.login_id if self._bot else "",
            })

    def _update_scanner_cache(self, results: Dict[str, MarketMomentum], active_symbol: str) -> None:
        sorted_items = sorted(results.values(), key=lambda m: m.pct_change, reverse=True)
        self._scanner_results = [
            {
                "rank": idx,
                "symbol": m.symbol,
                "price_5m_ago": round(m.price_5m_ago, m.pip_size),
                "current_price": round(m.current_price, m.pip_size),
                "pct_change": round(m.pct_change, 4),
                "pip_size": m.pip_size,
                "is_leader": idx == 1,
                "is_active": m.symbol == active_symbol,
            }
            for idx, m in enumerate(sorted_items, 1)
        ]
        self._last_scan_at = time.time()

    async def stop_bot(self) -> Dict[str, Any]:
        """Gracefully stop a running bot session."""
        async with self._lifecycle_lock:
            if self._bot and self._bot_task and not self._bot_task.done():
                self._status = "stopping"
                self._status_message = "Shutting down bot cleanly..."
                self._broadcast("status", {"status": self._status, "status_message": self._status_message})
                await self._bot.stop()
                try:
                    await asyncio.wait_for(self._bot_task, timeout=6.0)
                except asyncio.TimeoutError:
                    self._bot_task.cancel()
                    try:
                        await self._bot_task
                    except (asyncio.CancelledError, Exception):
                        pass
            self._status = "idle"
            self._status_message = "Stopped by user"
            self._active_trade = None
            snap = self.get_snapshot()
            self._broadcast("snapshot", snap)
            return snap

    async def reset_session(self) -> Dict[str, Any]:
        """Reset displayed session metrics when bot is not running."""
        async with self._lifecycle_lock:
            if self._bot_task and not self._bot_task.done():
                raise ValueError("Cannot reset while bot is running. Stop the bot first.")
            self._bot = None
            self._status = "idle"
            self._status_message = "Session reset and ready"
            self._started_at = None
            self._recent_ticks.clear()
            self._trades.clear()
            self._equity_curve.clear()
            self._last_signal = None
            self._last_tick = None
            self._active_trade = None
            snap = self.get_snapshot()
            self._broadcast("snapshot", snap)
            return snap

    async def run_market_scan(self, exclude_symbol: Optional[str] = None) -> Dict[str, Any]:
        """Execute an on-demand 5-minute momentum scan across all 13 Volatility Indices."""
        scanner = (
            self._bot.scanner
            if self._bot
            else MultiMarketScanner(
                symbols=list(CONFIG.SCANNER_SYMBOLS),
                public_ws_url=CONFIG.WS_URL_TEMPLATE,
            )
        )
        client = self._bot.client if (self._bot and self._bot.client.is_connected) else None
        top_symbol, top_pct, results = await scanner.scan_highest_momentum(
            client=client,
            exclude_symbol=exclude_symbol,
        )
        active_sym = self._bot.current_symbol if self._bot else top_symbol
        self._update_scanner_cache(results, active_sym)
        payload = {
            "top_symbol": top_symbol,
            "top_pct": round(top_pct, 4),
            "last_scan_at": self._last_scan_at,
            "results": list(self._scanner_results),
            "current_symbol": active_sym,
        }
        self._broadcast("scanner", payload)
        return payload

    async def run_backtest(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute Stage 1 Randomness Diagnostics & Stage 2 Walk-Forward Backtest
        for the Quantitative Parity Engine.
        """
        symbol = str(params.get("symbol", "1HZ100V")).strip().upper()
        tick_count = max(200, min(15000, int(params.get("ticks", 2000))))
        stake = max(0.35, float(params.get("stake", 0.35)))
        payout_mult = max(1.01, float(params.get("payout_multiplier", 1.8857)))
        buffer_size = max(100, min(5000, int(params.get("buffer_size", 2000))))
        min_ev = float(params.get("min_ev", 0.002))
        require_ci = bool(params.get("require_confidence_hurdle", False))
        source = str(params.get("source", "synthetic")).lower()  # synthetic | deriv

        if source == "deriv":
            client = DerivClient(
                app_id=CONFIG.APP_ID,
                api_token=CONFIG.API_TOKEN,
                ws_url_template=CONFIG.WS_URL_TEMPLATE,
            )
            connected = await client.connect()
            if not connected:
                raise ConnectionError("Could not connect to Deriv WebSocket to fetch historical ticks.")
            try:
                ticks = await fetch_paginated_ticks(client, symbol, target_ticks=tick_count)
            finally:
                await client.disconnect()
            if len(ticks) < 150:
                raise ValueError(f"Deriv returned only {len(ticks)} ticks for {symbol} (need >= 150).")
        else:
            # Deterministic-optional synthetic random walk for offline validation
            seed = params.get("seed")
            rng = random.Random(int(seed)) if seed not in (None, "") else random.Random()
            pip_size = resolve_pip_size(None, symbol)
            spot = 1250.50 if pip_size == 2 else (4864.835 if pip_size == 3 else 89.3331)
            epoch = int(time.time()) - tick_count
            ticks = []
            for _ in range(tick_count):
                spot += round(rng.uniform(-0.35, 0.35), pip_size)
                epoch += 1
                ticks.append(TickData(
                    symbol=symbol,
                    quote=spot,
                    pip_size=pip_size,
                    last_digit=StrategyEngine.extract_last_digit(spot, pip_size),
                    epoch=epoch,
                ))

        # Stage 1 + Stage 2 Threshold Audit
        audit_engine = ParityStrategyEngine(
            min_ticks_required=100,
            max_buffer_size=buffer_size,
            min_ev_threshold=min_ev,
            require_confidence_hurdle=False,
            stake_amount=stake,
            default_payout_multiplier=payout_mult,
        )
        audit_tester = ParityBacktester(strategy=audit_engine, stake=stake, payout_multiplier=payout_mult)
        audit = audit_tester.run_threshold_audit(ticks)

        # Also run single configured simulation for trade log & equity curve
        sim_engine = ParityStrategyEngine(
            min_ticks_required=100,
            max_buffer_size=buffer_size,
            min_ev_threshold=min_ev,
            require_confidence_hurdle=require_ci,
            stake_amount=stake,
            default_payout_multiplier=payout_mult,
        )
        sim_tester = ParityBacktester(strategy=sim_engine, stake=stake, payout_multiplier=payout_mult)
        sim_res = sim_tester.run_simulation(ticks)

        profiles_summary = []
        for key, prof in audit["profiles"].items():
            # Strip full per-trade list from profile summaries to keep payload lean
            profiles_summary.append({
                "key": key,
                "label": prof["label"],
                "total_trades": prof["total_trades"],
                "wins": prof["wins"],
                "losses": prof["losses"],
                "win_rate_pct": prof["win_rate_pct"],
                "break_even_pct": prof["break_even_pct"],
                "net_profit_usd": prof["net_profit_usd"],
                "roi_pct": prof["roi_pct"],
                "profit_factor": prof["profit_factor"],
                "max_drawdown_usd": prof["max_drawdown_usd"],
                "binom_p_vs_50": prof["binom_p_vs_50"],
                "binom_p_vs_breakeven": prof["binom_p_vs_breakeven"],
            })

        return {
            "symbol": symbol,
            "source": source,
            "ticks_analyzed": len(ticks),
            "stake": stake,
            "payout_multiplier": payout_mult,
            "break_even_pct": round((1.0 / payout_mult) * 100.0, 2),
            "randomness": audit["randomness"],
            "brier_score": audit["brier_score"],
            "profiles": profiles_summary,
            "configured_run": {
                "total_trades": sim_res["total_trades"],
                "wins": sim_res["wins"],
                "losses": sim_res["losses"],
                "win_rate_pct": sim_res["win_rate_pct"],
                "net_profit_usd": sim_res["net_profit_usd"],
                "roi_pct": sim_res["roi_pct"],
                "profit_factor": sim_res["profit_factor"],
                "max_drawdown_usd": sim_res["max_drawdown_usd"],
                "brier_score": sim_res["brier_score"],
                "binom_p_vs_50": sim_res["binom_p_vs_50"],
                "binom_p_vs_breakeven": sim_res["binom_p_vs_breakeven"],
                "equity_curve": [
                    {"trade_index": t["trade_index"], "equity": round(t["equity"], 4), "status": t["status"]}
                    for t in sim_res["trades"]
                ],
                "trades": sim_res["trades"][-100:],
            },
        }


BOT_MANAGER = BotManager()
